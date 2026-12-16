"""
Train EQGC Model with Memory Tracking

This script trains only the EQGC model with detailed memory monitoring
to identify OOM issues and optimize resource usage.

Usage:
    python train_eqgc_with_memory_tracking.py --seed 49 --batch-size 1
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "3"

import argparse
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from datetime import datetime
import json
import gc
import psutil
import time

try:
    from torch_geometric.loader import DataLoader
except ImportError:
    from torch_geometric.data import DataLoader

# Local imports
from data import gen_stratified_data
from models import EQGCModel


# ============================================================================
# Memory Tracking Utilities
# ============================================================================

class MemoryTracker:
    """Track GPU and CPU memory usage"""
    
    def __init__(self, device="cuda", log_file=None):
        self.device = device
        self.log_file = log_file
        self.logs = []
        
        if log_file:
            with open(log_file, 'w') as f:
                f.write("timestamp,event,gpu_allocated_mb,gpu_reserved_mb,gpu_free_mb,cpu_percent,cpu_available_gb\n")
    
    def get_gpu_memory(self):
        """Get GPU memory stats in MB"""
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / (1024**2)
            reserved = torch.cuda.memory_reserved() / (1024**2)
            total = torch.cuda.get_device_properties(0).total_memory / (1024**2)
            free = total - allocated
            return allocated, reserved, free, total
        return 0, 0, 0, 0
    
    def get_cpu_memory(self):
        """Get CPU memory stats"""
        mem = psutil.virtual_memory()
        return mem.percent, mem.available / (1024**3)  # GB
    
    def log(self, event: str, print_console: bool = True):
        """Log memory usage"""
        gpu_alloc, gpu_res, gpu_free, gpu_total = self.get_gpu_memory()
        cpu_percent, cpu_avail = self.get_cpu_memory()
        
        timestamp = datetime.now().strftime("%H:%M:%S")
        
        log_entry = {
            "timestamp": timestamp,
            "event": event,
            "gpu_allocated_mb": f"{gpu_alloc:.2f}",
            "gpu_reserved_mb": f"{gpu_res:.2f}",
            "gpu_free_mb": f"{gpu_free:.2f}",
            "gpu_total_mb": f"{gpu_total:.2f}",
            "cpu_percent": f"{cpu_percent:.1f}",
            "cpu_available_gb": f"{cpu_avail:.2f}"
        }
        
        self.logs.append(log_entry)
        
        if print_console:
            print(f"[{timestamp}] {event}")
            print(f"  GPU: {gpu_alloc:.0f}MB allocated, {gpu_free:.0f}MB free (total: {gpu_total:.0f}MB)")
            print(f"  CPU: {cpu_percent:.1f}% used, {cpu_avail:.2f}GB available")
        
        if self.log_file:
            with open(self.log_file, 'a') as f:
                f.write(f"{timestamp},{event},{gpu_alloc:.2f},{gpu_res:.2f},{gpu_free:.2f},{cpu_percent:.1f},{cpu_avail:.2f}\n")
        
        return log_entry
    
    def clear_cache(self):
        """Clear GPU cache"""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()


def set_reproducibility(seed):
    """Set random seeds"""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================================
# Training with Memory Tracking
# ============================================================================

def train_eqgc_with_tracking(
    model: EQGCModel,
    train_loader: DataLoader,
    tracker: MemoryTracker,
    epochs: int = 100,
    lr: float = 0.01,
    device: str = "cuda",
    checkpoint_every: int = 20,
    checkpoint_dir: Path = None
):
    """Train EQGC model with detailed memory tracking"""
    
    print(f"\n{'='*70}")
    print(f"Training EQGC Model with Memory Tracking")
    print(f"{'='*70}")
    
    tracker.log("Training Start", print_console=True)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, 0.99)
    criterion = nn.BCEWithLogitsLoss()
    
    model.train()
    loss_history = []
    accuracy_history = []
    memory_history = []
    
    try:
        for epoch in range(epochs):
            epoch_start_time = time.time()
            epoch_loss = 0.0
            correct = 0
            total = 0
            
            if epoch == 0 or (epoch + 1) % 10 == 0:
                print(f"\n{'='*70}")
                print(f"Epoch {epoch + 1}/{epochs}")
                print(f"{'='*70}")
                tracker.log(f"Epoch {epoch+1} Start", print_console=True)
            
            for batch_idx, batch in enumerate(train_loader):
                try:
                    # Log first batch memory
                    if epoch == 0 and batch_idx == 0:
                        tracker.log(f"Before First Forward Pass", print_console=True)
                    
                    # Move batch to device
                    batch = batch.to(device)
                    
                    if epoch == 0 and batch_idx == 0:
                        tracker.log(f"After Batch to Device (nodes={batch.num_nodes}, edges={batch.num_edges})", 
                                  print_console=True)
                    
                    optimizer.zero_grad()
                    
                    # Forward pass
                    logits = model(batch)
                    
                    if epoch == 0 and batch_idx == 0:
                        tracker.log(f"After Forward Pass", print_console=True)
                    
                    # Prepare target
                    out = logits.unsqueeze(0) if logits.dim() == 0 else logits
                    target = batch.y.to(dtype=torch.float32)
                    if target.dim() == 0:
                        target = target.unsqueeze(0)
                    target = target.view_as(out)
                    
                    # Compute loss
                    loss = criterion(out, target)
                    
                    if epoch == 0 and batch_idx == 0:
                        tracker.log(f"After Loss Computation", print_console=True)
                    
                    # Backward pass
                    loss.backward()
                    
                    if epoch == 0 and batch_idx == 0:
                        tracker.log(f"After Backward Pass", print_console=True)
                    
                    optimizer.step()
                    
                    if epoch == 0 and batch_idx == 0:
                        tracker.log(f"After Optimizer Step", print_console=True)
                    
                    # Track metrics
                    pred = (torch.sigmoid(out) > 0.5).long()
                    correct += (pred.squeeze() == batch.y).sum().item()
                    total += batch.y.size(0)
                    epoch_loss += loss.item()
                    
                    # Clear batch from GPU
                    del batch, logits, out, target, loss, pred
                    if epoch == 0 and batch_idx == 0:
                        tracker.clear_cache()
                        tracker.log(f"After Clearing Batch", print_console=True)
                
                except RuntimeError as e:
                    if "out of memory" in str(e):
                        print(f"\n{'!'*70}")
                        print(f"OUT OF MEMORY ERROR at Epoch {epoch+1}, Batch {batch_idx}")
                        print(f"{'!'*70}")
                        tracker.log(f"OOM Error - Epoch {epoch+1} Batch {batch_idx}", print_console=True)
                        raise e
                    else:
                        raise e
            
            # Step scheduler
            scheduler.step()
            
            # Epoch statistics
            epoch_time = time.time() - epoch_start_time
            avg_loss = epoch_loss / len(train_loader)
            accuracy = correct / total
            loss_history.append(avg_loss)
            accuracy_history.append(accuracy)
            
            mem_log = tracker.log(f"Epoch {epoch+1} End", print_console=False)
            memory_history.append(mem_log)
            
            if (epoch + 1) % 10 == 0:
                print(f"\n  Loss: {avg_loss:.4f} | Accuracy: {accuracy:.4f} | Time: {epoch_time:.1f}s")
                tracker.log(f"Epoch {epoch+1} Summary", print_console=True)
            
            # Checkpoint
            if checkpoint_dir and (epoch + 1) % checkpoint_every == 0:
                checkpoint_path = checkpoint_dir / f"eqgc_checkpoint_epoch{epoch+1}.pt"
                torch.save({
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "loss_history": loss_history,
                    "accuracy_history": accuracy_history
                }, checkpoint_path)
                print(f"  Checkpoint saved: {checkpoint_path.name}")
        
        print(f"\n✓ Training completed successfully!")
        tracker.log("Training Complete", print_console=True)
        
    except Exception as e:
        print(f"\n✗ Training failed: {e}")
        tracker.log(f"Training Failed: {e}", print_console=True)
        raise e
    
    return loss_history, accuracy_history, memory_history


# ============================================================================
# Evaluation
# ============================================================================

def evaluate_model(model, test_loader, tracker: MemoryTracker, device="cuda"):
    """Evaluate with memory tracking"""
    tracker.log("Evaluation Start", print_console=True)
    
    model.eval()
    correct = 0
    total = 0
    predictions = []
    targets = []
    confidences = []
    
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            logits = model(batch)
            prob = torch.sigmoid(logits)
            pred = (prob > 0.5).long()
            
            correct += (pred.squeeze() == batch.y).sum().item()
            total += batch.y.size(0)
            
            predictions.extend(pred.cpu().numpy().flatten().tolist())
            targets.extend(batch.y.cpu().numpy().flatten().tolist())
            confidences.extend(prob.cpu().numpy().flatten().tolist())
    
    accuracy = correct / total
    predictions = np.array(predictions)
    targets = np.array(targets)
    
    tp = np.sum((predictions == 1) & (targets == 1))
    fp = np.sum((predictions == 1) & (targets == 0))
    tn = np.sum((predictions == 0) & (targets == 0))
    fn = np.sum((predictions == 0) & (targets == 1))
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    tracker.log("Evaluation Complete", print_console=True)
    
    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "total_samples": int(total),
        "correct_predictions": int(correct)
    }


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Train EQGC with Memory Tracking")
    parser.add_argument("--seed", type=int, default=49)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch-size", type=int, default=1, 
                       help="Batch size (increase to test memory limits)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--samples-per-config", type=int, default=5)
    parser.add_argument("--train-nodes", type=int, nargs="+", default=[6, 7, 8, 10, 14, 15])
    parser.add_argument("--test-nodes", type=int, nargs="+", default=[9, 11, 12, 16])
    parser.add_argument("--checkpoint-every", type=int, default=20)
    parser.add_argument("--quantum-shots", type=int, default=1000,
                       help="Quantum circuit shots (reduce to save memory)")
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--mlp-hidden", type=int, default=16)
    args = parser.parse_args()
    
    # Setup
    DEVICE = args.device if torch.cuda.is_available() else "cpu"
    set_reproducibility(args.seed)
    
    # Create results directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = Path(f"./eqgc_memory_tracked_{timestamp}_seed{args.seed}")
    results_dir.mkdir(exist_ok=True)
    
    print(f"\n{'='*70}")
    print(f"EQGC Training with Memory Tracking")
    print(f"{'='*70}")
    print(f"Results: {results_dir}")
    print(f"Device: {DEVICE}")
    print(f"Seed: {args.seed}")
    print(f"Batch size: {args.batch_size}")
    print(f"Quantum shots: {args.quantum_shots}")
    
    # Initialize memory tracker
    log_file = results_dir / "memory_log.csv"
    tracker = MemoryTracker(device=DEVICE, log_file=log_file)
    tracker.log("Script Start", print_console=True)
    
    # Load data
    print(f"\n{'='*70}")
    print(f"Loading Data")
    print(f"{'='*70}")
    
    train_data, test_data, train_targets, test_targets = gen_stratified_data(
        train_node_counts=args.train_nodes,
        test_node_counts=args.test_nodes,
        samples_per_config=args.samples_per_config,
        seed=args.seed,
        verbose=True
    )
    
    print(f"Training samples: {len(train_data)}")
    print(f"Test samples: {len(test_data)}")
    
    tracker.log(f"Data Loaded ({len(train_data)} train, {len(test_data)} test)", print_console=True)
    
    # Create DataLoaders
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False)
    
    # Initialize model
    print(f"\n{'='*70}")
    print(f"Initializing EQGC Model")
    print(f"{'='*70}")
    
    tracker.log("Before Model Initialization", print_console=True)
    
    model = EQGCModel(
        n_layers=args.n_layers,
        qb_per_node=1,
        init_u3=False,
        mlp_hidden_dim=args.mlp_hidden,
        mlp_n_outputs=1,
        device=torch.device(DEVICE),
        verbose=False,
        quantum_shots=args.quantum_shots
    ).to(DEVICE)
    
    print(f"EQGC Configuration:")
    print(f"  - Qubits per node: 1")
    print(f"  - Quantum layers: {args.n_layers}")
    print(f"  - MLP hidden dim: {args.mlp_hidden}")
    print(f"  - Quantum shots: {args.quantum_shots}")
    print(f"  - Epochs: {args.epochs}")
    print(f"  - Learning rate: {args.lr}")
    
    tracker.log("After Model Initialization", print_console=True)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel Parameters:")
    print(f"  - Total: {total_params:,}")
    print(f"  - Trainable: {trainable_params:,}")
    
    # Train
    try:
        loss_history, acc_history, mem_history = train_eqgc_with_tracking(
            model, train_loader, tracker,
            epochs=args.epochs,
            lr=args.lr,
            device=DEVICE,
            checkpoint_every=args.checkpoint_every,
            checkpoint_dir=results_dir
        )
        
        # Evaluate
        print(f"\n{'='*70}")
        print(f"Evaluation")
        print(f"{'='*70}")
        
        metrics = evaluate_model(model, test_loader, tracker, device=DEVICE)
        
        print(f"\nTest Results:")
        print(f"  - Accuracy: {metrics['accuracy']:.4f}")
        print(f"  - Precision: {metrics['precision']:.4f}")
        print(f"  - Recall: {metrics['recall']:.4f}")
        print(f"  - F1 Score: {metrics['f1_score']:.4f}")
        
        # Save final model
        model_path = results_dir / f"eqgc_model_final_seed{args.seed}.pt"
        torch.save({
            "model_state_dict": model.state_dict(),
            "model_config": {
                "n_layers": args.n_layers,
                "qb_per_node": 1,
                "mlp_hidden_dim": args.mlp_hidden,
                "mlp_n_outputs": 1,
                "quantum_shots": args.quantum_shots
            },
            "metrics": metrics,
            "loss_history": loss_history,
            "accuracy_history": acc_history
        }, model_path)
        
        print(f"\n✓ Model saved: {model_path}")
        
        # Save metrics
        results = {
            "config": vars(args),
            "metrics": metrics,
            "training": {
                "loss_history": loss_history,
                "accuracy_history": acc_history
            },
            "memory_stats": {
                "peak_gpu_mb": max(float(m["gpu_allocated_mb"]) for m in mem_history),
                "avg_gpu_mb": np.mean([float(m["gpu_allocated_mb"]) for m in mem_history])
            }
        }
        
        with open(results_dir / "results.json", 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n✓ Results saved to: {results_dir}")
        print(f"  - Memory log: {log_file}")
        print(f"  - Model: {model_path.name}")
        print(f"  - Metrics: results.json")
        
    except Exception as e:
        print(f"\n{'='*70}")
        print(f"ERROR: {e}")
        print(f"{'='*70}")
        tracker.log(f"Training Failed: {e}", print_console=True)
        
        # Save error log
        with open(results_dir / "error.txt", 'w') as f:
            f.write(f"Error: {e}\n")
            f.write(f"Type: {type(e).__name__}\n")
            import traceback
            f.write(traceback.format_exc())
        
        raise e


if __name__ == "__main__":
    main()
