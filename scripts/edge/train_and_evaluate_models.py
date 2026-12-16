"""
Train and Evaluate Both GIN and EQGC Models on Bridge Detection Task

This script:
1. Loads stratified training and test data with configurable node counts
2. Trains both GIN and EQGC models
3. Evaluates their performance on bridge detection
4. Saves models and metrics
5. Compares performance

CLI Usage:
    python train_and_evaluate_models.py --seed 49 --samples-per-config 5
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "3"

import argparse
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple
import json

try:
    from torch_geometric.loader import DataLoader
except ImportError:
    from torch_geometric.data import DataLoader

# Local imports
from data import gen_stratified_data
from models import GINModel, EQGCModel

# Simple reproducibility function
def set_reproducibility(seed):
    import random
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ============================================================================
# Training Functions
# ============================================================================

def train_gin_model(
    model: GINModel,
    train_loader: DataLoader,
    epochs: int = 40,
    lr: float = 0.001,
    device: str = "cuda"
) -> Tuple[List[float], List[float]]:
    """
    Train GIN model on bridge detection task
    
    Args:
        model: GIN model instance
        train_loader: DataLoader for training data
        epochs: Number of training epochs
        lr: Learning rate
        device: Device to train on
        
    Returns:
        Tuple of (loss_history, accuracy_history)
    """
    print(f"\n{'='*60}")
    print(f"Training GIN Model")
    print(f"{'='*60}")
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()
    
    model.train()
    loss_history = []
    accuracy_history = []
    
    for epoch in range(epochs):
        epoch_loss = 0.0
        correct = 0
        total = 0
        
        for batch in train_loader:
            # Move batch to device
            batch.x = batch.x.to(device)
            batch.edge_index = batch.edge_index.to(device)
            batch.y = batch.y.to(device)
            if hasattr(batch, 'batch'):
                batch.batch = batch.batch.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            logits = model(batch)
            
            # Binary classification target
            target = batch.y.float().unsqueeze(1) if batch.y.dim() == 1 else batch.y.float()
            loss = criterion(logits, target)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Track metrics
            pred = (torch.sigmoid(logits) > 0.5).long()
            correct += (pred.squeeze() == batch.y).sum().item()
            total += batch.y.size(0)
            epoch_loss += loss.item()
        
        # Epoch statistics
        avg_loss = epoch_loss / len(train_loader)
        accuracy = correct / total
        loss_history.append(avg_loss)
        accuracy_history.append(accuracy)
        
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch + 1}/{epochs} - Loss: {avg_loss:.4f} - Acc: {accuracy:.4f}")
    
    print(f"\n✓ GIN Training completed. Final accuracy: {accuracy:.4f}")
    return loss_history, accuracy_history


def train_eqgc_model(
    model: EQGCModel,
    train_loader: DataLoader,
    epochs: int = 100,
    lr: float = 0.01,
    device: str = "cuda"
) -> Tuple[List[float], List[float]]:
    """
    Train EQGC model on bridge detection task
    
    Args:
        model: EQGC model instance
        train_loader: DataLoader for training data
        epochs: Number of training epochs
        lr: Learning rate
        device: Device to train on
        
    Returns:
        Tuple of (loss_history, accuracy_history)
    """
    print(f"\n{'='*60}")
    print(f"Training EQGC Model (Quantum GNN)")
    print(f"{'='*60}")
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, 0.99)
    criterion = nn.BCEWithLogitsLoss()
    
    model.train()
    loss_history = []
    accuracy_history = []
    
    for epoch in range(epochs):
        epoch_loss = 0.0
        correct = 0
        total = 0
        num_batches = len(train_loader)
        
        if (epoch + 1) % 10 == 0:
            print(f"\nEpoch {epoch + 1}/{epochs}")
        
        for i, batch in enumerate(train_loader):
            # Move batch to device
            batch = batch.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass (EQGC returns raw logits)
            logits = model(batch)
            
            # Prepare output and target for BCE loss
            out = logits.unsqueeze(0) if logits.dim() == 0 else logits
            target = batch.y.to(dtype=torch.float32)
            if target.dim() == 0:
                target = target.unsqueeze(0)
            target = target.view_as(out)
            
            loss = criterion(out, target)
            loss.backward()
            optimizer.step()
            
            # Track metrics
            pred = (torch.sigmoid(out) > 0.5).long()
            correct += (pred.squeeze() == batch.y).sum().item()
            total += batch.y.size(0)
            epoch_loss += loss.item()
        
        # Step scheduler
        scheduler.step()
        
        # Epoch statistics
        avg_loss = epoch_loss / len(train_loader)
        accuracy = correct / total
        loss_history.append(avg_loss)
        accuracy_history.append(accuracy)
        
        if (epoch + 1) % 10 == 0:
            print(f"  Average Loss: {avg_loss:.4f} - Accuracy: {accuracy:.4f}")
    
    print(f"\n✓ EQGC Training completed. Final accuracy: {accuracy:.4f}")
    return loss_history, accuracy_history


# ============================================================================
# Evaluation Functions
# ============================================================================

def evaluate_model(model, test_loader, device="cuda", model_type="GIN") -> Dict:
    """
    Evaluate model on test set
    
    Args:
        model: Model to evaluate
        test_loader: DataLoader for test data
        device: Device to evaluate on
        model_type: "GIN" or "EQGC"
        
    Returns:
        Dictionary with evaluation metrics
    """
    model.eval()
    correct = 0
    total = 0
    predictions = []
    targets = []
    confidences = []
    
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            
            # Forward pass
            logits = model(batch)
            
            # Get probability
            prob = torch.sigmoid(logits)
            pred = (prob > 0.5).long()
            
            # Track metrics
            correct += (pred.squeeze() == batch.y).sum().item()
            total += batch.y.size(0)
            
            predictions.extend(pred.cpu().numpy().flatten().tolist())
            targets.extend(batch.y.cpu().numpy().flatten().tolist())
            confidences.extend(prob.cpu().numpy().flatten().tolist())
    
    accuracy = correct / total
    
    # Calculate additional metrics
    predictions = np.array(predictions)
    targets = np.array(targets)
    confidences = np.array(confidences)
    
    # True Positives, False Positives, True Negatives, False Negatives
    tp = np.sum((predictions == 1) & (targets == 1))
    fp = np.sum((predictions == 1) & (targets == 0))
    tn = np.sum((predictions == 0) & (targets == 0))
    fn = np.sum((predictions == 0) & (targets == 1))
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "total_samples": int(total),
        "correct_predictions": int(correct),
        "confusion_matrix": {
            "true_positives": int(tp),
            "false_positives": int(fp),
            "true_negatives": int(tn),
            "false_negatives": int(fn)
        },
        "avg_confidence": float(np.mean(confidences))
    }


# ============================================================================
# Main Execution
# ============================================================================

def main():
    # Parse command-line arguments
    parser = argparse.ArgumentParser(
        description="Train GIN and EQGC models on bridge detection task"
    )
    parser.add_argument("--seed", type=int, default=49, help="Random seed (default: 49)")
    parser.add_argument("--device", type=str, default="cuda", help="Device (cuda/cpu)")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size (default: 1)")
    parser.add_argument("--gin-epochs", type=int, default=40, help="GIN training epochs (default: 40)")
    parser.add_argument("--eqgc-epochs", type=int, default=100, help="EQGC training epochs (default: 100)")
    parser.add_argument("--samples-per-config", type=int, default=5, 
                        help="Number of graphs per node count (default: 5)")
    parser.add_argument("--train-nodes", type=int, nargs="+", default=[6, 7, 8, 10, 14, 15],
                        help="Training node counts (default: 6 7 8 10 14 15)")
    parser.add_argument("--test-nodes", type=int, nargs="+", default=[9, 11, 12, 16],
                        help="Test node counts (default: 9 11 12 16)")
    parser.add_argument("--cache-data", type=str, default=None,
                        help="Path to cache/load dataset (e.g., cached_bridge_data.pt)")
    args = parser.parse_args()
    
    # Configuration from CLI args
    SEED = args.seed
    DEVICE = args.device if torch.cuda.is_available() else "cpu"
    BATCH_SIZE = args.batch_size
    GIN_EPOCHS = args.gin_epochs
    EQGC_EPOCHS = args.eqgc_epochs
    SAMPLES_PER_CONFIG = args.samples_per_config
    TRAIN_NODE_COUNTS = args.train_nodes
    TEST_NODE_COUNTS = args.test_nodes
    CACHE_PATH = args.cache_data
    
    # Training hyperparameters
    GIN_LR = 0.001
    EQGC_LR = 0.01
    
    # EQGC specific config
    N_QUBITS_PER_NODE = 1
    N_LAYERS = 2
    QUANTUM_SHOTS = 1000
    MLP_HIDDEN_DIM = 16
    
    # Set seed for reproducibility
    set_reproducibility(SEED)
    print(f"\n{'='*60}")
    print(f"Bridge Detection Task - Model Training & Evaluation")
    print(f"{'='*60}")
    print(f"Device: {DEVICE}")
    print(f"Seed: {SEED}")
    print(f"Samples per config: {SAMPLES_PER_CONFIG}")
    print(f"Training node counts: {TRAIN_NODE_COUNTS}")
    print(f"Test node counts: {TEST_NODE_COUNTS}")
    
    # Create results directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = Path(f"./model_comparison_results_{timestamp}_seed{SEED}")
    results_dir.mkdir(exist_ok=True, parents=True)
    print(f"Results directory: {results_dir}")
    
    # ========================================================================
    # 1. Load Data
    # ========================================================================
    print(f"\n{'='*60}")
    print(f"Step 1: Loading Stratified Data")
    print(f"{'='*60}")
    
    train_data, test_data, train_targets, test_targets = gen_stratified_data(
        train_node_counts=TRAIN_NODE_COUNTS,
        test_node_counts=TEST_NODE_COUNTS,
        samples_per_config=SAMPLES_PER_CONFIG,
        seed=SEED,
        cache_path=CACHE_PATH,
        verbose=True
    )
    
    print(f"Training samples: {len(train_data)}")
    print(f"Test samples: {len(test_data)}")
    
    # Analyze data distribution
    train_positive = sum([1 for d in train_data if d.y.item() == 1])
    test_positive = sum([1 for d in test_data if d.y.item() == 1])
    
    print(f"\nTraining set:")
    print(f"  - Positive (bridge) graphs: {train_positive}")
    print(f"  - Negative (two cycles) graphs: {len(train_data) - train_positive}")
    print(f"  - Balance: {train_positive/len(train_data):.1%} positive")
    print(f"\nTest set (BRIDGE GRAPHS ONLY - for explanation):")
    print(f"  - Positive (bridge) graphs: {test_positive}")
    print(f"  - Negative (two cycles) graphs: {len(test_data) - test_positive}")
    print(f"  - Purpose: Identify which nodes are bridge endpoints")
    
    # Create DataLoaders
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)
    
    # Sample graph statistics
    sample_graph = train_data[0]
    print(f"\nSample graph statistics:")
    print(f"  - Nodes: {sample_graph.num_nodes}")
    print(f"  - Edges: {sample_graph.num_edges}")
    print(f"  - Node features: {sample_graph.x.shape}")
    
    # ========================================================================
    # 2. Train GIN Model
    # ========================================================================
    print(f"\n{'='*60}")
    print(f"Step 2: Training GIN Model")
    print(f"{'='*60}")
    
    gin_model = GINModel(
        input_dim=1,  # Node feature dimension
        hidden_dim=128,
        output_dim=1,  # Binary classification
        device=DEVICE,
        num_layers=3,
        pooling="max"
    ).to(DEVICE)
    
    print(f"GIN Configuration:")
    print(f"  - Input dim: 1")
    print(f"  - Hidden dim: 128")
    print(f"  - Output dim: 1")
    print(f"  - Num layers: 3")
    print(f"  - Pooling: max")
    print(f"  - Epochs: {GIN_EPOCHS}")
    print(f"  - Learning rate: {GIN_LR}")
    
    gin_loss_history, gin_acc_history = train_gin_model(
        gin_model, train_loader, epochs=GIN_EPOCHS, lr=GIN_LR, device=DEVICE
    )
    
    # Evaluate GIN
    print(f"\nEvaluating GIN on test set...")
    gin_metrics = evaluate_model(gin_model, test_loader, device=DEVICE, model_type="GIN")
    
    print(f"\nGIN Test Results:")
    print(f"  - Accuracy: {gin_metrics['accuracy']:.4f}")
    print(f"  - Precision: {gin_metrics['precision']:.4f}")
    print(f"  - Recall: {gin_metrics['recall']:.4f}")
    print(f"  - F1 Score: {gin_metrics['f1_score']:.4f}")
    
    # Save GIN model
    gin_model_path = results_dir / f"gin_model_seed{SEED}.pt"
    torch.save({
        "model_state_dict": gin_model.state_dict(),
        "model_config": {
            "input_dim": 1,
            "hidden_dim": 128,
            "output_dim": 1,
            "num_layers": 3,
            "pooling": "max"
        },
        "metrics": gin_metrics,
        "loss_history": gin_loss_history,
        "accuracy_history": gin_acc_history
    }, gin_model_path)
    print(f"\n✓ GIN model saved to: {gin_model_path}")
    
    # ========================================================================
    # 3. Train EQGC Model
    # ========================================================================
    print(f"\n{'='*60}")
    print(f"Step 3: Training EQGC Model (Quantum GNN)")
    print(f"{'='*60}")
    
    eqgc_model = EQGCModel(
        n_layers=N_LAYERS,
        qb_per_node=N_QUBITS_PER_NODE,
        init_u3=False,
        mlp_hidden_dim=MLP_HIDDEN_DIM,
        mlp_n_outputs=1,  # Binary classification
        device=torch.device(DEVICE),
        verbose=False,
        quantum_shots=QUANTUM_SHOTS
    ).to(DEVICE)
    
    print(f"EQGC Configuration:")
    print(f"  - Qubits per node: {N_QUBITS_PER_NODE}")
    print(f"  - Quantum layers: {N_LAYERS}")
    print(f"  - MLP hidden dim: {MLP_HIDDEN_DIM}")
    print(f"  - MLP output dim: 1")
    print(f"  - Quantum shots: {QUANTUM_SHOTS}")
    print(f"  - Epochs: {EQGC_EPOCHS}")
    print(f"  - Learning rate: {EQGC_LR}")
    
    eqgc_loss_history, eqgc_acc_history = train_eqgc_model(
        eqgc_model, train_loader, epochs=EQGC_EPOCHS, lr=EQGC_LR, device=DEVICE
    )
    
    # Evaluate EQGC
    print(f"\nEvaluating EQGC on test set...")
    eqgc_metrics = evaluate_model(eqgc_model, test_loader, device=DEVICE, model_type="EQGC")
    
    print(f"\nEQGC Test Results:")
    print(f"  - Accuracy: {eqgc_metrics['accuracy']:.4f}")
    print(f"  - Precision: {eqgc_metrics['precision']:.4f}")
    print(f"  - Recall: {eqgc_metrics['recall']:.4f}")
    print(f"  - F1 Score: {eqgc_metrics['f1_score']:.4f}")
    
    # Save EQGC model
    eqgc_model_path = results_dir / f"eqgc_model_seed{SEED}.pt"
    torch.save({
        "model_state_dict": eqgc_model.state_dict(),
        "model_config": {
            "n_layers": N_LAYERS,
            "qb_per_node": N_QUBITS_PER_NODE,
            "mlp_hidden_dim": MLP_HIDDEN_DIM,
            "mlp_n_outputs": 1,
            "quantum_shots": QUANTUM_SHOTS
        },
        "metrics": eqgc_metrics,
        "loss_history": eqgc_loss_history,
        "accuracy_history": eqgc_acc_history
    }, eqgc_model_path)
    print(f"\n✓ EQGC model saved to: {eqgc_model_path}")
    
    # ========================================================================
    # 4. Compare Results
    # ========================================================================
    print(f"\n{'='*60}")
    print(f"Step 4: Model Comparison")
    print(f"{'='*60}")
    
    comparison = {
        "GIN": gin_metrics,
        "EQGC": eqgc_metrics,
        "training_info": {
            "seed": SEED,
            "device": DEVICE,
            "timestamp": timestamp,
            "gin_epochs": GIN_EPOCHS,
            "eqgc_epochs": EQGC_EPOCHS,
            "train_samples": len(train_data),
            "test_samples": len(test_data)
        }
    }
    
    # Save comparison
    comparison_path = results_dir / "model_comparison.json"
    with open(comparison_path, 'w') as f:
        json.dump(comparison, f, indent=2)
    
    print(f"\nComparison Summary:")
    print(f"\n{'Model':<10} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1':<12}")
    print(f"{'-'*58}")
    print(f"{'GIN':<10} {gin_metrics['accuracy']:<12.4f} {gin_metrics['precision']:<12.4f} {gin_metrics['recall']:<12.4f} {gin_metrics['f1_score']:<12.4f}")
    print(f"{'EQGC':<10} {eqgc_metrics['accuracy']:<12.4f} {eqgc_metrics['precision']:<12.4f} {eqgc_metrics['recall']:<12.4f} {eqgc_metrics['f1_score']:<12.4f}")
    
    # Determine winner
    if gin_metrics['accuracy'] > eqgc_metrics['accuracy']:
        winner = "GIN"
        margin = gin_metrics['accuracy'] - eqgc_metrics['accuracy']
    elif eqgc_metrics['accuracy'] > gin_metrics['accuracy']:
        winner = "EQGC"
        margin = eqgc_metrics['accuracy'] - gin_metrics['accuracy']
    else:
        winner = "TIE"
        margin = 0.0
    
    print(f"\n{'='*60}")
    if winner != "TIE":
        print(f"Winner: {winner} (margin: +{margin:.4f} accuracy)")
    else:
        print(f"Result: TIE")
    print(f"{'='*60}")
    
    print(f"\n✓ All results saved to: {results_dir}")
    print(f"  - {gin_model_path.name}")
    print(f"  - {eqgc_model_path.name}")
    print(f"  - {comparison_path.name}")
    
    return comparison


if __name__ == "__main__":
    main()
