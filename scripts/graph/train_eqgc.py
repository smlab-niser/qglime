"""
Training script for EQGC model on TUDataset graphs (e.g., FRANKENSTEIN)

Adapted for quantum GNN with proper sampling and evaluation on graph classification tasks.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss
from torch.optim import Adam
from torch.optim.lr_scheduler import ExponentialLR
from torch_geometric.data import DataLoader
from torch_geometric.datasets import TUDataset
from torch_geometric.utils import degree
from tqdm import tqdm

# Local imports
from models import EQGCModel
from utils import fix_seed


class NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder for numpy types"""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def train_epoch(
    model: EQGCModel,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    use_bce: bool = False,
    scheduler: torch.optim.lr_scheduler.LRScheduler = None,
) -> float:
    """Train for one epoch"""
    model.train()
    
    if use_bce:
        criterion = BCEWithLogitsLoss()
    else:
        criterion = CrossEntropyLoss()
    
    total_loss = 0.0
    
    for batch in tqdm(dataloader, desc="train steps", leave=False, dynamic_ncols=True):
        batch = batch.to(device)
        optimizer.zero_grad()
        
        # Forward pass (with quantum sampling in training)
        output = model(batch, sample_in_eval=False)
        
        # Handle different output formats
        if use_bce:
            # For binary classification with single output
            loss = criterion(output.squeeze(), batch.y.float())
        else:
            # For multi-class classification
            if output.dim() == 1:
                output = output.unsqueeze(0)
            loss = criterion(output, batch.y)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    
    # Update learning rate after epoch
    if scheduler is not None:
        scheduler.step()
    
    return total_loss / len(dataloader)


@torch.no_grad()
def evaluate(
    model: EQGCModel,
    dataloader: DataLoader,
    device: torch.device,
    use_bce: bool = False,
) -> Dict[str, float]:
    """Evaluate model"""
    model.eval()
    
    total_correct = 0
    total_samples = 0
    all_preds = []
    all_labels = []
    
    for batch in tqdm(dataloader, desc="eval steps", leave=False, dynamic_ncols=True):
        batch = batch.to(device)
        
        # Forward pass (with quantum sampling in eval)
        output = model(batch, sample_in_eval=True)
        
        # Get predictions
        if use_bce:
            pred = (torch.sigmoid(output.squeeze()) > 0.5).long()
        else:
            if output.dim() == 1:
                output = output.unsqueeze(0)
            pred = output.argmax(dim=-1)
        
        total_correct += int((pred == batch.y).sum())
        total_samples += batch.y.size(0)
        
        all_preds.extend(pred.cpu().numpy().tolist())
        all_labels.extend(batch.y.cpu().numpy().tolist())
    
    accuracy = total_correct / total_samples
    
    return {
        "accuracy": accuracy,
        "predictions": all_preds,
        "labels": all_labels,
    }


def plot_training_curves(history: Dict[str, list], save_path: Path):
    """Plot and save training curves"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Loss curve
    axes[0].plot(history["train_loss"], label="Train Loss", linewidth=2)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy curves
    axes[1].plot(history["train_acc"], label="Train Acc", linewidth=2)
    axes[1].plot(history["test_acc"], label="Test Acc", linewidth=2)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Training & Test Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved training curves to {save_path}")


def save_results(
    model: EQGCModel,
    history: Dict[str, list],
    config: Dict[str, Any],
    save_dir: Path,
):
    """Save model, history, and config"""
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Save model state dict
    model_path = save_dir / "model.pt"
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_config': {
            'n_layers': model.n_layers,
            'qb_per_node': model.qb_per_node,
            'init_u3': model.init_u3,
            'mlp_hidden_dim': model.mlp_hidden_dim,
            'mlp_n_outputs': model.mlp_n_outputs,
            'quantum_shots': model.quantum_shots,
        }
    }, model_path)
    print(f"Saved model state dict to {model_path}")
    
    # Save entire model (for compatibility with explain scripts)
    model_full_path = save_dir / f"EQGC_{config['dataset']}.model"
    torch.save(model, model_full_path)
    print(f"Saved full model to {model_full_path}")
    
    # Save training history
    history_path = save_dir / "training_history.json"
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2, cls=NumpyEncoder)
    print(f"Saved training history to {history_path}")
    
    # Save config
    config_path = save_dir / "config.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2, cls=NumpyEncoder)
    print(f"Saved config to {config_path}")
    
    # Plot training curves
    plot_path = save_dir / "training_curves.png"
    plot_training_curves(history, plot_path)


def main():
    parser = argparse.ArgumentParser(description="Train EQGC model on TUDataset graphs")
    parser.add_argument("--dataset", type=str, default="FRANKENSTEIN",
                        help="Name of TUDataset to load (default: FRANKENSTEIN)")
    parser.add_argument("--max_nodes", type=int, default=15,
                        help="Maximum number of nodes per graph (default: 15)")
    parser.add_argument("--n_layers", type=int, default=2,
                        help="Number of quantum layers")
    parser.add_argument("--qb_per_node", type=int, default=1,
                        help="Number of qubits per node (WARNING: total qubits = qb_per_node * max_nodes)")
    parser.add_argument("--mlp_hidden_dim", type=int, default=32,
                        help="Hidden dimension of MLP aggregator")
    parser.add_argument("--mlp_n_outputs", type=int, default=2,
                        help="Number of outputs from aggregator (num_classes for CrossEntropy)")
    parser.add_argument("--init_u3", action="store_true", default=True,
                        help="Use U3 initialization for quantum circuit (default: True)")
    parser.add_argument("--no-init-u3", dest="init_u3", action="store_false",
                        help="Disable U3 initialization")
    parser.add_argument("--quantum_shots", type=int, default=1000,
                        help="Number of quantum measurement shots")
    parser.add_argument("--lr", type=float, default=0.01,
                        help="Learning rate")
    parser.add_argument("--epochs", type=int, default=100,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Batch size (WARNING: EQGC with batch_size>1 may cause issues)")
    parser.add_argument("--train_split", type=float, default=0.8,
                        help="Fraction of data for training (default: 0.8)")
    parser.add_argument("--seed", type=int, default=49,
                        help="Random seed")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to use for training")
    parser.add_argument("--save_dir", type=str, default=None,
                        help="Directory to save results")
    parser.add_argument("--use_bce", action="store_true",
                        help="Use BCEWithLogitsLoss instead of CrossEntropyLoss (set mlp_n_outputs=1)")
    
    args = parser.parse_args()
    
    # Validate args
    if args.use_bce and args.mlp_n_outputs != 1:
        print("WARNING: Using BCEWithLogitsLoss requires mlp_n_outputs=1. Setting it now.")
        args.mlp_n_outputs = 1
    
    total_qubits = args.qb_per_node * args.max_nodes
    if total_qubits > 14:
        print(f" WARNING: Total qubits = {args.qb_per_node} × {args.max_nodes} = {total_qubits}")
        print(f"    This EXCEEDS the recommended limit of 14 qubits (requires ~60GB+ RAM)")
        print(f"    Training may be VERY SLOW or run out of memory!")
    
    if not args.init_u3:
        print("WARNING: init_u3 is False - node features will NOT be encoded into the initial quantum state.")
        print("         This may prevent the model from learning patterns in the data.")
        print("         Consider using --init_u3 to enable feature encoding.")
    
    # Set reproducibility
    fix_seed(args.seed)
    device = torch.device(args.device)
    
    # Create save directory
    if args.save_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_dir = Path(__file__).parent / "results" / f"eqgc_{args.dataset}_{timestamp}"
    else:
        save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 80)
    print(f"Training EQGC Model on {args.dataset} Dataset")
    print("=" * 80)
    print(f"Device: {device}")
    print(f"Seed: {args.seed}")
    print(f"Max nodes per graph: {args.max_nodes}")
    print(f"Quantum layers: {args.n_layers}")
    print(f"Qubits per node: {args.qb_per_node}")
    print(f"Total qubits (max): {total_qubits}")
    print(f"Quantum shots: {args.quantum_shots}")
    print(f"MLP hidden dim: {args.mlp_hidden_dim}")
    print(f"MLP outputs: {args.mlp_n_outputs}")
    print(f"Init U3: {args.init_u3}")
    print(f"Loss: {'BCEWithLogitsLoss' if args.use_bce else 'CrossEntropyLoss'}")
    print(f"Learning rate: {args.lr}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Train/Test split: {args.train_split:.1%}/{1-args.train_split:.1%}")
    print(f"Save dir: {save_dir}")
    print("=" * 80)
    
    # Load dataset
    print(f"\nLoading TUDataset '{args.dataset}'...")
    path = (Path(__file__).parent / "data").resolve()
    # Don't use node_attr - let preprocessing create simple degree features for EQGC
    dataset_full = TUDataset(path, name=args.dataset, use_node_attr=False)
    
    # Filter to graphs with <= max_nodes
    dataset = [data for data in dataset_full if data.num_nodes <= args.max_nodes]
    print(f"Filtered dataset size: {len(dataset)} (≤{args.max_nodes} nodes)")
    
    if len(dataset) == 0:
        print("ERROR: No graphs remaining after filtering! Try increasing --max_nodes")
        return
    
    # Dataset statistics
    node_counts = [d.num_nodes for d in dataset]
    print(f"\nDataset statistics:")
    print(f"  Node count - min: {np.min(node_counts)}, max: {np.max(node_counts)}, mean: {np.mean(node_counts):.2f}")
    
    # Preprocess: ensure node features exist
    print("\nPreprocessing node features...")
    
    # Check if features already exist and are suitable
    if hasattr(dataset[0], 'x') and dataset[0].x is not None:
        existing_dim = dataset[0].x.shape[1]
        if 2 <= existing_dim <= 3:
            # Perfect for EQGC - use as is
            print(f"  Using existing {existing_dim}D features (OPTIMAL for init_u3)")
        elif existing_dim > 3:
            # Too many features - need to reduce
            print(f"  Reducing {existing_dim}D features to 3D (selecting first 3 dims)")
            for d in dataset:
                d.x = d.x[:, :3]  # Use only first 3 features
        else:
            # 1D - add degree as 2nd feature
            print(f"  Expanding 1D features to 2D (adding degree)")
            for d in dataset:
                deg = degree(d.edge_index[0], d.num_nodes).unsqueeze(1)
                d.x = torch.cat([d.x, deg], dim=1)
    else:
        # No features - create from degree
        print("  Creating 2D features from degree")
        for d in dataset:
            deg = degree(d.edge_index[0], d.num_nodes).unsqueeze(1)
            d.x = torch.cat([deg, deg**2], dim=1)
    
    num_features = dataset[0].num_features
    
    # Check class distribution first to get correct num_classes
    labels = [int(d.y.item()) for d in dataset]
    unique_labels, counts = np.unique(labels, return_counts=True)
    num_classes = len(unique_labels)
    
    print(f"  Feature dim: {num_features}")
    print(f"  Num classes: {num_classes}")
    print(f"\nClass distribution:")
    for label, count in zip(unique_labels, counts):
        print(f"  Class {label}: {count} graphs ({100*count/len(dataset):.1f}%)")
    
    # Train/test split with shuffling
    import random
    random.seed(args.seed)
    indices = list(range(len(dataset)))
    random.shuffle(indices)
    
    n_train = int(len(dataset) * args.train_split)
    train_indices = indices[:n_train]
    test_indices = indices[n_train:]
    
    train_dataset = [dataset[i] for i in train_indices]
    test_dataset = [dataset[i] for i in test_indices]
    
    # Verify split balance
    train_labels = [int(dataset[i].y.item()) for i in train_indices]
    test_labels = [int(dataset[i].y.item()) for i in test_indices]
    train_counts = np.unique(train_labels, return_counts=True)[1]
    test_counts = np.unique(test_labels, return_counts=True)[1]
    
    print(f"\nTrain/Test split: {len(train_dataset)}/{len(test_dataset)}")
    print(f"  Train classes: {dict(zip(unique_labels, train_counts))}")
    print(f"  Test classes: {dict(zip(unique_labels, test_counts))}")
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Create model
    print("\nCreating EQGC model...")
    # Auto-adjust init_u3 if feature dim < 2
    init_u3 = args.init_u3
    if init_u3 and num_features < 2:
        print(f"   Feature dim ({num_features}) < 2, disabling init_u3")
        init_u3 = False
    
    model = EQGCModel(
        n_layers=args.n_layers,
        qb_per_node=args.qb_per_node,
        init_u3=init_u3,
        mlp_hidden_dim=args.mlp_hidden_dim,
        mlp_n_outputs=args.mlp_n_outputs,
        device=device,
        verbose=False,
        quantum_shots=args.quantum_shots,
    )
    
    print(f"\nModel architecture:")
    print(model)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Optimizer and scheduler
    optimizer = Adam(model.parameters(), lr=args.lr)
    scheduler = ExponentialLR(optimizer, gamma=0.99)
    
    # Training loop
    print("\nStarting training...")
    history = {
        "train_loss": [],
        "train_acc": [],
        "test_acc": [],
    }
    
    best_test_acc = 0.0
    best_epoch = 0
    
    with tqdm(range(1, args.epochs + 1), desc="Epochs", dynamic_ncols=True) as pbar:
        for epoch in pbar:
            pbar.set_description(f"Epoch {epoch}/{args.epochs}")
            
            # Train
            train_loss = train_epoch(model, train_loader, optimizer, device, use_bce=args.use_bce, scheduler=scheduler)
            
            # Evaluate
            train_results = evaluate(model, train_loader, device, use_bce=args.use_bce)
            test_results = evaluate(model, test_loader, device, use_bce=args.use_bce)
            
            train_acc = train_results["accuracy"]
            test_acc = test_results["accuracy"]
            
            # Update history
            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)
            history["test_acc"].append(test_acc)
            
            # Track best model
            if test_acc > best_test_acc:
                best_test_acc = test_acc
                best_epoch = epoch
                # Save best model
                best_model_path = save_dir / "best_model.pt"
                torch.save(model.state_dict(), best_model_path)
            
            # Update progress bar
            lr = optimizer.param_groups[0]["lr"] if optimizer.param_groups else 0.0
            pbar.set_postfix_str(
                f"Loss={train_loss:.4f} Train={train_acc:.3f} Test={test_acc:.3f} Best={best_test_acc:.3f}@{best_epoch} LR={lr:.4f}"
            )
    
    print("\n" + "=" * 80)
    print("Training Complete!")
    print("=" * 80)
    print(f"Final Train Loss: {history['train_loss'][-1]:.4f}")
    print(f"Final Train Acc: {history['train_acc'][-1]:.4f}")
    print(f"Final Test Acc: {history['test_acc'][-1]:.4f}")
    print(f"Best Test Acc: {best_test_acc:.4f} (epoch {best_epoch})")
    print("=" * 80)
    
    # Save results
    config = {
        "model_type": "EQGC",
        "dataset": args.dataset,
        "max_nodes": args.max_nodes,
        "n_layers": args.n_layers,
        "qb_per_node": args.qb_per_node,
        "total_qubits": total_qubits,
        "mlp_hidden_dim": args.mlp_hidden_dim,
        "mlp_n_outputs": args.mlp_n_outputs,
        "init_u3": args.init_u3,
        "quantum_shots": args.quantum_shots,
        "learning_rate": args.lr,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "train_split": args.train_split,
        "seed": args.seed,
        "device": str(device),
        "use_bce": args.use_bce,
        "train_size": len(train_dataset),
        "test_size": len(test_dataset),
        "num_features": num_features,
        "num_classes": num_classes,
        "best_test_acc": best_test_acc,
        "best_epoch": best_epoch,
        "final_train_acc": history['train_acc'][-1],
        "final_test_acc": history['test_acc'][-1],
    }
    
    save_results(model, history, config, save_dir)
    print(f"\nAll results saved to: {save_dir}")


if __name__ == "__main__":
    main()
