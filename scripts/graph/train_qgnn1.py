"""
Training script for QGNN1 model on PROTEINS dataset

This script trains the QGNN1 quantum graph neural network on the PROTEINS dataset
with graphs filtered to have ≤16 nodes for computational efficiency.

Usage:
    python train_qgnn1.py --dataset PROTEINS --max_nodes 16 --epochs 100
"""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.nn import BCELoss
from torch.optim import Adam
from torch.optim.lr_scheduler import ExponentialLR
from torch_geometric.data import DataLoader
from torch_geometric.datasets import TUDataset
from tqdm import tqdm

# Local imports
from qgnn1_wrapper import QGNN1Wrapper as QGNN1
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


def filter_dataset_by_nodes(dataset, max_nodes):
    """Filter dataset to only include graphs with <= max_nodes"""
    filtered = [data for data in dataset if data.num_nodes <= max_nodes]
    print(f"Filtered dataset: {len(filtered)}/{len(dataset)} graphs with ≤{max_nodes} nodes")
    return filtered


def split_dataset(dataset, train_ratio=0.8, seed=42):
    """Split dataset into train and test sets with stratification"""
    # Get labels
    labels = [data.y.item() for data in dataset]
    
    # Stratified split
    from sklearn.model_selection import train_test_split
    indices = list(range(len(dataset)))
    train_idx, test_idx = train_test_split(
        indices,
        train_size=train_ratio,
        random_state=seed,
        stratify=labels
    )
    
    train_dataset = [dataset[i] for i in train_idx]
    test_dataset = [dataset[i] for i in test_idx]
    
    # Print class distribution
    train_labels = [data.y.item() for data in train_dataset]
    test_labels = [data.y.item() for data in test_dataset]
    
    print(f"\nDataset split:")
    print(f"  Train: {len(train_dataset)} graphs")
    for label in set(train_labels):
        count = train_labels.count(label)
        print(f"    Class {label}: {count} ({count/len(train_labels)*100:.1f}%)")
    
    print(f"  Test: {len(test_dataset)} graphs")
    for label in set(test_labels):
        count = test_labels.count(label)
        print(f"    Class {label}: {count} ({count/len(test_labels)*100:.1f}%)")
    
    return train_dataset, test_dataset


def train_epoch(
    model: QGNN1,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scheduler: torch.optim.lr_scheduler.LRScheduler = None,
    print_params: bool = False,
) -> float:
    """Train for one epoch"""
    model.train()
    criterion = BCELoss()
    
    total_loss = 0.0
    
    for batch in tqdm(dataloader, desc="Training", leave=False, dynamic_ncols=True):
        batch = batch.to(device)
        optimizer.zero_grad()
        
        # Forward pass
        output = model(batch)
        
        # Compute loss (ensure shapes match)
        if output.dim() == 0:
            output = output.unsqueeze(0)
        loss = criterion(output, batch.y.float())
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        total_loss += loss.item()
    
    # Print parameters if requested
    if print_params:
        print("\nModel parameters:")
        for name, param in model.named_parameters():
            if param.requires_grad:
                print(f"  {name}: {param.data}")
    
    # Update learning rate
    if scheduler is not None:
        scheduler.step()
    
    return total_loss / len(dataloader)


@torch.no_grad()
def evaluate(
    model: QGNN1,
    dataloader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate model"""
    model.eval()
    
    total_correct = 0
    total_samples = 0
    all_preds = []
    all_labels = []
    
    for batch in tqdm(dataloader, desc="Evaluating", leave=False, dynamic_ncols=True):
        batch = batch.to(device)
        
        # Forward pass
        output = model(batch)
        
        # Get predictions
        if output.dim() == 0:
            output = output.unsqueeze(0)
        pred = (output > 0.5).long()
        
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
    model: QGNN1,
    history: Dict[str, list],
    config: Dict[str, Any],
    save_dir: Path,
):
    """Save model, history, and config"""
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Save model state dict
    model_path = save_dir / "qgnn1_model.pt"
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_config': {
            'n_qubits': model.hp_QGNN1['n_qubits'],
            'num_layers': model.num_layers,
            'diff_method': model.diff_method,
        }
    }, model_path)
    print(f"Saved model state dict to {model_path}")
    
    # Save full model
    model_full_path = save_dir / f"QGNN1_{config['dataset']}.model"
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
    parser = argparse.ArgumentParser(description="Train QGNN1 model on PROTEINS dataset")
    parser.add_argument("--dataset", type=str, default="PROTEINS",
                        help="Name of TUDataset to load (default: PROTEINS)")
    parser.add_argument("--max_nodes", type=int, default=16,
                        help="Maximum number of nodes per graph (default: 16)")
    parser.add_argument("--n_qubits", type=int, default=16,
                        help="Number of qubits (should be >= max_nodes, default: 16)")
    parser.add_argument("--num_layers", type=int, default=2,
                        help="Number of quantum circuit layers (default: 2)")
    parser.add_argument("--diff_method", type=str, default="best",
                        choices=["best", "backprop", "parameter-shift"],
                        help="PennyLane differentiation method (default: best)")
    parser.add_argument("--lr", type=float, default=0.1,
                        help="Learning rate (default: 0.1)")
    parser.add_argument("--lr_decay", type=float, default=0.95,
                        help="Learning rate decay per epoch (default: 0.95)")
    parser.add_argument("--epochs", type=int, default=100,
                        help="Number of training epochs (default: 100)")
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Batch size (default: 1)")
    parser.add_argument("--train_split", type=float, default=0.8,
                        help="Fraction of data for training (default: 0.8)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to use for training (default: cuda if available, else cpu)")
    parser.add_argument("--save_dir", type=str, default=None,
                        help="Directory to save results (default: auto-generated)")
    
    args = parser.parse_args()
    
    # Fix random seed
    fix_seed(args.seed)
    
    # Set device (keep as string for QGNN1, as torch.device for data)
    device_str = args.device
    device = torch.device(device_str)
    print(f"\n{'='*60}")
    print(f"Training QGNN1 on {args.dataset}")
    print(f"{'='*60}")
    print(f"Device: {device}")
    print(f"Max nodes: {args.max_nodes}")
    print(f"Qubits: {args.n_qubits}")
    print(f"Layers: {args.num_layers}")
    print(f"Learning rate: {args.lr}")
    print(f"Epochs: {args.epochs}")
    print(f"Seed: {args.seed}")
    print(f"{'='*60}\n")
    
    # Load dataset
    print("Loading dataset...")
    dataset = TUDataset(root="./data/TUDataset", name=args.dataset)
    print(f"Total graphs: {len(dataset)}")
    print(f"Number of features: {dataset.num_features}")
    print(f"Number of classes: {dataset.num_classes}")
    
    # Filter by node count
    filtered_dataset = filter_dataset_by_nodes(dataset, args.max_nodes)
    
    if len(filtered_dataset) == 0:
        print("ERROR: No graphs found with ≤ max_nodes. Try increasing max_nodes.")
        return
    
    # Split dataset
    train_dataset, test_dataset = split_dataset(
        filtered_dataset,
        train_ratio=args.train_split,
        seed=args.seed
    )
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Create model (using exact QGNN1 interface with hpars dict)
    print(f"\nCreating QGNN1 model...")
    hpars = {
        "n_qubits": args.n_qubits,
        "num_layers": args.num_layers,
        "diff_method": args.diff_method,
    }
    model = QGNN1(device=device_str, hpars=hpars).to(device)
    
    model.summary()
    
    # Create optimizer and scheduler
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = ExponentialLR(optimizer, gamma=args.lr_decay)
    
    # Training loop
    print(f"\nStarting training...")
    history = {
        "train_loss": [],
        "train_acc": [],
        "test_acc": [],
    }
    
    best_test_acc = 0.0
    
    for epoch in range(args.epochs):
        # Train (print params on first and last epoch)
        print_params = (epoch == 0 or epoch == args.epochs - 1)
        train_loss = train_epoch(model, train_loader, optimizer, device, scheduler, print_params)
        
        # Evaluate
        train_metrics = evaluate(model, train_loader, device)
        test_metrics = evaluate(model, test_loader, device)
        
        # Record history
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_metrics["accuracy"])
        history["test_acc"].append(test_metrics["accuracy"])
        
        # Update best
        if test_metrics["accuracy"] > best_test_acc:
            best_test_acc = test_metrics["accuracy"]
        
        # Print progress
        print(f"Epoch {epoch+1:3d}/{args.epochs} | "
              f"Loss: {train_loss:.4f} | "
              f"Train Acc: {train_metrics['accuracy']:.4f} | "
              f"Test Acc: {test_metrics['accuracy']:.4f} | "
              f"Best: {best_test_acc:.4f}")
    
    print(f"\nTraining completed!")
    print(f"Best test accuracy: {best_test_acc:.4f}")
    
    # Save results
    if args.save_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_dir = Path(f"./results/qgnn1_{args.dataset}_{timestamp}")
    else:
        save_dir = Path(args.save_dir)
    
    config = vars(args)
    config["best_test_acc"] = best_test_acc
    
    save_results(model, history, config, save_dir)
    
    print(f"\nAll results saved to: {save_dir}")


if __name__ == "__main__":
    main()
