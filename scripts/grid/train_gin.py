"""
Training script for GIN model on grid dataset (3x3 train, 4x4 test)

Based on StGraphLIME reference implementation
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import CrossEntropyLoss
from torch.optim import Adam
from torch_geometric.data import DataLoader
from tqdm import tqdm

# Local imports
from data import NUM_CLASSES, NUM_FEATURES, SIZE_GRID_TRAIN, SIZE_GRID_TEST, gen_data, gen_val_data, gen_exp_data
from models import GINModel
from utils import set_reproducibility, NumpyEncoder, visualize_grid_samples, visualize_class_distribution


def train_epoch(
    model: GINModel,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Train for one epoch"""
    model.train()
    ce_loss = CrossEntropyLoss()
    total_loss = 0.0
    
    for batch in tqdm(dataloader, desc="train steps", leave=False):
        batch = batch.to(device)
        optimizer.zero_grad()
        
        # Forward pass
        output = model(batch, batch=batch.batch)
        loss = ce_loss(output, batch.y)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        total_loss += float(loss)
    
    return total_loss / len(dataloader.dataset)


@torch.no_grad()
def evaluate(
    model: GINModel,
    dataloader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate model"""
    model.eval()
    
    total_correct = 0
    total_samples = 0
    all_preds = []
    all_labels = []
    
    for batch in tqdm(dataloader, desc="eval steps", leave=False):
        batch = batch.to(device)
        output = model(batch, batch=batch.batch)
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
    model: GINModel,
    history: Dict[str, list],
    config: Dict[str, Any],
    save_dir: Path,
):
    """Save model, history, and config"""
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Save model
    model_path = save_dir / "model.pt"
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_config': {
            'input_dim': model.encoder.in_features,
            'hidden_dim': model.encoder.out_features,
            'output_dim': model.classifier.out_features,
            'num_layers': model.num_layers,
            'pooling': model.pooling,
        }
    }, model_path)
    print(f"Saved model to {model_path}")
    
    # Save entire model (for compatibility with explain scripts)
    model_full_path = save_dir / f"GIN_{config['pooling']}_grid.model"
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
    parser = argparse.ArgumentParser(description="Train GIN model on grid dataset")
    parser.add_argument("--pool", type=str, default="max", choices=["max", "add", "mean"],
                        help="Pooling method for graph-level predictions")
    parser.add_argument("--hidden_dim", type=int, default=128,
                        help="Hidden dimension size")
    parser.add_argument("--num_layers", type=int, default=3,
                        help="Number of GIN layers")
    parser.add_argument("--lr", type=float, default=0.001,
                        help="Learning rate")
    parser.add_argument("--epochs", type=int, default=100,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Batch size")
    parser.add_argument("--seed", type=int, default=49,
                        help="Random seed")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to use for training")
    parser.add_argument("--save_dir", type=str, default=None,
                        help="Directory to save results")
    
    args = parser.parse_args()
    
    # Set reproducibility
    set_reproducibility(args.seed)
    device = torch.device(args.device)
    
    # Create save directory
    if args.save_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_dir = Path(__file__).parent / "results" / f"gin_{args.pool}_{timestamp}"
    else:
        save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 80)
    print(f"Training GIN Model on Grid Dataset")
    print("=" * 80)
    print(f"Training grids: {SIZE_GRID_TRAIN}x{SIZE_GRID_TRAIN}")
    print(f"Test grids: {SIZE_GRID_TEST}x{SIZE_GRID_TEST}")
    print(f"Device: {device}")
    print(f"Seed: {args.seed}")
    print(f"Pooling: {args.pool}")
    print(f"Hidden dim: {args.hidden_dim}")
    print(f"Num layers: {args.num_layers}")
    print(f"Learning rate: {args.lr}")
    print(f"Epochs: {args.epochs}")
    print(f"Save dir: {save_dir}")
    print("=" * 80)
    
    # Generate dataset
    print("\nGenerating dataset...")
    dataset = gen_data(size_grid=SIZE_GRID_TRAIN)
    
    # Split train/test
    trn_rate = 0.9
    n_trn = int(len(dataset) * trn_rate)
    train_dataset = dataset[:n_trn]
    test_dataset = dataset[n_trn:]
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    
    # Visualize dataset samples
    print("\nSaving dataset visualizations...")
    visualize_grid_samples(
        train_dataset, 
        save_dir / "train_samples.png",
        num_samples=16,
        title=f"Training Dataset Samples ({SIZE_GRID_TRAIN}x{SIZE_GRID_TRAIN} grids)"
    )
    visualize_grid_samples(
        test_dataset,
        save_dir / "test_samples.png",
        num_samples=12,
        title=f"Test Dataset Samples ({SIZE_GRID_TEST}x{SIZE_GRID_TEST} grids)"
    )
    visualize_class_distribution(
        train_dataset,
        save_dir / "train_class_distribution.png",
        title="Training Set Class Distribution"
    )
    visualize_class_distribution(
        test_dataset,
        save_dir / "test_class_distribution.png",
        title="Test Set Class Distribution"
    )
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Create model
    model = GINModel(
        input_dim=NUM_FEATURES,
        hidden_dim=args.hidden_dim,
        output_dim=NUM_CLASSES,
        device=device,
        num_layers=args.num_layers,
        pooling=args.pool,
    )
    
    print(f"\nModel architecture:")
    print(model)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Optimizer
    optimizer = Adam(model.parameters(), lr=args.lr)
    
    # Training loop
    print("\nStarting training...")
    history = {
        "train_loss": [],
        "train_acc": [],
        "test_acc": [],
    }
    
    best_test_acc = 0.0
    best_epoch = 0
    
    with tqdm(range(1, args.epochs + 1), desc="Epoch") as pbar:
        for epoch in pbar:
            # Train
            train_loss = train_epoch(model, train_loader, optimizer, device)
            
            # Evaluate
            train_results = evaluate(model, train_loader, device)
            test_results = evaluate(model, test_loader, device)
            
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
            
            # Update progress bar
            pbar.set_postfix({
                "Loss": f"{train_loss:.4f}",
                "Train Acc": f"{train_acc:.4f}",
                "Test Acc": f"{test_acc:.4f}",
                "Best": f"{best_test_acc:.4f} (@{best_epoch})",
            })
    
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
        "model_type": "GIN",
        "pooling": args.pool,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "learning_rate": args.lr,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "device": str(device),
        "train_size": len(train_dataset),
        "test_size": len(test_dataset),
        "num_features": NUM_FEATURES,
        "num_classes": NUM_CLASSES,
        "grid_size_train": SIZE_GRID_TRAIN,
        "grid_size_test": SIZE_GRID_TEST,
        "best_test_acc": best_test_acc,
        "best_epoch": best_epoch,
        "final_train_acc": history['train_acc'][-1],
        "final_test_acc": history['test_acc'][-1],
    }
    
    save_results(model, history, config, save_dir)
    print(f"\nAll results saved to: {save_dir}")


if __name__ == "__main__":
    main()
