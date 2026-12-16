#!/usr/bin/env python3
"""
Training script for Chord vs Cycle classification using EQGC model.

Loads the chord dataset (chord_train_dataset.pt, chord_test_dataset.pt),
trains an EQGC model, and saves all results, plots, and checkpoints
in a timestamped output directory.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader

# Add parent directories to path for imports
_THIS_DIR = Path(__file__).resolve().parent
_EDGE_DIR = _THIS_DIR.parent
_SCRIPTS_DIR = _EDGE_DIR.parent
sys.path.insert(0, str(_EDGE_DIR))
sys.path.insert(0, str(_SCRIPTS_DIR / "node"))

# Import EQGC model and utilities
from models import EQGCModel


def set_reproducibility(seed: int = 42):
    """Set random seeds for reproducibility."""
    import random
    import numpy as np
    import torch
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    # Make cudnn deterministic
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def evaluate_model(model, loader):
    """
    Evaluate binary classification accuracy on a dataset.
    
    Args:
        model: The EQGC model
        loader: DataLoader for evaluation
        
    Returns:
        Accuracy as float in [0, 1]
    """
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(model.device)
            logits = model(batch)
            
            # Convert logits to predictions
            pred = (torch.sigmoid(logits) > 0.5).long()
            
            # Get true labels
            target = batch.y
            if target.dim() == 0:
                target = target.unsqueeze(0)
            
            correct += (pred.squeeze() == target).sum().item()
            total += target.size(0)
    
    return correct / total if total > 0 else 0.0


def train_model(
    model,
    train_loader,
    epochs: int = 100,
    lr: float = 0.01,
    loss_log_file: str | None = None,
    eval_loader=None,
):
    """
    Train model for chord dataset - binary classification.

    Args:
        model: The EQGC model
        train_loader: DataLoader for training data
        epochs: Number of training epochs
        lr: Learning rate
        loss_log_file: Optional file path to save loss history
        eval_loader: Optional DataLoader for evaluation during training
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, 0.99)
    criterion = nn.BCEWithLogitsLoss()
    model.train()

    # Initialize loss tracking variables
    previous_loss = 0
    initial_loss = 0
    loss_history = []
    train_acc_history: list[float] = []
    eval_acc_history: list[float] = []

    for epoch in range(epochs):
        total_loss = 0
        num_batches = len(train_loader)

        print(f"\nEpoch {epoch + 1}/{epochs}")
        print("-" * 50)

        for i, batch in enumerate(train_loader):
            # Show progress every 20 batches or at the end
            if i % 20 == 0 or i == num_batches - 1:
                progress = (i + 1) / num_batches * 100
                print(f"  Batch {i + 1}/{num_batches} ({progress:.1f}%)")

            # Move batch to device
            batch = batch.to(model.device)

            optimizer.zero_grad()

            logits = model(batch)  # raw logits, shape: [1] for single graph

            # For single graph, add batch dimension for loss computation
            out = logits.unsqueeze(0)  # [1, 1]

            # Targets for BCE should be float in [0, 1] with the same shape
            target = batch.y
            if target.dim() == 0:
                target = target.unsqueeze(0)
            target = target.to(dtype=torch.float32).view_as(out)

            loss = criterion(out, target)
            loss.backward()
            optimizer.step()

            # Accumulate loss for epoch tracking
            total_loss += loss.item()

        # Epoch summary with detailed loss tracking
        avg_loss = total_loss / len(train_loader) if len(train_loader) > 0 else 0
        loss_history.append(avg_loss)

        # Evaluate accuracies (binary classification)
        model.eval()
        try:
            train_acc = evaluate_model(model, train_loader)
        except Exception:
            train_acc = 0.0
        if eval_loader is not None:
            try:
                eval_acc = evaluate_model(model, eval_loader)
            except Exception:
                eval_acc = 0.0
        else:
            eval_acc = None
        train_acc_history.append(float(train_acc))
        if eval_acc is not None:
            eval_acc_history.append(float(eval_acc))
        model.train()

        # Track loss changes
        if epoch == 0:
            initial_loss = avg_loss
            print(
                f"  Epoch {epoch + 1} Summary: Average Loss = {avg_loss:.6f} (Initial)"
            )
            print(
                f"    Train Acc = {train_acc:.4f}"
                + (f", Eval Acc = {eval_acc:.4f}" if eval_acc is not None else "")
            )
        else:
            loss_change = avg_loss - previous_loss
            loss_change_pct = (
                (loss_change / previous_loss * 100) if previous_loss != 0 else 0
            )
            print(
                f"  Epoch {epoch + 1} Summary: Average Loss = {avg_loss:.6f} (Change: {loss_change:+.6f}, {loss_change_pct:+.2f}%)"
            )
            print(
                f"    Train Acc = {train_acc:.4f}"
                + (f", Eval Acc = {eval_acc:.4f}" if eval_acc is not None else "")
            )

            # Show improvement from initial loss
            if epoch % 10 == 0 or epoch == epochs - 1:
                total_improvement = initial_loss - avg_loss
                improvement_pct = (
                    (total_improvement / initial_loss * 100) if initial_loss != 0 else 0
                )
                print(
                    f"    Total improvement from start: {total_improvement:.6f} ({improvement_pct:.2f}%)"
                )

        previous_loss = avg_loss

        # Step the scheduler
        scheduler.step()

    # Save loss history to file if specified
    if loss_log_file:
        try:
            loss_data = {
                "epochs": list(range(1, epochs + 1)),
                "loss_history": loss_history,
                "train_acc_history": train_acc_history,
                "eval_acc_history": eval_acc_history,
                "initial_loss": initial_loss,
                "final_loss": loss_history[-1] if loss_history else 0,
                "total_improvement": initial_loss
                - (loss_history[-1] if loss_history else 0),
                "improvement_percentage": (
                    (initial_loss - (loss_history[-1] if loss_history else 0))
                    / initial_loss
                    * 100
                )
                if initial_loss != 0
                else 0,
            }

            with open(loss_log_file, "w") as f:
                json.dump(loss_data, f, indent=2)
            print(f"  Loss history saved to: {loss_log_file}")
        except Exception as e:
            print(f"  Warning: Could not save loss history to {loss_log_file}: {e}")

    return loss_history, train_acc_history, eval_acc_history


def save_model_checkpoint(
    model: torch.nn.Module, out_dir: Path, filename: str, extra: dict | None = None
):
    """Save model state dict and minimal config to disk."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / filename
    payload = {
        "state_dict": model.state_dict(),
        "model_class": model.__class__.__name__,
        "device": str(model.device)
        if hasattr(model, "device")
        else str(next(model.parameters()).device),
        "extra": extra or {},
    }
    torch.save(payload, ckpt_path)
    print(f"Saved model checkpoint to {ckpt_path}")


def plot_training_curves(
    loss_history: list,
    train_acc_history: list,
    eval_acc_history: list,
    output_dir: Path,
    timestamp: str,
    seed: int,
):
    """Create and save training curve plots."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    epochs_range = list(range(1, len(loss_history) + 1))
    
    # Plot 1: Loss curve
    ax1.plot(epochs_range, loss_history, 'b-', linewidth=2, marker='o', markersize=4)
    ax1.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Loss', fontsize=12, fontweight='bold')
    ax1.set_title(f'Training Loss (seed={seed})', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Accuracy curves
    ax2.plot(epochs_range, train_acc_history, 'b-', linewidth=2, marker='o', 
             markersize=4, label='Train Accuracy')
    if eval_acc_history:
        ax2.plot(epochs_range, eval_acc_history, 'r-', linewidth=2, marker='s', 
                 markersize=4, label='Test Accuracy')
    ax2.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
    ax2.set_title(f'Accuracy (seed={seed})', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=10)
    ax2.set_ylim([0, 1.05])
    
    plt.tight_layout()
    plot_file = output_dir / f"training_curves_{timestamp}_seed{seed}.png"
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Training curves saved to {plot_file}")


def save_dataset_statistics(train_data, test_data, output_dir: Path):
    """Save dataset statistics to JSON file."""
    stats = {
        "train_size": len(train_data),
        "test_size": len(test_data),
        "train_class_0": sum(1 for g in train_data if int(g.y.item()) == 0),
        "train_class_1": sum(1 for g in train_data if int(g.y.item()) == 1),
        "test_class_0": sum(1 for g in test_data if int(g.y.item()) == 0),
        "test_class_1": sum(1 for g in test_data if int(g.y.item()) == 1),
        "train_node_counts": {},
        "test_node_counts": {},
    }
    
    # Count graphs by node count
    for g in train_data:
        n_nodes = g.x.size(0)
        stats["train_node_counts"][str(n_nodes)] = stats["train_node_counts"].get(str(n_nodes), 0) + 1
    
    for g in test_data:
        n_nodes = g.x.size(0)
        stats["test_node_counts"][str(n_nodes)] = stats["test_node_counts"].get(str(n_nodes), 0) + 1
    
    stats_file = output_dir / "dataset_statistics.json"
    with open(stats_file, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"Dataset statistics saved to {stats_file}")


def save_evaluation_metrics(
    train_acc: float,
    test_acc: float,
    output_dir: Path,
    extra_info: dict = None,
):
    """Save evaluation metrics to JSON file."""
    metrics = {
        "train_accuracy": float(train_acc),
        "test_accuracy": float(test_acc),
        "timestamp": datetime.now().isoformat(),
    }
    
    if extra_info:
        metrics.update(extra_info)
    
    metrics_file = output_dir / "evaluation_metrics.json"
    with open(metrics_file, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Evaluation metrics saved to {metrics_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Train EQGC model on Chord vs Cycle dataset"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="chord_data",
        help="Directory containing chord dataset files",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:2" if torch.cuda.is_available() else "cpu",
        help="Device to use for training (default: cuda:2 or cpu)",
    )
    parser.add_argument(
        "--epochs", type=int, default=50, help="Number of training epochs"
    )
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate")
    parser.add_argument(
        "--batch_size", type=int, default=1, help="Batch size (default: 1 for graph classification)"
    )
    parser.add_argument("--seed", type=int, default=49, help="Random seed")
    parser.add_argument(
        "--n_layers", type=int, default=2, help="Number of EQGC layers"
    )
    parser.add_argument(
        "--mlp_hidden_dim", type=int, default=32, help="MLP hidden dimension"
    )
    parser.add_argument(
        "--quantum_shots", type=int, default=2000, help="Number of quantum shots"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory (default: chord_results_<timestamp>)",
    )

    args = parser.parse_args()

    # Set reproducibility
    set_reproducibility(args.seed)
    print(f"Using seed: {args.seed}")

    # Create output directory with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = Path(_THIS_DIR) / f"chord_results_{timestamp}_seed{args.seed}"
    
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nOutput directory: {output_dir}")

    # Save training configuration
    config = vars(args)
    config["timestamp"] = timestamp
    config_file = output_dir / "training_config.json"
    with open(config_file, "w") as f:
        json.dump(config, f, indent=2)
    print(f"Configuration saved to {config_file}")

    # Load datasets
    data_dir = Path(_THIS_DIR) / args.data_dir
    train_file = data_dir / "chord_train_dataset.pt"
    test_file = data_dir / "chord_test_dataset.pt"

    if not train_file.exists() or not test_file.exists():
        print(f"Error: Dataset files not found in {data_dir}")
        print(f"  Looking for: {train_file.name} and {test_file.name}")
        print("  Please run the dataset generation notebook first.")
        return

    print(f"\nLoading datasets from {data_dir}...")
    train_data = torch.load(train_file,weights_only=False)
    test_data = torch.load(test_file,weights_only=False)

    print(f"Loaded {len(train_data)} training graphs")
    print(f"Loaded {len(test_data)} test graphs")

    # Print dataset statistics
    train_cycles = sum(1 for g in train_data if int(g.y.item()) == 0)
    train_chords = sum(1 for g in train_data if int(g.y.item()) == 1)
    test_cycles = sum(1 for g in test_data if int(g.y.item()) == 0)
    test_chords = sum(1 for g in test_data if int(g.y.item()) == 1)

    print(f"\nDataset statistics:")
    print(f"  Training: {train_cycles} cycles (0), {train_chords} chords (1)")
    print(f"  Test: {test_cycles} cycles (0), {test_chords} chords (1)")

    # Save dataset statistics
    save_dataset_statistics(train_data, test_data, output_dir)

    # Create data loaders
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False)

    # Get max nodes for model initialization
    all_graphs = train_data + test_data
    max_nodes = max(g.x.size(0) for g in all_graphs)
    print(f"\nMaximum nodes in dataset: {max_nodes}")

    # Create model
    device = torch.device(args.device)
    print(f"\nCreating EQGC model on device: {device}")
    model = EQGCModel(
        n_layers=args.n_layers,
        qb_per_node=1,
        init_u3=False,
        mlp_hidden_dim=args.mlp_hidden_dim,
        mlp_n_outputs=1,
        device=device,
        quantum_shots=args.quantum_shots,
    ).to(device)

    print(f"Model configuration:")
    print(f"  Layers: {args.n_layers}")
    print(f"  MLP hidden dim: {args.mlp_hidden_dim}")
    print(f"  Quantum shots: {args.quantum_shots}")

    # Train model
    print(f"\n{'='*60}")
    print(f"Starting training for {args.epochs} epochs...")
    print(f"{'='*60}")

    loss_log_file = output_dir / "training_loss.json"
    loss_history, train_acc_history, eval_acc_history = train_model(
        model,
        train_loader,
        epochs=args.epochs,
        lr=args.lr,
        loss_log_file=str(loss_log_file),
        eval_loader=test_loader,
    )

    # Final evaluation
    print(f"\n{'='*60}")
    print("Final Evaluation")
    print(f"{'='*60}")

    final_train_acc = evaluate_model(model, train_loader)
    final_test_acc = evaluate_model(model, test_loader)

    print(f"Final Train Accuracy: {final_train_acc:.4f}")
    print(f"Final Test Accuracy:  {final_test_acc:.4f}")

    # Save evaluation metrics
    save_evaluation_metrics(
        final_train_acc,
        final_test_acc,
        output_dir,
        extra_info={
            "epochs": args.epochs,
            "lr": args.lr,
            "seed": args.seed,
            "max_nodes": max_nodes,
        },
    )

    # Plot training curves
    plot_training_curves(
        loss_history,
        train_acc_history,
        eval_acc_history,
        output_dir,
        timestamp,
        args.seed,
    )

    # Save model checkpoint
    checkpoint_name = f"chord_model_{timestamp}_seed{args.seed}.pt"
    save_model_checkpoint(
        model,
        output_dir,
        checkpoint_name,
        extra={
            "epochs": args.epochs,
            "max_nodes": max_nodes,
            "n_layers": args.n_layers,
            "mlp_hidden_dim": args.mlp_hidden_dim,
            "mlp_n_outputs": 1,
            "qb_per_node": 1,
            "quantum_shots": args.quantum_shots,
            "init_u3": False,
            "train_acc": final_train_acc,
            "test_acc": final_test_acc,
        },
    )

    # Create summary report
    summary = f"""
{'='*60}
TRAINING SUMMARY
{'='*60}

Dataset:
  Train: {len(train_data)} graphs ({train_cycles} cycles, {train_chords} chords)
  Test:  {len(test_data)} graphs ({test_cycles} cycles, {test_chords} chords)

Model Configuration:
  Layers: {args.n_layers}
  MLP Hidden Dim: {args.mlp_hidden_dim}
  Quantum Shots: {args.quantum_shots}

Training:
  Epochs: {args.epochs}
  Learning Rate: {args.lr}
  Seed: {args.seed}
  Device: {device}

Results:
  Final Train Accuracy: {final_train_acc:.4f}
  Final Test Accuracy:  {final_test_acc:.4f}

Output Directory: {output_dir}

Files Saved:
  - {checkpoint_name} (model checkpoint)
  - training_loss.json (loss history)
  - training_curves_{timestamp}_seed{args.seed}.png (plots)
  - evaluation_metrics.json (final metrics)
  - dataset_statistics.json (dataset info)
  - training_config.json (configuration)

{'='*60}
"""
    print(summary)

    # Save summary to file
    summary_file = output_dir / "training_summary.txt"
    with open(summary_file, "w") as f:
        f.write(summary)
    print(f"Summary saved to {summary_file}")

    print("\nTraining completed successfully!")


if __name__ == "__main__":
    main()
