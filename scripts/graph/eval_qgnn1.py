"""
Evaluation script for trained QGNN1 models

This script loads a trained QGNN1 model and evaluates it on the test set,
providing detailed metrics and comparison with EQGC results.

Usage:
    python eval_qgnn1.py --model_path results/qgnn1_PROTEINS_20251221_123456/QGNN1_PROTEINS.model
"""

import argparse
import json
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)
from torch_geometric.data import DataLoader
from torch_geometric.datasets import TUDataset
from tqdm import tqdm

# Local imports
from models_qgnn1 import QGNN1


def filter_dataset_by_nodes(dataset, max_nodes):
    """Filter dataset to only include graphs with <= max_nodes"""
    filtered = [data for data in dataset if data.num_nodes <= max_nodes]
    return filtered


def split_dataset(dataset, train_ratio=0.8, seed=42):
    """Split dataset into train and test sets (same as training)"""
    from sklearn.model_selection import train_test_split
    labels = [data.y.item() for data in dataset]
    indices = list(range(len(dataset)))
    train_idx, test_idx = train_test_split(
        indices,
        train_size=train_ratio,
        random_state=seed,
        stratify=labels
    )
    return [dataset[i] for i in test_idx]


@torch.no_grad()
def evaluate_detailed(
    model: QGNN1,
    dataloader: DataLoader,
    device: torch.device,
) -> Dict:
    """Evaluate model with detailed metrics"""
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    for batch in tqdm(dataloader, desc="Evaluating", dynamic_ncols=True):
        batch = batch.to(device)
        
        # Forward pass
        output = model(batch)
        probs = output.squeeze()
        pred = (probs > 0.5).long()
        
        all_preds.extend(pred.cpu().numpy().tolist())
        all_labels.extend(batch.y.cpu().numpy().tolist())
        all_probs.extend(probs.cpu().numpy().tolist())
    
    # Convert to numpy
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # Compute metrics
    accuracy = accuracy_score(all_labels, all_preds)
    precision, recall, f1, support = precision_recall_fscore_support(
        all_labels, all_preds, average='binary'
    )
    cm = confusion_matrix(all_labels, all_preds)
    
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": cm,
        "predictions": all_preds,
        "labels": all_labels,
        "probabilities": all_probs,
    }


def plot_confusion_matrix(cm, save_path):
    """Plot confusion matrix"""
    fig, ax = plt.subplots(figsize=(8, 6))
    
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=['Class 0', 'Class 1'],
           yticklabels=['Class 0', 'Class 1'],
           title='Confusion Matrix',
           ylabel='True label',
           xlabel='Predicted label')
    
    # Loop over data dimensions and create text annotations
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                   ha="center", va="center",
                   color="white" if cm[i, j] > thresh else "black")
    
    fig.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved confusion matrix to {save_path}")


def plot_probability_distribution(probs, labels, save_path):
    """Plot distribution of predicted probabilities"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Separate by true label
    probs_class0 = probs[labels == 0]
    probs_class1 = probs[labels == 1]
    
    ax.hist(probs_class0, bins=20, alpha=0.5, label='True Class 0', color='blue')
    ax.hist(probs_class1, bins=20, alpha=0.5, label='True Class 1', color='red')
    ax.axvline(x=0.5, color='black', linestyle='--', label='Decision Threshold')
    
    ax.set_xlabel('Predicted Probability')
    ax.set_ylabel('Count')
    ax.set_title('Distribution of Predicted Probabilities')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved probability distribution to {save_path}")


def compare_with_eqgc(qgnn1_metrics, eqgc_results_path=None):
    """Compare QGNN1 results with EQGC if available"""
    print("\n" + "=" * 60)
    print("QGNN1 Evaluation Results")
    print("=" * 60)
    print(f"Accuracy:  {qgnn1_metrics['accuracy']:.4f}")
    print(f"Precision: {qgnn1_metrics['precision']:.4f}")
    print(f"Recall:    {qgnn1_metrics['recall']:.4f}")
    print(f"F1 Score:  {qgnn1_metrics['f1']:.4f}")
    print("\nConfusion Matrix:")
    print(qgnn1_metrics['confusion_matrix'])
    print("=" * 60)
    
    if eqgc_results_path and Path(eqgc_results_path).exists():
        print("\n" + "=" * 60)
        print("Comparison with EQGC")
        print("=" * 60)
        try:
            with open(eqgc_results_path, 'r') as f:
                eqgc_config = json.load(f)
            
            # Try to find EQGC test accuracy from history
            eqgc_history_path = Path(eqgc_results_path).parent / "training_history.json"
            if eqgc_history_path.exists():
                with open(eqgc_history_path, 'r') as f:
                    eqgc_history = json.load(f)
                eqgc_test_acc = max(eqgc_history.get('test_acc', [0]))
                
                print(f"EQGC Test Accuracy:  {eqgc_test_acc:.4f}")
                print(f"QGNN1 Test Accuracy: {qgnn1_metrics['accuracy']:.4f}")
                
                diff = qgnn1_metrics['accuracy'] - eqgc_test_acc
                print(f"Difference: {diff:+.4f}")
                
                if diff > 0:
                    print("✓ QGNN1 outperforms EQGC")
                elif diff < 0:
                    print("✗ EQGC outperforms QGNN1")
                else:
                    print("= Equal performance")
            else:
                print("EQGC training history not found")
        except Exception as e:
            print(f"Error loading EQGC results: {e}")
        print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained QGNN1 model")
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to saved QGNN1 model (.model file)")
    parser.add_argument("--dataset", type=str, default="PROTEINS",
                        help="Name of TUDataset (default: PROTEINS)")
    parser.add_argument("--max_nodes", type=int, default=16,
                        help="Maximum number of nodes per graph (default: 16)")
    parser.add_argument("--train_split", type=float, default=0.8,
                        help="Train split ratio (must match training, default: 0.8)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (must match training, default: 42)")
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Batch size for evaluation (default: 1)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to use (default: auto)")
    parser.add_argument("--eqgc_results", type=str, default=None,
                        help="Path to EQGC config.json for comparison (optional)")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Directory to save evaluation results (default: same as model)")
    
    args = parser.parse_args()
    
    # Set device
    device = torch.device(args.device)
    
    print(f"\n{'='*60}")
    print(f"Evaluating QGNN1 Model")
    print(f"{'='*60}")
    print(f"Model: {args.model_path}")
    print(f"Dataset: {args.dataset}")
    print(f"Device: {device}")
    print(f"{'='*60}\n")
    
    # Load model
    print("Loading model...")
    model_path = Path(args.model_path)
    if not model_path.exists():
        print(f"ERROR: Model file not found: {model_path}")
        return
    
    model = torch.load(model_path, map_location=device)
    model.eval()
    model.summary()
    
    # Load dataset
    print("\nLoading dataset...")
    dataset = TUDataset(root="./data/TUDataset", name=args.dataset)
    
    # Filter and split
    filtered_dataset = filter_dataset_by_nodes(dataset, args.max_nodes)
    test_dataset = split_dataset(filtered_dataset, args.train_split, args.seed)
    
    print(f"Test set: {len(test_dataset)} graphs")
    
    # Create dataloader
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Evaluate
    print("\nEvaluating...")
    metrics = evaluate_detailed(model, test_loader, device)
    
    # Print results
    compare_with_eqgc(metrics, args.eqgc_results)
    
    # Save results
    if args.output_dir is None:
        output_dir = model_path.parent / "evaluation"
    else:
        output_dir = Path(args.output_dir)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save metrics
    metrics_path = output_dir / "test_metrics.json"
    metrics_to_save = {
        "accuracy": float(metrics["accuracy"]),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "f1": float(metrics["f1"]),
        "confusion_matrix": metrics["confusion_matrix"].tolist(),
    }
    with open(metrics_path, 'w') as f:
        json.dump(metrics_to_save, f, indent=2)
    print(f"\nSaved metrics to {metrics_path}")
    
    # Save classification report
    report_path = output_dir / "classification_report.txt"
    from sklearn.metrics import classification_report
    report = classification_report(metrics["labels"], metrics["predictions"])
    with open(report_path, 'w') as f:
        f.write(report)
    print(f"Saved classification report to {report_path}")
    
    # Plot confusion matrix
    cm_path = output_dir / "confusion_matrix.png"
    plot_confusion_matrix(metrics["confusion_matrix"], cm_path)
    
    # Plot probability distribution
    prob_path = output_dir / "probability_distribution.png"
    plot_probability_distribution(
        metrics["probabilities"],
        metrics["labels"],
        prob_path
    )
    
    print(f"\nAll evaluation results saved to: {output_dir}")


if __name__ == "__main__":
    main()
