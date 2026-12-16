#!/usr/bin/env python3
"""
QM9 EDU-QGC Utility Functions and Visualizations
Supporting functions for the QM9 EDU-QGC experiment pipeline.
"""

import os
import json
import pickle
import random
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional, Union

import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch_geometric.data import Data
from torch_geometric.datasets import QM9

# Import base paths
from scripts.node.base import RES_ROOT

# Set style for plots
plt.style.use("default")
sns.set_palette("husl")

# Set style for plots
plt.style.use("default")
sns.set_palette("husl")


def set_reproducibility(seed: int = 42) -> None:
    """
    Set reproducibility across all random number generators.

    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)
    print(f"Reproducibility set with seed: {seed}")


def setup_device() -> torch.device:
    """
    Setup computing device and print system information.

    Returns:
        torch.device: The selected device
    """
    # TODONOW: "cpu" -> "cuda:0" for GIN
    device = "cuda:0"  # torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f" PyTorch version: {torch.__version__}")
    print(f" Using device: {device}")

    # if device.type == "cuda":
    #     try:
    #         print(f" GPU: {torch.cuda.get_device_name(0)}")
    #         print(
    #             f" Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB"
    #         )
    #     except Exception:
    #         pass

    return device


def setup_directories(exp_name: str) -> Tuple[Path, Path, Path, str]:
    """
    Setup experiment directories with timestamp in RES_ROOT.

    Args:
        exp_name: Experiment name

    Returns:
        Tuple of (results_dir, graphs_dir, metrics_dir, timestamp)
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = RES_ROOT / f"{exp_name}_{timestamp}"
    graphs_dir = results_dir / "visualizations"
    metrics_dir = results_dir / "metrics"

    # Create directories
    results_dir.mkdir(parents=True, exist_ok=True)
    graphs_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    print(f"Results directory: {results_dir}")
    print(f"Visualizations: {graphs_dir}")
    print(f"Metrics: {metrics_dir}")

    return results_dir, graphs_dir, metrics_dir, timestamp


def save_metrics(data: Dict[str, Any], filename: str, save_dir: Path) -> None:
    """
    Save metrics dictionary as JSON.

    Args:
        data: Dictionary to save
        filename: Filename without extension
        save_dir: Directory to save to
    """
    save_path = save_dir / f"{filename}.json"

    # Convert numpy arrays to lists for JSON serialization
    def convert_for_json(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, dict):
            return {key: convert_for_json(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [convert_for_json(item) for item in obj]
        return obj

    json_data = convert_for_json(data)

    with open(save_path, "w") as f:
        json.dump(json_data, f, indent=2)

    print(f"Saved metrics: {save_path}")


def visualize_dataset_statistics(
    dataset: QM9,
    train_idx: List[int],
    val_idx: List[int],
    test_idx: List[int],
    targets: np.ndarray,
    metadata: Dict[str, Any],
    save_dir: Path,
) -> None:
    """
    Visualize dataset statistics and properties.

    Args:
        dataset: QM9 dataset
        train_idx, val_idx, test_idx: Data split indices
        targets: Target values
        metadata: Dataset metadata
        save_dir: Directory to save plots
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle("QM9 Dataset Statistics", fontsize=16, fontweight="bold")

    # Sample some graphs for analysis
    sample_indices = train_idx[:1000]  # Use first 1000 for speed
    num_nodes = []
    num_edges = []

    for idx in sample_indices:
        graph = dataset[idx]
        num_nodes.append(graph.x.size(0))
        num_edges.append(graph.edge_index.size(1))

    # Plot 1: Number of nodes distribution
    axes[0, 0].hist(num_nodes, bins=30, alpha=0.7, edgecolor="black")
    axes[0, 0].set_title("Distribution of Number of Nodes")
    axes[0, 0].set_xlabel("Number of Nodes")
    axes[0, 0].set_ylabel("Frequency")
    axes[0, 0].axvline(
        np.mean(num_nodes),
        color="red",
        linestyle="--",
        label=f"Mean: {np.mean(num_nodes):.1f}",
    )
    axes[0, 0].legend()

    # Plot 2: Number of edges distribution
    axes[0, 1].hist(num_edges, bins=30, alpha=0.7, edgecolor="black", color="orange")
    axes[0, 1].set_title("Distribution of Number of Edges")
    axes[0, 1].set_xlabel("Number of Edges")
    axes[0, 1].set_ylabel("Frequency")
    axes[0, 1].axvline(
        np.mean(num_edges),
        color="red",
        linestyle="--",
        label=f"Mean: {np.mean(num_edges):.1f}",
    )
    axes[0, 1].legend()

    # Plot 3: Data split sizes
    split_sizes = [len(train_idx), len(val_idx), len(test_idx)]
    split_labels = ["Train", "Validation", "Test"]
    colors = ["skyblue", "lightgreen", "lightcoral"]

    bars = axes[0, 2].bar(
        split_labels, split_sizes, color=colors, alpha=0.7, edgecolor="black"
    )
    axes[0, 2].set_title("Dataset Split Sizes")
    axes[0, 2].set_ylabel("Number of Samples")

    # Add value labels on bars
    for bar, size in zip(bars, split_sizes):
        axes[0, 2].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + size * 0.01,
            f"{size:,}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    # Plot 4: Target property distribution
    if targets.ndim == 1:
        unique, counts = np.unique(targets, return_counts=True)
        axes[1, 0].bar(unique, counts, alpha=0.7, edgecolor="black")
        axes[1, 0].set_title("Target Class Distribution")
        axes[1, 0].set_xlabel("Class")
        axes[1, 0].set_ylabel("Count")
    else:
        # Multiple targets - show first one as classification
        unique, counts = np.unique(targets[:, 0], return_counts=True)
        axes[1, 0].bar(unique, counts, alpha=0.7, edgecolor="black")
        axes[1, 0].set_title(f"Target Class 0 Distribution")
        axes[1, 0].set_xlabel("Class")
        axes[1, 0].set_ylabel("Count")

    # Plot 5: Node-Edge relationship
    axes[1, 1].scatter(num_nodes, num_edges, alpha=0.6, s=20)
    axes[1, 1].set_title("Nodes vs Edges Relationship")
    axes[1, 1].set_xlabel("Number of Nodes")
    axes[1, 1].set_ylabel("Number of Edges")

    # Add trend line
    z = np.polyfit(num_nodes, num_edges, 1)
    p = np.poly1d(z)
    axes[1, 1].plot(sorted(num_nodes), p(sorted(num_nodes)), "r--", alpha=0.8)

    # Plot 6: Experiment configuration
    config_text = f"""Experiment Configuration:
    
Task Type: CLASSIFICATION
Target Properties: {metadata["target_properties"]}
Total Samples: {metadata["n_samples"]:,}

Training Samples: {len(train_idx):,}
Validation Samples: {len(val_idx):,}
Test Samples: {len(test_idx):,}

Avg. Nodes per Graph: {np.mean(num_nodes):.1f}
Avg. Edges per Graph: {np.mean(num_edges):.1f}"""

    axes[1, 2].text(
        0.05,
        0.95,
        config_text,
        transform=axes[1, 2].transAxes,
        verticalalignment="top",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.8),
    )
    axes[1, 2].set_xlim(0, 1)
    axes[1, 2].set_ylim(0, 1)
    axes[1, 2].axis("off")
    axes[1, 2].set_title("Configuration Summary")

    plt.tight_layout()
    save_path = save_dir / "dataset_statistics.png"
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved dataset statistics: {save_path}")

    # Save dataset statistics as JSON
    stats = {
        "num_nodes_stats": {
            "mean": float(np.mean(num_nodes)),
            "std": float(np.std(num_nodes)),
            "min": int(np.min(num_nodes)),
            "max": int(np.max(num_nodes)),
        },
        "num_edges_stats": {
            "mean": float(np.mean(num_edges)),
            "std": float(np.std(num_edges)),
            "min": int(np.min(num_edges)),
            "max": int(np.max(num_edges)),
        },
        "split_sizes": {
            "train": len(train_idx),
            "validation": len(val_idx),
            "test": len(test_idx),
        },
    }

    save_metrics(stats, "dataset_statistics", save_dir.parent / "metrics")


def visualize_training_metrics(history: Dict[str, List[float]], save_dir: Path) -> None:
    """
    Visualize training metrics over epochs for binary classification.

    Args:
        history: Training history dictionary
        save_dir: Directory to save plots
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle("Training Metrics", fontsize=16, fontweight="bold")

    epochs = range(1, len(history["train_losses"]) + 1)

    # Plot 1: Loss curves
    axes[0].plot(
        epochs, history["train_losses"], "b-", label="Training Loss", linewidth=2
    )
    axes[0].plot(
        epochs, history["val_losses"], "r-", label="Validation Loss", linewidth=2
    )
    axes[0].set_title("Loss Curves")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Plot 2: Accuracy curves
    axes[1].plot(
        epochs,
        history["train_metrics"],
        "b-",
        label="Training Accuracy",
        linewidth=2,
    )
    axes[1].plot(
        epochs,
        history["val_metrics"],
        "r-",
        label="Validation Accuracy",
        linewidth=2,
    )
    axes[1].set_title("Accuracy Curves")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = save_dir / "training_metrics.png"
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved training metrics: {save_path}")


def visualize_test_results(results: Dict[str, Any], save_dir: Path) -> None:
    """
    Visualize test results and model performance for classification.

    Args:
        results: Test results dictionary
        save_dir: Directory to save plots

    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    fig.suptitle("Classification Test Results", fontsize=16, fontweight="bold")

    predictions = np.array(results["predictions"])
    true_labels = np.array(results["true_labels"])

    # Plot 1: Confusion Matrix
    cm = np.array(results["confusion_matrix"])  # Convert back to numpy array
    im = axes[0].imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    axes[0].set_title("Confusion Matrix")

    # Add text annotations
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            axes[0].text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    axes[0].set_ylabel("True Label")
    axes[0].set_xlabel("Predicted Label")

    # Plot 2: Metrics summary
    report = results["classification_report"]
    metrics_text = f"""Test Results:

Accuracy: {results["accuracy"]:.4f}
ROC AUC: {results["roc_auc_score"]:.4f}
RSo50: {results["rso50"]:.4f}
Margin: {results["margin"]:.4f}

Precision: {report["macro avg"]["precision"]:.4f}
Recall: {report["macro avg"]["recall"]:.4f}
F1-Score: {report["macro avg"]["f1-score"]:.4f}

Sample Size: {len(predictions):,}"""

    axes[1].text(
        0.05,
        0.95,
        metrics_text,
        transform=axes[1].transAxes,
        verticalalignment="top",
        fontsize=12,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.8),
    )
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, 1)
    axes[1].axis("off")
    axes[1].set_title("Performance Summary")

    plt.tight_layout()
    save_path = save_dir / "test_results.png"
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved test results: {save_path}")


# TODO: Use when explanation metrics have been added
# def visualize_explanations(explanations: List[Dict[str, Any]], save_dir: Path) -> None:
#     """
#     Visualize explanation analysis for classification.

#     Args:
#         explanations: List of explanation dictionaries
#         save_dir: Directory to save plots
#     """
#     if not explanations:
#         print(" No explanations to visualize")
#         return

#     fig, axes = plt.subplots(2, 2, figsize=(15, 12))
#     fig.suptitle("StGraphLIME Explanation Analysis", fontsize=16, fontweight="bold")

#     # Extract data from explanations
#     all_scores = []
#     num_nodes_list = []
#     predicted_values = []
#     true_values = []

#     for exp in explanations:
#         all_scores.extend(exp["importance_scores"])
#         num_nodes_list.append(exp["num_nodes"])
#         predicted_values.append(exp["predicted_value"])
#         true_values.append(exp["true_value"])

#     all_scores = np.array(all_scores)
#     num_nodes_list = np.array(num_nodes_list)
#     predicted_values = np.array(predicted_values)
#     true_values = np.array(true_values)

#     # Plot 1: Distribution of importance scores
#     axes[0, 0].hist(all_scores, bins=50, alpha=0.7, edgecolor="black")
#     axes[0, 0].set_title("Distribution of Node Importance Scores")
#     axes[0, 0].set_xlabel("Importance Score")
#     axes[0, 0].set_ylabel("Frequency")
#     axes[0, 0].axvline(
#         np.mean(all_scores),
#         color="red",
#         linestyle="--",
#         label=f"Mean: {np.mean(all_scores):.4f}",
#     )
#     axes[0, 0].legend()
#     axes[0, 0].grid(True, alpha=0.3)

#     # Plot 2: Graph size vs average importance
#     avg_importance_per_graph = []
#     for exp in explanations:
#         avg_importance_per_graph.append(np.mean(exp["importance_scores"]))

#     axes[0, 1].scatter(num_nodes_list, avg_importance_per_graph, alpha=0.7, s=50)
#     axes[0, 1].set_title("Graph Size vs Average Importance")
#     axes[0, 1].set_xlabel("Number of Nodes")
#     axes[0, 1].set_ylabel("Average Importance Score")
#     axes[0, 1].grid(True, alpha=0.3)

#     # Add correlation coefficient
#     if len(num_nodes_list) > 1:
#         corr = np.corrcoef(num_nodes_list, avg_importance_per_graph)[0, 1]
#         axes[0, 1].text(
#             0.05,
#             0.95,
#             f"Correlation: {corr:.3f}",
#             transform=axes[0, 1].transAxes,
#             fontsize=10,
#             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
#         )

#     # Plot 3: Prediction confidence distribution
#     confidences = [exp.get("confidence", 0.5) for exp in explanations]
#     axes[1, 0].hist(confidences, bins=20, alpha=0.7, edgecolor="black", color="orange")
#     axes[1, 0].set_title("Prediction Confidence Distribution")
#     axes[1, 0].set_xlabel("Confidence")
#     axes[1, 0].set_ylabel("Frequency")

#     axes[1, 0].grid(True, alpha=0.3)

#     # Plot 4: Explanation statistics
#     stats_text = f"""Explanation Statistics:

# Total Graphs Explained: {len(explanations)}
# Total Nodes Analyzed: {len(all_scores):,}

# Importance Scores:
#   Mean: {np.mean(all_scores):.4f}
#   Std: {np.std(all_scores):.4f}
#   Min: {np.min(all_scores):.4f}
#   Max: {np.max(all_scores):.4f}

# Graph Sizes:
#   Mean Nodes: {np.mean(num_nodes_list):.1f}
#   Min Nodes: {np.min(num_nodes_list)}
#   Max Nodes: {np.max(num_nodes_list)}"""

#     axes[1, 1].text(
#         0.05,
#         0.95,
#         stats_text,
#         transform=axes[1, 1].transAxes,
#         verticalalignment="top",
#         fontsize=10,
#         bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8),
#     )
#     axes[1, 1].set_xlim(0, 1)
#     axes[1, 1].set_ylim(0, 1)
#     axes[1, 1].axis("off")
#     axes[1, 1].set_title("Summary Statistics")

#     plt.tight_layout()
#     save_path = save_dir / "explanation_analysis.png"
#     plt.savefig(save_path, dpi=300, bbox_inches="tight")
#     plt.close()

#     print(f"Saved explanation analysis: {save_path}")


def save_model_and_results(
    model: torch.nn.Module, results: Dict[str, Any], save_dir: Path, timestamp: str
) -> None:
    """
    Save trained model and complete results.

    Args:
        model: Trained model
        results: Complete results dictionary
        save_dir: Directory to save to
        timestamp: Timestamp string
    """
    # Save model
    model_path = save_dir / f"eduqgc_qm9binary_model_{timestamp}.pth"
    torch.save(
        {
            "model_state_dict": model.state_dict(),  # NOTE: Load only this into the model, when generating explanations
            "model_config": {
                "n_outputs": 2,  # Binary classification
                # TODONOW: Commented out for GIN - generalize anyway
                # "qb_per_node": model.eduqgc.qb_per_node,
                # "n_layers": model.eduqgc.n_layers,
                # "mlp_hidden": model.aggregator.mlp[0].out_features,
            },
            # Save key metrics
            "metrics": {
                "accuracy": results["test_results"]["accuracy"],
                "roc_auc_score": results["test_results"]["roc_auc_score"],
                "rso50": results["test_results"]["rso50"],
                "margin": results["test_results"]["margin"],
            },
        },
        model_path,
    )

    print(f"Saved model: {model_path}")

    # Save complete results
    save_metrics(results, "complete_results", save_dir / "metrics")

    # Create experiment summary
    # TODONOW: Add this for EDUQGC - removed for GIN
    # === Model Architecture ===
    # Qubits per Node: {model.eduqgc.qb_per_node}
    # Quantum Layers: {model.eduqgc.n_layers}
    # MLP Hidden Dim: {model.aggregator.mlp[0].out_features}
    summary_text = f"""QM9 EDU-QGC Binary Classification Experiment Summary
Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

=== Configuration ===
Experiment: {results["config"]["exp_name"]}
Task Type: BINARY CLASSIFICATION
Random Seed: {results["config"]["seed"]}

=== Dataset ===
Total Samples: {results["metadata"]["n_samples"]:,}
Train/Val/Test Split: {results["metadata"]["train_size"]}/{results["metadata"]["val_size"]}/{results["metadata"]["test_size"]}

=== Model Architecture ===
Total Parameters: {sum(p.numel() for p in model.parameters()):,}

=== Training ===
Epochs: {results["config"]["epochs"]}
Learning Rate: {results["config"]["learning_rate"]}
Best Validation Accuracy: {results["history"]["best_val_metric"]:.4f}

=== Test Results ===
Accuracy: {results["test_results"]["accuracy"]:.4f}
ROC AUC: {results["test_results"]["roc_auc_score"]:.4f}
RSo50: {results["test_results"]["rso50"]:.4f}
Margin: {results["test_results"]["margin"]:.4f}"""

    summary_path = save_dir / "experiment_summary.txt"
    with open(summary_path, "w") as f:
        f.write(summary_text)

    print(f"Saved summary: {summary_path}")


def print_experiment_summary(
    results_dir: Path,
    exp_name: str,
    timestamp: str,
    device: torch.device,
    epochs: int,
    test_results: Dict[str, Any],
) -> None:
    """
    Print final experiment summary for classification.

    Args:
        results_dir: Results directory
        exp_name: Experiment name
        timestamp: Timestamp
        device: Device used
        epochs: Number of epochs
        test_results: Test results
    """
    print("\n" + "" + "=" * 78 + "")
    print("QM9 EDU-QGC EXPERIMENT COMPLETED SUCCESSFULLY!")
    print("" + "=" * 78 + "")

    print("\nFINAL RESULTS:")
    print(f"   Accuracy: {test_results['accuracy']:.4f}")
    print(f"   ROC AUC: {test_results['roc_auc_score']:.4f}")
    print(f"   RSo50: {test_results['rso50']:.4f}")
    print(f"   Margin: {test_results['margin']:.4f}")

    print("\nRESULTS SAVED TO:")
    print(f"   Directory: {results_dir}")
    print(f"   Timestamp: {timestamp}")

    print("\n⚙️  SYSTEM INFO:")
    print(f"   Device: {device}")
    print(f"   Epochs: {epochs}")

    # Count saved files
    all_files = list(results_dir.rglob("*"))
    json_files = len([f for f in all_files if f.suffix == ".json"])
    png_files = len([f for f in all_files if f.suffix == ".png"])
    pth_files = len([f for f in all_files if f.suffix == ".pth"])
    txt_files = len([f for f in all_files if f.suffix == ".txt"])

    print("\nFILES GENERATED:")
    print(f"   Metrics: {json_files} JSON files")
    print(f"    Visualizations: {png_files} PNG files")
    print(f"   Models: {pth_files} PyTorch files")
    print(f"   Summaries: {txt_files} text files")

    print(f"\nEXPERIMENT COMPLETE: {exp_name}")
    print("=" * 80 + "\n")
