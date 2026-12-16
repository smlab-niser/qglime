"""
Shared plotting utilities for both node and edge explanation experiments.

This module contains plotting functions that are common to both node-level and edge-level
explanation tasks. It provides:
- Baseline comparison plots
- Training loss curve visualization  
- Comprehensive explanation summaries

Usage:
    from plot_utils import create_baseline_comparison, plot_training_loss_curves
"""

import matplotlib.pyplot as plt
import json
from pathlib import Path
import numpy as np


def setup_plotting_style():
    """Setup publication-ready plotting style"""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "mathtext.fontset": "cm",
            "font.size": 8,
            "axes.titlesize": 18,
            "axes.labelsize": 18,
            "xtick.labelsize": 18,
            "ytick.labelsize": 18,
            "legend.fontsize": 15,
            "figure.titlesize": 10,
            "lines.linewidth": 5,
            "lines.markersize": 12.5,
            "axes.linewidth": 1.2,
            "xtick.major.width": 1.2,
            "ytick.major.width": 1.2,
            "grid.linewidth": 0.8,
            "grid.alpha": 0.3,
            "figure.dpi": 100,
            "savefig.dpi": 300,
        }
    )


def create_baseline_comparison(
    results_dict, 
    results_dir, 
    metric_key="top1", 
    ylabel="Top-1 Accuracy",
    filename_prefix="baseline_comparison"
):
    """
    Create baseline comparison plots for explanation methods.
    
    Works for both node and edge tasks by using a configurable metric key.
    
    Args:
        results_dict: Dictionary of results (e.g., case_1_1_results or edge results)
        results_dir: Directory to save plots
        metric_key: Key to extract from results (e.g., "top1", "top2", "both_2")
        ylabel: Y-axis label for the plot
        filename_prefix: Prefix for saved filename
    """
    setup_plotting_style()

    # Create baseline_plots directory
    baseline_plots_dir = results_dir / "baseline_plots"
    baseline_plots_dir.mkdir(exist_ok=True)

    if not results_dict:
        print(f"No results to plot for {filename_prefix}")
        return

    plt.figure(figsize=(8, 6))
    methods = []
    scores = []
    colors = []

    for method, result in results_dict.items():
        # Clean method name (remove model prefix if present)
        clean_method = method.replace("EQGC_", "").replace("GIN_", "")
        methods.append(clean_method)
        scores.append(result[metric_key])

        # Assign colors based on method type
        if clean_method.startswith("StGraphLIME"):
            colors.append("steelblue")
        elif clean_method.startswith("Random"):
            colors.append("red")
        elif clean_method.startswith("QLIME (Logistic)"):
            colors.append("orange")
        elif clean_method.startswith("QLIME (HSIC-L1)"):
            colors.append("darkorange")
        elif clean_method.startswith("QLIME (HSIC-Group)"):
            colors.append("orangered")
        elif clean_method.startswith("QLIME"):
            colors.append("coral")
        else:
            colors.append("gray")

    bars = plt.bar(list(range(len(methods))), scores, color=colors, alpha=0.7)
    plt.ylabel(ylabel)
    plt.xticks(list(range(len(methods))))
    plt.gca().set_xticklabels(methods, rotation=45, ha="right")
    plt.ylim(0, 1.0)

    # Add value labels on bars
    for bar, score in zip(bars, scores):
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + 0.01,
            f"{score:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()
    save_path = baseline_plots_dir / f"{filename_prefix}.png"
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved baseline comparison plot to {save_path}")


def create_explanation_summary(
    results_dict,
    results_dir,
    primary_metric="top1",
    secondary_metric="top3",
    primary_label="Top-1",
    secondary_label="Top-3",
    filename_prefix="explanation_summary",
    title_prefix="",
):
    """
    Create comprehensive explanation summary plots.
    
    Works for both node and edge tasks with configurable metrics.
    
    Args:
        results_dict: Dictionary of results
        results_dir: Directory to save plots
        primary_metric: Key for primary metric (e.g., "top1", "top2")
        secondary_metric: Key for secondary metric (e.g., "top3", "top5")
        primary_label: Label for primary metric
        secondary_label: Label for secondary metric
        filename_prefix: Prefix for saved filename
        title_prefix: Prefix for plot title (e.g., "Case 1.1")
    """
    setup_plotting_style()

    # Create comprehensive comparison plots directory
    comprehensive_plots_dir = results_dir / "comprehensive_plots"
    comprehensive_plots_dir.mkdir(exist_ok=True)

    if not results_dict:
        print(f"No results to plot for {filename_prefix}")
        return

    # Extract StGraphLIME methods dynamically
    stgraphlime_methods = [
        method.replace("EQGC_", "").replace("GIN_", "")
        for method in results_dict.keys()
        if "StGraphLIME" in method
    ]

    for stg_method in stgraphlime_methods:
        plt.figure(figsize=(6, 4))
        
        # Find the key that contains this method
        key = None
        for k in results_dict.keys():
            if stg_method in k:
                key = k
                break
        
        if key and key in results_dict:
            primary_score = results_dict[key][primary_metric]
            secondary_score = results_dict[key][secondary_metric]
        else:
            primary_score = 0
            secondary_score = 0

        # Plot as bars
        width = 0.35
        plt.bar(-width / 2, primary_score, width, label=primary_label, alpha=0.7)
        plt.bar(width / 2, secondary_score, width, label=secondary_label, alpha=0.7)
        
        if title_prefix:
            plt.title(f"{title_prefix}: {stg_method}")
        plt.ylabel("Accuracy")
        plt.xticks([0])
        plt.gca().set_xticklabels(["EQGC/GIN"])
        plt.ylim(0, 1.0)
        plt.legend()
        plt.tight_layout()

        # Save individual plot
        safe_method_name = (
            stg_method.replace(" ", "_").replace("(", "").replace(")", "").lower()
        )
        save_path = comprehensive_plots_dir / f"{filename_prefix}_{safe_method_name}.png"
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()

    print(f"Saved comprehensive analysis plots to {comprehensive_plots_dir}")


def plot_training_loss_curves(
    metrics_dir,
    results_dir,
    loss_filename="training_loss_case_2_edge.json",
    output_filename="training_loss_curves.png",
    title="Training Loss Curves",
):
    """
    Plot training loss curves from saved metrics.
    
    Works for both node and edge tasks.
    
    Args:
        metrics_dir: Directory containing loss metrics
        results_dir: Directory to save plot
        loss_filename: Name of the loss metrics JSON file
        output_filename: Name of the output plot file
        title: Title for the plot
    """
    setup_plotting_style()

    loss_file = Path(metrics_dir) / loss_filename
    
    if not loss_file.exists():
        print(f"Loss file not found: {loss_file}")
        return

    try:
        with open(loss_file, "r") as f:
            data = json.load(f)

        if "loss_history" not in data:
            print(f"No loss_history found in {loss_file}")
            return

        loss_history = data["loss_history"]
        train_acc = data.get("train_acc_history", [])
        eval_acc = data.get("eval_acc_history", [])

        # Create figure with subplots if we have accuracy data
        if train_acc or eval_acc:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        else:
            fig, ax1 = plt.subplots(1, 1, figsize=(8, 5))
            ax2 = None

        # Plot loss
        epochs = list(range(1, len(loss_history) + 1))
        ax1.plot(epochs, loss_history, 'b-', linewidth=2, label='Training Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training Loss')
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        # Plot accuracy if available
        if ax2 is not None and (train_acc or eval_acc):
            if train_acc:
                ax2.plot(epochs, train_acc, 'g-', linewidth=2, label='Train Accuracy')
            if eval_acc:
                ax2.plot(list(range(1, len(eval_acc) + 1)), eval_acc, 'r-', linewidth=2, label='Eval Accuracy')
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('Accuracy')
            ax2.set_title('Model Accuracy')
            ax2.grid(True, alpha=0.3)
            ax2.legend()

        plt.tight_layout()
        
        # Save plot
        loss_plot_path = Path(results_dir) / output_filename
        plt.savefig(loss_plot_path, dpi=300, bbox_inches="tight")
        plt.close()
        
        print(f"Saved training loss curves to {loss_plot_path}")

    except Exception as e:
        print(f"Error plotting training loss curves: {e}")
        import traceback
        traceback.print_exc()


def create_multi_case_baseline_comparison(
    case_results_list,
    case_names,
    results_dir,
    metric_keys,
    ylabels,
    filename="multi_case_baseline_comparison.png"
):
    """
    Create baseline comparison plots for multiple cases side-by-side.
    
    Args:
        case_results_list: List of result dictionaries (one per case)
        case_names: List of case names (e.g., ["Case 1.1", "Case 1.2"])
        results_dir: Directory to save plots
        metric_keys: List of metric keys to extract (one per case)
        ylabels: List of y-axis labels (one per case)
        filename: Output filename
    """
    setup_plotting_style()

    baseline_plots_dir = results_dir / "baseline_plots"
    baseline_plots_dir.mkdir(exist_ok=True)

    n_cases = len(case_results_list)
    fig, axes = plt.subplots(1, n_cases, figsize=(8 * n_cases, 6))
    
    if n_cases == 1:
        axes = [axes]

    for idx, (results_dict, case_name, metric_key, ylabel) in enumerate(
        zip(case_results_list, case_names, metric_keys, ylabels)
    ):
        ax = axes[idx]
        
        if not results_dict:
            continue

        methods = []
        scores = []
        colors = []

        for method, result in results_dict.items():
            clean_method = method.replace("EQGC_", "").replace("GIN_", "")
            methods.append(clean_method)
            scores.append(result[metric_key])

            # Assign colors
            if clean_method.startswith("StGraphLIME"):
                colors.append("steelblue")
            elif clean_method.startswith("Random"):
                colors.append("red")
            elif clean_method.startswith("QLIME (Logistic)"):
                colors.append("orange")
            elif clean_method.startswith("QLIME (HSIC-L1)"):
                colors.append("darkorange")
            elif clean_method.startswith("QLIME (HSIC-Group)"):
                colors.append("orangered")
            elif clean_method.startswith("QLIME"):
                colors.append("coral")
            else:
                colors.append("gray")

        bars = ax.bar(list(range(len(methods))), scores, color=colors, alpha=0.7)
        ax.set_ylabel(ylabel)
        ax.set_xticks(list(range(len(methods))))
        ax.set_xticklabels(methods, rotation=45, ha="right")
        ax.set_ylim(0, 1.0)
        ax.set_title(case_name)

        # Add value labels
        for bar, score in zip(bars, scores):
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + 0.01,
                f"{score:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    plt.tight_layout()
    save_path = baseline_plots_dir / filename
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved multi-case baseline comparison to {save_path}")
