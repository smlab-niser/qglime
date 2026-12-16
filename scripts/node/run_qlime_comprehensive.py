#!/usr/bin/env python3
"""
Comprehensive QLIME Analysis Script

This script integrates QLIME explainers with surrogate tracking, variance analysis,
and probability cloud visualization. It implements metrics from the synthetic
dataset notebook and QNN interpreters, including RSO (Relative Strength Oscillation)
and local region analysis.

Features:
- QLIME explainers with multiple surrogate models
- Surrogate convergence tracking and analysis
- Probability cloud visualization with confidence regions
- RSO and margin analysis metrics
- Model checkpoint saving and loading
- Configurable perturbation strategies
- Comprehensive evaluation metrics

Usage:
    python run_qlime_comprehensive.py --model_path checkpoints/eqgc_model.pt --case 1.1 --n_surrogates 10
"""

import argparse
import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
import json
from typing import Dict, List, Tuple, Optional
import warnings

# Local imports
from models import EQGCModel
from data import (
    create_wheel_graph,
    create_cycle_graph,
    create_two_connected_cycle_graph,
    create_two_connected_wheel_graph,
)
from explainers import QLIMEExplainer
# from surrogate_tracker import SurrogateTracker
from utils import set_reproducibility, top_k_accuracy

warnings.filterwarnings("ignore")


class QLIMEAnalyzer:
    """
    Comprehensive QLIME analyzer that integrates explainers, surrogate tracking,
    and probability cloud visualization with detailed metrics.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device,
        results_dir: Path,
        n_surrogates: int = 25,
        perturbation_samples: int = 200,
        local_region_size: float = 0.025,
        confidence_level: float = 0.9,
    ):
        """
        Initialize the QLIME analyzer.

        Args:
            model: Trained quantum neural network model
            device: Computing device
            results_dir: Directory to save results
            n_surrogates: Number of surrogate models to train
            perturbation_samples: Number of perturbed samples per surrogate
            local_region_size: Size of local perturbation region (now used!)
            confidence_level: Confidence level for uncertainty quantification
        """
        self.model = model
        self.device = device
        self.results_dir = results_dir
        self.n_surrogates = n_surrogates
        self.perturbation_samples = perturbation_samples
        self.local_region_size = local_region_size
        self.confidence_level = confidence_level

        # Create results directories
        self.results_dir.mkdir(parents=True, exist_ok=True)
        (self.results_dir / "probability_clouds").mkdir(exist_ok=True)
        (self.results_dir / "convergence_plots").mkdir(exist_ok=True)
        (self.results_dir / "metrics").mkdir(exist_ok=True)

        # Initialize components
        # self.surrogate_tracker = SurrogateTracker()
        self.explainers = self._create_explainers()

        # Storage for results
        self.all_results = {}
        self.rso_metrics = {}
        self.margin_metrics = {}

    def _create_explainers(self) -> Dict[str, QLIMEExplainer]:
        """Create QLIME explainers with different configurations."""
        explainers = {
            "QLIME_Logistic": QLIMEExplainer(
                model=self.model,
                surrogate_type="logistic",
                n_surrogates=self.n_surrogates,
                local_region_size=self.local_region_size,
                confidence_level=self.confidence_level,
            ),
            "QLIME_HSIC_L1": QLIMEExplainer(
                model=self.model,
                surrogate_type="hsic_l1",
                lam=1e-6,
                n_surrogates=self.n_surrogates,
                local_region_size=self.local_region_size,
                confidence_level=self.confidence_level,
            ),
            "QLIME_HSIC_Group": QLIMEExplainer(
                model=self.model,
                surrogate_type="hsic_group",
                lam=1e-2,
                n_surrogates=self.n_surrogates,
                local_region_size=self.local_region_size,
                confidence_level=self.confidence_level,
            ),
            "QLIME_HSIC_Fused": QLIMEExplainer(
                model=self.model,
                surrogate_type="hsic_fused",
                lam=1.0,
                mu=1.0,
                n_surrogates=self.n_surrogates,
                local_region_size=self.local_region_size,
                confidence_level=self.confidence_level,
            ),
        }

        # Test with single surrogate for debugging
        if self.n_surrogates == 1:
            print("Running with single surrogate for debugging...")

        return explainers

    def compute_rso_metrics(
        self, predictions: np.ndarray, labels: np.ndarray, threshold: float = 0.5
    ) -> Dict[str, float]:
        """
        # CHECK: What is RSO? Is it actually "Relative Strength Oscillation"?
        Compute RSO (Relative Strength Oscillation) metrics from the synthetic dataset notebook.

        Args:
            predictions: Model predictions (probabilities)
            labels: True labels
            threshold: Classification threshold

        Returns:
            Dictionary containing RSO metrics
        """
        correct = 0.0
        rso50 = 0  # Predictions with margin >= 0.5
        rso55 = 0  # Predictions with margin >= 0.55
        min_margin = float("inf")
        max_margin = 0.0

        total = len(predictions)

        for pred, label in zip(predictions, labels):
            # Convert to binary prediction for analysis
            if label == 1:  # Positive class
                correct += pred
                margin = pred - threshold
                if pred >= threshold:
                    rso50 += 1
                    min_margin = min(margin, min_margin)
                if pred >= 0.55:
                    rso55 += 1
                max_margin = max(margin, max_margin)
            else:  # Negative class
                correct += 1 - pred
                margin = threshold - pred
                if pred < threshold:
                    rso50 += 1
                    min_margin = min(margin, min_margin)
                if pred <= 0.45:
                    rso55 += 1
                max_margin = max(margin, max_margin)

        if min_margin == float("inf"):
            min_margin = 0.0

        return {
            "accuracy": correct / total,
            "rso50": rso50 / total,
            "rso55": rso55 / total,
            "min_margin": min_margin,
            "max_margin": max_margin,
            "avg_confidence": np.mean(np.abs(predictions - threshold)),
        }

    def analyze_local_region(
        self,
        data: Data,
        target_nodes: List[int],
        explainer_name: str,
        n_samples: int = 25,
    ) -> Dict[str, np.ndarray]:
        """
        Analyze local region around the input with multiple explanations (probability cloud).

        This implements the "region of indecision" concept from the QNN interpreters notebook.
        """
        explainer = self.explainers[explainer_name]

        # Generate multiple explanations with perturbations in the local region
        explanation_lines = []
        surrogate_accuracies = []

        print(f"Generating {n_samples} local explanations for probability cloud...")

        for i in range(n_samples):
            # Add noise to node features to simulate local region sampling
            perturbed_data = data.clone()
            noise_scale = self.local_region_size
            # CHECK: This is not structural noise, just feature noise
            perturbed_data.x += noise_scale * torch.randn_like(data.x)

            try:
                # Get explanation for this perturbed sample
                explanation_result = explainer.explain_nodes(
                    perturbed_data,
                    self.device,
                    num_samples=self.perturbation_samples
                    // 4,  # Faster for local analysis
                    num_remove=2,
                )

                explanation_lines.append(explanation_result["mean_scores"])
                if len(explanation_result["surrogate_accuracies"]) > 0:
                    surrogate_accuracies.append(
                        np.mean(explanation_result["surrogate_accuracies"])
                    )

            except Exception as e:
                print(f"Warning: Local explanation {i} failed: {e}")
                # Use zeros as fallback
                explanation_lines.append(np.zeros(data.x.size(0)))
                surrogate_accuracies.append(0.0)

        explanation_lines = np.array(explanation_lines)  # Shape: (n_samples, n_nodes)

        # Compute confidence bounds for the probability cloud
        lower_bound = np.percentile(explanation_lines, 25, axis=0)
        upper_bound = np.percentile(explanation_lines, 75, axis=0)
        mean_explanation = np.mean(explanation_lines, axis=0)
        std_explanation = np.std(explanation_lines, axis=0)

        return {
            "explanation_lines": explanation_lines,
            "mean_explanation": mean_explanation,
            "std_explanation": std_explanation,
            "lower_bound": lower_bound,
            "upper_bound": upper_bound,
            "surrogate_accuracies": np.array(surrogate_accuracies),
            "local_region_variance": np.var(explanation_lines, axis=0),
            "target_stability": np.std(explanation_lines[:, target_nodes], axis=0)
            if target_nodes
            else np.array([]),
        }

    def visualize_probability_cloud(
        self,
        data: Data,
        target_nodes: List[int],
        explainer_name: str,
        graph_id: str,
        local_analysis: Dict[str, np.ndarray],
    ):
        """
        Create probability cloud visualization showing explanation uncertainty.
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(
            f"QLIME Probability Cloud Analysis - {explainer_name} (Graph {graph_id})",
            fontsize=16,
            fontweight="bold",
        )

        n_nodes = data.x.size(0)
        node_indices = np.arange(n_nodes)

        # 1. Mean explanation with uncertainty bands
        ax1 = axes[0, 0]
        mean_scores = local_analysis["mean_explanation"]
        std_scores = local_analysis["std_explanation"]

        bars = ax1.bar(
            node_indices,
            mean_scores,
            yerr=std_scores,
            capsize=5,
            alpha=0.7,
            color="skyblue",
            edgecolor="navy",
        )

        # Highlight target nodes
        if target_nodes:
            for target in target_nodes:
                bars[target].set_color("red")
                bars[target].set_alpha(0.8)

        ax1.set_xlabel("Node Index")
        ax1.set_ylabel("Importance Score")
        ax1.set_title("Mean Importance with Uncertainty")
        ax1.grid(True, alpha=0.3)

        # 2. Explanation lines (probability cloud)
        ax2 = axes[0, 1]
        explanation_lines = local_analysis["explanation_lines"]

        # Plot all explanation lines with transparency
        for i, line in enumerate(explanation_lines):
            ax2.plot(node_indices, line, alpha=0.2, color="blue", linewidth=0.5)

        # Plot mean and bounds
        ax2.plot(node_indices, mean_scores, "r-", linewidth=2, label="Mean")
        ax2.fill_between(
            node_indices,
            local_analysis["lower_bound"],
            local_analysis["upper_bound"],
            alpha=0.3,
            color="red",
            label="IQR",
        )

        # Highlight target nodes
        if target_nodes:
            for target in target_nodes:
                ax2.axvline(x=target, color="orange", linestyle="--", alpha=0.8)

        ax2.set_xlabel("Node Index")
        ax2.set_ylabel("Importance Score")
        ax2.set_title("Probability Cloud (Individual Explanations)")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # 3. Variance analysis
        ax3 = axes[1, 0]
        variance = local_analysis["local_region_variance"]

        bars3 = ax3.bar(
            node_indices, variance, alpha=0.7, color="lightgreen", edgecolor="darkgreen"
        )

        # Highlight target nodes
        if target_nodes:
            for target in target_nodes:
                bars3[target].set_color("red")
                bars3[target].set_alpha(0.8)

        ax3.set_xlabel("Node Index")
        ax3.set_ylabel("Explanation Variance")
        ax3.set_title("Local Region Explanation Variance")
        ax3.grid(True, alpha=0.3)

        # 4. Surrogate accuracy distribution
        ax4 = axes[1, 1]
        surrogate_accs = local_analysis["surrogate_accuracies"]
        surrogate_accs = surrogate_accs[surrogate_accs > 0]  # Remove failed ones

        if len(surrogate_accs) > 0:
            ax4.hist(
                surrogate_accs,
                bins=min(10, len(surrogate_accs)),
                alpha=0.7,
                color="purple",
                edgecolor="black",
            )
            ax4.axvline(
                np.mean(surrogate_accs),
                color="red",
                linestyle="--",
                label=f"Mean: {np.mean(surrogate_accs):.3f}",
            )
            ax4.set_xlabel("Surrogate Accuracy")
            ax4.set_ylabel("Frequency")
            ax4.set_title("Surrogate Model Accuracy Distribution")
            ax4.legend()
            ax4.grid(True, alpha=0.3)
        else:
            ax4.text(
                0.5,
                0.5,
                "No accuracy data available\n(HSIC methods)",
                ha="center",
                va="center",
                transform=ax4.transAxes,
                fontsize=12,
            )
            ax4.set_title("Surrogate Model Accuracy Distribution")

        plt.tight_layout()

        # Save plot
        save_path = (
            self.results_dir
            / "probability_clouds"
            / f"{explainer_name}_{graph_id}_cloud.png"
        )
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"Saved probability cloud plot to {save_path}")

    def analyze_graph(
        self,
        data: Data,
        target_nodes: List[int],
        graph_id: str,
        graph_type: str = "unknown",
    ) -> Dict[str, Dict]:
        """
        Comprehensive analysis of a single graph with all QLIME explainers.
        """
        print(
            f"\nAnalyzing graph {graph_id} ({graph_type}) with {len(target_nodes)} target nodes..."
        )

        graph_results = {}

        # Get model predictions for RSO analysis
        self.model.eval()
        with torch.no_grad():
            data_device = data.to(self.device)
            model_output = self.model(data_device)

            # Handle different output formats
            if hasattr(model_output, "exp"):
                # Log probabilities - convert to probabilities
                probs = model_output.exp().cpu().numpy()
            else:
                # Already probabilities
                probs = model_output.cpu().numpy()

            if len(probs.shape) > 1 and probs.shape[0] == 1:
                probs = probs.flatten()

            # For binary classification, use positive class probability
            if len(probs) == 2:
                pos_prob = probs[1]
            else:
                pos_prob = probs[0] if len(probs) == 1 else np.mean(probs)

        # Determine true label based on graph type
        true_label = 1 if graph_type == "wheel" else 0

        # Compute RSO metrics
        rso_metrics = self.compute_rso_metrics(
            predictions=np.array([pos_prob]), labels=np.array([true_label])
        )

        print(f"Model prediction: {pos_prob:.3f}, True label: {true_label}")
        print(
            f"RSO Metrics: Acc={rso_metrics['accuracy']:.3f}, RSO50={rso_metrics['rso50']:.3f}, Margin={rso_metrics['min_margin']:.3f}"
        )

        # Analyze with each explainer
        for explainer_name, explainer in self.explainers.items():
            print(f"\nRunning {explainer_name}...")

            try:
                # Get QLIME explanation
                explanation_result = explainer.explain_nodes(
                    data,
                    self.device,
                    num_samples=self.perturbation_samples,
                    num_remove=2,
                )

                # Compute confidence metrics
                confidence_metrics = explainer.compute_confidence_metrics(
                    explanation_result, target_nodes
                )

                # Track surrogate convergence
                # if len(explanation_result["individual_scores"]) > 1:
                    # convergence_data = (
                    #     self.surrogate_tracker.track_surrogate_convergence(
                    #         method_name=explainer_name,
                    #         individual_scores=explanation_result["individual_scores"],
                    #         target_nodes=target_nodes,
                    #         graph_id=graph_id,
                    #     )
                    # )
                # else:
                convergence_data = {}

                # Perform local region analysis (probability cloud)
                local_analysis = self.analyze_local_region(
                    data, target_nodes, explainer_name, n_samples=15
                )

                # Visualize probability cloud
                self.visualize_probability_cloud(
                    data, target_nodes, explainer_name, graph_id, local_analysis
                )

                # Compute explanation quality metrics
                mean_scores = explanation_result["mean_scores"]
                top1_acc = top_k_accuracy(mean_scores, target_nodes, k=1)
                top3_acc = top_k_accuracy(mean_scores, target_nodes, k=3)

                # Store results
                graph_results[explainer_name] = {
                    "explanation_result": explanation_result,
                    "confidence_metrics": confidence_metrics,
                    "convergence_data": convergence_data,
                    "local_analysis": local_analysis,
                    "top1_accuracy": top1_acc,
                    "top3_accuracy": top3_acc,
                    "rso_metrics": rso_metrics,
                    "model_prediction": pos_prob,
                    "true_label": true_label,
                }

                print(f"  Top-1 Acc: {top1_acc:.3f}, Top-3 Acc: {top3_acc:.3f}")
                print(
                    f"  Target Confidence: {confidence_metrics.get('target_confidence', 0):.3f}"
                )
                print(
                    f"  Local Variance: {np.mean(local_analysis['local_region_variance']):.4f}"
                )

            except Exception as e:
                print(f"Error with {explainer_name}: {e}")
                graph_results[explainer_name] = {"error": str(e)}

        return graph_results

    def run_comprehensive_analysis(
        self,
        test_graphs: List[Data],
        target_nodes_list: List[List[int]],
        graph_types: List[str],
        save_results: bool = True,
    ) -> Dict:
        """
        Run comprehensive QLIME analysis on multiple graphs.
        """
        print(
            f"\nStarting comprehensive QLIME analysis on {len(test_graphs)} graphs..."
        )
        print("Configuration:")
        print(f"  - Number of surrogates: {self.n_surrogates}")
        print(f"  - Perturbation samples: {self.perturbation_samples}")
        print(f"  - Local region size: {self.local_region_size}")
        print(f"  - Confidence level: {self.confidence_level}")

        all_results = {}
        summary_metrics = {
            explainer_name: [] for explainer_name in self.explainers.keys()
        }

        for i, (graph, target_nodes, graph_type) in enumerate(
            zip(test_graphs, target_nodes_list, graph_types)
        ):
            graph_id = f"graph_{i + 1}"

            # Analyze single graph
            graph_results = self.analyze_graph(
                graph, target_nodes, graph_id, graph_type
            )
            all_results[graph_id] = graph_results

            # Collect summary metrics
            for explainer_name in self.explainers.keys():
                if (
                    explainer_name in graph_results
                    and "error" not in graph_results[explainer_name]
                ):
                    result = graph_results[explainer_name]
                    summary_metrics[explainer_name].append(
                        {
                            "top1_accuracy": result["top1_accuracy"],
                            "top3_accuracy": result["top3_accuracy"],
                            "target_confidence": result["confidence_metrics"].get(
                                "target_confidence", 0
                            ),
                            "local_variance": np.mean(
                                result["local_analysis"]["local_region_variance"]
                            ),
                            "rso_accuracy": result["rso_metrics"]["accuracy"],
                            "rso50": result["rso_metrics"]["rso50"],
                            "min_margin": result["rso_metrics"]["min_margin"],
                        }
                    )

        # Generate summary plots
        self._generate_summary_plots(summary_metrics)

        # Save results
        if save_results:
            self._save_results(all_results, summary_metrics)

        return all_results

    def _generate_summary_plots(self, summary_metrics: Dict):
        """Generate summary plots comparing all explainers."""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle(
            "QLIME Comprehensive Analysis Summary", fontsize=16, fontweight="bold"
        )

        explainer_names = list(summary_metrics.keys())
        colors = plt.cm.Set3(np.linspace(0, 1, len(explainer_names)))

        metrics_to_plot = [
            ("top1_accuracy", "Top-1 Accuracy"),
            ("top3_accuracy", "Top-3 Accuracy"),
            ("target_confidence", "Target Confidence"),
            ("local_variance", "Local Variance"),
            ("rso_accuracy", "RSO Accuracy"),
            ("rso50", "RSO@50"),
        ]

        for idx, (metric, title) in enumerate(metrics_to_plot):
            ax = axes[idx // 3, idx % 3]

            data_to_plot = []
            labels = []

            for explainer_name, color in zip(explainer_names, colors):
                if summary_metrics[explainer_name]:  # Has data
                    values = [
                        result[metric]
                        for result in summary_metrics[explainer_name]
                        if metric in result and not np.isnan(result[metric])
                    ]
                    if values:
                        data_to_plot.append(values)
                        labels.append(explainer_name.replace("QLIME_", ""))

            if data_to_plot:
                box_plot = ax.boxplot(data_to_plot, labels=labels, patch_artist=True)
                for patch, color in zip(box_plot["boxes"], colors[: len(data_to_plot)]):
                    patch.set_facecolor(color)
                    patch.set_alpha(0.7)

                ax.set_title(title)
                ax.tick_params(axis="x", rotation=45)
                ax.grid(True, alpha=0.3)
            else:
                ax.text(
                    0.5,
                    0.5,
                    f"No data for {title}",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                )
                ax.set_title(title)

        plt.tight_layout()
        save_path = self.results_dir / "qlime_summary_comparison.png"
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"Saved summary comparison plot to {save_path}")

    def _save_results(self, all_results: Dict, summary_metrics: Dict):
        """Save comprehensive results to files."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Save detailed results (without numpy arrays for JSON compatibility)
        results_for_json = {}
        for graph_id, graph_results in all_results.items():
            results_for_json[graph_id] = {}
            for explainer_name, result in graph_results.items():
                if "error" in result:
                    results_for_json[graph_id][explainer_name] = result
                else:
                    # Convert numpy arrays to lists for JSON serialization
                    json_result = {
                        "top1_accuracy": float(result["top1_accuracy"]),
                        "top3_accuracy": float(result["top3_accuracy"]),
                        "confidence_metrics": {
                            k: float(v) if isinstance(v, (int, float, np.number)) else v
                            for k, v in result["confidence_metrics"].items()
                            if v is not None
                        },
                        "rso_metrics": {
                            k: float(v) if isinstance(v, (int, float, np.number)) else v
                            for k, v in result["rso_metrics"].items()
                        },
                        "model_prediction": float(result["model_prediction"]),
                        "true_label": int(result["true_label"]),
                        "local_variance_mean": float(
                            np.mean(result["local_analysis"]["local_region_variance"])
                        ),
                    }
                    results_for_json[graph_id][explainer_name] = json_result

        # Save to JSON
        json_path = self.results_dir / "metrics" / f"qlime_results_{timestamp}.json"
        with open(json_path, "w") as f:
            json.dump(results_for_json, f, indent=2)

        # Save summary metrics
        summary_path = self.results_dir / "metrics" / f"qlime_summary_{timestamp}.json"
        summary_for_json = {}
        for explainer_name, metrics_list in summary_metrics.items():
            if metrics_list:
                summary_for_json[explainer_name] = {
                    "mean_top1": float(
                        np.mean([m["top1_accuracy"] for m in metrics_list])
                    ),
                    "std_top1": float(
                        np.std([m["top1_accuracy"] for m in metrics_list])
                    ),
                    "mean_top3": float(
                        np.mean([m["top3_accuracy"] for m in metrics_list])
                    ),
                    "std_top3": float(
                        np.std([m["top3_accuracy"] for m in metrics_list])
                    ),
                    "mean_confidence": float(
                        np.mean([m["target_confidence"] for m in metrics_list])
                    ),
                    "mean_variance": float(
                        np.mean([m["local_variance"] for m in metrics_list])
                    ),
                    "mean_rso_acc": float(
                        np.mean([m["rso_accuracy"] for m in metrics_list])
                    ),
                    "mean_rso50": float(np.mean([m["rso50"] for m in metrics_list])),
                    "count": len(metrics_list),
                }

        with open(summary_path, "w") as f:
            json.dump(summary_for_json, f, indent=2)

        print(f"Saved detailed results to {json_path}")
        print(f"Saved summary metrics to {summary_path}")


def load_or_train_model(
    model_path: Optional[str], device: torch.device, train_graphs=None, epochs: int = 10
) -> torch.nn.Module:
    """Load existing model or train a new one."""
    if model_path and Path(model_path).exists():
        print(f"Loading model from {model_path}")
        model = EQGCModel(
            n_layers=1,
            qb_per_node=1,
            init_u3=False,
            mlp_hidden_dim=32,
            mlp_n_outputs=2,
            device=device,
            quantum_shots=1000,
        ).to(device)

        model.load_state_dict(torch.load(model_path, map_location=device))
        return model
    else:
        print("Training new model...")
        if train_graphs is None:
            raise ValueError("Need training data to train new model")

        model = EQGCModel(
            n_layers=1,
            qb_per_node=1,
            init_u3=False,
            mlp_hidden_dim=32,
            mlp_n_outputs=2,
            device=device,
            quantum_shots=1000,
        ).to(device)

        # Create data loader
        train_loader = DataLoader(train_graphs, batch_size=1, shuffle=True)

        # Training loop (following run_eqgc.py pattern)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        criterion = nn.NLLLoss()

        model.train()
        for epoch in range(epochs):
            total_loss = 0
            for batch in train_loader:
                batch = batch.to(device)
                optimizer.zero_grad()

                log_probs = model(batch)
                out = log_probs.unsqueeze(0)  # Add batch dimension
                loss = criterion(out, batch.y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            if epoch % 5 == 0:
                avg_loss = total_loss / len(train_loader)
                print(f"Epoch {epoch}: Loss = {avg_loss:.4f}")

        print("Model training completed")
        return model


def create_test_data(
    case: str = "1.1", device: torch.device = torch.device("cpu")
) -> Tuple[List[Data], List[List[int]], List[str]]:
    """Create test data for analysis."""
    test_graphs = []
    target_nodes_list = []
    graph_types = []

    if case == "1.1":
        # Case 1.1: Single hub detection (Wheel graphs only for testing)
        # CHECK: Customizable - ensure no overlap with train set
        for n in [6, 8, 10]:
            # Create wheel graph (target: hub node)
            wheel_data, hub_node = create_wheel_graph(n, device)
            test_graphs.append(wheel_data)
            target_nodes_list.append([hub_node] if hub_node is not None else [0])
            graph_types.append("wheel")

    elif case == "1.2":
        # Case 1.2: Two hub detection
        # CHECK: Customizable - ensure no overlap with train set
        for n in [4, 6]:
            # Create two connected wheels (targets: both hubs)
            wheel_data, hub_nodes = create_two_connected_wheel_graph(n, device)
            test_graphs.append(wheel_data)
            target_nodes_list.append(hub_nodes if hub_nodes else [0, n])
            graph_types.append("two_wheel")

    return test_graphs, target_nodes_list, graph_types


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description="Comprehensive QLIME Analysis")
    parser.add_argument(
        "--model_path", type=str, default=None, help="Path to saved model checkpoint"
    )
    parser.add_argument(
        "--case",
        type=str,
        default="1.1",
        choices=["1.1", "1.2"],
        help="Test case to run",
    )
    parser.add_argument(
        "--n_surrogates",
        type=int,
        default=10,
        help="Number of surrogate models (set to 1 for debugging)",
    )
    parser.add_argument(
        "--perturbation_samples",
        type=int,
        default=200,
        help="Number of perturbation samples per surrogate",
    )
    parser.add_argument(
        "--local_region_size",
        type=float,
        default=0.025,
        help="Size of local perturbation region",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device to use")
    parser.add_argument(
        "--results_dir",
        type=str,
        default="results/qlime_analysis",
        help="Directory to save results",
    )

    args = parser.parse_args()

    # Set reproducibility
    set_reproducibility(args.seed)

    # Setup device
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create results directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = Path(args.results_dir) / f"qlime_{args.case}_{timestamp}"

    # Create training data based on case (following run_eqgc.py pattern)
    print("Creating training data...")
    train_data = []

    if args.case == "1.1":
        # Case 1.1: Wheel vs Cycle classification
        # CHECK: Customizable - ensure no overlap with test set
        # CHECK: Take from `run_eqgc.py`
        train_orders = [6, 7, 8, 9]
        for n in train_orders:
            for j in range(5):  # Multiple samples per configuration
                # Cycle graphs (class 0)
                data, _ = create_cycle_graph(n, device=device)
                data.y = torch.tensor(0, device=device, dtype=torch.long)
                train_data.append(data)

                # Wheel graphs (class 1)
                data, _ = create_wheel_graph(n, device=device)
                data.y = torch.tensor(1, device=device, dtype=torch.long)
                train_data.append(data)
    else:
        # Case 1.2: Two-connected structures
        # CHECK: Customizable - ensure no overlap with test set
        train_orders = [3, 4, 5]
        for n in train_orders:
            for j in range(3):
                # Two-connected-cycle (class 0)
                data, _ = create_two_connected_cycle_graph(n, device=device)
                data.y = torch.tensor(0, device=device, dtype=torch.long)
                train_data.append(data)

                # Two-connected-wheel (class 1)
                data, _ = create_two_connected_wheel_graph(n, device=device)
                data.y = torch.tensor(1, device=device, dtype=torch.long)
                train_data.append(data)

    # Load or train model
    model = load_or_train_model(args.model_path, device, train_data, epochs=10)

    # Create test data
    test_graphs, target_nodes_list, graph_types = create_test_data(args.case, device)
    print(f"Created {len(test_graphs)} test graphs for case {args.case}")

    # Initialize analyzer
    analyzer = QLIMEAnalyzer(
        model=model,
        device=device,
        results_dir=results_dir,
        n_surrogates=args.n_surrogates,
        perturbation_samples=args.perturbation_samples,
        local_region_size=args.local_region_size,
    )

    # Run comprehensive analysis
    analyzer.run_comprehensive_analysis(
        test_graphs=test_graphs,
        target_nodes_list=target_nodes_list,
        graph_types=graph_types,
    )

    print(f"\n{'=' * 60}")
    print("QLIME Comprehensive Analysis Complete!")
    print(f"Results saved to: {results_dir}")
    print("Configuration used:")
    print(f"  - Case: {args.case}")
    print(f"  - Surrogates: {args.n_surrogates}")
    print(f"  - Perturbation samples: {args.perturbation_samples}")
    print(f"  - Local region size: {args.local_region_size}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
