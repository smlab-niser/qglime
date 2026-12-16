#!/usr/bin/env python3
"""
Script to recreate plots from saved EQGC experiment results.

This script reads JSON data files saved by run_eqgc.py and recreates
the various plots and visualizations that were generated during the
original experiments.

Usage:
    python recreate_plots.py --results_dir /path/to/results
    python recreate_plots.py --results_dir /path/to/results --plot_type accuracy
    python recreate_plots.py --results_dir /path/to/results --interactive
"""

import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from pathlib import Path
from typing import Dict, List, Optional

# Local imports
from utils import setup_plotting_style


class PlotRecreator:
    """Class to handle recreation of plots from saved experiment data."""

    def __init__(self, results_dir: Path):
        """
        Initialize the plot recreator.

        Args:
            results_dir: Path to the results directory containing JSON files
        """
        self.results_dir = Path(results_dir)
        self.output_dir = self.results_dir / "recreated_plots"
        self.output_dir.mkdir(exist_ok=True)

        # Setup plotting style
        setup_plotting_style()

        # Data containers
        self.case_1_1_results = None
        self.case_1_2_results = None
        self.case_1_1_stats = None
        self.case_1_2_stats = None
        self.case_1_1_binary = None
        self.case_1_2_binary = None
        self.case_1_1_fidelity = None
        self.case_1_2_fidelity = None
        self.case_1_1_loss = None
        self.case_1_2_loss = None
        self.combined_results = None
        self.case_1_1_graph_summary = None
        self.case_1_2_graph_summary = None
        self.explanation_data = {}
        self.graph_summaries = {}

        # Load all available data
        self._load_data()

    def _load_data(self):
        """Load all available JSON data from the results directory."""
        print(f"Loading data from {self.results_dir}")

        # Define data files to look for
        data_files = {
            "case_1_1_results": ["case_1_1/case_1_1_eqgc_accuracy_results.json"],
            "case_1_2_results": ["case_1_2/case_1_2_eqgc_accuracy_results.json"],
            "case_1_1_stats": ["case_1_1/case_1_1_eqgc_dataset_statistics.json"],
            "case_1_2_stats": ["case_1_2/case_1_2_eqgc_dataset_statistics.json"],
            "case_1_1_binary": ["case_1_1/case_1_1_eqgc_binary_metrics.json"],
            "case_1_2_binary": ["case_1_2/case_1_2_eqgc_binary_metrics.json"],
            "case_1_1_fidelity": ["case_1_1/case_1_1_eqgc_fidelity_sparsity.json"],
            "case_1_2_fidelity": ["case_1_2/case_1_2_eqgc_fidelity_sparsity.json"],
            "case_1_1_loss": ["case_1_1/training_loss_case_1_1.json"],
            "case_1_2_loss": ["case_1_2/training_loss_case_1_2.json"],
            "combined_results": ["combined_experimental_results.json"],
            "case_1_1_graph_summary": ["case_1_1/case_1_1_graph_data_summary.json"],
            "case_1_2_graph_summary": ["case_1_2/case_1_2_graph_data_summary.json"],
        }

        # Load main data files
        for attr_name, possible_paths in data_files.items():
            loaded = False
            for rel_path in possible_paths:
                file_path = self.results_dir / rel_path
                if file_path.exists():
                    try:
                        with open(file_path, "r") as f:
                            data = json.load(f)
                        setattr(self, attr_name, data)
                        print(f"✓ Loaded {attr_name} from {rel_path}")
                        loaded = True
                        break
                    except Exception as e:
                        print(f"✗ Error loading {rel_path}: {e}")

            if not loaded:
                print(f"✗ Could not find {attr_name} in any of: {possible_paths}")

        # Load explanation data files
        self._load_explanation_data()

        # Summary
        loaded_count = sum(
            1 for attr in data_files.keys() if getattr(self, attr, None) is not None
        )
        print(f"\nLoaded {loaded_count}/{len(data_files)} main data files.")
        print(f"Found {len(self.explanation_data)} explanation data files.")

    def _load_explanation_data(self):
        """Load explanation data files for individual graphs."""
        # Look for explanation data files in both case directories
        for case_dir in ["case_1_1", "case_1_2"]:
            case_path = self.results_dir / case_dir
            if not case_path.exists():
                continue

            # Find explanation data files
            explanation_files = list(case_path.glob("explanation_data_*.json"))
            for file_path in explanation_files:
                try:
                    with open(file_path, "r") as f:
                        data = json.load(f)

                    # Create key from method name and graph index
                    method = data.get("method_name", "unknown")
                    graph_idx = data.get("graph_idx", 0)
                    key = f"{case_dir}_{method}_{graph_idx}"
                    self.explanation_data[key] = data

                except Exception as e:
                    print(f"Error loading explanation data from {file_path}: {e}")

    def list_available_plots(self) -> List[str]:
        """List all available plot types that can be recreated."""
        available_plots = []

        # Accuracy plots
        if self.case_1_1_results or self.case_1_2_results:
            available_plots.extend(
                ["accuracy_comparison", "method_comparison", "baseline_comparison"]
            )

        # Training loss plots
        if self.case_1_1_loss or self.case_1_2_loss:
            available_plots.append("training_loss")

        # Fidelity/Sparsity plots
        if self.case_1_1_fidelity or self.case_1_2_fidelity:
            available_plots.append("fidelity_sparsity")

        # Dataset statistics plots
        if self.case_1_1_stats or self.case_1_2_stats:
            available_plots.append("dataset_statistics")

        # Binary metrics plots
        if self.case_1_1_binary or self.case_1_2_binary:
            available_plots.append("binary_metrics")

        # Individual explanation plots
        if self.explanation_data:
            available_plots.extend(
                ["explanation_scores", "top_k_rankings", "graph_visualizations"]
            )

        # Probability clouds (if QLIME data available)
        qlime_data = any(
            "individual_scores" in data for data in self.explanation_data.values()
        )
        if qlime_data:
            available_plots.append("probability_clouds")

        return available_plots

    def _get_method_color(self, method_name: str) -> str:
        """Get consistent color for method based on name."""
        if method_name.startswith("StGraphLIME"):
            return "steelblue"
        elif method_name.startswith("Random"):
            return "red"
        elif method_name.startswith("QGLIME (Logistic)"):
            return "orange"
        elif method_name.startswith("QGLIME (HSIC-L1)"):
            return "darkorange"
        elif method_name.startswith("QGLIME (HSIC-Group)"):
            return "orangered"
        elif method_name.startswith("QGLIME"):
            return "coral"
        else:
            return "gray"

    def create_accuracy_comparison(self, save: bool = True) -> None:
        """Recreate accuracy comparison plots."""
        print("Creating accuracy comparison plots...")

        # Case 1.1 accuracy plot
        if self.case_1_1_results:
            plt.figure(figsize=(10, 6))
            methods = []
            scores = []
            errors = []
            colors = []

            for method, result in self.case_1_1_results.items():
                if "EQGC" in method:
                    clean_method = method.replace("EQGC_", "")
                    methods.append(clean_method)
                    scores.append(result["top1"])
                    errors.append(result.get("top1_std", 0))
                    colors.append(self._get_method_color(clean_method))

            if methods:
                bars = plt.bar(
                    list(range(len(methods))),
                    scores,
                    yerr=errors,
                    capsize=5,
                    color=colors,
                    alpha=0.7,
                )
                plt.ylabel("Top-1 Accuracy")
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
                if save:
                    plt.savefig(
                        self.output_dir / "case_1_1_accuracy_comparison.png",
                        dpi=300,
                        bbox_inches="tight",
                    )
                plt.show()

        # Case 1.2 accuracy plot
        if self.case_1_2_results:
            plt.figure(figsize=(10, 6))
            methods = []
            scores = []
            errors = []
            colors = []

            for method, result in self.case_1_2_results.items():
                if "EQGC" in method:
                    clean_method = method.replace("EQGC_", "")
                    methods.append(clean_method)
                    scores.append(result["both_2"])
                    errors.append(result.get("both_2_std", 0))
                    colors.append(self._get_method_color(clean_method))

            if methods:
                bars = plt.bar(
                    list(range(len(methods))),
                    scores,
                    yerr=errors,
                    capsize=5,
                    color=colors,
                    alpha=0.7,
                )
                plt.ylabel("Both@2 Accuracy")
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
                if save:
                    plt.savefig(
                        self.output_dir / "case_1_2_accuracy_comparison.png",
                        dpi=300,
                        bbox_inches="tight",
                    )
                plt.show()

    def create_training_loss_plots(self, save: bool = True) -> None:
        """Recreate training loss curves."""
        print("Creating training loss plots...")

        plt.figure(figsize=(12, 5))

        # Case 1.1 loss
        if self.case_1_1_loss:
            plt.subplot(1, 2, 1)
            epochs = self.case_1_1_loss["epochs"]
            loss_history = self.case_1_1_loss["loss_history"]

            plt.plot(epochs, loss_history, "b-", linewidth=2, label="Case 1.1")
            plt.title("Case 1.1: Training Loss")
            plt.xlabel("Epoch")
            plt.ylabel("Average Loss")
            plt.grid(True, alpha=0.3)
            plt.legend()

            # Add improvement text
            # improvement = self.case_1_1_loss.get("improvement_percentage", 0)
            # plt.text(
            #     0.05,
            #     0.95,
            #     f"Total Improvement: {improvement:.2f}%",
            #     transform=plt.gca().transAxes,
            #     verticalalignment="top",
            #     bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7),
            # )

        # Case 1.2 loss
        if self.case_1_2_loss:
            plt.subplot(1, 2, 2)
            epochs = self.case_1_2_loss["epochs"]
            loss_history = self.case_1_2_loss["loss_history"]

            plt.plot(epochs, loss_history, "r-", linewidth=2, label="Case 1.2")
            plt.title("Case 1.2: Training Loss")
            plt.xlabel("Epoch")
            plt.ylabel("Average Loss")
            plt.grid(True, alpha=0.3)
            plt.legend()

            # Add improvement text
            # improvement = self.case_1_2_loss.get("improvement_percentage", 0)
            # plt.text(
            #     0.05,
            #     0.95,
            #     f"Total Improvement: {improvement:.2f}%",
            #     transform=plt.gca().transAxes,
            #     verticalalignment="top",
            #     bbox=dict(boxstyle="round,pad=0.3", facecolor="lightcoral", alpha=0.7),
            # )

        plt.tight_layout()
        if save:
            plt.savefig(
                self.output_dir / "training_loss_curves.png",
                dpi=300,
                bbox_inches="tight",
            )
        plt.show()

    def create_fidelity_sparsity_plots(self, save: bool = True) -> None:
        """Recreate fidelity and sparsity comparison plots."""
        print("Creating fidelity/sparsity plots...")

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # Case 1.1 Fidelity
        if self.case_1_1_fidelity:
            methods = list(self.case_1_1_fidelity.keys())
            fid_plus = [
                self.case_1_1_fidelity[m]["fidelity_plus_mean"] for m in methods
            ]
            fid_plus_err = [
                self.case_1_1_fidelity[m]["fidelity_plus_std"] for m in methods
            ]

            axes[0, 0].bar(
                list(range(len(methods))), fid_plus, yerr=fid_plus_err, capsize=5
            )
            axes[0, 0].set_title("Case 1.1: Fidelity+")
            axes[0, 0].set_ylabel("Fidelity+ Score")
            axes[0, 0].set_xticks(list(range(len(methods))))
            axes[0, 0].set_xticklabels(methods, rotation=45, ha="right")

        # Case 1.1 Sparsity
        if self.case_1_1_fidelity:
            sparsity = [
                self.case_1_1_fidelity[m].get("sparsity_mean", 0) for m in methods
            ]
            sparsity_err = [
                self.case_1_1_fidelity[m].get("sparsity_std", 0) for m in methods
            ]

            axes[0, 1].bar(
                list(range(len(methods))), sparsity, yerr=sparsity_err, capsize=5
            )
            axes[0, 1].set_title("Case 1.1: Sparsity")
            axes[0, 1].set_ylabel("Sparsity Score")
            axes[0, 1].set_xticks(list(range(len(methods))))
            axes[0, 1].set_xticklabels(methods, rotation=45, ha="right")

        # Case 1.2 Fidelity
        if self.case_1_2_fidelity:
            methods = list(self.case_1_2_fidelity.keys())
            fid_plus = [
                self.case_1_2_fidelity[m]["fidelity_plus_mean"] for m in methods
            ]
            fid_plus_err = [
                self.case_1_2_fidelity[m]["fidelity_plus_std"] for m in methods
            ]

            axes[1, 0].bar(
                list(range(len(methods))), fid_plus, yerr=fid_plus_err, capsize=5
            )
            axes[1, 0].set_title("Case 1.2: Fidelity+")
            axes[1, 0].set_ylabel("Fidelity+ Score")
            axes[1, 0].set_xticks(list(range(len(methods))))
            axes[1, 0].set_xticklabels(methods, rotation=45, ha="right")

        # Case 1.2 Sparsity
        if self.case_1_2_fidelity:
            sparsity = [
                self.case_1_2_fidelity[m].get("sparsity_mean", 0) for m in methods
            ]
            sparsity_err = [
                self.case_1_2_fidelity[m].get("sparsity_std", 0) for m in methods
            ]

            axes[1, 1].bar(
                list(range(len(methods))), sparsity, yerr=sparsity_err, capsize=5
            )
            axes[1, 1].set_title("Case 1.2: Sparsity")
            axes[1, 1].set_ylabel("Sparsity Score")
            axes[1, 1].set_xticks(list(range(len(methods))))
            axes[1, 1].set_xticklabels(methods, rotation=45, ha="right")

        plt.tight_layout()
        if save:
            plt.savefig(
                self.output_dir / "fidelity_sparsity_comparison.png",
                dpi=300,
                bbox_inches="tight",
            )
        plt.show()

    def create_dataset_statistics_plots(self, save: bool = True) -> None:
        """Recreate dataset statistics plots."""
        print("Creating dataset statistics plots...")

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # Case 1.1 dataset composition
        if self.case_1_1_stats:
            labels = ["Train Cycles", "Train Wheels", "Test Wheels"]
            sizes = [
                self.case_1_1_stats.get("train_cycles", 0),
                self.case_1_1_stats.get("train_wheels", 0),
                self.case_1_1_stats.get("test_wheels", 0),
            ]
            colors = ["lightblue", "lightgreen", "lightcoral"]

            axes[0].pie(
                sizes, labels=labels, colors=colors, autopct="%1.1f%%", startangle=90
            )
            axes[0].set_title("Case 1.1: Dataset Composition")

        # Case 1.2 dataset composition
        if self.case_1_2_stats:
            labels = ["Train Two-Wheels", "Train Two-Cycles", "Test Two-Wheels"]
            sizes = [
                self.case_1_2_stats.get("train_two_wheels", 0),
                self.case_1_2_stats.get("train_two_cycles", 0),
                self.case_1_2_stats.get("test_two_wheels", 0),
            ]
            colors = ["lightblue", "lightgreen", "lightcoral"]

            axes[1].pie(
                sizes, labels=labels, colors=colors, autopct="%1.1f%%", startangle=90
            )
            axes[1].set_title("Case 1.2: Dataset Composition")

        plt.tight_layout()
        if save:
            plt.savefig(
                self.output_dir / "dataset_statistics.png", dpi=300, bbox_inches="tight"
            )
        plt.show()

    def create_explanation_visualizations(
        self,
        case: str = "both",
        method: str = "all",
        graph_idx: Optional[int] = None,
        save: bool = True,
    ) -> None:
        """Recreate explanation visualizations for specific graphs."""
        print(
            f"Creating explanation visualizations for case={case}, method={method}, graph_idx={graph_idx}"
        )

        # Filter explanation data
        filtered_data = {}
        for key, data in self.explanation_data.items():
            case_match = case == "both" or key.startswith(
                f"case_1_{case.replace('.', '_')}"
            )
            method_match = (
                method == "all" or method.lower() in data.get("method_name", "").lower()
            )
            graph_match = graph_idx is None or data.get("graph_idx") == graph_idx

            if case_match and method_match and graph_match:
                filtered_data[key] = data

        if not filtered_data:
            print("No matching explanation data found.")
            return

        # Create visualizations for each matching explanation
        for key, exp_data in filtered_data.items():
            self._create_single_explanation_plot(exp_data, key, save)

    def _create_single_explanation_plot(
        self, exp_data: Dict, key: str, save: bool
    ) -> None:
        """Create visualization for a single explanation."""
        try:
            # Extract data
            scores = np.array(exp_data["explanation_scores"])
            target_nodes = exp_data.get("target_nodes", [])
            method_name = exp_data.get("method_name", "Unknown")
            graph_idx = exp_data.get("graph_idx", 0)
            num_nodes = exp_data.get("num_nodes", len(scores))

            # Create graph structure if available
            edge_index = exp_data.get("edge_index", [])
            G = nx.Graph()
            G.add_nodes_from(range(num_nodes))
            if edge_index:
                edge_list = np.array(edge_index).T
                G.add_edges_from(edge_list)

            # Create plot
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

            # Plot 1: Graph with node colors based on scores
            if len(edge_index) > 0:
                pos = nx.spring_layout(G, seed=42)

                # Normalize scores for colormap
                norm_scores = (scores - scores.min()) / (
                    scores.max() - scores.min() + 1e-10
                )
                node_colors = plt.cm.Reds(norm_scores)

                nx.draw(
                    G,
                    pos,
                    ax=ax1,
                    node_color=node_colors,
                    with_labels=True,
                    node_size=600,
                    font_size=10,
                    font_weight="bold",
                    font_color="white",
                )

                # Highlight target nodes
                if target_nodes:
                    for target in target_nodes:
                        if target < num_nodes:
                            x, y = pos[target]
                            circle = plt.Circle(
                                (x, y), 0.1, color="green", fill=False, linewidth=3
                            )
                            ax1.add_patch(circle)

                ax1.set_title(f"{method_name} - Graph {graph_idx}")

                # Add colorbar
                sm = plt.cm.ScalarMappable(
                    cmap=plt.cm.Reds,
                    norm=plt.Normalize(vmin=scores.min(), vmax=scores.max()),
                )
                sm.set_array([])
                plt.colorbar(sm, ax=ax1, fraction=0.06, pad=0.04)

            # Plot 2: Top-K node scores
            k = min(10, num_nodes)
            top_k_indices = np.argsort(scores)[-k:]
            top_k_scores = scores[top_k_indices]

            bars = ax2.bar(
                list(range(k)), top_k_scores[::-1]
            )  # Reverse for descending order

            # Color target nodes differently
            if target_nodes:
                for i, idx in enumerate(top_k_indices[::-1]):
                    if idx in target_nodes:
                        bars[i].set_color("green")

            ax2.set_xlabel("Node Index")
            ax2.set_ylabel("Explanation Score")
            ax2.set_title(f"Top-{k} Node Scores")
            ax2.set_xticks(list(range(k)))
            ax2.set_xticklabels([f"{idx}" for idx in top_k_indices[::-1]])

            plt.tight_layout()

            if save:
                safe_key = (
                    key.replace(" ", "_").replace("(", "").replace(")", "").lower()
                )
                filename = f"explanation_{safe_key}.png"
                plt.savefig(self.output_dir / filename, dpi=300, bbox_inches="tight")

            plt.show()

        except Exception as e:
            print(f"Error creating explanation plot for {key}: {e}")

    def interactive_plot_menu(self) -> None:
        """Interactive menu for selecting and creating plots."""
        available_plots = self.list_available_plots()

        if not available_plots:
            print("No plots can be recreated with the available data.")
            return

        while True:
            print("\n" + "=" * 50)
            print("EQGC Plot Recreation Menu")
            print("=" * 50)
            print("Available plot types:")
            for i, plot_type in enumerate(available_plots, 1):
                print(f"{i:2d}. {plot_type.replace('_', ' ').title()}")
            print(f"{len(available_plots) + 1:2d}. Create all plots")
            print(f"{len(available_plots) + 2:2d}. Exit")

            try:
                choice = int(input(f"\nSelect option (1-{len(available_plots) + 2}): "))

                if choice == len(available_plots) + 2:  # Exit
                    break
                elif choice == len(available_plots) + 1:  # All plots
                    self.create_all_plots()
                elif 1 <= choice <= len(available_plots):
                    plot_type = available_plots[choice - 1]
                    self._create_specific_plot(plot_type)
                else:
                    print("Invalid choice. Please try again.")

            except (ValueError, KeyboardInterrupt):
                print("\nExiting...")
                break

        print(f"\nAll plots saved to: {self.output_dir}")

    def _create_specific_plot(self, plot_type: str) -> None:
        """Create a specific plot type."""
        print(f"\nCreating {plot_type} plots...")

        if plot_type == "accuracy_comparison":
            self.create_accuracy_comparison()
        elif plot_type == "training_loss":
            self.create_training_loss_plots()
        elif plot_type == "fidelity_sparsity":
            self.create_fidelity_sparsity_plots()
        elif plot_type == "dataset_statistics":
            self.create_dataset_statistics_plots()
        elif plot_type == "explanation_scores":
            self.create_explanation_visualizations()
        else:
            print(f"Plot type '{plot_type}' not yet implemented.")

    def create_all_plots(self) -> None:
        """Create all available plots."""
        print("\nCreating all available plots...")

        available_plots = self.list_available_plots()
        for plot_type in available_plots:
            try:
                self._create_specific_plot(plot_type)
                print(f"✓ Created {plot_type}")
            except Exception as e:
                print(f"✗ Error creating {plot_type}: {e}")

        print(f"\nAll plots saved to: {self.output_dir}")


def main():
    """Main function to handle command line arguments and run the plot recreator."""
    parser = argparse.ArgumentParser(
        description="Recreate plots from EQGC experiment results"
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        required=True,
        help="Path to the results directory containing JSON files",
    )
    parser.add_argument(
        "--plot_type",
        type=str,
        default="all",
        help="Specific plot type to create (default: all)",
    )
    parser.add_argument(
        "--interactive", action="store_true", help="Run in interactive mode with menu"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory for plots (default: results_dir/recreated_plots)",
    )

    args = parser.parse_args()

    # Validate results directory
    results_dir = Path(args.results_dir)
    if not results_dir.exists():
        print(f"Error: Results directory {results_dir} does not exist.")
        return 1

    # Initialize plot recreator
    recreator = PlotRecreator(results_dir)

    # Set custom output directory if specified
    if args.output_dir:
        recreator.output_dir = Path(args.output_dir)
        recreator.output_dir.mkdir(parents=True, exist_ok=True)

    # Run based on mode
    if args.interactive:
        recreator.interactive_plot_menu()
    elif args.plot_type == "all":
        recreator.create_all_plots()
    else:
        available_plots = recreator.list_available_plots()
        if args.plot_type in available_plots:
            recreator._create_specific_plot(args.plot_type)
        else:
            print(f"Plot type '{args.plot_type}' not available.")
            print(f"Available plot types: {', '.join(available_plots)}")
            return 1

    return 0


if __name__ == "__main__":
    exit(main())
