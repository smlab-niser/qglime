import os
import random
import numpy as np
import torch
import json
import matplotlib.pyplot as plt
import networkx as nx
from pathlib import Path


class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy arrays and torch tensors"""

    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif hasattr(obj, "cpu"):  # Handle torch tensors first (before .item() check)
            return obj.cpu().numpy().tolist()
        elif hasattr(obj, "item") and hasattr(obj, "numel"):  # Handle torch scalars
            if obj.numel() == 1:
                return obj.item()
            else:
                # Multi-element tensor - convert to list
                return (
                    obj.tolist()
                    if hasattr(obj, "tolist")
                    else obj.cpu().numpy().tolist()
                )
        elif hasattr(obj, "item"):  # Handle numpy scalars
            try:
                return obj.item()
            except (ValueError, RuntimeError):
                # If .item() fails, try converting to list
                return obj.tolist() if hasattr(obj, "tolist") else str(obj)
        elif hasattr(obj, "tolist"):  # Handle other array-like objects
            return obj.tolist()
        return super().default(obj)


def setup_plotting_style() -> None:
    """
    Custom setup for publication-ready styling

    """
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",  # Sans serif for publication
            "mathtext.fontset": "cm",
            "font.size": 24,  # Much larger base font
            "axes.titlesize": 36,  # Bigger title
            "axes.labelsize": 36,  # Bigger axis labels
            "xtick.labelsize": 30,  # Bigger tick labels
            "ytick.labelsize": 30,  # Bigger tick labels
            "legend.fontsize": 28,  # Bigger legend
            "figure.titlesize": 32,  # Bigger figure title
            "lines.linewidth": 5,
            "lines.markersize": 12.5,
            "axes.linewidth": 1.5,
            "xtick.major.width": 1.5,
            "ytick.major.width": 1.5,
            "grid.linewidth": 1.0,
            "grid.alpha": 0.3,
            "figure.dpi": 100,
            "savefig.dpi": 300,
        }
    )


def set_reproducibility(
    seed: int = 42, cuda_deterministic: bool = True, cudnn_benchmark: bool = False
):
    """Set seeds and torch/cudnn options for reproducibility.

    Args:
        seed: integer random seed
        cuda_deterministic: if True, try to force deterministic CUDA ops
        cudnn_benchmark: if True, enable cudnn.benchmark (can improve speed but reduce determinism)
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Torch deterministic settings (best-effort, may raise on older/newer versions)
    # try:
    #     # Newer PyTorch: enforce deterministic algorithms
    #     torch.use_deterministic_algorithms(cuda_deterministic)
    # except Exception:
    #     # Fallback to cudnn flags
    torch.backends.cudnn.deterministic = bool(cuda_deterministic)
    torch.backends.cudnn.benchmark = bool(cudnn_benchmark)


# Set CuBLAS workspace for reproducible results on CUDA >= 10.2
# os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # alternative: ":16:8"
# torch.use_deterministic_algorithms(True)


def top_k_accuracy(scores, ground_truth_nodes, k):
    """Compute Top-K accuracy"""
    if len(ground_truth_nodes) == 0:
        return 0.0

    top_k_indices = np.argsort(scores)[-k:]
    return len(set(top_k_indices) & set(ground_truth_nodes)) / len(ground_truth_nodes)


def both_nodes_accuracy(scores, ground_truth_nodes, k):
    """Check if both target nodes are in top-k"""
    if len(ground_truth_nodes) != 2:
        return 0.0

    top_k_indices = np.argsort(scores)[-k:]
    return 1.0 if all(node in top_k_indices for node in ground_truth_nodes) else 0.0


def precision_at_k(scores, ground_truth_nodes, k):
    """Compute Precision@K"""
    if len(ground_truth_nodes) == 0:
        return 0.0

    top_k_indices = np.argsort(scores)[-k:]
    true_positives = len(set(top_k_indices) & set(ground_truth_nodes))
    return true_positives / min(k, len(ground_truth_nodes))


def rescale_scores_to_01(scores):
    """
    Rescale scores to 0-1 range for comparison between methods

    Args:
        scores: Array of scores to rescale

    Returns:
        Array of rescaled scores in [0, 1] range

    """
    scores = np.array(scores)
    if scores.size == 0:
        return scores

    min_score = scores.min()
    max_score = scores.max()

    # Handle the case where all scores are the same
    if max_score == min_score:
        return np.ones_like(scores) * 0.5  # Set to middle value

    return (scores - min_score) / (max_score - min_score)


def rescale_variance_to_01(variance, original_scores):
    """
    Rescale variance to match the 0-1 rescaling applied to scores.

    When means are rescaled with g(x) = (x - min) / (max - min),
    the variance should be rescaled as Var' = Var / (max - min)^2

    Args:
        variance: Array of variance values to rescale
        original_scores: Original scores array (before rescaling) to get min/max

    Returns:
        Array of rescaled variances

    """
    variance = np.array(variance)
    original_scores = np.array(original_scores)

    if variance.size == 0 or original_scores.size == 0:
        return variance

    min_score = original_scores.min()
    max_score = original_scores.max()

    # Handle the case where all scores are the same
    if max_score == min_score:
        return np.zeros_like(variance)  # No variance after rescaling constant values

    scale_factor = max_score - min_score
    return variance / (scale_factor**2)


def rescale_explanation_results(explanation_results, original_scores=None):
    """
    Rescale all score-related quantities in explanation results to 0-1 range.

    This function properly handles:
    - mean_scores: linear rescaling to [0, 1]
    - variance: rescaled by 1/(max-min)^2
    - std_scores: rescaled by 1/(max-min) (square root of variance scaling)
    - confidence_bounds: both bounds rescaled linearly
    - individual_scores: each sample rescaled linearly

    Args:
        explanation_results: Dictionary containing explanation results
        original_scores: Optional original scores for variance rescaling.
                        If None, uses mean_scores from explanation_results

    Returns:
        Dictionary with rescaled results

    """
    results = explanation_results.copy()

    # Use mean_scores as the reference for rescaling if no original scores provided
    if original_scores is None:
        original_scores = explanation_results.get("mean_scores", np.array([]))

    original_scores = np.array(original_scores)

    if original_scores.size == 0:
        return results

    min_score = original_scores.min()
    max_score = original_scores.max()

    # Handle the case where all scores are the same
    if max_score == min_score:
        # Set everything to middle values
        if "mean_scores" in results:
            results["mean_scores"] = np.ones_like(results["mean_scores"]) * 0.5
        if "variance" in results:
            results["variance"] = np.zeros_like(results["variance"])
        if "std_scores" in results:
            results["std_scores"] = np.zeros_like(results["std_scores"])
        if "confidence_bounds" in results:
            bounds = results["confidence_bounds"]
            results["confidence_bounds"] = (
                np.ones_like(bounds[0]) * 0.5,
                np.ones_like(bounds[1]) * 0.5,
            )
        if "individual_scores" in results:
            results["individual_scores"] = (
                np.ones_like(results["individual_scores"]) * 0.5
            )
        return results

    scale_factor = max_score - min_score

    # Rescale mean scores
    if "mean_scores" in results:
        results["mean_scores"] = rescale_scores_to_01(results["mean_scores"])

    # Rescale variance (by scale_factor^2)
    if "variance" in results:
        results["variance"] = results["variance"] / (scale_factor**2)

    # Rescale standard deviation (by scale_factor)
    if "std_scores" in results:
        results["std_scores"] = results["std_scores"] / scale_factor

    # Rescale confidence bounds
    # if "confidence_bounds" in results:
    #     lower_bounds, upper_bounds = results["confidence_bounds"]
    #     results["confidence_bounds"] = (
    #         rescale_scores_to_01(lower_bounds),
    #         rescale_scores_to_01(upper_bounds),
    #     )

    # Rescale individual scores
    # if "individual_scores" in results:
    #     individual = np.array(results["individual_scores"])
    #     if individual.size > 0:
    #         # Rescale each node's scores
    #         rescaled_individual = np.zeros_like(individual)
    #         for i in range(individual.shape[0]):
    #             rescaled_individual[i] = rescale_scores_to_01(individual[i])
    #         results["individual_scores"] = rescaled_individual

    # FIXME: HERE: Suggested fix # CHECK: plots after this.
    # Rescale confidence bounds using SAME global transformation
    if "confidence_bounds" in results:
        lower_bounds, upper_bounds = results["confidence_bounds"]
        results["confidence_bounds"] = (
            (lower_bounds - min_score) / scale_factor,
            (upper_bounds - min_score) / scale_factor,
        )

    # FIXME: HERE: Suggested fix # CHECK: plots after this.
    # Rescale individual scores using SAME global min/max
    if "individual_scores" in results:
        individual = np.array(results["individual_scores"])
        if individual.size > 0:
            results["individual_scores"] = (individual - min_score) / scale_factor

    return results


def compute_clipped_error_bars(values, errors, y_min=0.0, y_max=1.0):
    """
    Compute asymmetric error bars clipped to bounds [y_min, y_max]

    Args:
        values: Array of central values
        errors: Array of error magnitudes (symmetric)
        y_min: Lower bound for clipping
        y_max: Upper bound for clipping

    Returns:
        tuple: (lower_errors, upper_errors, lolims, uplims)
            - lower_errors: clipped lower error bars
            - upper_errors: clipped upper error bars
            - lolims: boolean array indicating lower limits
            - uplims: boolean array indicating upper limits

    """
    values = np.array(values)
    errors = np.array(errors)

    # Compute raw error bar bounds
    lower_bounds = values - errors
    upper_bounds = values + errors

    # Clip to bounds
    lower_clipped = np.maximum(lower_bounds, y_min)
    upper_clipped = np.minimum(upper_bounds, y_max)

    # Compute clipped error magnitudes
    lower_errors = values - lower_clipped
    upper_errors = upper_clipped - values

    # Identify which bounds were clipped (for limit markers)
    lolims = lower_bounds < y_min  # Lower bound was clipped
    uplims = upper_bounds > y_max  # Upper bound was clipped

    return lower_errors, upper_errors, lolims, uplims


def clean_method_name(method_name):
    """
    Clean method name by removing model name prefix and keeping only explainer name and variant

    Args:
        method_name: Full method name like "EQGC QGLIME (HSIC-L1)" or "EQGC_QGLIME (HSIC-L1)"

    Returns:
        Cleaned method name like "QGLIME (HSIC-L1)"

    """
    # Remove model name prefixes (both space and underscore variants)
    prefixes_to_remove = ["EQGC_", "EQGC ", "GIN_", "GIN ", "Model_", "Model "]

    cleaned_name = method_name
    for prefix in prefixes_to_remove:
        if cleaned_name.startswith(prefix):
            cleaned_name = cleaned_name[len(prefix) :]
            break

    return cleaned_name


def save_metrics(data, filename, metrics_dir):
    """Save metrics to JSON file with numpy array support"""
    with open(Path(metrics_dir) / f"{filename}.json", "w") as f:
        json.dump(data, f, indent=2, cls=NumpyEncoder)
    print(f"Saved metrics to {Path(metrics_dir) / filename}.json")


def save_explanation_scores(
    graph_data,
    scores,
    explanation_results,
    method_name,
    graph_idx,
    target_nodes,
    metrics_dir,
):
    """Save explanation scores and graph data for later plot recreation"""
    try:
        # Build graph info dictionary - NumpyEncoder will handle all conversions
        graph_info = {
            "graph_idx": graph_idx,
            "method_name": method_name,
            "target_nodes": target_nodes,
            "num_nodes": int(graph_data.x.size(0)),
            "num_edges": int(graph_data.edge_index.size(1))
            if graph_data.edge_index.numel() > 0
            else 0,
            "node_features": graph_data.x,
            "edge_index": graph_data.edge_index,
            "explanation_scores": scores,
        }

        # Add QGLIME-specific data if available
        if explanation_results is not None and isinstance(explanation_results, dict):
            graph_info.update(explanation_results)

        # Save to file
        filename = f"explanation_data_{method_name.lower().replace(' ', '_').replace('(', '').replace(')', '')}_graph_{graph_idx}"
        save_metrics(graph_info, filename, metrics_dir)

    except Exception as e:
        print(
            f"Warning: Could not save explanation data for {method_name} graph {graph_idx}: {e}"
        )


def save_graph_data_summary(all_graphs, all_targets, metrics_dir, case_name):
    """Save summary of all graph data for later use"""
    try:
        summary_data = {
            "case_name": case_name,
            "num_graphs": len(all_graphs),
            "graphs": [],
        }

        for i, (graph, targets) in enumerate(zip(all_graphs, all_targets)):
            graph_summary = {
                "graph_idx": i,
                "num_nodes": int(graph.x.size(0)),
                "num_edges": int(graph.edge_index.size(1))
                if graph.edge_index.numel() > 0
                else 0,
                "target_nodes": targets,
                "label": int(graph.y.item()) if hasattr(graph, "y") else None,
                "node_features": graph.x.cpu().numpy().tolist()
                if hasattr(graph.x, "cpu")
                else graph.x.tolist(),
                "edge_index": graph.edge_index.cpu().numpy().tolist()
                if graph.edge_index.numel() > 0
                else [],
            }
            summary_data["graphs"].append(graph_summary)

        save_metrics(
            summary_data,
            f"{case_name.lower().replace(' ', '_')}_graph_data_summary",
            metrics_dir,
        )

    except Exception as e:
        print(f"Warning: Could not save graph data summary for {case_name}: {e}")


def save_graph_visualization(data, title, filename, graphs_dir):
    """Convert PyTorch Geometric data to NetworkX and save visualization"""
    try:
        setup_plotting_style()

        # Convert to networkx
        G = nx.Graph()

        # Add nodes
        num_nodes = data.x.size(0)
        G.add_nodes_from(range(num_nodes))

        # Add edges
        if data.edge_index.numel() > 0:
            edge_list = data.edge_index.t().cpu().numpy()
            G.add_edges_from(edge_list)

        # Create visualization
        plt.figure(figsize=(28, 24))
        pos = nx.spring_layout(G, seed=42)

        # Draw graph
        nx.draw(
            G,
            pos,
            with_labels=True,
            node_color="lightblue",
            node_size=4000,
            font_size=40,
            font_weight="bold",
            font_family="DejaVu Sans",
        )

        # plt.title(title)
        try:
            plt.tight_layout()
        except Exception:
            pass  # Ignore tight_layout warnings/errors

        # Save
        plt.savefig(Path(graphs_dir) / f"{filename}.png", dpi=150, bbox_inches="tight")
        plt.close()

    except Exception as e:
        print(f"Error saving graph {filename}: {e}")


def save_graph_with_scores(
    data, scores, title, filename, graphs_dir, target_nodes=None, rescale_scores=False
):
    """Save graph visualization with node explanation scores as colors"""
    try:
        setup_plotting_style()

        # Handle case where scores might be a dict or other format
        if isinstance(scores, dict):
            if "mean_scores" in scores:
                scores = scores["mean_scores"]
            else:
                scores = np.array(list(scores.values()))

        # Convert to numpy array if not already
        if not isinstance(scores, np.ndarray):
            scores = np.array(scores)

        # Ensure we have at least 1D array - handle scalar case
        if scores.ndim == 0:
            scores = np.array([scores])
        elif scores.ndim > 1:
            scores = scores.flatten()

        # Convert to networkx
        G = nx.Graph()

        # Add nodes
        num_nodes = data.x.size(0)

        # Ensure we have the right number of elements for the graph
        if len(scores) != num_nodes:
            if len(scores) == 1:
                # Single score - broadcast to all nodes
                scores = np.full(num_nodes, scores[0])
            else:
                print(
                    f"Warning: scores length ({len(scores)}) doesn't match node count ({num_nodes})"
                )
                # Pad or truncate as needed
                if len(scores) < num_nodes:
                    scores = np.pad(scores, (0, num_nodes - len(scores)))
                else:
                    scores = scores[:num_nodes]
        G.add_nodes_from(range(num_nodes))

        # Add edges
        if data.edge_index.numel() > 0:
            edge_list = data.edge_index.t().cpu().numpy()
            G.add_edges_from(edge_list)

        # Create visualization
        fig, ax = plt.subplots(figsize=(24, 20))
        pos = nx.spring_layout(G, seed=42)

        # Optionally rescale scores to 0-1 for consistent comparison
        if rescale_scores:
            rescaled_scores = rescale_scores_to_01(scores)
        else:
            rescaled_scores = scores
        norm_scores = rescaled_scores

        # Color nodes based on scores
        # Ensure proper color array to avoid NetworkX warnings
        if len(rescaled_scores) == 1:
            node_colors = [plt.cm.Reds(rescaled_scores[0])]
        else:
            node_colors = plt.cm.Reds(norm_scores)

        # Draw graph with explanation score colors
        nx.draw(
            G,
            pos,
            node_color=node_colors,
            with_labels=True,
            node_size=3000,
            font_size=36,
            font_weight="bold",
            font_color="white",
            font_family="DejaVu Sans",
            ax=ax,
        )

        # Add green outlines for target nodes if provided
        if target_nodes:
            # Convert target_nodes to a list of integers
            target_list = []
            for node in target_nodes:
                if isinstance(node, np.ndarray):
                    target_list.extend(node.flatten().tolist())
                elif hasattr(node, "item"):  # Handle scalar tensors
                    target_list.append(node.item())
                else:
                    target_list.append(int(node))

            for target in target_list:
                if target < len(pos):  # Check if node exists in position dict
                    # Draw green outline for target nodes
                    nx.draw_networkx_nodes(
                        G,
                        pos,
                        nodelist=[target],
                        node_color="none",  # Transparent fill
                        edgecolors="green",  # Green outline
                        linewidths=12,  # Thick outline
                        node_size=3200,  # Slightly larger to make outline visible
                        ax=ax,
                    )

        # Add colorbar
        sm = plt.cm.ScalarMappable(
            cmap=plt.cm.Reds, norm=plt.Normalize(vmin=scores.min(), vmax=scores.max())
        )
        sm.set_array([])
        plt.colorbar(
            sm, ax=ax, fraction=0.06, pad=0.04
        )  # label="Explanation Score" - commented out

        # plt.title(title)
        plt.tight_layout()

        # Save
        plt.savefig(Path(graphs_dir) / f"{filename}.png", dpi=150, bbox_inches="tight")
        plt.close()

    except Exception as e:
        print(f"Error saving graph with scores {filename}: {e}")


def plot_top_k_scores(
    scores, title, filename, graphs_dir, k=10, target_nodes=None, rescale_scores=False
):
    """Plot bar chart of top-k node explanation scores"""
    try:
        setup_plotting_style()

        # Handle case where scores might be a dict or other format
        if isinstance(scores, dict):
            if "mean_scores" in scores:
                scores = scores["mean_scores"]
            else:
                scores = np.array(list(scores.values()))

        # Convert to numpy array if not already
        if not isinstance(scores, np.ndarray):
            scores = np.array(scores)

        # Ensure we have at least 1D array - handle scalar case
        if scores.ndim == 0:
            scores = np.array([scores])
        elif scores.ndim > 1:
            scores = scores.flatten()

        # Handle case where we might have empty scores
        if len(scores) == 0:
            print(f"Warning: Empty scores array for plot {filename}")
            return

        # Optionally rescale scores to 0-1 for consistent comparison across methods
        if rescale_scores:
            rescaled_scores = rescale_scores_to_01(scores)
        else:
            rescaled_scores = scores

        # Ensure k doesn't exceed the number of nodes
        actual_k = min(k, len(rescaled_scores))

        # Get top-k indices and scores using rescaled scores
        top_k_indices = np.argsort(rescaled_scores)[-actual_k:]
        top_k_scores = rescaled_scores[top_k_indices]

        # Create bar plot
        plt.figure(figsize=(28, 14))
        bars = plt.bar(
            list(range(actual_k)), top_k_scores[::-1]
        )  # Reverse for descending order

        # Color target nodes differently
        if target_nodes:
            # Convert target_nodes to a list of integers for comparison
            target_list = []
            for node in target_nodes:
                if isinstance(node, np.ndarray):
                    target_list.extend(node.flatten().tolist())
                elif hasattr(node, "item"):  # Handle scalar tensors
                    target_list.append(node.item())
                else:
                    target_list.append(int(node))

            for i, idx in enumerate(top_k_indices[::-1]):
                if idx in target_list:
                    bars[i].set_color("green")
                    bars[i].set_alpha(0.8)

        plt.xlabel("Node Index", fontsize=18)
        plt.ylabel("Explanation Score", fontsize=18)
        # plt.title(title)

        # Add node indices as x-tick labels
        plt.xticks(
            list(range(actual_k)),
            [f"{idx}" for idx in top_k_indices[::-1]],  # rotation=45 - removed rotation
        )

        plt.tight_layout()

        # Save
        plt.savefig(Path(graphs_dir) / f"{filename}.png", dpi=150, bbox_inches="tight")
        plt.close()

    except Exception as e:
        print(f"Error saving top-k scores plot {filename}: {e}")


def sample_and_save_graphs(
    train_data, test_data, graphs_dir, num_samples=5, case_prefix=""
):
    """Sample graphs from train and test data and save visualizations"""
    print(f"Sampling and saving {num_samples} graphs from each dataset...")

    # Sample training graphs
    if len(train_data) > 0:
        train_samples = random.sample(train_data, min(num_samples, len(train_data)))
        for i, data in enumerate(train_samples):
            # Determine graph type based on case and label
            if case_prefix.lower() == "case 1.2":
                graph_type = "two_wheel" if data.y.item() == 1 else "two_cycle"
            else:
                graph_type = "wheel" if data.y.item() == 1 else "cycle"

            title = (
                f"{case_prefix} Train Graph {i + 1} ({graph_type})"
                if case_prefix
                else f"Train Graph {i + 1} ({graph_type})"
            )
            filename = (
                f"{case_prefix.lower().replace(' ', '_')}_train_graph_{i + 1}_{graph_type}"
                if case_prefix
                else f"train_graph_{i + 1}_{graph_type}"
            )
            save_graph_visualization(data, title, filename, graphs_dir)

    # Sample test graphs
    if len(test_data) > 0:
        test_samples = random.sample(test_data, min(num_samples, len(test_data)))
        for i, data in enumerate(test_samples):
            # Determine graph type based on case and label
            if case_prefix.lower() == "case 1.2":
                graph_type = "two_wheel" if data.y.item() == 1 else "two_cycle"
            else:
                graph_type = "wheel" if data.y.item() == 1 else "cycle"

            title = (
                f"{case_prefix} Test Graph {i + 1} ({graph_type})"
                if case_prefix
                else f"Test Graph {i + 1} ({graph_type})"
            )
            filename = (
                f"{case_prefix.lower().replace(' ', '_')}_test_graph_{i + 1}_{graph_type}"
                if case_prefix
                else f"test_graph_{i + 1}_{graph_type}"
            )
            save_graph_visualization(data, title, filename, graphs_dir)


def save_test_graph_explanations(
    test_graphs,
    test_targets,
    explainers,
    graphs_dir,
    case_prefix,
    device,
    num_samples=3,
    rescale_scores=False,
):
    """Generate explanation visualizations for sample test graphs"""
    print(f"Generating explanation visualizations for {case_prefix} test graphs...")

    # Sample test graphs for explanation visualization
    valid_graphs = [
        (graph, targets)
        for graph, targets in zip(test_graphs, test_targets)
        if len(targets) > 0
    ]

    if len(valid_graphs) == 0:
        print(f"No valid test graphs with targets found for {case_prefix}")
        return

    # Sample graphs to visualize
    sample_graphs = random.sample(valid_graphs, min(num_samples, len(valid_graphs)))

    for graph_idx, (graph, target_nodes) in enumerate(sample_graphs):
        for method_name, explainer in explainers.items():
            try:
                # Generate explanation scores
                if case_prefix.lower() == "case_1_1":
                    result = explainer.explain_nodes(
                        graph, device, num_samples=200, num_remove=2
                    )
                else:  # case_1_2
                    result = explainer.explain_nodes(
                        graph, device, num_samples=200, num_remove=4
                    )

                    # Handle QGLIME vs regular explainer results
                    if isinstance(result, dict) and "mean_scores" in result:
                        # QGLIME explainer result
                        scores = result["mean_scores"]
                    else:
                        # Regular explainer result
                        scores = result

                # Ensure scores is a numpy array
                if hasattr(scores, "cpu"):  # PyTorch tensor
                    scores = scores.cpu().numpy()
                elif not isinstance(scores, np.ndarray):
                    scores = np.array(scores)

                # Skip if we have invalid scores
                if len(scores) == 0:
                    print(f"Warning: Empty scores for {method_name}")
                    continue

                # Clean method name for filename
                method_clean = (
                    method_name.replace("(", "").replace(")", "").replace(" ", "_")
                )

                # Save graph with explanation scores
                title = f"{case_prefix}: {method_name} - Test Graph {graph_idx + 1}"
                filename = f"{case_prefix.lower().replace(' ', '_')}_{method_clean}_test_graph_{graph_idx + 1}_scores"
                save_graph_with_scores(
                    graph,
                    scores,
                    title,
                    filename,
                    graphs_dir,
                    target_nodes,
                    rescale_scores,
                )

                # Save top-k bar plot
                title = f"{case_prefix}: {method_name} - Top-10 Nodes (Test Graph {graph_idx + 1})"
                filename = f"{case_prefix.lower().replace(' ', '_')}_{method_clean}_test_graph_{graph_idx + 1}_topk"
                plot_top_k_scores(
                    scores, title, filename, graphs_dir, k=10, target_nodes=target_nodes
                )

            except Exception as e:
                print(
                    f"Error generating explanation for {method_name} on test graph {graph_idx + 1}: {e}"
                )
                # Print traceback for debugging
                import traceback

                traceback.print_exc()
                continue


# QGLIME-specific utility functions
def compute_node_variance(explanation_samples: np.ndarray) -> dict:
    """
    Compute per-node variance from multiple surrogate model samples

    Args:
        explanation_samples: Array of shape (n_surrogates, n_nodes)

    Returns:
        Dictionary containing variance statistics
    """
    n_surrogates, n_nodes = explanation_samples.shape

    # Per-node statistics
    node_variance = np.var(explanation_samples, axis=0)
    node_std = np.std(explanation_samples, axis=0)
    node_mean = np.mean(explanation_samples, axis=0)

    # Coefficient of variation (std/mean) - normalized uncertainty
    with np.errstate(divide="ignore", invalid="ignore"):
        node_cv = node_std / (np.abs(node_mean) + 1e-10)
        node_cv = np.nan_to_num(node_cv, nan=1.0, posinf=1.0, neginf=1.0)

    # Global statistics
    total_variance = np.sum(node_variance)
    mean_variance = np.mean(node_variance)
    max_variance = np.max(node_variance)
    min_variance = np.min(node_variance)

    # Relative variance (each node's variance as fraction of total)
    relative_variance = node_variance / (total_variance + 1e-10)

    return {
        "node_variance": node_variance,
        "node_std": node_std,
        "node_mean": node_mean,
        "node_cv": node_cv,
        "relative_variance": relative_variance,
        "total_variance": total_variance,
        "mean_variance": mean_variance,
        "max_variance": max_variance,
        "min_variance": min_variance,
        "n_surrogates": n_surrogates,
        "n_nodes": n_nodes,
    }


def plot_probability_clouds(
    data,
    explanation_results: dict,
    title: str,
    filename: str,
    graphs_dir,
    target_nodes=None,
    confidence_level: float = 0.9,
    rescale_scores=False,
):
    """
    Plot probability clouds showing uncertainty regions across multiple samples

    Args:
        data: Graph data
        explanation_results: Results from QGLIME explainer
        title: Plot title
        filename: Filename for saving
        graphs_dir: Directory to save plots
        target_nodes: List of ground truth important nodes
        confidence_level: Confidence level for uncertainty bounds

    """
    try:
        setup_plotting_style()

        import matplotlib.patches as patches

        # Optionally rescale all data consistently
        if rescale_scores:
            original_mean_scores = explanation_results["mean_scores"]
            rescaled_results = rescale_explanation_results(
                explanation_results, original_mean_scores
            )
        else:
            rescaled_results = explanation_results

        mean_scores = rescaled_results["mean_scores"]
        variance = rescaled_results["variance"]
        std_scores = rescaled_results["std_scores"]
        lower_bounds, upper_bounds = rescaled_results["confidence_bounds"]
        individual_scores = rescaled_results["individual_scores"]

        # Convert to networkx for positioning
        G = nx.Graph()
        num_nodes = data.x.size(0)
        G.add_nodes_from(range(num_nodes))

        if data.edge_index.numel() > 0:
            edge_list = data.edge_index.t().cpu().numpy()
            G.add_edges_from(edge_list)

        pos = nx.spring_layout(G, seed=42)

        # Create probability_clouds directory
        prob_clouds_dir = Path(graphs_dir) / "probability_clouds"
        prob_clouds_dir.mkdir(exist_ok=True)

        # 1. Mean scores with uncertainty bounds
        plt.figure(figsize=(20, 16))

        # Draw graph structure
        nx.draw_networkx_edges(G, pos, alpha=0.3)

        # Mean scores are already rescaled to 0-1
        norm_mean = mean_scores
        node_colors = plt.cm.RdYlBu_r(norm_mean)

        # Node size inversely proportional to uncertainty (larger = more confident)
        # Increased size range to better highlight differences
        confidence = 1.0 / (std_scores + 1e-10)
        norm_confidence = (confidence - confidence.min()) / (
            confidence.max() - confidence.min() + 1e-10
        )
        node_sizes = (
            200 + 800 * norm_confidence
        )  # NOTE: Increased from 300+400 to 200+800

        nx.draw_networkx_nodes(
            G, pos, node_color=node_colors, node_size=node_sizes, alpha=0.8
        )

        # Add uncertainty as colored rings around nodes
        for node, (x, y) in pos.items():
            uncertainty_level = std_scores[node]
            # Scale uncertainty for visualization
            ring_radius = 0.08 + uncertainty_level * 0.15
            ring_color = plt.cm.Reds(uncertainty_level / (std_scores.max() + 1e-10))
            circle = patches.Circle(
                (x, y),
                ring_radius,
                fill=False,
                color=ring_color,
                alpha=0.7,
                linewidth=2,
            )
            plt.gca().add_patch(circle)

        # Highlight target nodes with distinctive green border and annotation
        if target_nodes:
            nx.draw_networkx_nodes(
                G,
                pos,
                nodelist=target_nodes,
                node_color="none",
                edgecolors="darkgreen",
                linewidths=4,
                node_size=900,
            )
            # Add target labels
            for node in target_nodes:
                if node in pos:
                    x, y = pos[node]
                    plt.annotate(
                        f"T{node}",
                        (x, y + 0.15),
                        ha="center",
                        va="center",
                        fontsize=14,
                        fontweight="bold",
                        color="darkgreen",
                        bbox=dict(
                            boxstyle="round,pad=0.2", facecolor="lightgreen", alpha=0.8
                        ),
                    )

        nx.draw_networkx_labels(G, pos)
        # plt.title(
        #     "Mean Scores with Uncertainty\n(Node size = confidence, Ring = uncertainty)",
        #     fontsize=12,
        # )
        plt.axis("off")

        # Add colorbar for mean scores (rescaled 0-1)
        sm1 = plt.cm.ScalarMappable(
            cmap=plt.cm.RdYlBu_r,
            norm=plt.Normalize(vmin=0, vmax=1),
        )
        sm1.set_array([])
        plt.colorbar(
            sm1, ax=plt.gca(), fraction=0.06, pad=0.04
        )  # shrink=0.6, label="Mean Score" - commented out label

        plt.tight_layout()
        plt.savefig(
            prob_clouds_dir / f"{filename}_mean_scores_uncertainty.png",
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()

        # 2. Variance heatmap
        plt.figure(figsize=(20, 16))

        # Draw graph structure
        nx.draw_networkx_edges(G, pos, alpha=0.3)

        # Color nodes by variance
        norm_var = (variance - variance.min()) / (
            variance.max() - variance.min() + 1e-10
        )
        var_colors = plt.cm.Oranges(norm_var)

        nx.draw_networkx_nodes(G, pos, node_color=var_colors, node_size=600)

        # Highlight target nodes with distinctive green border
        if target_nodes:
            nx.draw_networkx_nodes(
                G,
                pos,
                nodelist=target_nodes,
                node_color="none",
                edgecolors="darkgreen",
                linewidths=4,
                node_size=900,
            )
            # Add target labels
            for node in target_nodes:
                if node in pos:
                    x, y = pos[node]
                    plt.annotate(
                        f"T{node}",
                        (x, y + 0.15),
                        ha="center",
                        va="center",
                        fontsize=14,
                        fontweight="bold",
                        color="darkgreen",
                        bbox=dict(
                            boxstyle="round,pad=0.2", facecolor="lightgreen", alpha=0.8
                        ),
                    )

        nx.draw_networkx_labels(G, pos)
        # plt.title("Node Variance Heatmap", fontsize=12)
        plt.axis("off")

        # Add colorbar for variance (properly rescaled)
        sm2 = plt.cm.ScalarMappable(
            cmap=plt.cm.Oranges,
            norm=plt.Normalize(vmin=variance.min(), vmax=variance.max()),
        )
        sm2.set_array([])
        plt.colorbar(
            sm2, ax=plt.gca(), fraction=0.06, pad=0.04
        )  # shrink=0.6, label="Variance" - commented out label

        plt.tight_layout()
        plt.savefig(
            prob_clouds_dir / f"{filename}_variance_heatmap.png",
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()

        # 3. Individual surrogate scores distribution
        plt.figure(figsize=(20, 16))

        # Box plots for each node
        box_data = [individual_scores[:, i] for i in range(num_nodes)]
        bp = plt.boxplot(box_data, patch_artist=True)

        # Color target nodes differently
        for i, box in enumerate(bp["boxes"]):
            if target_nodes and i in target_nodes:
                box.set_facecolor("lightgreen")
                box.set_edgecolor("darkgreen")
                box.set_linewidth(2)
                box.set_alpha(0.8)
            else:
                box.set_facecolor("lightblue")
                box.set_edgecolor("darkblue")
                box.set_alpha(0.6)

        plt.xlabel("Node Index", fontsize=36)
        plt.ylabel("Explanation Score", fontsize=36)
        # plt.title("Score Distribution Across Surrogates", fontsize=12)

        # Set x-axis to use 0-based indexing to match node indices
        plt.xticks(list(range(1, num_nodes + 1)), list(range(num_nodes)))
        plt.grid(True, alpha=0.3)

        # Add legend for target/non-target distinction
        if target_nodes:
            from matplotlib.patches import Rectangle

            legend_elements = [
                Rectangle(
                    (0, 0),
                    1,
                    1,
                    facecolor="lightgreen",
                    edgecolor="darkgreen",
                    alpha=0.8,
                    label="Target Nodes",
                ),
                Rectangle(
                    (0, 0),
                    1,
                    1,
                    facecolor="lightblue",
                    edgecolor="darkblue",
                    alpha=0.6,
                    label="Other Nodes",
                ),
            ]
            plt.legend(handles=legend_elements, loc="upper right")

        plt.tight_layout()
        plt.savefig(
            prob_clouds_dir / f"{filename}_score_distribution.png",
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()

        # 4. Confidence bounds
        plt.figure(figsize=(20, 16))

        x_nodes = range(num_nodes)
        # Use rescaled mean scores for consistency
        plt.plot(x_nodes, mean_scores, "b-", label="Mean Score", linewidth=2)
        # Confidence bounds are already rescaled
        plt.fill_between(
            x_nodes,
            lower_bounds,
            upper_bounds,
            alpha=0.3,
            color="blue",
            label=f"{confidence_level * 100:.0f}% Confidence",
        )

        # Highlight target nodes with enhanced visualization
        if target_nodes:
            for target in target_nodes:
                plt.axvline(
                    x=target, color="darkgreen", linestyle="--", alpha=0.8, linewidth=2
                )
                plt.scatter(
                    [target],
                    [mean_scores[target]],
                    color="darkgreen",
                    s=150,
                    zorder=5,
                    edgecolors="white",
                    linewidth=2,
                    label="Target Nodes" if target == target_nodes[0] else "",
                )
                # Add annotation for target nodes
                plt.annotate(
                    f"T{target}",
                    (target, mean_scores[target]),
                    xytext=(5, 10),
                    textcoords="offset points",
                    fontsize=14,
                    fontweight="bold",
                    color="darkgreen",
                    bbox=dict(
                        boxstyle="round,pad=0.2", facecolor="lightgreen", alpha=0.8
                    ),
                )

        plt.xlabel("Node Index", fontsize=18)
        plt.ylabel("Explanation Score", fontsize=18)

        # plt.title("Confidence Bounds with Target Highlighting", fontsize=12)
        plt.legend(loc="best")
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(
            prob_clouds_dir / f"{filename}_confidence_bounds.png",
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()

        print(f"Saved probability cloud plots to {prob_clouds_dir}")

    except Exception as e:
        print(f"Error creating probability cloud plot {filename}: {e}")
        import traceback

        traceback.print_exc()


def compute_explanation_confidence_correlation(
    explanation_results: dict, target_nodes: list, n_bootstrap: int = 100
) -> dict:
    """
    Compute metrics that correlate explanation confidence with presence/absence of relevant nodes

    Args:
        explanation_results: Results from QGLIME explainer
        target_nodes: Ground truth important nodes
        n_bootstrap: Number of bootstrap samples for statistical significance

    Returns:
        Dictionary of correlation metrics
    """
    mean_scores = explanation_results["mean_scores"]
    variance = explanation_results["variance"]
    individual_scores = explanation_results["individual_scores"]

    n_nodes = len(mean_scores)
    n_surrogates = len(individual_scores)

    # 1. Target vs Non-target score separation
    if target_nodes:
        non_target_nodes = [i for i in range(n_nodes) if i not in target_nodes]
        target_mean_scores = mean_scores[target_nodes] if target_nodes else []
        non_target_mean_scores = (
            mean_scores[non_target_nodes] if non_target_nodes else []
        )

        # Statistical tests
        from scipy import stats

        if len(target_mean_scores) > 0 and len(non_target_mean_scores) > 0:
            # Mann-Whitney U test for difference in medians
            stat, p_value = stats.mannwhitneyu(
                target_mean_scores, non_target_mean_scores, alternative="greater"
            )
            effect_size = stat / (len(target_mean_scores) * len(non_target_mean_scores))
        else:
            p_value = 1.0
            effect_size = 0.0
    else:
        p_value = 1.0
        effect_size = 0.0

    # 2. Consistency metrics across surrogates
    consistency_scores = []
    if target_nodes and n_surrogates > 1:
        for k in [1, 2, 3]:  # Top-k consistency
            k = min(k, n_nodes)
            target_in_topk_counts = []

            for target in target_nodes:
                count = 0
                for surrogate_idx in range(n_surrogates):
                    top_k_indices = np.argsort(individual_scores[surrogate_idx])[-k:]
                    if target in top_k_indices:
                        count += 1
                target_in_topk_counts.append(count / n_surrogates)

            consistency_scores.append(np.mean(target_in_topk_counts))

    # 3. Stability metrics (lower variance = higher confidence)
    if target_nodes:
        target_stability = 1.0 / (1.0 + np.mean(variance[target_nodes]))
        non_target_stability = 1.0 / (
            1.0
            + np.mean(variance[[i for i in range(n_nodes) if i not in target_nodes]])
        )
        stability_ratio = target_stability / (non_target_stability + 1e-10)
    else:
        stability_ratio = 1.0

    # 4. Bootstrap confidence intervals for robustness
    bootstrap_target_means = []
    if target_nodes and n_surrogates > 5:
        for _ in range(n_bootstrap):
            # Bootstrap sample of surrogates
            bootstrap_indices = np.random.choice(
                n_surrogates, size=n_surrogates, replace=True
            )
            bootstrap_scores = individual_scores[bootstrap_indices]
            bootstrap_mean = np.mean(bootstrap_scores, axis=0)
            bootstrap_target_means.append(np.mean(bootstrap_mean[target_nodes]))

        bootstrap_ci_lower = np.percentile(bootstrap_target_means, 2.5)
        bootstrap_ci_upper = np.percentile(bootstrap_target_means, 97.5)
        bootstrap_ci_width = bootstrap_ci_upper - bootstrap_ci_lower
    else:
        bootstrap_ci_width = float("inf")

    return {
        "target_vs_nontarget_pvalue": p_value,
        "target_vs_nontarget_effect_size": effect_size,
        "top1_consistency": consistency_scores[0]
        if len(consistency_scores) > 0
        else 0.0,
        "top2_consistency": consistency_scores[1]
        if len(consistency_scores) > 1
        else 0.0,
        "top3_consistency": consistency_scores[2]
        if len(consistency_scores) > 2
        else 0.0,
        "stability_ratio": stability_ratio,
        "bootstrap_ci_width": bootstrap_ci_width,
        "n_surrogates": n_surrogates,
        "n_target_nodes": len(target_nodes) if target_nodes else 0,
    }
