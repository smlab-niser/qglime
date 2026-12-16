"""
GIN Edge Explanation Script with Visualization

This script:
1. Loads trained GIN model
2. Generates edge explanations using StGraphLIME (L1, Group, Fused)
3. Computes comprehensive metrics (Top-2, Top-5, Fidelity, Sparsity)
4. Creates visualizations for each graph
5. Saves detailed results and plots

Usage:
    python explain_gin_edges.py --model path/to/gin_model.pt --seed 49
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "3"

import argparse
import numpy as np
import random
from pathlib import Path
from datetime import datetime
import json
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
from typing import Dict, List, Tuple

try:
    from torch_geometric.loader import DataLoader
except ImportError:
    from torch_geometric.data import DataLoader

from torch_geometric.utils import to_networkx

# Local imports
from data import gen_stratified_data
from models import GINModel
from explainers import StGraphLIME, PerturbationType
from expl_edge import undirected_edge_pairs
from utils import edge_score2node_score


# ============================================================================
# Setup and Configuration
# ============================================================================

def set_reproducibility(seed: int = 49):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def setup_device(device_str: str = "cuda"):
    """Setup compute device"""
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        try:
            print(f"GPU: {torch.cuda.get_device_name(0)}")
        except Exception:
            pass
    return device


# ============================================================================
# Model Loading
# ============================================================================

def load_gin_model(checkpoint_path: Path, device) -> GINModel:
    """Load trained GIN model from checkpoint"""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Model not found: {checkpoint_path}")
    
    print(f"Loading GIN model from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    config = checkpoint.get("model_config", {})
    
    model = GINModel(
        input_dim=config.get("input_dim", 1),
        hidden_dim=config.get("hidden_dim", 128),
        output_dim=config.get("output_dim", 1),
        device=device,
        num_layers=config.get("num_layers", 3),
        pooling=config.get("pooling", "max")
    ).to(device)
    
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    
    print(f"✓ Model loaded: {config}")
    if "metrics" in checkpoint:
        print(f"  Test Accuracy: {checkpoint['metrics'].get('accuracy', 'N/A'):.4f}")
    
    return model


# ============================================================================
# Metrics Computation
# ============================================================================

def compute_top_k_metrics(node_scores: np.ndarray, bridge_nodes: List[int], k_values: List[int] = [2, 5]) -> Dict:
    """Compute Top-K accuracy metrics"""
    metrics = {}
    top_nodes = np.argsort(node_scores)[::-1]
    
    for k in k_values:
        top_k = top_nodes[:k]
        # Check if BOTH bridge nodes are in top-k
        both_in_topk = all(node in top_k for node in bridge_nodes) if len(bridge_nodes) == 2 else False
        metrics[f"top{k}_correct"] = both_in_topk
        metrics[f"top{k}_nodes"] = top_k.tolist()
    
    return metrics


def compute_fidelity_sparsity_edge(
    model: torch.nn.Module,
    data,
    edge_scores: np.ndarray,
    device,
    k: int = 2
) -> Dict:
    """Compute fidelity and sparsity for edge explanations"""
    from expl_edge import undirected_edge_pairs
    from torch_geometric.utils import to_undirected
    
    model.eval()
    data = data.to(device)
    
    # Get original prediction
    with torch.no_grad():
        orig_logits = model(data)
        orig_prob = torch.sigmoid(orig_logits).item()
    
    # Get undirected edge pairs
    fr_u, to_u = undirected_edge_pairs(data.edge_index)
    n_edges = fr_u.numel()
    
    if n_edges == 0:
        return {"fidelity_plus": 0.0, "fidelity_minus": 0.0, "sparsity": 1.0}
    
    # Select top-k edges
    k = min(k, n_edges)
    top_k_edges = np.argsort(edge_scores)[-k:]
    
    # Keep only top-k edges
    fr_keep = fr_u[top_k_edges]
    to_keep = to_u[top_k_edges]
    edge_index_keep = to_undirected(
        torch.stack([fr_keep, to_keep], dim=0),
        num_nodes=data.num_nodes
    )
    
    data_keep = type(data)(x=data.x, edge_index=edge_index_keep)
    with torch.no_grad():
        keep_logits = model(data_keep.to(device))
        keep_prob = torch.sigmoid(keep_logits).item()
    
    # Remove top-k edges
    remaining_edges = np.setdiff1d(np.arange(n_edges), top_k_edges)
    if len(remaining_edges) > 0:
        fr_remove = fr_u[remaining_edges]
        to_remove = to_u[remaining_edges]
        edge_index_remove = to_undirected(
            torch.stack([fr_remove, to_remove], dim=0),
            num_nodes=data.num_nodes
        )
        data_remove = type(data)(x=data.x, edge_index=edge_index_remove)
        with torch.no_grad():
            remove_logits = model(data_remove.to(device))
            remove_prob = torch.sigmoid(remove_logits).item()
    else:
        remove_prob = 0.0
    
    # Fidelity: how much prediction changes when removing/keeping top edges
    fidelity_plus = orig_prob - remove_prob  # Positive if removing top edges hurts prediction
    fidelity_minus = orig_prob - keep_prob   # Positive if keeping only top edges hurts prediction
    
    # Sparsity: fraction of edges NOT selected
    tau = 0.1 * edge_scores.max() if edge_scores.max() > 0 else 0.0
    selected = (edge_scores >= tau).sum()
    sparsity = 1.0 - (selected / n_edges)
    
    return {
        "fidelity_plus": float(fidelity_plus),
        "fidelity_minus": float(fidelity_minus),
        "sparsity": float(sparsity),
        "orig_prob": float(orig_prob),
        "keep_prob": float(keep_prob),
        "remove_prob": float(remove_prob)
    }


# ============================================================================
# Visualization
# ============================================================================

def visualize_edge_explanation(
    data,
    edge_scores: np.ndarray,
    bridge_nodes: List[int],
    explainer_name: str,
    save_path: Path,
    graph_idx: int
):
    """Visualize edge importance with bridge nodes highlighted"""
    # Convert to NetworkX
    G = to_networkx(data, to_undirected=True)
    
    # Get undirected edges
    fr_u, to_u = undirected_edge_pairs(data.edge_index)
    edge_list = [(int(fr_u[i]), int(to_u[i])) for i in range(fr_u.numel())]
    
    # Normalize scores for visualization
    edge_scores_norm = edge_scores / (edge_scores.max() + 1e-10)
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(12, 10))
    
    # Layout
    pos = nx.spring_layout(G, seed=42, k=2, iterations=50)
    
    # Node colors: highlight bridge nodes
    node_colors = []
    for node in G.nodes():
        if node in bridge_nodes:
            node_colors.append('#ff4444')  # Red for bridge nodes
        else:
            node_colors.append('#88ccff')  # Light blue for others
    
    # Draw nodes
    nx.draw_networkx_nodes(
        G, pos, 
        node_color=node_colors,
        node_size=800,
        alpha=0.9,
        ax=ax
    )
    
    # Draw edges with importance-based width and color
    for i, (u, v) in enumerate(edge_list):
        importance = edge_scores_norm[i]
        width = 1 + 5 * importance  # Scale width by importance
        alpha = 0.3 + 0.7 * importance  # Scale alpha by importance
        
        # Color: red for high importance, blue for low
        color = plt.cm.RdYlBu_r(importance)
        
        nx.draw_networkx_edges(
            G, pos,
            edgelist=[(u, v)],
            width=width,
            alpha=alpha,
            edge_color=[color],
            ax=ax
        )
    
    # Draw labels
    nx.draw_networkx_labels(G, pos, font_size=12, font_weight='bold', ax=ax)
    
    # Title and legend
    ax.set_title(
        f"{explainer_name} - Graph {graph_idx}\n"
        f"Bridge Nodes: {bridge_nodes} | Edges: {len(edge_list)} | Nodes: {data.num_nodes}",
        fontsize=14, fontweight='bold'
    )
    
    # Create legend
    legend_elements = [
        mpatches.Patch(color='#ff4444', label='Bridge Nodes'),
        mpatches.Patch(color='#88ccff', label='Other Nodes'),
        plt.Line2D([0], [0], color='#d73027', linewidth=3, label='High Importance Edge'),
        plt.Line2D([0], [0], color='#4575b4', linewidth=1, label='Low Importance Edge')
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=10)
    
    ax.axis('off')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


# ============================================================================
# Main Explanation Pipeline
# ============================================================================

def explain_graph(
    model: torch.nn.Module,
    data,
    bridge_nodes: List[int],
    explainer_name: str,
    explainer,
    device,
    graph_idx: int,
    viz_dir: Path,
    num_samples: int = 200,
    num_remove: int = 3
) -> Dict:
    """Generate explanation for a single graph"""
    model.eval()
    data = data.to(device)
    
    # Get model prediction
    with torch.no_grad():
        logits = model(data)
        prob = torch.sigmoid(logits).item()
        pred = int(prob > 0.5)
    
    # Generate edge importance scores
    edge_scores = explainer.explain_edges(
        data, device, num_samples=num_samples, num_remove=num_remove
    )
    
    # Convert edge scores to node scores
    node_scores = edge_score2node_score(data, edge_scores)
    
    # Compute metrics
    topk_metrics = compute_top_k_metrics(node_scores, bridge_nodes)
    fidelity_metrics = compute_fidelity_sparsity_edge(model, data, edge_scores, device, k=2)
    
    # Visualize
    viz_path = viz_dir / f"{explainer_name.lower().replace(' ', '_')}_graph{graph_idx}.png"
    visualize_edge_explanation(data, edge_scores, bridge_nodes, explainer_name, viz_path, graph_idx)
    
    return {
        "graph_idx": graph_idx,
        "model_prediction": pred,
        "model_confidence": prob,
        "bridge_nodes": bridge_nodes,
        "edge_scores": edge_scores.tolist(),
        "node_scores": node_scores.tolist(),
        **topk_metrics,
        **fidelity_metrics,
        "num_nodes": data.num_nodes,
        "num_edges": data.edge_index.shape[1] // 2
    }


def run_explanations(
    model: torch.nn.Module,
    test_data: List,
    test_targets: List,
    explainers: Dict,
    device,
    results_dir: Path,
    num_samples: int = 200,
    num_remove: int = 3,
    max_graphs: int = None
) -> Dict:
    """Run all explainers on test set"""
    print(f"\n{'='*70}")
    print(f"Running Edge Explanations")
    print(f"{'='*70}")
    
    # Create visualization directory
    viz_dir = results_dir / "visualizations"
    viz_dir.mkdir(exist_ok=True)
    
    # Limit graphs if specified
    graphs_to_explain = test_data[:max_graphs] if max_graphs else test_data
    targets_to_explain = test_targets[:max_graphs] if max_graphs else test_targets
    
    all_results = {}
    
    for explainer_name, explainer in explainers.items():
        print(f"\n{'-'*70}")
        print(f"Explainer: {explainer_name}")
        print(f"{'-'*70}")
        
        per_graph_results = []
        top2_correct = 0
        top5_correct = 0
        fidelity_plus_sum = 0.0
        fidelity_minus_sum = 0.0
        
        for idx, (data, bridge_nodes) in enumerate(zip(graphs_to_explain, targets_to_explain)):
            print(f"  Graph {idx}: nodes={data.num_nodes}, edges={data.edge_index.shape[1]//2}, bridge={bridge_nodes}", end=" ")
            
            result = explain_graph(
                model, data, bridge_nodes, explainer_name, explainer, device,
                idx, viz_dir, num_samples, num_remove
            )
            
            per_graph_results.append(result)
            
            if result["top2_correct"]:
                top2_correct += 1
            if result["top5_correct"]:
                top5_correct += 1
            
            fidelity_plus_sum += result["fidelity_plus"]
            fidelity_minus_sum += result["fidelity_minus"]
            
            print(f"→ Top-2: {'✓' if result['top2_correct'] else '✗'}, Fid+: {result['fidelity_plus']:.3f}")
        
        # Aggregate metrics
        n_graphs = len(per_graph_results)
        all_results[explainer_name] = {
            "top2_accuracy": top2_correct / n_graphs,
            "top5_accuracy": top5_correct / n_graphs,
            "mean_fidelity_plus": fidelity_plus_sum / n_graphs,
            "mean_fidelity_minus": fidelity_minus_sum / n_graphs,
            "per_graph_results": per_graph_results
        }
        
        print(f"\n  Summary:")
        print(f"    Top-2: {all_results[explainer_name]['top2_accuracy']:.1%} ({top2_correct}/{n_graphs})")
        print(f"    Top-5: {all_results[explainer_name]['top5_accuracy']:.1%} ({top5_correct}/{n_graphs})")
        print(f"    Fidelity+: {all_results[explainer_name]['mean_fidelity_plus']:.4f}")
        
        # Save per-explainer results
        result_file = results_dir / f"{explainer_name.lower().replace(' ', '_')}_results.json"
        with open(result_file, 'w') as f:
            json.dump(all_results[explainer_name], f, indent=2)
    
    return all_results


def create_summary_report(all_results: Dict, results_dir: Path):
    """Create summary comparison table"""
    print(f"\n{'='*70}")
    print(f"Summary Report")
    print(f"{'='*70}")
    
    summary_lines = [
        f"{'Explainer':<25} {'Top-2':<10} {'Top-5':<10} {'Fid+':<10} {'Fid-':<10}"
    ]
    summary_lines.append("-" * 70)
    
    for name, results in all_results.items():
        line = (f"{name:<25} "
                f"{results['top2_accuracy']:<10.3f} "
                f"{results['top5_accuracy']:<10.3f} "
                f"{results['mean_fidelity_plus']:<10.4f} "
                f"{results['mean_fidelity_minus']:<10.4f}")
        summary_lines.append(line)
        print(line)
    
    # Save summary
    summary_file = results_dir / "explanation_summary.txt"
    with open(summary_file, 'w') as f:
        f.write('\n'.join(summary_lines))
    
    # Save combined JSON
    combined_file = results_dir / "all_explanations_combined.json"
    with open(combined_file, 'w') as f:
        json.dump(all_results, f, indent=2)


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="GIN Edge Explanation with Visualization")
    parser.add_argument("--model", type=str, required=True, help="Path to GIN model checkpoint")
    parser.add_argument("--seed", type=int, default=49, help="Random seed")
    parser.add_argument("--device", type=str, default="cuda", help="Device")
    parser.add_argument("--num-samples", type=int, default=200, help="Perturbation samples")
    parser.add_argument("--num-remove", type=int, default=3, help="Edges to remove")
    parser.add_argument("--max-graphs", type=int, default=None, help="Max graphs to explain")
    parser.add_argument("--samples-per-config", type=int, default=5, help="Graphs per node count")
    parser.add_argument("--train-nodes", type=int, nargs="+", default=[6, 7, 8, 10, 14, 15])
    parser.add_argument("--test-nodes", type=int, nargs="+", default=[9, 11, 12, 16])
    args = parser.parse_args()
    
    # Setup
    set_reproducibility(args.seed)
    device = setup_device(args.device)
    
    # Create results directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = Path(f"./gin_edge_explanations_{timestamp}_seed{args.seed}")
    results_dir.mkdir(exist_ok=True)
    
    print(f"\n{'='*70}")
    print(f"GIN Edge Explanation with StGraphLIME")
    print(f"{'='*70}")
    print(f"Results: {results_dir}")
    print(f"Seed: {args.seed}")
    
    # Load data
    print(f"\n{'='*70}")
    print(f"Loading Data")
    print(f"{'='*70}")
    
    _, test_data, _, test_targets = gen_stratified_data(
        train_node_counts=args.train_nodes,
        test_node_counts=args.test_nodes,
        samples_per_config=args.samples_per_config,
        seed=args.seed,
        verbose=True
    )
    
    print(f"Test samples: {len(test_data)} (all bridge graphs)")
    
    # Load model
    model = load_gin_model(Path(args.model), device)
    
    # Initialize explainers
    print(f"\n{'='*70}")
    print(f"Initializing Explainers")
    print(f"{'='*70}")
    
    explainers = {
        "StGraphLIME L1": StGraphLIME(
            model=model,
            regularization="l1",
            lam=1e-7,
            perturbation_type=PerturbationType.RANDOM
        ),
        "StGraphLIME Group": StGraphLIME(
            model=model,
            regularization="group",
            lam=1e-2,
            perturbation_type=PerturbationType.RANDOM
        ),
        "StGraphLIME Fused": StGraphLIME(
            model=model,
            regularization="fused",
            lam=1.0,
            mu=1.0,
            perturbation_type=PerturbationType.RANDOM
        )
    }
    
    for name in explainers:
        print(f"  ✓ {name}")
    
    # Run explanations
    all_results = run_explanations(
        model, test_data, test_targets, explainers, device,
        results_dir, args.num_samples, args.num_remove, args.max_graphs
    )
    
    # Create summary
    create_summary_report(all_results, results_dir)
    
    print(f"\n{'='*70}")
    print(f"Explanation Complete!")
    print(f"{'='*70}")
    print(f"Results saved to: {results_dir}")
    print(f"  - Visualizations: {results_dir / 'visualizations'}")
    print(f"  - Metrics: *_results.json")
    print(f"  - Summary: explanation_summary.txt")


if __name__ == "__main__":
    main()
