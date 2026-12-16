"""
GIN Edge Explanation Script for Bridge Detection Task

This script performs comprehensive edge-level explanations using the trained GIN model.
It follows the structure from node/run_gin.py but adapted for edge prediction.

Key Features:
- Loads trained GIN model from checkpoint
- Uses HSIC-based explainers (L1, Group Lasso, Fused Lasso)
- Evaluates edge importance scores
- Computes Top-2 and Top-5 accuracy metrics (both bridge nodes in top-k)
- Saves detailed metrics per graph and aggregated results
- Generates visualization and comparison plots

Author: Based on node explanation framework
Date: December 2025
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

try:
    from torch_geometric.loader import DataLoader
except ImportError:
    from torch_geometric.data import DataLoader

# Local imports
from data import gen_stratified_data
from models import GINModel
from explainers import StGraphLIME, PerturbationType
from expl_edge import (
    undirected_edge_pairs,
    edge_groups_from_pairs,
    edge_fused_pairs_from_pairs,
)
from utils import (
    edge_score2node_score,
    top_k_accuracy,
    save_metrics,
    save_graph_with_scores,
    setup_plotting_style,
    compute_flip_probabilities,
    compute_fidelity_sparsity_edge,
)


# ============================================================================
# Configuration and Setup
# ============================================================================

def setup_device(device_str: str = "cuda"):
    """Setup compute device and print system information"""
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    print(f"PyTorch version: {torch.__version__}")
    print(f"Using device: {device}")
    if device.type == "cuda":
        try:
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        except Exception:
            pass
    return device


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


# ============================================================================
# Model Loading
# ============================================================================

def load_gin_model(checkpoint_path: Path, device) -> GINModel:
    """
    Load trained GIN model from checkpoint
    
    Args:
        checkpoint_path: Path to model checkpoint (.pt file)
        device: Device to load model onto
        
    Returns:
        Loaded GIN model in eval mode
    """
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")
    
    print(f"\nLoading GIN model from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Extract model configuration
    config = checkpoint.get("model_config", {})
    
    # Create model instance
    model = GINModel(
        input_dim=config.get("input_dim", 1),
        hidden_dim=config.get("hidden_dim", 128),
        output_dim=config.get("output_dim", 1),
        device=device,
        num_layers=config.get("num_layers", 3),
        pooling=config.get("pooling", "max")
    ).to(device)
    
    # Load state dict
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    
    print(f"✓ Model loaded successfully")
    print(f"  Config: {config}")
    
    # Print model performance if available
    if "metrics" in checkpoint:
        metrics = checkpoint["metrics"]
        print(f"  Test Accuracy: {metrics.get('accuracy', 'N/A'):.4f}")
        print(f"  Test F1: {metrics.get('f1_score', 'N/A'):.4f}")
    
    return model


# ============================================================================
# Edge Explanation Functions
# ============================================================================

def explain_graph_edge(
    model: torch.nn.Module,
    data,
    explainer_name: str,
    explainer,
    device,
    num_samples: int = 200,
    num_remove: int = 3
) -> dict:
    """
    Generate edge-level explanation for a single graph
    
    Args:
        model: Trained GNN model
        data: PyG Data object (single graph)
        explainer_name: Name of explanation method
        explainer: Explainer instance (StGraphLIME or random)
        device: Compute device
        num_samples: Number of perturbation samples
        num_remove: Number of edges to remove per perturbation
        
    Returns:
        Dictionary containing:
        - edge_scores: Importance scores for edges (undirected)
        - node_scores: Node scores (converted from edge scores)
        - model_prediction: Model's predicted class
        - model_confidence: Prediction confidence
        - bridge_nodes: Ground truth bridge node indices
        - top2_nodes: Top-2 ranked nodes by explanation
        - top5_nodes: Top-5 ranked nodes
        - top2_correct: Whether both bridge nodes in top-2
        - top5_correct: Whether both bridge nodes in top-5
    """
    model.eval()
    data = data.to(device)
    
    # Get model prediction
    with torch.no_grad():
        logits = model(data)
        prob = torch.sigmoid(logits).item()
        pred = int(prob > 0.5)
    
    # Generate edge importance scores
    if explainer_name == "Random":
        # Random baseline: random edge scores
        fr_u, to_u = undirected_edge_pairs(data.edge_index)
        n_edges = fr_u.numel()
        edge_scores = np.random.rand(n_edges)
    else:
        # StGraphLIME edge explanation
        edge_scores = explainer.explain_edges(
            data, device, num_samples=num_samples, num_remove=num_remove
        )
    
    # Convert edge scores to node scores (max aggregation)
    node_scores = edge_score2node_score(data, edge_scores)
    
    # Ground truth: bridge nodes (if label is 1 = bridge graph)
    # For bridge graphs, bridge_nodes should be provided in data
    # Otherwise, identify as the two highest degree nodes
    if hasattr(data, 'bridge_nodes') and data.bridge_nodes is not None:
        bridge_nodes = data.bridge_nodes
    else:
        # Fallback: use degree heuristic
        from torch_geometric.utils import degree
        node_degrees = degree(data.edge_index[0], num_nodes=data.num_nodes)
        bridge_nodes = torch.topk(node_degrees, k=2).indices.cpu().numpy().tolist()
    
    # Get top-k nodes by explanation score
    n_nodes = data.num_nodes
    sorted_indices = np.argsort(node_scores)[::-1]  # Descending order
    
    top2_nodes = sorted_indices[:2].tolist() if n_nodes >= 2 else sorted_indices.tolist()
    top5_nodes = sorted_indices[:5].tolist() if n_nodes >= 5 else sorted_indices.tolist()
    
    # Check if both bridge nodes are in top-k
    top2_correct = all(node in top2_nodes for node in bridge_nodes) if len(bridge_nodes) == 2 else False
    top5_correct = all(node in top5_nodes for node in bridge_nodes) if len(bridge_nodes) == 2 else False
    
    return {
        "edge_scores": edge_scores,
        "node_scores": node_scores,
        "model_prediction": pred,
        "model_confidence": prob,
        "bridge_nodes": bridge_nodes,
        "top2_nodes": top2_nodes,
        "top5_nodes": top5_nodes,
        "top2_correct": top2_correct,
        "top5_correct": top5_correct,
        "num_nodes": n_nodes,
        "num_edges": data.edge_index.shape[1] // 2,  # Undirected
    }


def run_explanations_on_testset(
    model: torch.nn.Module,
    test_data: list,
    test_targets: list,
    explainers: dict,
    device,
    results_dir: Path,
    num_samples: int = 200,
    num_remove: int = 3,
    max_graphs: int = None
) -> dict:
    """
    Run all explainers on test set and collect results
    
    Args:
        model: Trained model
        test_data: List of test graphs
        test_targets: List of bridge node indices for each graph
        explainers: Dict mapping explainer_name -> explainer instance
        device: Compute device
        results_dir: Directory to save results
        num_samples: Perturbation samples per graph
        num_remove: Edges to remove per perturbation
        max_graphs: Maximum number of graphs to explain (None = all)
        
    Returns:
        Dictionary with results per explainer:
        {
            "explainer_name": {
                "top2_accuracy": float,
                "top5_accuracy": float,
                "per_graph_results": [list of dicts],
                "mean_confidence": float,
                ...
            }
        }
    """
    print(f"\n{'='*70}")
    print(f"Running Explanations on Test Set")
    print(f"{'='*70}")
    print(f"Total test graphs: {len(test_data)}")
    if max_graphs:
        print(f"Explaining first {max_graphs} graphs")
    print(f"Explainers: {list(explainers.keys())}")
    print(f"Perturbation samples: {num_samples}, Edges removed: {num_remove}")
    
    # Limit number of graphs if specified
    graphs_to_explain = test_data[:max_graphs] if max_graphs else test_data
    targets_to_explain = test_targets[:max_graphs] if max_graphs else test_targets
    
    all_results = {}
    
    for explainer_name, explainer in explainers.items():
        print(f"\n{'-'*70}")
        print(f"Explainer: {explainer_name}")
        print(f"{'-'*70}")
        
        per_graph_results = []
        top2_correct_count = 0
        top5_correct_count = 0
        total_bridge_graphs = 0
        
        for idx, (data, bridge_nodes) in enumerate(zip(graphs_to_explain, targets_to_explain)):
            # Skip non-bridge graphs (label 0)
            if data.y.item() == 0:
                continue
            
            total_bridge_graphs += 1
            
            # Attach bridge_nodes to data for explanation function
            data.bridge_nodes = bridge_nodes
            
            print(f"  Graph {idx + 1}/{len(graphs_to_explain)}: nodes={data.num_nodes}, edges={data.edge_index.shape[1]//2}, bridge_nodes={bridge_nodes}", end=" ")
            
            # Generate explanation
            result = explain_graph_edge(
                model, data, explainer_name, explainer, device,
                num_samples=num_samples, num_remove=num_remove
            )
            
            # Track correctness
            if result["top2_correct"]:
                top2_correct_count += 1
            if result["top5_correct"]:
                top5_correct_count += 1
            
            # Store result
            result["graph_idx"] = idx
            per_graph_results.append(result)
            
            print(f"→ Top-2: {'✓' if result['top2_correct'] else '✗'}, Top-5: {'✓' if result['top5_correct'] else '✗'}")
        
        # Compute aggregate metrics
        top2_acc = top2_correct_count / total_bridge_graphs if total_bridge_graphs > 0 else 0.0
        top5_acc = top5_correct_count / total_bridge_graphs if total_bridge_graphs > 0 else 0.0
        mean_conf = np.mean([r["model_confidence"] for r in per_graph_results])
        
        print(f"\n  Summary for {explainer_name}:")
        print(f"    Top-2 Accuracy: {top2_acc:.4f} ({top2_correct_count}/{total_bridge_graphs})")
        print(f"    Top-5 Accuracy: {top5_acc:.4f} ({top5_correct_count}/{total_bridge_graphs})")
        print(f"    Mean Model Confidence: {mean_conf:.4f}")
        
        # Store aggregated results
        all_results[explainer_name] = {
            "top2_accuracy": float(top2_acc),
            "top5_accuracy": float(top5_acc),
            "top2_correct_count": int(top2_correct_count),
            "top5_correct_count": int(top5_correct_count),
            "total_bridge_graphs": int(total_bridge_graphs),
            "mean_confidence": float(mean_conf),
            "per_graph_results": per_graph_results
        }
        
        # Save per-explainer results
        explainer_file = results_dir / f"{explainer_name.replace(' ', '_').replace('(', '').replace(')', '').lower()}_results.json"
        with open(explainer_file, 'w') as f:
            json.dump(all_results[explainer_name], f, indent=2, default=str)
        print(f"  ✓ Saved to: {explainer_file.name}")
    
    return all_results


# ============================================================================
# Results Analysis and Visualization
# ============================================================================

def create_comparison_summary(all_results: dict, results_dir: Path):
    """
    Create summary comparison table and save to file
    
    Args:
        all_results: Dictionary of results per explainer
        results_dir: Directory to save summary
    """
    print(f"\n{'='*70}")
    print(f"Explainer Performance Summary")
    print(f"{'='*70}")
    
    summary_lines = []
    summary_lines.append(f"{'Explainer':<30} {'Top-2 Acc':<12} {'Top-5 Acc':<12} {'Mean Conf':<12}")
    summary_lines.append("-" * 70)
    
    for explainer_name, results in all_results.items():
        line = f"{explainer_name:<30} {results['top2_accuracy']:<12.4f} {results['top5_accuracy']:<12.4f} {results['mean_confidence']:<12.4f}"
        summary_lines.append(line)
        print(line)
    
    # Save summary to file
    summary_file = results_dir / "explanation_summary.txt"
    with open(summary_file, 'w') as f:
        f.write('\n'.join(summary_lines))
    
    print(f"\n✓ Summary saved to: {summary_file.name}")
    
    # Save combined JSON
    combined_file = results_dir / "all_explainers_combined.json"
    with open(combined_file, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"✓ Combined results saved to: {combined_file.name}")


# ============================================================================
# Main Execution
# ============================================================================

def main():
    """Main execution function for GIN edge explanations"""
    
    # Parse arguments
    parser = argparse.ArgumentParser(description="GIN Edge Explanation for Bridge Detection")
    parser.add_argument("--model", type=str, required=True, help="Path to trained GIN model checkpoint")
    parser.add_argument("--seed", type=int, default=49, help="Random seed")
    parser.add_argument("--device", type=str, default="cuda", help="Device (cuda/cpu)")
    parser.add_argument("--num-samples", type=int, default=200, help="Number of perturbation samples")
    parser.add_argument("--num-remove", type=int, default=3, help="Number of edges to remove per perturbation")
    parser.add_argument("--max-graphs", type=int, default=None, help="Max graphs to explain (None=all)")
    parser.add_argument("--lam-l1", type=float, default=1e-7, help="L1 regularization strength")
    parser.add_argument("--lam-group", type=float, default=1e-2, help="Group Lasso regularization strength")
    parser.add_argument("--lam-fused", type=float, default=1.0, help="Fused Lasso L1 strength")
    parser.add_argument("--mu-fused", type=float, default=1.0, help="Fused Lasso fusion strength")
    args = parser.parse_args()
    
    # Setup
    set_reproducibility(args.seed)
    device = setup_device(args.device)
    
    # Create results directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = Path(f"./gin_edge_explanations_{timestamp}_seed{args.seed}")
    results_dir.mkdir(exist_ok=True, parents=True)
    
    print(f"\n{'='*70}")
    print(f"GIN Edge Explanation - Bridge Detection")
    print(f"{'='*70}")
    print(f"Results directory: {results_dir}")
    print(f"Seed: {args.seed}")
    
    # Load data
    print(f"\n{'='*70}")
    print(f"Loading Test Data")
    print(f"{'='*70}")
    
    _, test_data, _, test_targets = gen_stratified_data()
    
    print(f"Test samples: {len(test_data)}")
    print(f"Test distribution:")
    print(f"  - Bridge graphs (y=1): {sum(1 for d in test_data if d.y.item() == 1)}")
    print(f"  - Two-cycles graphs (y=0): {sum(1 for d in test_data if d.y.item() == 0)}")
    
    # Load model
    model = load_gin_model(Path(args.model), device)
    
    # Initialize explainers
    print(f"\n{'='*70}")
    print(f"Initializing Explainers")
    print(f"{'='*70}")
    
    explainers = {
        "StGraphLIME (L1)": StGraphLIME(
            model=model,
            regularization="l1",
            lam=args.lam_l1,
            perturbation_type=PerturbationType.RANDOM
        ),
        "StGraphLIME (Group)": StGraphLIME(
            model=model,
            regularization="group",
            lam=args.lam_group,
            perturbation_type=PerturbationType.RANDOM
        ),
        "StGraphLIME (Fused)": StGraphLIME(
            model=model,
            regularization="fused",
            lam=args.lam_fused,
            mu=args.mu_fused,
            perturbation_type=PerturbationType.RANDOM
        ),
        "Random": "random"  # Placeholder for random baseline
    }
    
    for name, explainer in explainers.items():
        print(f"  ✓ {name}")
    
    # Run explanations
    all_results = run_explanations_on_testset(
        model=model,
        test_data=test_data,
        test_targets=test_targets,
        explainers=explainers,
        device=device,
        results_dir=results_dir,
        num_samples=args.num_samples,
        num_remove=args.num_remove,
        max_graphs=args.max_graphs
    )
    
    # Create summary
    create_comparison_summary(all_results, results_dir)
    
    # Save configuration
    config = {
        "model_path": args.model,
        "seed": args.seed,
        "device": str(device),
        "num_samples": args.num_samples,
        "num_remove": args.num_remove,
        "max_graphs": args.max_graphs,
        "hyperparameters": {
            "lam_l1": args.lam_l1,
            "lam_group": args.lam_group,
            "lam_fused": args.lam_fused,
            "mu_fused": args.mu_fused
        },
        "timestamp": timestamp
    }
    
    config_file = results_dir / "experiment_config.json"
    with open(config_file, 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"\n{'='*70}")
    print(f"Explanation Complete!")
    print(f"{'='*70}")
    print(f"All results saved to: {results_dir}")
    print(f"  - Individual explainer results: *_results.json")
    print(f"  - Combined results: all_explainers_combined.json")
    print(f"  - Summary: explanation_summary.txt")
    print(f"  - Config: experiment_config.json")


if __name__ == "__main__":
    main()
