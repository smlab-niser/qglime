import os
import random
import numpy as np
import torch
import json
import matplotlib.pyplot as plt
import networkx as nx
from pathlib import Path
from typing import Tuple
from torch_geometric.data import Data
from torch_geometric.utils import to_networkx
try:
    from torch_geometric.loader import DataLoader
except ImportError:
    from torch_geometric.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)
import traceback
import matplotlib.patches as patches


def _forward(model, data, sampled: bool = False):
    """
    Forward pass tolerant of models without a `sample_in_eval` flag.

    EQGCModel takes `sample_in_eval` (shot-sampled readout); classical models
    such as GIN do not. Some call sites below already guarded this with
    try/except TypeError and some did not, which made the metric helpers crash
    on classical models. Behaviour for EQGCModel is unchanged.
    """
    try:
        return model(data, sample_in_eval=sampled)
    except TypeError:
        return model(data)


def extract_subgraph(
    sub_nodes: np.ndarray, edge_index: torch.Tensor
) -> Tuple[np.ndarray, torch.Tensor]:
    """Extract subgraph containing only the specified nodes and update edge indices."""
    sub_nodes_set = set(sub_nodes)

    edge_mask = torch.tensor(
        [
            edge_index[0, i].item() in sub_nodes_set
            and edge_index[1, i].item() in sub_nodes_set
            for i in range(edge_index.size(1))
        ],
        dtype=torch.bool,
        device=edge_index.device,
    )

    if edge_mask.sum() == 0:
        return np.sort(sub_nodes), torch.empty(
            (2, 0), dtype=torch.long, device=edge_index.device
        )

    sub_edge_index = edge_index[:, edge_mask]

    sorted_sub_nodes = np.sort(sub_nodes)
    node_mapping = {
        old_idx: new_idx for new_idx, old_idx in enumerate(sorted_sub_nodes)
    }

    remapped_edges = torch.zeros_like(sub_edge_index)
    for i in range(sub_edge_index.size(1)):
        src = sub_edge_index[0, i].item()
        dst = sub_edge_index[1, i].item()
        remapped_edges[0, i] = node_mapping[src]
        remapped_edges[1, i] = node_mapping[dst]

    return sorted_sub_nodes, remapped_edges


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
    Custom setup for publication-ready styling with VERY LARGE fonts (Nature style)
    Settings match the notebook for consistency
    """
    # Try to use SciencePlots nature style if available
    try:
        plt.style.use(['science', 'nature'])
    except:
        print("SciencePlots not installed, using default matplotlib style")
    
    # VERY VERY VERY LARGE FONTS - NO BOLD (matching notebook exactly)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 80,  # Base font - VERY LARGE
            "axes.labelsize": 96,  # Axis labels - HUGE
            "axes.titlesize": 96,
            "xtick.labelsize": 80,  # Tick labels
            "ytick.labelsize": 80,
            "legend.fontsize": 70,  # Legend - VERY LARGE (matching notebook)
            "axes.linewidth": 4,
            "xtick.major.width": 4,
            "ytick.major.width": 4,
            "xtick.major.size": 14,
            "ytick.major.size": 14,
            "lines.linewidth": 6,
            "lines.markersize": 22,
            # Remove bold - use normal weight
            "font.weight": "normal",
            "axes.labelweight": "normal",
            # Disable background grid (Nature style)
            "axes.grid": False,
            "grid.alpha": 0.0,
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


def edge_score2node_score(G: Data, edge_score: np.ndarray, verbose: bool = False) -> np.ndarray:
    """
    Convert edge importance scores to node importance scores.
    
    For each node, the importance is the maximum importance of all edges incident to that node.
    This is useful for visualizing edge explanations as node colors.
    
    Args:
        G: PyTorch Geometric Data object representing the graph
        edge_score: Array of edge importance scores
        verbose: If True, print detailed debug information about the mapping
        
    Returns:
        Array of node importance scores (one per node)
        
    Handles two cases:
    1. edge_score.shape == (num_edges,) - Full edge list (both directions)
    2. edge_score.shape == (num_edges // 2,) - Undirected edges (HSIC explainer format)
    """
    # Ensure edge_index is on CPU for numpy operations
    edge_index_cpu = G.edge_index.cpu() if hasattr(G.edge_index, 'cpu') else G.edge_index
    
    if verbose:
        print(f"\n=== Edge-to-Node Score Mapping ===")
        print(f"Input edge_score shape: {edge_score.shape}")
        print(f"Edge index shape: {edge_index_cpu.shape}")
        print(f"Number of nodes: {G.num_nodes}")
        print(f"Top-5 edge scores: {np.sort(edge_score)[-5:][::-1]}")
    
    if edge_score.shape == (edge_index_cpu.shape[1],):
        # For edge_mask - full edge list (both directions in undirected graph)
        if verbose:
            print("Using full edge list mode (both directions)")
        data = Data(
            edge_index=edge_index_cpu, edge_score=edge_score, num_nodes=G.num_nodes
        )
        nxg = to_networkx(data, edge_attrs=["edge_score"])
        node_score = np.zeros(data.num_nodes)
        for s, t, d in nxg.edges(data=True):
            node_score[s] = max(node_score[s], d["edge_score"])
            node_score[t] = max(node_score[t], d["edge_score"])
        if verbose:
            print(f"Top-5 node scores: {np.sort(node_score)[-5:][::-1]}")
    elif edge_score.shape == (edge_index_cpu.shape[1] // 2,):
        # For HSICExplainer - undirected edges (half the edge list)
        # CRITICAL FIX: edge_score has one value per undirected edge pair
        # We need to map these to both directions in edge_index
        if verbose:
            print("Using undirected edge mode (half edge list)")
        node_score = np.zeros(G.num_nodes)
        edge_index_np = edge_index_cpu.numpy() if hasattr(edge_index_cpu, 'numpy') else edge_index_cpu.cpu().numpy()
        
        # Get undirected edge pairs (u < v)
        fr_all, to_all = edge_index_np[0], edge_index_np[1]
        mask = fr_all < to_all
        undirected_edges = np.column_stack([fr_all[mask], to_all[mask]])
        
        if verbose:
            print(f"Number of undirected edges: {len(undirected_edges)}")
            print(f"First 5 undirected edges: {undirected_edges[:5]}")
        
        # Assign scores to both nodes of each undirected edge
        for i, (s, t) in enumerate(undirected_edges):
            if i < len(edge_score):
                node_score[s] = max(node_score[s], edge_score[i])
                node_score[t] = max(node_score[t], edge_score[i])
        if verbose:
            print(f"Top-5 node scores: {np.sort(node_score)[-5:][::-1]}")
    else:
        print(f"Edge score shape: {edge_score.shape}, Edge index shape: {edge_index_cpu.shape}")
        raise NotImplementedError(
            f"Unsupported edge_score shape {edge_score.shape} for graph with {edge_index_cpu.shape[1]} edges"
        )

    return node_score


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


# ============================================================================
# Model Evaluation Functions
# ============================================================================

def evaluate_model(model, test_loader):
    """Evaluate model accuracy"""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(model.device)
            logits = model(batch)
            # For binary classification with single output
            pred = (torch.sigmoid(logits) > 0.5).long().item()
            correct += int(pred == int(batch.y.item()))
            total += 1
    return correct / total


def evaluate_binary_metrics(model: torch.nn.Module, loader: DataLoader) -> dict:
    """
    Compute comprehensive binary classification metrics on a dataloader.
    Matches the evaluation in run_eqgc.py for consistency.

    Returns dict with: accuracy, precision, recall, f1, roc_auc, avg_precision,
                       confusion_matrix, and rso50 (robust separation metric)
    """
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    y_score: list[float] = []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(model.device)
            logits = model(batch)
            # For binary classification with single output
            prob = torch.sigmoid(logits).item()
            pred = int(prob > 0.5)

            y_true.append(int(batch.y.item()))
            y_pred.append(pred)
            y_score.append(prob)

    y_true_np = np.array(y_true)
    y_pred_np = np.array(y_pred)
    y_score_np = np.array(y_score)

    metrics: dict = {
        "accuracy": float(accuracy_score(y_true_np, y_pred_np)),
        "precision": float(precision_score(y_true_np, y_pred_np, zero_division=0)),
        "recall": float(recall_score(y_true_np, y_pred_np, zero_division=0)),
        "f1": float(f1_score(y_true_np, y_pred_np, zero_division=0)),
    }

    # Some metrics require both classes present; guard accordingly
    try:
        metrics["roc_auc"] = float(roc_auc_score(y_true_np, y_score_np))
    except Exception:
        metrics["roc_auc"] = 0.0

    try:
        metrics["avg_precision"] = float(average_precision_score(y_true_np, y_score_np))
    except Exception:
        metrics["avg_precision"] = 0.0

    # Confusion matrix
    try:
        cm = confusion_matrix(y_true_np, y_pred_np)
        metrics["confusion_matrix"] = cm.tolist()
    except Exception:
        metrics["confusion_matrix"] = [[0, 0], [0, 0]]

    # RSO50: Percentage of samples correctly classified with >= 0.5 margin from decision boundary
    rso50_count = 0
    min_margin = 0.5
    total_samples = len(y_true_np)

    for i in range(total_samples):
        is_correct = y_pred_np[i] == y_true_np[i]
        if is_correct:
            if y_true_np[i] == 1:  # Positive class
                margin = y_score_np[i] - 0.5
            else:  # Negative class
                margin = 0.5 - y_score_np[i]

            if margin >= min_margin:
                rso50_count += 1

    metrics["rso50"] = float(rso50_count / total_samples) if total_samples > 0 else 0.0
    metrics["min_margin"] = float(min_margin)

    return metrics


# ============================================================================
# Ensemble Metrics: Probability Cloud Analysis (TIP, IQR)
# ============================================================================
# These metrics quantify uncertainty/confidence in QLIME explanations by 
# analyzing the distribution of importance scores across multiple surrogate models

def compute_tip(individual_scores: np.ndarray, k: int) -> np.ndarray:
    """
    Compute TIP (Top-k Inclusion Probability) per edge/node from ensemble scores.

    TIP measures how consistently an element (edge/node) appears in the top-k 
    most important elements across different surrogate models.
    
    TIP[e] = (# surrogates where element e is in top-k) / (total # surrogates)
    
    Interpretation:
        - TIP = 1.0: Element is in top-k for ALL surrogates (high confidence)
        - TIP = 0.0: Element is NEVER in top-k (low importance)
        - TIP ∈ (0,1): Element is sometimes in top-k (uncertain importance)
    
    High TIP values indicate robust, reliable importance assignments.

    Args:
        individual_scores: 2D array (n_surrogates, n_elements) where each row
                          contains one surrogate's importance scores
        k: Number of top elements to consider for inclusion

    Returns:
        TIP array of shape (n_elements,) with values in [0, 1]
    """
    if individual_scores.ndim != 2:
        raise ValueError("individual_scores must be a 2D array (n_surrogates, n_elements)")
    n_surrogates, n_elements = individual_scores.shape
    k = max(1, min(k, n_elements))
    tip = np.zeros(n_elements, dtype=float)
    
    # Count how many times each element appears in top-k across surrogates
    for s in range(n_surrogates):
        topk_idx = np.argsort(individual_scores[s])[-k:]
        tip[topk_idx] += 1.0
    
    # Normalize by number of surrogates to get probability
    tip /= max(1, n_surrogates)
    return tip


def compute_iqr(individual_scores: np.ndarray) -> np.ndarray:
    """
    Compute IQR (Interquartile Range: Q3 - Q1) per element across surrogate scores.

    IQR measures the spread/variability of importance scores for each element
    across different surrogate models. It quantifies uncertainty in the explanation.
    
    IQR[e] = 75th percentile score - 25th percentile score
    
    Interpretation:
        - Low IQR: Surrogate models agree on this element's importance (high confidence)
        - High IQR: Large disagreement between surrogates (high uncertainty)
    
    IQR is robust to outliers (unlike standard deviation) and provides a 
    stable measure of explanation variability.

    Args:
        individual_scores: 2D array (n_surrogates, n_elements) where each row
                          contains one surrogate's importance scores

    Returns:
        IQR array of shape (n_elements,) - higher values = more uncertainty
    """
    if individual_scores.ndim != 2:
        raise ValueError("individual_scores must be a 2D array (n_surrogates, n_elements)")
    q75 = np.percentile(individual_scores, 75, axis=0)
    q25 = np.percentile(individual_scores, 25, axis=0)
    return q75 - q25


def compute_tip_iqr(
    individual_scores: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute both TIP and IQR metrics for ensemble explanation analysis.
    
    This is a convenience wrapper that computes both probability cloud metrics:
    - TIP: Top-k inclusion probability (how often in top-k)
    - IQR: Interquartile range (spread of scores)
    
    Together, these metrics provide complementary views of explanation reliability:
    - High TIP + Low IQR = Very confident, reliable explanation
    - High TIP + High IQR = Important but with score uncertainty
    - Low TIP + Low IQR = Consistently unimportant
    - Low TIP + High IQR = Highly uncertain importance

    Args:
        individual_scores: 2D array (n_surrogates, n_elements)
        k: Top-k elements to consider for TIP calculation

    Returns:
        Tuple of (TIP array, IQR array), both shape (n_elements,)
    """
    tip = compute_tip(individual_scores, k)
    iqr = compute_iqr(individual_scores)
    return tip, iqr


# ============================================================================
# Quantum Uncertainty Metrics
# ============================================================================

def compute_flip_probabilities(
    model: torch.nn.Module, data, trials: int = 20, mode: str = "edge"
) -> np.ndarray:
    """
    Compute flip probability per edge/node by removing it and re-evaluating model over multiple trials.

    For edge explanations, we remove edges and check if prediction changes.
    For node explanations, we mask/remove nodes and check if prediction changes.
    Flip probability is the fraction of trials where predicted label differs from the original.
    Each trial re-runs the model forward; stochasticity comes from quantum measurement shots.

    Args:
        model: Trained quantum model
        data: Graph data object
        trials: Number of trials per edge/node removal
        mode: "edge" for edge explanations, "node" for node explanations

    Returns:
        Flip probability array of shape (n_edges,) or (n_nodes,)
    """
    model.eval()
    with torch.no_grad():
        # Get base prediction (without sampling for stability)
        base_out = _forward(model, data, sampled=False)
        base_pred = int((torch.sigmoid(base_out) > 0.5).item())

    if mode == "edge":
        # Convert edge_index to list of edges
        edge_index = data.edge_index.cpu().numpy()
        n_edges = edge_index.shape[1]
        fp = np.zeros(n_edges, dtype=float)

        for e in range(n_edges):
            # Remove edge e
            edge_mask = np.ones(n_edges, dtype=bool)
            # Remove the undirected BOND, i.e. column e and its reverse. Removing only
            # column e left the reverse direction in place, which is not deleting the
            # edge: for mp-qgnn only one endpoint's degree dropped, for EQGC only half
            # of the edge's phase was removed. Output stays one value per directed
            # column (both columns of a bond now carry the same value), so callers are
            # unchanged.
            u_e, v_e = int(edge_index[0, e]), int(edge_index[1, e])
            edge_mask[(edge_index[0] == u_e) & (edge_index[1] == v_e)] = False
            edge_mask[(edge_index[0] == v_e) & (edge_index[1] == u_e)] = False
            sub_edge_index = edge_index[:, edge_mask]

            # Create subgraph data
            sub_data = type(data)(
                x=data.x.clone(), edge_index=torch.tensor(sub_edge_index, dtype=torch.long)
            )
            if hasattr(data, "y"):
                sub_data.y = data.y

            flips = 0
            with torch.no_grad():
                for _ in range(trials):
                    # Use sampling to capture quantum uncertainty
                    out = _forward(model, sub_data, sampled=True)
                    pred = int((torch.sigmoid(out) > 0.5).item())
                    if pred != base_pred:
                        flips += 1
            fp[e] = flips / float(trials)

        return fp
    
    elif mode == "node":
        # Node removal mode
        n_nodes = data.x.size(0)
        fp = np.zeros(n_nodes, dtype=float)

        for n in range(n_nodes):
            # Create node mask (keeping all nodes except n)
            node_mask = torch.ones(n_nodes, dtype=torch.bool)
            node_mask[n] = False
            
            # Filter edges to exclude the removed node
            edge_index = data.edge_index.cpu().numpy()
            valid_edges = (edge_index[0] != n) & (edge_index[1] != n)
            sub_edge_index = edge_index[:, valid_edges]
            
            # Remap node indices
            node_mapping = torch.cumsum(node_mask.long(), dim=0) - 1
            sub_edge_index_remapped = node_mapping[torch.tensor(sub_edge_index, dtype=torch.long)].numpy()
            
            # Create subgraph data
            sub_data = type(data)(
                x=data.x[node_mask].clone(),
                edge_index=torch.tensor(sub_edge_index_remapped, dtype=torch.long)
            )
            if hasattr(data, "y"):
                sub_data.y = data.y

            flips = 0
            with torch.no_grad():
                for _ in range(trials):
                    # Use sampling to capture quantum uncertainty
                    out = _forward(model, sub_data, sampled=True)
                    pred = int((torch.sigmoid(out) > 0.5).item())
                    if pred != base_pred:
                        flips += 1
            fp[n] = flips / float(trials)

        return fp
    
    else:
        raise ValueError(f"Unknown mode: {mode}. Expected 'edge' or 'node'")


def compute_occlusion_stats(
    model: torch.nn.Module, data, trials: int = 20, mode: str = "edge"
) -> dict:
    """
    Single-element occlusion: label-flip rate AND probability shift, in one pass.

    `compute_flip_probabilities` records only whether the predicted *label*
    changed. That is uninformative whenever the model never crosses its 0.5
    decision threshold -- which happens for a model that has learned a useful
    ranking but stayed miscalibrated (observed here: EQGC at majority accuracy
    with test ROC-AUC ~0.65). In that regime every flip probability is 0.0, so
    the metric cannot distinguish important elements from irrelevant ones and an
    occlusion baseline built on it is degenerate.

    `delta_p` is the continuous analogue: the mean absolute change in predicted
    probability when the element is removed. It stays informative regardless of
    calibration, and it is what the Occlusion explainer baseline ranks by.

    Both quantities come from the same forward passes, so this costs exactly
    what computing the flip probabilities alone would.

    Returns:
        dict with
          - flip_prob: (n,) fraction of trials whose predicted label changed
          - delta_p:   (n,) mean |p_removed - p_base| over trials
          - p_base:    scalar baseline probability
    """
    model.eval()
    with torch.no_grad():
        base_out = _forward(model, data, sampled=False)
        p_base = float(torch.sigmoid(base_out).item())
        base_pred = int(p_base > 0.5)

    def _stats(sub_data):
        flips = 0
        deltas = []
        with torch.no_grad():
            for _ in range(trials):
                out = _forward(model, sub_data, sampled=True)
                p = float(torch.sigmoid(out).item())
                deltas.append(abs(p - p_base))
                if int(p > 0.5) != base_pred:
                    flips += 1
        return flips / float(trials), float(np.mean(deltas))

    if mode == "edge":
        edge_index = data.edge_index.cpu().numpy()
        n_edges = edge_index.shape[1]
        fp = np.zeros(n_edges, dtype=float)
        dp = np.zeros(n_edges, dtype=float)

        for e in range(n_edges):
            edge_mask = np.ones(n_edges, dtype=bool)
            # Remove the undirected BOND, i.e. column e and its reverse. Removing only
            # column e left the reverse direction in place, which is not deleting the
            # edge: for mp-qgnn only one endpoint's degree dropped, for EQGC only half
            # of the edge's phase was removed. Output stays one value per directed
            # column (both columns of a bond now carry the same value), so callers are
            # unchanged.
            u_e, v_e = int(edge_index[0, e]), int(edge_index[1, e])
            edge_mask[(edge_index[0] == u_e) & (edge_index[1] == v_e)] = False
            edge_mask[(edge_index[0] == v_e) & (edge_index[1] == u_e)] = False
            sub_data = type(data)(
                x=data.x.clone(),
                edge_index=torch.tensor(edge_index[:, edge_mask], dtype=torch.long),
            )
            if hasattr(data, "y"):
                sub_data.y = data.y
            fp[e], dp[e] = _stats(sub_data)

    elif mode == "node":
        n_nodes = data.x.size(0)
        fp = np.zeros(n_nodes, dtype=float)
        dp = np.zeros(n_nodes, dtype=float)

        for n in range(n_nodes):
            node_mask = torch.ones(n_nodes, dtype=torch.bool)
            node_mask[n] = False
            edge_index = data.edge_index.cpu().numpy()
            valid = (edge_index[0] != n) & (edge_index[1] != n)
            sub_ei = edge_index[:, valid]
            mapping = torch.cumsum(node_mask.long(), dim=0) - 1
            sub_ei = mapping[torch.tensor(sub_ei, dtype=torch.long)].numpy()
            sub_data = type(data)(
                x=data.x[node_mask].clone(),
                edge_index=torch.tensor(sub_ei, dtype=torch.long),
            )
            if hasattr(data, "y"):
                sub_data.y = data.y
            fp[n], dp[n] = _stats(sub_data)

    elif mode == "feature":
        # Feature occlusion: mask one node's features (-> 0, see
        # expl_node.feature_mask_perturbation), keep every node and edge.
        n_nodes = data.x.size(0)
        fp = np.zeros(n_nodes, dtype=float)
        dp = np.zeros(n_nodes, dtype=float)
        for n in range(n_nodes):
            x_m = data.x.clone()
            x_m[n] = 0.0
            sub_data = type(data)(x=x_m, edge_index=data.edge_index.clone())
            if hasattr(data, "y"):
                sub_data.y = data.y
            fp[n], dp[n] = _stats(sub_data)

    else:
        raise ValueError(f"Unknown mode: {mode}. Expected 'edge', 'node' or 'feature'")

    return {"flip_prob": fp, "delta_p": dp, "p_base": p_base}


# ============================================================================
# Fidelity and Sparsity Metrics
# ============================================================================

def compute_fidelity_sparsity_edge(
    model: torch.nn.Module,
    data,
    edge_scores: np.ndarray,
    k: int,
) -> dict:
    """
    Compute Fidelity+/-, Sparsity metrics for edge explanations.

    FIDELITY METRICS (measure explanation quality):
    ================================================
    Fidelity+ (Removal): How much prediction DROPS when REMOVING top-k important edges
        - Computation: p_base - p_remove
        - Interpretation: Higher is BETTER
        - Meaning: If removing important edges significantly changes the prediction,
                   the explanation correctly identified influential edges
        - Range: Can be positive (prediction drops) or negative (prediction increases)
        
    Fidelity- (Sufficiency): How much prediction DROPS when KEEPING ONLY top-k important edges  
        - Computation: p_base - p_keep
        - Interpretation: Lower is BETTER (closer to 0 or negative)
        - Meaning: If keeping only important edges maintains the prediction,
                   these edges are sufficient to explain the model's decision
        - Range: Can be positive (prediction drops) or negative (prediction maintained/increased)

    SPARSITY METRIC (measure explanation simplicity):
    ==================================================
    Sparsity: Fraction of edges with low importance scores (below threshold)
        - Computation: 1 - (n_edges_above_threshold / n_total_edges)
        - Threshold: tau = 0.1 * max_score
        - Interpretation: Higher is BETTER
        - Meaning: Good explanations should be sparse (few important edges)
        - Range: [0, 1] where 1 = very sparse, 0 = not sparse

    Args:
        model: Trained model (must support forward pass with graph data)
        data: Graph data object with x (features) and edge_index
        edge_scores: Importance scores for edges (can be undirected or directed)
        k: Number of top edges to consider for fidelity calculation

    Returns:
        Dict with:
            - fidelity_plus: Prediction drop when removing top-k edges (higher=better)
            - fidelity_minus: Prediction drop when keeping only top-k edges (lower=better)
            - sparsity: Fraction of low-importance edges (higher=better)
            - p_base: Original prediction probability
            - p_keep: Prediction with only top-k edges
            - p_remove: Prediction without top-k edges  
            - k: Number of edges considered
            - n_edges: Total number of (directed) edges
    """
    # ============================================================================
    # PREPARE EDGE SCORES - Handle undirected vs directed edge indexing
    # ============================================================================
    # Handle case where scores might be a dict or other format
    if isinstance(edge_scores, dict):
        if "mean_scores" in edge_scores:
            edge_scores = edge_scores["mean_scores"]
        else:
            edge_scores = np.array(list(edge_scores.values()))

    # Convert to numpy array if not already
    if not isinstance(edge_scores, np.ndarray):
        edge_scores = np.array(edge_scores)

    # Ensure we have at least 1D array - handle scalar case
    if edge_scores.ndim == 0:
        edge_scores = np.array([edge_scores])
    elif edge_scores.ndim > 1:
        edge_scores = edge_scores.flatten()

    n_edges_directed = data.edge_index.size(1)
    
    # ============================================================================
    # HANDLE UNDIRECTED/DIRECTED EDGE SCORE MISMATCH
    # ============================================================================
    # Explainers return scores for UNDIRECTED edges (n_edges // 2)
    # But PyG uses DIRECTED edges (both u->v and v->u stored)
    # We need to map undirected scores to directed edges for proper graph manipulation
    # ============================================================================
    if len(edge_scores) == n_edges_directed // 2:
        # Explainer returned undirected edge scores
        # Build mapping from undirected edges to directed edges
        edge_index_np = data.edge_index.cpu().numpy()
        fr_all, to_all = edge_index_np[0], edge_index_np[1]
        
        # Get undirected edge pairs (u < v)
        undirected_edges = []
        for i in range(n_edges_directed):
            u, v = fr_all[i], to_all[i]
            if u < v:
                undirected_edges.append((u, v))
        
        # Map each directed edge to its undirected edge score
        edge_scores_directed = np.zeros(n_edges_directed)
        for i in range(n_edges_directed):
            u, v = fr_all[i], to_all[i]
            u_sorted, v_sorted = (u, v) if u < v else (v, u)
            # Find the index of this undirected edge
            try:
                undirected_idx = undirected_edges.index((u_sorted, v_sorted))
                edge_scores_directed[i] = edge_scores[undirected_idx]
            except ValueError:
                # Edge not found in undirected list (shouldn't happen)
                edge_scores_directed[i] = 0.0
        
        edge_scores = edge_scores_directed
        n_edges = n_edges_directed
    elif len(edge_scores) == n_edges_directed:
        # Already directed edge scores
        n_edges = n_edges_directed
    elif len(edge_scores) == 1:
        # Single score - broadcast to all edges
        edge_scores = np.full(n_edges_directed, edge_scores[0])
        n_edges = n_edges_directed
    else:
        # Length mismatch - this shouldn't happen with proper handling
        print(
            f"Error: edge_scores length ({len(edge_scores)}) doesn't match directed ({n_edges_directed}) or undirected ({n_edges_directed // 2}) edge count"
        )
        # Pad or truncate as fallback
        if len(edge_scores) < n_edges_directed:
            edge_scores = np.pad(edge_scores, (0, n_edges_directed - len(edge_scores)))
        else:
            edge_scores = edge_scores[:n_edges_directed]
        n_edges = n_edges_directed

    k = max(1, min(k, n_edges))

    # We must ensure that when explanations provide UNDIRECTED scores (one value per undirected edge),
    # the keep/remove operations act on both directed representations of that undirected edge.
    # Build undirected edge list (u < v) to report top-k as node pairs and to map directed->undirected
    edge_index_np = data.edge_index.cpu().numpy()
    fr_all, to_all = edge_index_np[0], edge_index_np[1]
    undirected_edges = []
    undirected_map = []  # maps undirected idx -> list of directed indices
    seen = {}
    for i in range(n_edges):
        u, v = int(fr_all[i]), int(to_all[i])
        key = (u, v) if u < v else (v, u)
        if key not in seen:
            seen[key] = len(undirected_edges)
            undirected_edges.append(key)
            undirected_map.append([i])
        else:
            undirected_map[seen[key]].append(i)

    # Compute undirected scores by collapsing directed scores (take max across both directions)
    und_scores = np.array([float(np.max(edge_scores[dirs])) for dirs in undirected_map])

    # Select top-k undirected indices, then mark ALL corresponding directed indices as kept
    topk_undir_idx = np.argsort(und_scores)[-k:]
    mask_keep = np.zeros(n_edges, dtype=bool)
    for ui in topk_undir_idx:
        for di in undirected_map[int(ui)]:
            mask_keep[di] = True

    keep_edges = np.where(mask_keep)[0]
    remove_edges = np.where(~mask_keep)[0]

    # Build undirected edge list (u < v) to report top-k as node pairs
    edge_index_np = data.edge_index.cpu().numpy()
    fr_all, to_all = edge_index_np[0], edge_index_np[1]
    undirected_edges = []
    undirected_map = []  # maps undirected idx -> list of directed indices
    seen = set()
    for i in range(n_edges):
        u, v = int(fr_all[i]), int(to_all[i])
        key = (u, v) if u < v else (v, u)
        if key not in seen:
            seen.add(key)
            undirected_edges.append(key)
            undirected_map.append([i])
        else:
            # append directed index to the existing undirected entry
            idx = undirected_edges.index(key)
            undirected_map[idx].append(i)

    # Determine top-k undirected edges (choose undirected index with highest score)
    topk_undirected = []
    if len(edge_scores) == n_edges:  # directed scores
        # collapse directed to undirected by taking max across pairs
        und_scores = []
        for dirs in undirected_map:
            und_scores.append(float(np.max(edge_scores[dirs])))
        und_scores = np.array(und_scores)
        topk_undir_idx = np.argsort(und_scores)[-k:]
        topk_undirected = [tuple(undirected_edges[i]) for i in topk_undir_idx]
    elif len(edge_scores) == len(undirected_edges):
        topk_undir_idx = np.argsort(edge_scores)[-k:]
        topk_undirected = [tuple(undirected_edges[i]) for i in topk_undir_idx]
    else:
        # fallback: map available indices as best-effort
        try:
            topk_undir_idx = np.argsort(edge_scores)[-k:]
            topk_undirected = [tuple(undirected_edges[i]) for i in topk_undir_idx if i < len(undirected_edges)]
        except Exception:
            topk_undirected = []

    # ============================================================================
    # COMPUTE BASE PREDICTION (original graph, no perturbation)
    # ============================================================================
    with torch.no_grad():
        base_out = _forward(model, data, sampled=False)
        p_base = torch.sigmoid(base_out).item()

    # ============================================================================
    # FIDELITY- (SUFFICIENCY): Keep ONLY top-k important edges
    # ============================================================================
    # Tests if top-k edges alone are sufficient to maintain prediction
    # Good explanation: p_keep ≈ p_base (top edges maintain prediction)
    # Result: fidelity- = p_base - p_keep should be LOW (close to 0 or negative)
    # ============================================================================
    edge_index_keep = data.edge_index[:, keep_edges]
    g_keep = type(data)(x=data.x.clone(), edge_index=edge_index_keep)
    if hasattr(data, "y"):
        g_keep.y = data.y
    with torch.no_grad():
        out_keep = _forward(model, g_keep, sampled=False)
        p_keep = torch.sigmoid(out_keep).item()

    # ============================================================================
    # FIDELITY+ (NECESSITY): Remove top-k important edges, keep the rest
    # ============================================================================
    # Tests if removing important edges significantly changes prediction
    # Good explanation: p_remove << p_base (removing important edges hurts prediction)
    # Result: fidelity+ = p_base - p_remove should be HIGH (positive)
    # ============================================================================
    if remove_edges.size == 0:
        # If we're keeping all edges (k >= n_edges), removal gives same as base
        p_remove = p_base
    else:
        edge_index_rem = data.edge_index[:, remove_edges]
        g_rem = type(data)(x=data.x.clone(), edge_index=edge_index_rem)
        if hasattr(data, "y"):
            g_rem.y = data.y
        with torch.no_grad():
            out_rem = _forward(model, g_rem, sampled=False)
            p_remove = torch.sigmoid(out_rem).item()

    # ============================================================================
    # CALCULATE FIDELITY METRICS
    # ============================================================================
    # Fidelity+: How much does prediction drop when we remove important edges?
    # Higher is better (removing important edges should change prediction)
    fidelity_plus = p_base - p_remove

    # Fidelity-: How much does prediction drop when we keep only important edges?
    # Lower is better (keeping important edges should maintain prediction)
    fidelity_minus = p_base - p_keep

    # ============================================================================
    # CALCULATE SPARSITY METRIC
    # ============================================================================
    # Sparsity: Fraction of edges with low importance (below 10% of max score)
    # Higher is better - good explanations should be sparse (few important edges)
    # ============================================================================
    tau = 0.1 * (float(edge_scores.max()) if edge_scores.size > 0 else 0.0)
    selected = int((edge_scores >= tau).sum())
    sparsity = 1.0 - (selected / float(n_edges))

    return {
        "fidelity_plus": float(fidelity_plus),
        "fidelity_minus": float(fidelity_minus),
        "sparsity": float(sparsity),
        "p_base": float(p_base),
        "p_keep": float(p_keep),
        "p_remove": float(p_remove),
        "k": int(k),
        "n_edges": int(n_edges),
        "topk_undirected_edges": [list(e) for e in topk_undirected],
    }


def compute_node_fidelity_sparsity(
    model: torch.nn.Module, data, node_scores: np.ndarray, k: int
) -> dict:
    """
    Compute node-induced-subgraph fidelity and sparsity metrics.

    Uses induced subgraphs (reindexed) for keep/remove operations and
    computes fidelity metrics as differences: p_base - p_remove and p_base - p_keep.

    Returns a dict with keys: fidelity_plus, fidelity_minus, sparsity,
    p_base, p_keep, p_remove, k, n_nodes, keep_nodes, remove_nodes.
    """
    # Normalize/prepare node_scores
    if isinstance(node_scores, dict):
        if "mean_scores" in node_scores:
            node_scores = node_scores["mean_scores"]
        else:
            node_scores = np.array(list(node_scores.values()))

    if not isinstance(node_scores, np.ndarray):
        node_scores = np.array(node_scores)
    if node_scores.ndim == 0:
        node_scores = np.array([node_scores])
    elif node_scores.ndim > 1:
        node_scores = node_scores.flatten()

    n_nodes = int(data.x.size(0))
    if len(node_scores) != n_nodes:
        if len(node_scores) == 1:
            node_scores = np.full(n_nodes, node_scores[0])
        else:
            if len(node_scores) < n_nodes:
                node_scores = np.pad(node_scores, (0, n_nodes - len(node_scores)))
            else:
                node_scores = node_scores[:n_nodes]

    k = max(1, min(int(k), n_nodes))
    topk_idx = np.argsort(node_scores)[-k:]
    keep_nodes = np.sort(topk_idx)
    remove_nodes = np.sort(np.setdiff1d(np.arange(n_nodes), keep_nodes))

    # Base prediction
    with torch.no_grad():
        try:
            base_out = _forward(model, data, sampled=False)
        except TypeError:
            base_out = model(data)
        p_base = float(torch.sigmoid(base_out).item())

    # Keep: induced subgraph on keep_nodes
    if keep_nodes.size == 0:
        p_keep = p_base
    else:
        sub_nodes_keep, sub_edge_keep = extract_subgraph(keep_nodes, data.edge_index)
        sub_x_keep = data.x[sub_nodes_keep]
        g_keep = type(data)(x=sub_x_keep, edge_index=sub_edge_keep)
        # DO NOT copy label - let model predict from structure alone
        # if hasattr(data, "y"):
        #     g_keep.y = data.y
        with torch.no_grad():
            try:
                out_keep = _forward(model, g_keep, sampled=False)
            except TypeError:
                out_keep = model(g_keep)
            p_keep = float(torch.sigmoid(out_keep).item())

    # Remove: induced subgraph on complement
    if remove_nodes.size == 0:
        p_remove = p_base
    else:
        sub_nodes_rem, sub_edge_rem = extract_subgraph(remove_nodes, data.edge_index)
        sub_x_rem = data.x[sub_nodes_rem]
        g_rem = type(data)(x=sub_x_rem, edge_index=sub_edge_rem)
        # DO NOT copy label - let model predict from structure alone
        # if hasattr(data, "y"):
        #     g_rem.y = data.y
        with torch.no_grad():
            try:
                out_rem = _forward(model, g_rem, sampled=False)
            except TypeError:
                out_rem = model(g_rem)
            p_remove = float(torch.sigmoid(out_rem).item())

    fidelity_plus = float(p_base - p_remove)
    fidelity_minus = float(p_base - p_keep)

    tau = 0.1 * (float(node_scores.max()) if node_scores.size > 0 else 0.0)
    selected = int((node_scores >= tau).sum())
    sparsity = 1.0 - (selected / float(n_nodes)) if n_nodes > 0 else 1.0

    return {
        "fidelity_plus": fidelity_plus,
        "fidelity_minus": fidelity_minus,
        "sparsity": float(sparsity),
        "p_base": float(p_base),
        "p_keep": float(p_keep),
        "p_remove": float(p_remove),
        "k": int(k),
        "n_nodes": int(n_nodes),
        "keep_nodes": keep_nodes.tolist(),
        "remove_nodes": remove_nodes.tolist(),
    }


def compute_feature_fidelity_sparsity(
    model: torch.nn.Module, data, node_scores: np.ndarray, k: int
) -> dict:
    """
    Fidelity/sparsity for FEATURE explanations (scores = one per node's features).

    Same definitions as compute_node_fidelity_sparsity -- same top-k, same
    sparsity rule, Fid+ = p_base - p_remove, Fid- = p_base - p_keep -- but the
    graph is never cut: "remove" masks the features of the top-k nodes and
    "keep" masks the features of every other node (masked value 0, as in
    expl_node.feature_mask_perturbation). Structure is identical in all three
    forward passes, so the metric isolates the contribution of the features.
    """
    node_scores = np.asarray(
        node_scores["mean_scores"] if isinstance(node_scores, dict) else node_scores,
        dtype=float,
    ).flatten()
    n_nodes = int(data.x.size(0))
    if node_scores.size != n_nodes:
        raise ValueError(f"feature scores ({node_scores.size}) != nodes ({n_nodes})")

    k = max(1, min(int(k), n_nodes))
    keep_nodes = np.sort(np.argsort(node_scores)[-k:])
    remove_nodes = np.sort(np.setdiff1d(np.arange(n_nodes), keep_nodes))

    def _p(masked: np.ndarray) -> float:
        x_m = data.x.clone()
        if masked.size:
            x_m[torch.as_tensor(masked, device=data.x.device)] = 0.0
        g = type(data)(x=x_m, edge_index=data.edge_index)
        with torch.no_grad():
            return float(torch.sigmoid(_forward(model, g, sampled=False)).item())

    p_base = _p(np.array([], dtype=int))
    p_remove = _p(keep_nodes)     # top-k features masked
    p_keep = _p(remove_nodes)     # everything except top-k masked

    tau = 0.1 * (float(node_scores.max()) if node_scores.size > 0 else 0.0)
    sparsity = 1.0 - float((node_scores >= tau).sum()) / float(n_nodes)

    return {
        "fidelity_plus": float(p_base - p_remove),
        "fidelity_minus": float(p_base - p_keep),
        "sparsity": float(sparsity),
        "p_base": p_base, "p_keep": p_keep, "p_remove": p_remove,
        "k": int(k), "n_nodes": n_nodes,
        "keep_nodes": keep_nodes.tolist(), "remove_nodes": remove_nodes.tolist(),
        "perturbation": "feature_mask",
    }


# ============================================================================
# Probability Cloud Visualization: Score Distribution Histograms
# ============================================================================

def plot_edge_histograms(individual_scores: np.ndarray, out_dir: Path, prefix: str):
    """
    Visualize probability clouds by plotting score distributions for each edge.
    
    Creates histograms showing how each edge's importance score varies across
    different surrogate models in the QLIME ensemble. This visualizes the
    "probability cloud" - the distribution of possible importance values.
    
    Interpretation:
        - Narrow distribution (peaked histogram): High confidence, low uncertainty
        - Wide distribution (spread out): High uncertainty, low confidence
        - Bimodal distribution: Surrogates disagree on edge importance
        - Histogram centered on high scores: Consistently important edge
        - Histogram centered on low scores: Consistently unimportant edge
    
    This visualization complements TIP and IQR metrics by showing the full
    distribution shape, not just summary statistics.

    Args:
        individual_scores: 2D array (n_surrogates, n_edges) where each row is
                          one surrogate's edge importance scores
        out_dir: Directory to save histogram plots
        prefix: Prefix for output filenames (e.g., "method_graph0")
    
    Creates:
        One histogram per edge (up to 20 edges) showing distribution of scores
        across surrogates, saved as PNG files in out_dir
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    n_surrogates, n_edges = individual_scores.shape

    # Limit number of histograms to avoid excessive file creation
    max_plots = min(20, n_edges)

    for e in range(max_plots):
        plt.figure(figsize=(8, 6))
        # Plot distribution of scores for this edge across all surrogates
        plt.hist(individual_scores[:, e], bins=10, color="steelblue", alpha=0.8, edgecolor='black')
        plt.title(f"Edge {e} Score Distribution (n={n_surrogates} surrogates)")
        plt.xlabel("Importance Score")
        plt.ylabel("Number of Surrogates")
        
        # Add vertical line at mean for reference
        mean_score = individual_scores[:, e].mean()
        plt.axvline(mean_score, color='red', linestyle='--', linewidth=2, 
                   label=f'Mean: {mean_score:.3f}')
        plt.legend()
        
        save_path = out_dir / f"{prefix}_edge{e:03d}_hist.png"
        plt.tight_layout()
        plt.savefig(save_path, dpi=200)
        plt.close()

    if n_edges > max_plots:
        print(f"    Plotted first {max_plots} of {n_edges} edge histograms (probability clouds)")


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
    data, scores, title, filename, graphs_dir, target_nodes=None, rescale_scores=False, 
    visualize_as_nodes=False, score_type=None, node_labels=None
):
    """
    Save graph visualization with explanation scores.
    
    For node explanations: scores should be array of length num_nodes
    For edge explanations: scores should be array of length num_edges
    
    Automatically detects whether scores are for nodes or edges based on length.
    
    Args:
        data: PyTorch Geometric Data object
        scores: Importance scores (nodes or edges)
        title: Plot title (currently unused)
        filename: Base filename for saving
        graphs_dir: Directory to save visualization
        target_nodes: For edge explanations: list of target edge indices
                     For node explanations: list of target node indices
        rescale_scores: If True, rescale scores to [0,1]
        visualize_as_nodes: If True and scores are edge scores, convert to node scores
                           for visualization (colors nodes instead of edges)
    """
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
        G.add_nodes_from(range(num_nodes))

        # Add edges and get edge list
        edge_list = []
        if data.edge_index.numel() > 0:
            edge_list = data.edge_index.t().cpu().numpy()
            G.add_edges_from(edge_list)
        
        num_edges = len(edge_list)
        num_undirected_edges = num_edges // 2  # For undirected graphs

        # Determine if scores are for nodes or edges.
        #
        # score_type ("node"/"edge") states it explicitly. Without it the type is
        # guessed from the length, which is ambiguous whenever #nodes equals the
        # number of undirected edges -- every graph with exactly one ring, i.e.
        # 41% of the Mutagenicity molecules (never the case for the synthetic
        # wheels, which is why the original runs never hit it). The guess then
        # prefers "edge": node scores get drawn as edges, and node scores passed
        # with visualize_as_nodes=True get re-converted through
        # edge_score2node_score, silently corrupting the colours. Omitting
        # score_type keeps the original behaviour exactly.
        if score_type == "node":
            is_edge_scores, is_node_scores = False, True
        elif score_type == "edge":
            is_edge_scores, is_node_scores = True, False
        else:
            is_edge_scores = (len(scores) == num_edges) or (len(scores) == num_undirected_edges)
            is_node_scores = (len(scores) == num_nodes)
        
        if not is_edge_scores and not is_node_scores:
            # Length doesn't match either - try to infer
            # Compare distances to all possibilities
            dist_to_edges = abs(len(scores) - num_edges)
            dist_to_undirected_edges = abs(len(scores) - num_undirected_edges)
            dist_to_nodes = abs(len(scores) - num_nodes)
            
            min_dist = min(dist_to_edges, dist_to_undirected_edges, dist_to_nodes)
            
            if min_dist == dist_to_edges or min_dist == dist_to_undirected_edges:
                is_edge_scores = True
                print(f"Warning: scores length ({len(scores)}) closest to edge count (directed: {num_edges}, undirected: {num_undirected_edges}), treating as edge scores")
            else:
                is_node_scores = True
                print(f"Warning: scores length ({len(scores)}) closest to node count ({num_nodes}), treating as node scores")

        # Convert edge scores to node scores if requested
        if is_edge_scores and visualize_as_nodes:
            try:
                scores = edge_score2node_score(data, scores, verbose=True)
                is_edge_scores = False
                is_node_scores = True
                print("Converted edge scores to node scores for visualization")
            except Exception as e:
                print(f"Warning: Could not convert edge to node scores: {e}, using edge visualization")

        # Create visualization - much larger figure
        fig, ax = plt.subplots(figsize=(20, 16))
        pos = nx.spring_layout(G, seed=42)

        # Optionally rescale scores to 0-1 for consistent comparison
        if rescale_scores:
            rescaled_scores = rescale_scores_to_01(scores)
        else:
            rescaled_scores = scores

        if is_edge_scores:
            # Visualize EDGE scores
            # Draw nodes with neutral color first
            nx.draw_networkx_nodes(G, pos, node_color='lightgray', node_size=3000, ax=ax)
            
            # Draw edges with colors based on scores (thicker lines)
            # If scores correspond to undirected edges (half the directed list),
            # expand each undirected score to both directions in the directed edge list.
            if len(rescaled_scores) == num_undirected_edges:
                # Build mapping from undirected edge (u<v) to indices in directed list
                edge_arr = np.array(edge_list)
                fr_all, to_all = edge_arr[:, 0], edge_arr[:, 1]
                directed_scores = np.zeros(num_edges)

                undirected_map = {}  # key (u,v) -> undirected_idx
                undirected_idx = 0
                for di in range(num_edges):
                    u, v = int(fr_all[di]), int(to_all[di])
                    key = (u, v) if u < v else (v, u)
                    if key not in undirected_map:
                        undirected_map[key] = undirected_idx
                        undirected_idx += 1

                # Assign directed scores by looking up undirected idx
                for di in range(num_edges):
                    u, v = int(fr_all[di]), int(to_all[di])
                    key = (u, v) if u < v else (v, u)
                    ui = undirected_map.get(key, None)
                    if ui is not None and ui < len(rescaled_scores):
                        directed_scores[di] = float(rescaled_scores[ui])

                rescaled_scores = directed_scores
            else:
                # Pad/truncate as fallback
                if len(rescaled_scores) < num_edges:
                    rescaled_scores = np.pad(rescaled_scores, (0, num_edges - len(rescaled_scores)))
                elif len(rescaled_scores) > num_edges:
                    rescaled_scores = rescaled_scores[:num_edges]
            
            # Highlight target edges FIRST (so score colors draw on top)
            if target_nodes and isinstance(target_nodes, list) and len(target_nodes) > 0:
                # target_nodes are edge indices for edge explanations
                target_edge_indices = target_nodes if isinstance(target_nodes[0], int) else []
                if target_edge_indices:
                    target_edges = [tuple(edge_list[idx]) for idx in target_edge_indices if idx < len(edge_list)]
                    if target_edges:
                        # Draw green highlight FIRST with transparency
                        nx.draw_networkx_edges(G, pos, edgelist=target_edges, 
                                             edge_color='green', width=10, style='solid', ax=ax, alpha=0.3)
            
            # Color each edge with thicker lines (DRAW ON TOP so score colors are visible)
            edge_colors = [plt.cm.Reds(score) for score in rescaled_scores]
            nx.draw_networkx_edges(G, pos, edge_color=edge_colors, width=10, ax=ax)
            
            # Draw labels on top with bigger font
            nx.draw_networkx_labels(G, pos, labels=node_labels, font_size=40, font_weight="bold", font_color="black", font_family="DejaVu Sans", ax=ax)
            
            # Add colorbar for edge scores
            sm = plt.cm.ScalarMappable(
                cmap=plt.cm.Reds, norm=plt.Normalize(vmin=scores.min(), vmax=scores.max())
            )
            sm.set_array([])
            cbar = plt.colorbar(sm, ax=ax, fraction=0.06, pad=0.04)
            cbar.set_label("Edge Importance", fontsize=28, fontweight='bold')
            cbar.ax.tick_params(labelsize=24)
            
        else:
            # Visualize NODE scores (original behavior)
            # Ensure we have the right number of elements for nodes
            if len(scores) != num_nodes:
                if len(scores) == 1:
                    scores = np.full(num_nodes, scores[0])
                else:
                    if len(scores) < num_nodes:
                        scores = np.pad(scores, (0, num_nodes - len(scores)))
                    else:
                        scores = scores[:num_nodes]
            
            # Normalize node scores to 0-1 for consistent colormap mapping and colorbar
            norm_scores = rescale_scores_to_01(scores)

            # Color nodes based on normalized scores (colormap expects 0-1)
            if norm_scores.ndim == 0 or len(norm_scores) == 1:
                node_colors = [plt.cm.Reds(float(norm_scores))]
            else:
                node_colors = plt.cm.Reds(norm_scores)

            # Draw graph with explanation score colors (bigger nodes and fonts)
            nx.draw(
                G,
                pos,
                node_color=node_colors,
                # Chemical labels are drawn separately below (black on a white
                # outline) because white-on-pale is unreadable on low-score
                # nodes; without node_labels the original white labels are kept.
                with_labels=(node_labels is None),
                labels=node_labels,     # e.g. {0: "C0", 7: "N7"}; None = node index
                node_size=3000,
                font_size=40,
                font_weight="bold",
                font_family="DejaVu Sans",
                font_color="white",
                ax=ax,
                width=10,  # Thicker edges
            )

            if node_labels is not None:
                import matplotlib.patheffects as _pe
                _t = nx.draw_networkx_labels(
                    G, pos, labels=node_labels, font_size=34, font_weight="bold",
                    font_color="black", font_family="DejaVu Sans", ax=ax,
                )
                for _txt in _t.values():
                    _txt.set_path_effects([_pe.withStroke(linewidth=6, foreground="white")])

            # Add BOLD green outlines for target nodes if provided
            if target_nodes:
                target_list = []
                for node in target_nodes:
                    if isinstance(node, np.ndarray):
                        target_list.extend(node.flatten().tolist())
                    elif hasattr(node, "item"):
                        target_list.append(node.item())
                    else:
                        target_list.append(int(node))

                for target in target_list:
                    if target < len(pos):
                        # BOLD green outline for target nodes
                        nx.draw_networkx_nodes(
                            G,
                            pos,
                            nodelist=[target],
                            node_color="none",
                            edgecolors="green",
                            linewidths=14,  # Much bolder outline
                            node_size=3200,  # Bigger to show outline better
                            ax=ax,
                        )

            # Add colorbar with bigger font
            # Colorbar should reflect normalized scale (0-1) used for mapping
            sm = plt.cm.ScalarMappable(
                cmap=plt.cm.Reds, norm=plt.Normalize(vmin=0.0, vmax=1.0)
            )
            sm.set_array([])
            cbar = plt.colorbar(sm, ax=ax, fraction=0.06, pad=0.04)
            cbar.set_label("Node Importance", fontsize=28, fontweight='bold')
            cbar.ax.tick_params(labelsize=24)

        plt.tight_layout()

        # Save
        plt.savefig(Path(graphs_dir) / f"{filename}.png", dpi=150, bbox_inches="tight")
        plt.close()

    except Exception as e:
        print(f"Error saving graph with scores {filename}: {e}")
        import traceback
        traceback.print_exc()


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
        plt.figure(figsize=(12, 6))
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


def plot_edge_scores_bar(
    scores, data, filename, graphs_dir, target_edge_idx=None, rescale_scores=False, 
    score_type="edge"
):
    """
    Plot bar chart of all edge/node explanation scores in descending order.
    Green bars for target edges/nodes, blue for others.
    
    Args:
        scores: Array of explanation scores
        data: PyTorch Geometric Data object (to get edge structure)
        filename: Base filename for saving
        graphs_dir: Directory to save visualization
        target_edge_idx: List of target edge indices (for edge explanations) or target node indices (for node explanations)
        rescale_scores: If True, rescale scores to [0,1]
        score_type: "edge" or "node" - type of scores being plotted
    """
    try:
        setup_plotting_style()

        # Convert to numpy array if not already
        if not isinstance(scores, np.ndarray):
            scores = np.array(scores)

        # Ensure we have at least 1D array
        if scores.ndim == 0:
            scores = np.array([scores])
        elif scores.ndim > 1:
            scores = scores.flatten()

        # Handle case where we might have empty scores
        if len(scores) == 0:
            print(f"Warning: Empty scores array for plot {filename}")
            return

        # Optionally rescale scores to 0-1
        if rescale_scores:
            rescaled_scores = rescale_scores_to_01(scores)
        else:
            rescaled_scores = scores

        # Get indices sorted by score (descending)
        sorted_indices = np.argsort(rescaled_scores)[::-1]
        sorted_scores = rescaled_scores[sorted_indices]

        # Determine bar colors (green for targets, blue for others)
        bar_colors = []
        # Determine mapping for undirected edge scores: if scores length equals undirected edges
        edge_arr = None
        try:
            edge_arr = data.edge_index.t().cpu().numpy()
            num_directed = edge_arr.shape[0]
            num_undirected = num_directed // 2
        except Exception:
            edge_arr = None
            num_undirected = None

        # If scores are undirected (len == num_undirected), map any provided target_edge_idx (directed indices)
        # to undirected indices so we can highlight correctly.
        mapped_target_set = set()
        # Map targets as directed->undirected EDGE indices only for edge scores.
        # For node scores the targets already are node indices; checking the
        # length alone mis-maps them on graphs where #nodes == #undirected edges.
        if (score_type == "edge" and edge_arr is not None
                and len(scores) == num_undirected and target_edge_idx):
            # build mapping: directed_idx -> undirected_idx
            und_list = []
            for di in range(edge_arr.shape[0]):
                u, v = int(edge_arr[di, 0]), int(edge_arr[di, 1])
                key = (u, v) if u < v else (v, u)
                if key not in und_list:
                    und_list.append(key)
            # und_list index is undirected idx
            directed_to_und = {}
            for di in range(edge_arr.shape[0]):
                u, v = int(edge_arr[di, 0]), int(edge_arr[di, 1])
                key = (u, v) if u < v else (v, u)
                if key in und_list:
                    directed_to_und[di] = und_list.index(key)

            # Map provided target_edge_idx (which may be directed indices) to undirected indices
            for t in target_edge_idx:
                if isinstance(t, int):
                    undi = directed_to_und.get(t, None)
                    if undi is not None:
                        mapped_target_set.add(undi)
                else:
                    try:
                        mapped_target_set.add(int(t))
                    except Exception:
                        pass
        else:
            # Use target_edge_idx as provided (assume they index the same axis as scores)
            try:
                mapped_target_set = set(int(t) for t in target_edge_idx) if target_edge_idx else set()
            except Exception:
                mapped_target_set = set()

        for rank_idx, idx in enumerate(sorted_indices):
            # idx indexes into the scores array; compare against mapped_target_set
            if idx in mapped_target_set:
                bar_colors.append('green')
            else:
                bar_colors.append('steelblue')

        # Create bar plot - much larger figure
        fig, ax = plt.subplots(figsize=(max(20, len(scores) * 0.6), 12))
        bars = ax.bar(list(range(len(sorted_scores))), sorted_scores, color=bar_colors, alpha=0.8)

        # Set labels
        xlabel = "Edge Index" if score_type == "edge" else "Node Index"
        ylabel = "Explanation Score"
        if score_type == "edge":
            title = f"Edge Importance Scores (sorted descending)"
        else:
            title = f"Node Importance Scores (sorted descending)"
        
        ax.set_xlabel(xlabel, fontsize=32)
        ax.set_ylabel(ylabel, fontsize=32)
        ax.set_title(title, fontsize=36, fontweight='bold')

        # Add index labels on x-axis
        ax.set_xticks(list(range(len(sorted_indices))))
        ax.set_xticklabels([f"{idx}" for idx in sorted_indices], rotation=45 if len(sorted_indices) > 20 else 0, ha='right' if len(sorted_indices) > 20 else 'center')

        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='green', alpha=0.8, label='Target (Ground Truth)'),
            Patch(facecolor='steelblue', alpha=0.8, label='Other')
        ]
        ax.legend(handles=legend_elements, loc='upper right', fontsize=26)

        plt.tight_layout()

        # Save
        plt.savefig(Path(graphs_dir) / f"{filename}.png", dpi=150, bbox_inches="tight")
        plt.close()

    except Exception as e:
        print(f"Error saving edge scores bar plot {filename}: {e}")
        import traceback
        traceback.print_exc()


def create_method_comparison_plot(results, save_dir, filename="method_comparison"):
    """
    Create comparison bar plots for different explanation methods.
    
    Args:
        results: Dictionary with method names as keys and metrics dict as values
                 e.g., {"QGLIME (HSIC-L1)": {"top2": 0.85, "top2_std": 0.1, "top5": 0.95, "top5_std": 0.05}}
        save_dir: Directory to save the plots
        filename: Base filename for the plots
    """
    try:
        setup_plotting_style()
        
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        if not results or len(results) == 0:
            print("No results to plot for method comparison")
            return
        
        methods = []
        top2_scores = []
        top2_stds = []
        top5_scores = []
        top5_stds = []
        
        for method, result in results.items():
            if "top2" in result and "top5" in result:
                methods.append(method)
                top2_scores.append(result["top2"])
                top2_stds.append(result.get("top2_std", 0))
                top5_scores.append(result["top5"])
                top5_stds.append(result.get("top5_std", 0))
        
        if not methods:
            print("No valid results with top2/top5 metrics")
            return
        
        # Assign colors based on method type
        colors = []
        for method in methods:
            if "StGraphLIME" in method:
                colors.append("steelblue")
            elif "Random" in method:
                colors.append("red")
            elif "QGLIME (Logistic)" in method:
                colors.append("orange")
            elif "QGLIME (HSIC-L1)" in method or "HSIC-L1" in method:
                colors.append("darkorange")
            elif "QGLIME (HSIC-Group)" in method or "HSIC-Group" in method:
                colors.append("orangered")
            elif "QGLIME (HSIC-Fused)" in method or "HSIC-Fused" in method:
                colors.append("coral")
            elif "QGLIME" in method:
                colors.append("lightsalmon")
            else:
                colors.append("gray")
        
        # Plot 1: Top-2 Accuracy
        fig, ax = plt.subplots(figsize=(max(18, len(methods) * 1.2), 12))
        x_pos = np.arange(len(methods))
        bars = ax.bar(x_pos, top2_scores, color=colors, alpha=0.7, yerr=top2_stds, capsize=8)
        
        ax.set_ylabel("Top-2 Accuracy", fontsize=32)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(methods, rotation=45, ha="right")
        ax.set_ylim(0, 1.0)
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar, score in zip(bars, top2_scores):
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + 0.01,
                f"{score:.3f}",
                ha="center",
                va="bottom",
                fontsize=22,
            )
        
        plt.tight_layout()
        plt.savefig(save_dir / f"{filename}_top2.png", dpi=300, bbox_inches="tight")
        plt.close()
        
        # Plot 2: Top-5 Accuracy
        fig, ax = plt.subplots(figsize=(max(18, len(methods) * 1.2), 12))
        bars = ax.bar(x_pos, top5_scores, color=colors, alpha=0.7, yerr=top5_stds, capsize=8)
        
        ax.set_ylabel("Top-5 Accuracy", fontsize=32)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(methods, rotation=45, ha="right")
        ax.set_ylim(0, 1.0)
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar, score in zip(bars, top5_scores):
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + 0.01,
                f"{score:.3f}",
                ha="center",
                va="bottom",
                fontsize=22,
            )
        
        plt.tight_layout()
        plt.savefig(save_dir / f"{filename}_top5.png", dpi=300, bbox_inches="tight")
        plt.close()
        
        # Plot 3: Combined comparison (both metrics side by side)
        fig, ax = plt.subplots(figsize=(max(20, len(methods) * 1.5), 12))
        x_pos = np.arange(len(methods))
        width = 0.35
        
        bars1 = ax.bar(x_pos - width/2, top2_scores, width, label='Top-2', 
                      color='skyblue', alpha=0.8, yerr=top2_stds, capsize=5)
        bars2 = ax.bar(x_pos + width/2, top5_scores, width, label='Top-5', 
                      color='salmon', alpha=0.8, yerr=top5_stds, capsize=5)
        
        ax.set_ylabel("Accuracy", fontsize=32)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(methods, rotation=45, ha="right")
        ax.set_ylim(0, 1.0)
        ax.legend(fontsize=28)
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_dir / f"{filename}_combined.png", dpi=300, bbox_inches="tight")
        plt.close()
        
        print(f"Saved method comparison plots to {save_dir}")
        
    except Exception as e:
        print(f"Error creating method comparison plot: {e}")
        import traceback
        traceback.print_exc()


def save_dataset_visualization(
    train_data, test_data, train_targets, test_targets, save_path, config=None
):
    """Create comprehensive dataset visualization - simplified version without text issues"""
    # Gather statistics
    train_nodes = [g.x.size(0) for g in train_data]
    test_nodes = [g.x.size(0) for g in test_data]
    train_edges = [g.edge_index.size(1) for g in train_data]
    test_edges = [g.edge_index.size(1) for g in test_data]
    
    train_labels = [g.y.item() for g in train_data]
    test_labels = [g.y.item() for g in test_data]
    train_bridge = sum(1 for l in train_labels if l == 1)
    test_bridge = sum(1 for l in test_labels if l == 1)
    
    # Create simple overview plot
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'Dataset Overview (Seed: {config.get("seed", "N/A") if config else "N/A"})', 
                 fontsize=16, fontweight='bold')
    
    # Node distribution
    axes[0, 0].hist([train_nodes, test_nodes], label=['Train', 'Test'], bins=15, alpha=0.7)
    axes[0, 0].set_xlabel('Number of Nodes')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Node Count Distribution')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Edge distribution
    axes[0, 1].hist([train_edges, test_edges], label=['Train', 'Test'], bins=15, alpha=0.7)
    axes[0, 1].set_xlabel('Number of Edges')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('Edge Count Distribution')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Class distribution
    x = np.arange(2)
    width = 0.35
    axes[1, 0].bar(x - width/2, [train_bridge, len(train_data) - train_bridge], width, label='Train')
    axes[1, 0].bar(x + width/2, [test_bridge, len(test_data) - test_bridge], width, label='Test')
    axes[1, 0].set_ylabel('Number of Graphs')
    axes[1, 0].set_title('Class Distribution')
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(['Bridge (1)', 'Two-Cycle (0)'])
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    
    # Nodes vs Edges
    axes[1, 1].scatter(train_nodes, train_edges, alpha=0.6, label='Train', s=50)
    axes[1, 1].scatter(test_nodes, test_edges, alpha=0.6, label='Test', s=50)
    axes[1, 1].set_xlabel('Number of Nodes')
    axes[1, 1].set_ylabel('Number of Edges')
    axes[1, 1].set_title('Nodes vs Edges')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Dataset visualization saved to: {save_path}")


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
    import sys
    print(f"\n=== ENTERED plot_probability_clouds for {filename} ===", flush=True)
    sys.stdout.flush()
    try:
        setup_plotting_style()

        import matplotlib.patches as patches

        # Optionally rescale all data consistently
        if rescale_scores:
            original_mean_scores = explanation_results.get("mean_scores")
            rescaled_results = rescale_explanation_results(
                explanation_results, original_mean_scores
            )
        else:
            rescaled_results = explanation_results

        mean_scores = np.array(rescaled_results.get("mean_scores", np.array([])))
        variance = np.array(rescaled_results.get("variance", np.array([])))
        std_scores = np.array(rescaled_results.get("std_scores", np.array([])))
        lower_bounds, upper_bounds = rescaled_results.get("confidence_bounds", (np.array([]), np.array([])))
        individual_scores = np.array(rescaled_results.get("individual_scores", np.array([])))
        
        import sys
        print(f"DEBUG plot_probability_clouds: rescale_scores={rescale_scores}", flush=True)
        print(f"DEBUG plot_probability_clouds: rescaled_results keys={list(rescaled_results.keys())}", flush=True)
        print(f"DEBUG plot_probability_clouds: mean_scores.shape={mean_scores.shape}", flush=True)
        print(f"DEBUG plot_probability_clouds: individual_scores.shape={individual_scores.shape}, size={individual_scores.size}", flush=True)
        print(f"DEBUG plot_probability_clouds: lower_bounds.shape={lower_bounds.shape if hasattr(lower_bounds, 'shape') else type(lower_bounds)}, size={lower_bounds.size if hasattr(lower_bounds, 'size') else 'N/A'}", flush=True)
        print(f"DEBUG plot_probability_clouds: upper_bounds.shape={upper_bounds.shape if hasattr(upper_bounds, 'shape') else type(upper_bounds)}, size={upper_bounds.size if hasattr(upper_bounds, 'size') else 'N/A'}", flush=True)
        sys.stdout.flush()
        
        # FORCE ERROR TO TEST IF THIS CODE IS REACHED
        if individual_scores.size > 0:
            print(f"!!! CRITICAL: individual_scores has size {individual_scores.size}, plots 3 and 4 SHOULD be created !!!", flush=True)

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
        nx.draw_networkx_edges(G, pos, alpha=0.3, width=3)

        # Use explicit Normalize so colormap mapping is consistent and robust
        import matplotlib as mpl
        cmap = plt.cm.RdYlBu_r
        if mean_scores.size == 0:
            norm = mpl.colors.Normalize(vmin=0.0, vmax=1.0)
        else:
            vmin = float(np.min(mean_scores))
            vmax = float(np.max(mean_scores))
            # Avoid degenerate range
            if abs(vmax - vmin) < 1e-8:
                vmin -= 1e-4
                vmax += 1e-4
            norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)

        node_colors = [cmap(norm(float(s))) for s in mean_scores]

        # Node size inversely proportional to uncertainty (larger = more confident)
        # Much larger size range for better visibility
        confidence = 1.0 / (std_scores + 1e-10)
        norm_confidence = (confidence - confidence.min()) / (
            confidence.max() - confidence.min() + 1e-10
        )
        node_sizes = (
            800 + 2400 * norm_confidence
        )  # Much larger: 800-3200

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
                linewidth=4,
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
                linewidths=8,
                node_size=3600,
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
                        fontsize=32,
                        fontweight="bold",
                        color="darkgreen",
                        bbox=dict(
                            boxstyle="round,pad=0.4", facecolor="lightgreen", alpha=0.8
                        ),
                    )

        nx.draw_networkx_labels(G, pos, font_size=40, font_weight='bold', font_family='DejaVu Sans')
        # plt.title(
        #     "Mean Scores with Uncertainty\n(Node size = confidence, Ring = uncertainty)",
        #     fontsize=12,
        # )
        plt.axis("off")

        # Add colorbar showing ACTUAL score range (not normalized 0-1)
        sm1 = plt.cm.ScalarMappable(
            cmap=plt.cm.RdYlBu_r,
            norm=plt.Normalize(vmin=mean_scores.min(), vmax=mean_scores.max()),
        )
        sm1.set_array([])
        cbar = plt.colorbar(
            sm1, ax=plt.gca(), fraction=0.06, pad=0.04
        )  # shrink=0.6, label="Mean Score" - commented out label
        cbar.set_label('Node Importance', rotation=270, labelpad=30, fontsize=28)
        cbar.ax.tick_params(labelsize=24)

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
        nx.draw_networkx_edges(G, pos, alpha=0.3, width=3)

        # Color nodes by variance using explicit Normalize
        cmap_var = plt.cm.Oranges
        if variance.size == 0:
            var_norm = mpl.colors.Normalize(vmin=0.0, vmax=1.0)
        else:
            vmin_var = float(np.min(variance))
            vmax_var = float(np.max(variance))
            if abs(vmax_var - vmin_var) < 1e-8:
                vmin_var -= 1e-4
                vmax_var += 1e-4
            var_norm = mpl.colors.Normalize(vmin=vmin_var, vmax=vmax_var)
        var_colors = [cmap_var(var_norm(float(v))) for v in variance]

        nx.draw_networkx_nodes(G, pos, node_color=var_colors, node_size=2000)

        # Highlight target nodes with distinctive green border
        if target_nodes:
            nx.draw_networkx_nodes(
                G,
                pos,
                nodelist=target_nodes,
                node_color="none",
                edgecolors="darkgreen",
                linewidths=8,
                node_size=3600,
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
                        fontsize=32,
                        fontweight="bold",
                        color="darkgreen",
                        bbox=dict(
                            boxstyle="round,pad=0.4", facecolor="lightgreen", alpha=0.8
                        ),
                    )

        nx.draw_networkx_labels(G, pos, font_size=40, font_weight='bold', font_family='DejaVu Sans')
        # plt.title("Node Variance Heatmap", fontsize=12)
        plt.axis("off")

        # Add colorbar for variance (properly rescaled)
        sm2 = plt.cm.ScalarMappable(
            cmap=plt.cm.Oranges,
            norm=plt.Normalize(vmin=variance.min(), vmax=variance.max()),
        )
        sm2.set_array([])
        cbar2 = plt.colorbar(
            sm2, ax=plt.gca(), fraction=0.06, pad=0.04
        )  # shrink=0.6, label="Variance" - commented out label
        cbar2.set_label('Variance', rotation=270, labelpad=30, fontsize=28)
        cbar2.ax.tick_params(labelsize=24)

        plt.tight_layout()
        plt.savefig(
            prob_clouds_dir / f"{filename}_variance_heatmap.png",
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()

        # 3. Individual surrogate scores distribution
        try:
            print(f"DEBUG: Attempting box plot for {filename}")
            print(f"DEBUG: individual_scores shape: {individual_scores.shape if hasattr(individual_scores, 'shape') else type(individual_scores)}")
            print(f"DEBUG: individual_scores size: {individual_scores.size if hasattr(individual_scores, 'size') else len(individual_scores) if hasattr(individual_scores, '__len__') else 'N/A'}")
            print(f"DEBUG: num_nodes: {num_nodes}")
            
            plt.figure(figsize=(20, 12))

            # Box plots for each node
            box_data = [individual_scores[:, i] for i in range(num_nodes)]
            bp = plt.boxplot(box_data, patch_artist=True)

            # Color target nodes differently
            for i, box in enumerate(bp["boxes"]):
                if target_nodes and i in target_nodes:
                    box.set_facecolor("lightgreen")
                    box.set_edgecolor("darkgreen")
                    box.set_linewidth(3)
                    box.set_alpha(0.8)
                else:
                    box.set_facecolor("lightblue")
                    box.set_edgecolor("darkblue")
                    box.set_linewidth(2)
                    box.set_alpha(0.6)

            plt.xlabel("Node Index", fontsize=32)
            plt.ylabel("Explanation Score", fontsize=32)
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
        except Exception as e:
            print(f"Error creating box plot distribution for {filename}: {e}")
            import traceback
            traceback.print_exc()

        # 4. Confidence bounds - much larger figure
        try:
            print(f"DEBUG: Attempting confidence bounds for {filename}")
            print(f"DEBUG: lower_bounds shape: {lower_bounds.shape if hasattr(lower_bounds, 'shape') else type(lower_bounds)}")
            print(f"DEBUG: upper_bounds shape: {upper_bounds.shape if hasattr(upper_bounds, 'shape') else type(upper_bounds)}")
            print(f"DEBUG: mean_scores shape: {mean_scores.shape if hasattr(mean_scores, 'shape') else type(mean_scores)}")
            print(f"DEBUG: num_nodes: {num_nodes}")
            
            plt.figure(figsize=(20, 12))

            x_nodes = range(num_nodes)
            # Use rescaled mean scores for consistency
            plt.plot(x_nodes, mean_scores, "b-", label="Mean Score", linewidth=5)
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
                        x=target, color="darkgreen", linestyle="--", alpha=0.8, linewidth=4
                    )
                    plt.scatter(
                        [target],
                        [mean_scores[target]],
                        color="darkgreen",
                        s=400,
                        zorder=5,
                        edgecolors="white",
                        linewidth=3,
                        label="Target Nodes" if target == target_nodes[0] else "",
                    )
                    # Add annotation for target nodes
                    plt.annotate(
                        f"T{target}",
                        (target, mean_scores[target]),
                        xytext=(5, 10),
                        textcoords="offset points",
                        fontsize=32,
                        fontweight="bold",
                        color="darkgreen",
                        bbox=dict(
                            boxstyle="round,pad=0.4", facecolor="lightgreen", alpha=0.8
                        ),
                    )

            plt.xlabel("Node Index", fontsize=32)
            plt.ylabel("Explanation Score", fontsize=32)

            # plt.title("Confidence Bounds with Target Highlighting", fontsize=12)
            plt.legend(loc="best", fontsize=28)
            plt.grid(True, alpha=0.3)

            plt.tight_layout()
            plt.savefig(
                prob_clouds_dir / f"{filename}_confidence_bounds.png",
                dpi=150,
                bbox_inches="tight",
            )
            plt.close()
        except Exception as e:
            print(f"Error creating confidence bounds plot for {filename}: {e}")
            import traceback
            traceback.print_exc()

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


def plot_uncertainty_metrics_per_graph(
    tip_scores, iqr_scores, flip_probs, graph_idx, method_name, out_dir, target_nodes=None
):
    """
    Plot uncertainty metrics (TIP, IQR, flip probability) for a single graph.
    Adapted from plot_edge_scores_bar and plot_top_k_scores style.
    
    Args:
        tip_scores: Array of TIP scores per node
        iqr_scores: Array of IQR scores per node
        flip_probs: Array of flip probabilities per node
        graph_idx: Graph index for filename
        method_name: Method name for title
        out_dir: Directory to save plots
        target_nodes: List of target node indices to highlight in green
    """
    try:
        setup_plotting_style()
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        
        n_nodes = len(tip_scores)
        target_set = set(target_nodes) if target_nodes else set()
        
        # Color nodes: green for targets, blue for others
        colors = ['green' if i in target_set else 'steelblue' for i in range(n_nodes)]
        
        # Plot 1: TIP scores (higher = more consistently important)
        fig, ax = plt.subplots(figsize=(max(8, n_nodes * 0.4), 6))
        bars = ax.bar(range(n_nodes), tip_scores, color=colors, alpha=0.8)
        ax.set_xlabel('Node Index', fontsize=14)
        ax.set_ylabel('TIP Score (Top-1 Inclusion Probability)', fontsize=14)
        ax.set_title(f'{method_name} - Graph {graph_idx}: TIP Scores', fontsize=16, fontweight='bold')
        ax.set_xticks(range(n_nodes))
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar, score in zip(bars, tip_scores):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2.0, height + 0.01,
                   f'{score:.2f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(out_dir / f'graph_{graph_idx}_tip.png', dpi=200, bbox_inches='tight')
        plt.close()
        
        # Plot 2: IQR scores (lower = more confident)
        fig, ax = plt.subplots(figsize=(max(8, n_nodes * 0.4), 6))
        bars = ax.bar(range(n_nodes), iqr_scores, color=colors, alpha=0.8)
        ax.set_xlabel('Node Index', fontsize=14)
        ax.set_ylabel('IQR (Interquartile Range)', fontsize=14)
        ax.set_title(f'{method_name} - Graph {graph_idx}: IQR Scores', fontsize=16, fontweight='bold')
        ax.set_xticks(range(n_nodes))
        ax.grid(axis='y', alpha=0.3)
        
        for bar, score in zip(bars, iqr_scores):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2.0, height + 0.01,
                   f'{score:.2f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(out_dir / f'graph_{graph_idx}_iqr.png', dpi=200, bbox_inches='tight')
        plt.close()
        
        # Plot 3: Flip probabilities (higher = prediction more sensitive to node removal)
        fig, ax = plt.subplots(figsize=(max(8, n_nodes * 0.4), 6))
        bars = ax.bar(range(n_nodes), flip_probs, color=colors, alpha=0.8)
        ax.set_xlabel('Node Index', fontsize=14)
        ax.set_ylabel('Flip Probability', fontsize=14)
        ax.set_title(f'{method_name} - Graph {graph_idx}: Flip Probabilities', fontsize=16, fontweight='bold')
        ax.set_xticks(range(n_nodes))
        ax.grid(axis='y', alpha=0.3)
        
        for bar, score in zip(bars, flip_probs):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2.0, height + 0.01,
                   f'{score:.2f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(out_dir / f'graph_{graph_idx}_flip_prob.png', dpi=200, bbox_inches='tight')
        plt.close()
        
        # Plot 4: Combined heatmap
        fig, ax = plt.subplots(figsize=(10, max(6, n_nodes * 0.3)))
        uncertainty_matrix = np.array([tip_scores, iqr_scores, flip_probs])
        
        im = ax.imshow(uncertainty_matrix, cmap='YlOrRd', aspect='auto')
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels(['TIP', 'IQR', 'Flip Prob'], fontsize=12)
        ax.set_xticks(range(n_nodes))
        ax.set_xticklabels(range(n_nodes), fontsize=10)
        ax.set_xlabel('Node Index', fontsize=14)
        ax.set_title(f'{method_name} - Graph {graph_idx}: Uncertainty Metrics Heatmap', 
                    fontsize=16, fontweight='bold')
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Score Value', fontsize=12)
        
        # Highlight target nodes with rectangles
        if target_nodes:
            for target in target_nodes:
                ax.add_patch(plt.Rectangle((target - 0.5, -0.5), 1, 3, 
                                          fill=False, edgecolor='green', linewidth=3))
        
        plt.tight_layout()
        plt.savefig(out_dir / f'graph_{graph_idx}_uncertainty_heatmap.png', dpi=200, bbox_inches='tight')
        plt.close()
        
    except Exception as e:
        print(f"Error creating uncertainty plots for graph {graph_idx}: {e}")
        import traceback
        traceback.print_exc()


def plot_confidence_metrics_per_graph(
    confidence_dict, graph_idx, method_name, out_dir
):
    """
    Plot confidence metrics (consensus, relative_importance, etc.) for a single graph.
    Adapted from create_method_comparison_plot style.
    
    Args:
        confidence_dict: Dictionary with confidence metrics (consensus, relative_importance, etc.)
        graph_idx: Graph index for filename
        method_name: Method name for title
        out_dir: Directory to save plots
    """
    try:
        setup_plotting_style()
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        
        # Extract metrics
        metrics_to_plot = {}
        for key, value in confidence_dict.items():
            if isinstance(value, (int, float, np.floating, np.integer)):
                metrics_to_plot[key] = float(value)
        
        if not metrics_to_plot:
            return
        
        # Create bar plot - much larger
        fig, ax = plt.subplots(figsize=(max(18, len(metrics_to_plot) * 1.2), 12))
        
        metric_names = list(metrics_to_plot.keys())
        metric_values = list(metrics_to_plot.values())
        
        bars = ax.bar(range(len(metric_names)), metric_values, color='coral', alpha=0.8)
        ax.set_xticks(range(len(metric_names)))
        ax.set_xticklabels(metric_names, rotation=45, ha='right', fontsize=24)
        ax.set_ylabel('Metric Value', fontsize=32)
        ax.set_title(f'{method_name} - Graph {graph_idx}: Confidence Metrics', 
                    fontsize=36, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar, value in zip(bars, metric_values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2.0, height + 0.01,
                   f'{value:.3f}', ha='center', va='bottom', fontsize=22)
        
        plt.tight_layout()
        plt.savefig(out_dir / f'graph_{graph_idx}_confidence.png', dpi=200, bbox_inches='tight')
        plt.close()
        
    except Exception as e:
        print(f"Error creating confidence plot for graph {graph_idx}: {e}")
        import traceback
        traceback.print_exc()


def plot_uncertainty_summary_across_graphs(
    all_tip_scores, all_iqr_scores, all_flip_probs, method_name, out_dir
):
    """
    Plot summary statistics of uncertainty metrics across all graphs.
    Adapted from plot_edge_histograms style.
    
    Args:
        all_tip_scores: List of TIP score arrays (one per graph)
        all_iqr_scores: List of IQR score arrays (one per graph)
        all_flip_probs: List of flip probability arrays (one per graph)
        method_name: Method name for title
        out_dir: Directory to save plots
    """
    try:
        setup_plotting_style()
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        
        # Flatten all scores across graphs
        tip_flat = np.concatenate([arr for arr in all_tip_scores if len(arr) > 0])
        iqr_flat = np.concatenate([arr for arr in all_iqr_scores if len(arr) > 0])
        flip_flat = np.concatenate([arr for arr in all_flip_probs if len(arr) > 0])
        
        # Plot 1: TIP distribution histogram
        fig, ax = plt.subplots(figsize=(20, 12))
        ax.hist(tip_flat, bins=20, color='steelblue', alpha=0.8, edgecolor='black', linewidth=2)
        ax.axvline(tip_flat.mean(), color='red', linestyle='--', linewidth=4,
                  label=f'Mean: {tip_flat.mean():.3f}')
        ax.set_xlabel('TIP Score', fontsize=32)
        ax.set_ylabel('Frequency', fontsize=32)
        ax.set_title(f'{method_name}: TIP Distribution Across All Graphs', 
                    fontsize=36, fontweight='bold')
        ax.legend(fontsize=28)
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(out_dir / 'summary_tip_distribution.png', dpi=200, bbox_inches='tight')
        plt.close()
        
        # Plot 2: IQR distribution histogram
        fig, ax = plt.subplots(figsize=(20, 12))
        ax.hist(iqr_flat, bins=20, color='orange', alpha=0.8, edgecolor='black', linewidth=2)
        ax.axvline(iqr_flat.mean(), color='red', linestyle='--', linewidth=4,
                  label=f'Mean: {iqr_flat.mean():.3f}')
        ax.set_xlabel('IQR Score', fontsize=32)
        ax.set_ylabel('Frequency', fontsize=32)
        ax.set_title(f'{method_name}: IQR Distribution Across All Graphs', 
                    fontsize=36, fontweight='bold')
        ax.legend(fontsize=28)
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(out_dir / 'summary_iqr_distribution.png', dpi=200, bbox_inches='tight')
        plt.close()
        
        # Plot 3: Flip probability distribution histogram
        fig, ax = plt.subplots(figsize=(20, 12))
        ax.hist(flip_flat, bins=20, color='coral', alpha=0.8, edgecolor='black', linewidth=2)
        ax.axvline(flip_flat.mean(), color='red', linestyle='--', linewidth=4,
                  label=f'Mean: {flip_flat.mean():.3f}')
        ax.set_xlabel('Flip Probability', fontsize=32)
        ax.set_ylabel('Frequency', fontsize=32)
        ax.set_title(f'{method_name}: Flip Probability Distribution Across All Graphs', 
                    fontsize=36, fontweight='bold')
        ax.legend(fontsize=28)
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(out_dir / 'summary_flip_prob_distribution.png', dpi=200, bbox_inches='tight')
        plt.close()
        
        # Plot 4: Combined box plots
        fig, axes = plt.subplots(1, 3, figsize=(30, 12))
        
        box1 = axes[0].boxplot([tip_flat], labels=['TIP'], patch_artist=True)
        box1['boxes'][0].set_facecolor('steelblue')
        axes[0].set_ylabel('Score', fontsize=32)
        axes[0].set_title('TIP Distribution', fontsize=36, fontweight='bold')
        axes[0].grid(axis='y', alpha=0.3)
        
        box2 = axes[1].boxplot([iqr_flat], labels=['IQR'], patch_artist=True)
        box2['boxes'][0].set_facecolor('orange')
        axes[1].set_ylabel('Score', fontsize=32)
        axes[1].set_title('IQR Distribution', fontsize=36, fontweight='bold')
        axes[1].grid(axis='y', alpha=0.3)
        
        box3 = axes[2].boxplot([flip_flat], labels=['Flip Prob'], patch_artist=True)
        box3['boxes'][0].set_facecolor('coral')
        axes[2].set_ylabel('Score', fontsize=32)
        axes[2].set_title('Flip Probability Distribution', fontsize=36, fontweight='bold')
        axes[2].grid(axis='y', alpha=0.3)
        
        fig.suptitle(f'{method_name}: Uncertainty Metrics Summary', 
                    fontsize=40, fontweight='bold', y=1.02)
        
        plt.tight_layout()
        plt.savefig(out_dir / 'summary_uncertainty_boxplots.png', dpi=200, bbox_inches='tight')
        plt.close()
        
    except Exception as e:
        print(f"Error creating uncertainty summary plots: {e}")
        import traceback
        traceback.print_exc()
