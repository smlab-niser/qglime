# run_eqgc_edge_chord.py (Chord Edge Explanation)
import argparse
import numpy as np
import random
from pathlib import Path
import torch
import torch.nn as nn

try:
    from torch_geometric.loader import DataLoader
except ImportError:
    from torch_geometric.data import DataLoader
from datetime import datetime
import networkx as nx
from torch_geometric.utils import from_networkx
from expl_edge import (
    undirected_edge_pairs,
)
# Ensure sibling script directories are on PYTHONPATH so imports like
# `from expl_node import ...` work when running this script directly.
import sys
from pathlib import Path as _Path
_THIS_DIR = _Path(__file__).resolve().parent
_SCRIPTS_DIR = _THIS_DIR.parent
# Prefer local `edge` folder first, then `node` and `graph` siblings.
for _p in (_THIS_DIR, _SCRIPTS_DIR / "node", _SCRIPTS_DIR / "graph"):
    _sp = str(_p)
    if _sp not in sys.path:
        sys.path.insert(0, _sp)

# Load the local `utils.py` explicitly to avoid name conflicts with other
# `utils.py` modules (graph/node). This is minimal and reliable.
import importlib.util, os
_local_utils_path = os.path.join(os.path.dirname(__file__), "utils.py")
spec = importlib.util.spec_from_file_location("edge_utils", _local_utils_path)
edge_utils = importlib.util.module_from_spec(spec)
spec.loader.exec_module(edge_utils)

# Bind expected symbols from the local utils module
set_reproducibility = edge_utils.set_reproducibility
top_k_accuracy = edge_utils.top_k_accuracy
save_metrics = edge_utils.save_metrics
save_graph_with_scores = edge_utils.save_graph_with_scores
sample_and_save_graphs = edge_utils.sample_and_save_graphs
plot_top_k_scores = edge_utils.plot_top_k_scores
plot_edge_scores_bar = edge_utils.plot_edge_scores_bar
save_graph_data_summary = edge_utils.save_graph_data_summary
save_explanation_scores = edge_utils.save_explanation_scores
setup_plotting_style = edge_utils.setup_plotting_style
edge_score2node_score = edge_utils.edge_score2node_score
create_method_comparison_plot = edge_utils.create_method_comparison_plot
evaluate_model = edge_utils.evaluate_model
evaluate_binary_metrics = edge_utils.evaluate_binary_metrics
compute_tip_iqr = edge_utils.compute_tip_iqr
compute_flip_probabilities = edge_utils.compute_flip_probabilities
compute_fidelity_sparsity_edge = edge_utils.compute_fidelity_sparsity_edge
compute_node_fidelity_sparsity = getattr(edge_utils, "compute_node_fidelity_sparsity", None)
plot_edge_histograms = edge_utils.plot_edge_histograms
plot_uncertainty_metrics_per_graph = edge_utils.plot_uncertainty_metrics_per_graph
plot_confidence_metrics_per_graph = edge_utils.plot_confidence_metrics_per_graph
plot_uncertainty_summary_across_graphs = edge_utils.plot_uncertainty_summary_across_graphs
plot_probability_clouds = edge_utils.plot_probability_clouds
from models import EQGCModel
from explainers import QLIMEExplainer, StGraphLIME, PerturbationType, random_explainer


# ==========================================================================
# Chord dataset helpers
# ==========================================================================


def _resolve_data_dir(data_dir: str | Path) -> Path:
    """Resolve chord dataset directory.

    Accepts either an absolute path, or a path relative to this script directory.
    """
    p = Path(data_dir)
    if p.is_dir():
        return p
    rel = Path(__file__).resolve().parent / p
    return rel


def load_chord_datasets(data_dir: str | Path) -> tuple[list, list]:
    data_dir_path = _resolve_data_dir(data_dir)
    train_file = data_dir_path / "chord_train_dataset.pt"
    test_file = data_dir_path / "chord_test_dataset.pt"
    if not train_file.exists() or not test_file.exists():
        raise FileNotFoundError(
            f"Chord dataset files not found. Expected: {train_file} and {test_file}"
        )

    train_data = torch.load(train_file, weights_only=False)
    test_data = torch.load(test_file, weights_only=False)
    return train_data, test_data


def get_chord_edge_endpoints(graph) -> list[int]:
    """Return [u, v] endpoints of the chord edge for chord graphs; [] otherwise."""
    if not hasattr(graph, "chord_edge"):
        return []
    ce = graph.chord_edge
    if ce is None or (hasattr(ce, "numel") and ce.numel() == 0):
        return []
    if isinstance(ce, torch.Tensor):
        ce = ce.cpu().tolist()
    return [int(ce[0]), int(ce[1])] if len(ce) >= 2 else []


def chord_edge_to_undirected_index(graph, chord_nodes: list[int]) -> int:
    """Map chord endpoints [u,v] to undirected edge index."""
    if not chord_nodes or len(chord_nodes) < 2:
        return -1
    u, v = int(chord_nodes[0]), int(chord_nodes[1])
    fr, to = undirected_edge_pairs(graph.edge_index)
    for idx in range(len(fr)):
        a, b = int(fr[idx]), int(to[idx])
        if (a == u and b == v) or (a == v and b == u):
            return int(idx)
    return -1


def chord_edge_to_directed_indices(graph, chord_nodes: list[int]) -> list[int]:
    """Map chord endpoints [u,v] to both directed edge indices in edge_index."""
    if not chord_nodes or len(chord_nodes) < 2:
        return []
    u, v = int(chord_nodes[0]), int(chord_nodes[1])
    ei = graph.edge_index
    result = []
    for idx in range(ei.size(1)):
        s, t = int(ei[0, idx]), int(ei[1, idx])
        if (s == u and t == v) or (s == v and t == u):
            result.append(idx)
    return result


def topk_edge_hit(scores_edge: np.ndarray, target_undirected_idx: int, k: int) -> float:
    """Check if target_undirected_idx is in top-k of scores_edge."""
    if target_undirected_idx < 0:
        return 0.0
    scores_edge = np.array(scores_edge).flatten()
    if scores_edge.size == 0 or float(scores_edge.max()) == 0.0:
        return 0.0
    k_eff = min(int(k), int(scores_edge.size))
    topk = scores_edge.argsort()[::-1][:k_eff]
    return 1.0 if int(target_undirected_idx) in set(int(x) for x in topk) else 0.0


# ============================================================================
# Training and Model Management Functions
# ============================================================================


def train_model(
    model,
    train_loader,
    epochs: int = 100,
    lr: float = 0.01,
    loss_log_file: str | None = None,
    eval_loader=None,
):
    """
    Train model for chord edge dataset - works with EQGC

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
    criterion = (
        nn.BCEWithLogitsLoss()
    )  # Using BCEWithLogitsLoss for binary classification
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
            # Show progress every 100 batches or at the end
            if i % 100 == 0 or i == num_batches - 1:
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
            import json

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


def save_model_checkpoint(
    model: torch.nn.Module, out_dir: Path, filename: str, extra: dict | None = None
):
    """
    Save model state dict and minimal config to disk.

    """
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


def load_model_checkpoint(
    checkpoint_path: str | Path, device
) -> tuple[torch.nn.Module, dict]:
    """
    Load a model from a checkpoint file.

    Args:
        checkpoint_path: Path to the checkpoint file (.pt)
        device: Device to load the model onto

    Returns:
        Tuple of (model, extra_info_dict)
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    print(f"Loading model checkpoint from {checkpoint_path}")
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Handle both checkpoint formats
    if "model_state_dict" in payload:
        # Format from train_and_evaluate_models.py
        state_dict = payload["model_state_dict"]
        model_config = payload.get("model_config", {})
        extra = {
            "n_layers": model_config.get("n_layers", 2),
            "mlp_hidden_dim": model_config.get("mlp_hidden_dim", 16),
            "mlp_n_outputs": model_config.get("mlp_n_outputs", 1),
            "qb_per_node": model_config.get("qb_per_node", 1),
            "quantum_shots": model_config.get("quantum_shots", 500),
            "init_u3": model_config.get("init_u3", False),
        }
        model_class = "EQGCModel"
    else:
        # Original format
        model_class = payload.get("model_class", "EQGCModel")
        state_dict = payload["state_dict"]
        extra = payload.get("extra", {})

    # Infer model configuration from state_dict (prefer explicit shapes if present)
    if model_class == "EQGCModel":
        # Base defaults (may be overridden by checkpoint values)
        n_layers = extra.get("n_layers", 2)
        mlp_hidden_dim = extra.get("mlp_hidden_dim", None)
        mlp_n_outputs = extra.get("mlp_n_outputs", None)
        init_u3 = extra.get("init_u3", False)
        qb_per_node = extra.get("qb_per_node", 1)
        quantum_shots = extra.get("quantum_shots", 2000)

        # Try to infer MLP sizes from state_dict if available to avoid size-mismatch
        try:
            if mlp_hidden_dim is None:
                w0 = state_dict.get("aggregator.mlp.0.weight")
                if w0 is not None:
                    mlp_hidden_dim = int(w0.shape[0])
            if mlp_n_outputs is None:
                w2 = state_dict.get("aggregator.mlp.2.weight")
                if w2 is not None:
                    mlp_n_outputs = int(w2.shape[0])
                # If w2 exists but hidden dim still None, infer from its shape[1]
                if mlp_hidden_dim is None and w2 is not None:
                    mlp_hidden_dim = int(w2.shape[1])
        except Exception:
            # Fallback to safe defaults on any unexpected state_dict layout
            mlp_hidden_dim = mlp_hidden_dim or 16
            mlp_n_outputs = mlp_n_outputs or 1

        # Final defaults if still None
        mlp_hidden_dim = int(mlp_hidden_dim or 16)
        mlp_n_outputs = int(mlp_n_outputs or 1)

        model = EQGCModel(
            n_layers=n_layers,
            qb_per_node=qb_per_node,
            init_u3=init_u3,
            mlp_hidden_dim=mlp_hidden_dim,
            mlp_n_outputs=mlp_n_outputs,
            device=device,
            quantum_shots=quantum_shots,
        ).to(device)
    else:
        raise ValueError(f"Unknown model class: {model_class}")

    model.load_state_dict(state_dict)
    print(f"Successfully loaded {model_class} with extra info: {extra}")

    return model, extra


def run_chord_edge(
    device,
    graphs_dir,
    metrics_dir,
    epochs=40,
    model_checkpoint_path=None,
    max_explanation_samples=10,
    n_surrogates=25,
    l1_lam=1e-7,
    group_lam=1e-2,
    fused_mu=1e-2,
    rescale_scores=False,
    data_dir="chord_data",
    num_remove=1,
    *,
    seed: int | None = None,
    timestamp: str | None = None,
):
    print("\n=== Chord Edge Explanation with EQGC ===")
    # Prepare timestamp and seed for file naming and reproducibility
    ts = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    seed_val = int(seed) if seed is not None else None
    if seed_val is not None:
        # Ensure deterministic behavior for graph generation and torch
        set_reproducibility(seed=seed_val)
        print(f"Using seed: {seed_val}")

    # Load chord datasets from disk
    print(f"Loading chord datasets from {data_dir}...")
    train_data, test_data = load_chord_datasets(data_dir)
    print(f"Successfully loaded dataset with {len(train_data)} train and {len(test_data)} test graphs")

    # Build target lists: for chord graphs, target = chord edge endpoints [u, v]
    train_targets = [get_chord_edge_endpoints(g) for g in train_data]
    test_targets = [get_chord_edge_endpoints(g) for g in test_data]
    all_graphs = train_data + test_data
    max_nodes = max(g.x.size(0) for g in all_graphs)

    # Print dataset details for user visibility
    print(f"Maximum nodes in dataset (Chord Edge): {max_nodes}")
    print(f"Training graphs: {len(train_data)} | Test graphs: {len(test_data)}")
    train_chord_count = sum(1 for g in train_data if int(g.y.item()) == 1)
    train_cycle_count = sum(1 for g in train_data if int(g.y.item()) == 0)
    test_chord_count = sum(1 for g in test_data if int(g.y.item()) == 1)
    test_cycle_count = sum(1 for g in test_data if int(g.y.item()) == 0)
    print(
        f"Training - chord graphs (class=1): {train_chord_count}, cycle graphs (class=0): {train_cycle_count}"
    )
    print(
        f"Test - chord graphs (class=1): {test_chord_count}, cycle graphs (class=0): {test_cycle_count}"
    )
    print(f"Data loaded from: {data_dir}")

    train_loader = DataLoader(train_data, batch_size=1, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=1, shuffle=False)

    # Model setup/load
    if model_checkpoint_path is not None:
        model, checkpoint_extra = load_model_checkpoint(model_checkpoint_path, device)
        print(
            f"Loaded model for Chord Edge (epochs in ckpt: {checkpoint_extra.get('epochs', 'unknown')})"
        )
    else:
        model = EQGCModel(
            n_layers=2,
            qb_per_node=1,
            init_u3=False,
            mlp_hidden_dim=16,  # Match trained model
            mlp_n_outputs=1,
            device=device,
            quantum_shots=500,  # Reduced to avoid OOM
        ).to(device)
        loss_log_file = metrics_dir / "training_loss_chord_edge.json"
        train_model(
            model,
            train_loader,
            epochs=epochs,
            loss_log_file=str(loss_log_file),
            eval_loader=test_loader,
        )
        
        # Plot training loss curve (matching node experiments)
        try:
            import json
            import matplotlib.pyplot as plt
            setup_plotting_style()
            
            with open(loss_log_file, 'r') as f:
                all_train_losses = json.load(f)
            
            fig, ax = plt.subplots(figsize=(20, 12))
            epochs_range = list(range(1, len(all_train_losses) + 1))
            ax.plot(epochs_range, all_train_losses, 'b-', linewidth=4, marker='o', markersize=10, label='Training Loss')
            ax.set_xlabel('Epoch', fontsize=32, fontweight='bold')
            ax.set_ylabel('Loss', fontsize=32, fontweight='bold')
            title_suffix = f', seed={seed_val}' if seed_val is not None else ''
            ax.set_title(f'EQGC Training Loss Curve (Chord Edge{title_suffix})', fontsize=36, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=28)
            
            plt.tight_layout()
            loss_curve_file = graphs_dir.parent / f"eqgc_training_loss_curves_chord_edge_{ts}"
            if seed_val is not None:
                loss_curve_file = graphs_dir.parent / f"eqgc_training_loss_curves_chord_edge_{ts}_seed{seed_val}.png"
            else:
                loss_curve_file = graphs_dir.parent / f"eqgc_training_loss_curves_chord_edge_{ts}.png"
            plt.savefig(loss_curve_file, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"Training loss curve saved to {loss_curve_file}")
        except Exception as e:
            print(f"Warning: Could not plot training loss curve: {e}")
        
        # Save model checkpoint with timestamp and seed if available
        ckpt_name = f"eqgc_model_chord_edge_{ts}"
        if seed_val is not None:
            ckpt_name = f"{ckpt_name}_seed{seed_val}.pt"
        else:
            ckpt_name = f"{ckpt_name}.pt"
        save_model_checkpoint(
            model,
            out_dir=metrics_dir,
            filename=ckpt_name,
            extra={"epochs": epochs, "max_nodes": max_nodes},
        )
        # If the user did not provide a model path, also save a default checkpoint
        # at the repository root named `edeq.pt` so subsequent runs can auto-load it.
        try:
            default_ckpt = Path("./edeq.pt")
            save_model_checkpoint(
                model,
                out_dir=default_ckpt.parent,
                filename=default_ckpt.name,
                extra={"epochs": epochs, "max_nodes": max_nodes},
            )
            print(f"Saved default checkpoint to: {default_ckpt}")
        except Exception as _e:
            print(f"Warning: could not save default checkpoint to ./edeq.pt: {_e}")

    # Evaluate model - basic accuracy
    acc = evaluate_model(model, test_loader)
    print(f"EQGC Model accuracy (Case 2 Edge): {acc:.3f}")

    # Evaluate comprehensive binary classification metrics
    print("\nComputing comprehensive binary classification metrics...")
    binary_metrics = evaluate_binary_metrics(model, test_loader)
    metrics_filename = f"chord_eqgc_binary_metrics_{ts}"
    if seed_val is not None:
        metrics_filename = f"{metrics_filename}_seed{seed_val}"
    save_metrics(binary_metrics, metrics_filename, metrics_dir)

    print(f"\nBinary Classification Metrics:")
    print(f"  Accuracy:       {binary_metrics['accuracy']:.4f}")
    print(f"  Precision:      {binary_metrics['precision']:.4f}")
    print(f"  Recall:         {binary_metrics['recall']:.4f}")
    print(f"  F1 Score:       {binary_metrics['f1']:.4f}")
    print(f"  ROC-AUC:        {binary_metrics['roc_auc']:.4f}")
    print(f"  Avg Precision:  {binary_metrics['avg_precision']:.4f}")
    print(
        f"  RSO50:          {binary_metrics['rso50']:.4f} (margin >= {binary_metrics['min_margin']:.2f})"
    )
    print(f"  Confusion Matrix: {binary_metrics['confusion_matrix']}")

    # Save sample graphs
    # Save sample graphs with timestamp/seed in the prefix for traceability
    case_prefix = f"Chord Edge {ts}" if ts else "Chord Edge"
    if seed_val is not None:
        case_prefix = f"{case_prefix} seed{seed_val}"
    sample_and_save_graphs(
        train_data, test_data, graphs_dir, num_samples=5, case_prefix=case_prefix
    )

    # Explanation methods
    # Note: Edge perturbations always use random edge removal (no perturbation_type parameter)
    # since create_edge_perturbations() only supports random sampling, not random_walk
    
    methods = {
        "QGLIME (HSIC-L1)": QLIMEExplainer(
            model=model,
            surrogate_type="hsic_l1",
            lam=l1_lam,
            n_surrogates=n_surrogates,
            confidence_level=0.9,
        ),
        "QGLIME (HSIC-Group)": QLIMEExplainer(
            model=model,
            surrogate_type="hsic_group",
            lam=group_lam,
            n_surrogates=n_surrogates,
            confidence_level=0.9,
        ),
        "QGLIME (HSIC-Fused)": QLIMEExplainer(
            model=model,
            surrogate_type="hsic_fused",
            lam=group_lam,
            mu=fused_mu,
            n_surrogates=n_surrogates,
            confidence_level=0.9,
        ),
        "StGraphLIME (L1)": StGraphLIME(
            model, regularization="l1", lam=l1_lam
        ),
        "StGraphLIME (Group)": StGraphLIME(
            model, regularization="group", lam=group_lam
        ),
        "StGraphLIME (Fused)": StGraphLIME(
            model,
            regularization="fused",
            lam=group_lam,
            mu=fused_mu,
        ),
    }

    if globals().get("_INCLUDE_LOGISTIC"):

        methods = {"QGLIME (Logistic)": QLIMEExplainer(model=model, surrogate_type="logistic",

                    n_surrogates=n_surrogates, confidence_level=0.9), **methods}

    for _m in methods.values():

        _m.perturbation_type = globals().get("_PERTURBATION", PerturbationType.RANDOM)

    print(f"perturbation: {globals().get('_PERTURBATION', PerturbationType.RANDOM).value} | methods: {list(methods)}")

    print("\nGenerating edge explanations and visualizations...")
    results = {}
    fidelity_summary = {}

    # Since test set now contains ONLY chord graphs (class=1), no filtering needed
    # All test graphs have chord edges to explain
    chord_test_data = test_data
    chord_test_targets = test_targets

    # Limit number of graphs to process based on max_explanation_samples
    graphs_to_process = min(max_explanation_samples, len(chord_test_data))
    chord_test_data_limited = chord_test_data[:graphs_to_process]
    chord_test_targets_limited = chord_test_targets[:graphs_to_process]

    print(f"Explaining {graphs_to_process} chord graphs from test set (limited by max_explanation_samples={max_explanation_samples})...")
    print(f"Note: Test set contains ONLY chord graphs for edge explanation evaluation")

    # Maximum number of graphs to save visualizations for
    # Limited to max_explanation_samples to avoid excessive disk usage
    MAX_VISUALIZATIONS = graphs_to_process  # Save visualizations for all graphs we're processing

    # ============================================================================
    # IMPORTANT: Edge Scores for Chord Edge Detection
    # ============================================================================
    # For chord edge detection, we use EDGE scores directly:
    #
    # - Identifies the chord EDGE from graph.chord_edge attribute
    # - Checks if the chord edge (undirected) is in top-K most important edges
    # - Edge importance rankings come directly from the explainer
    # - Evaluation uses topk_edge_hit() to check undirected edge inclusion
    #
    # FIDELITY: Uses EDGE scores with k=1 (the single chord edge)
    # - Measures how removing/keeping the chord edge affects predictions
    # - Uses compute_fidelity_sparsity_edge() with k=1
    # ============================================================================

    for method_name, explainer in methods.items():
        acc1_scores = []
        acc2_scores = []
        acc3_scores = []
        acc5_scores = []
        acc10_scores = []
        is_qlime = method_name.startswith("QGLIME")

        # Store all explanation results for later visualization
        all_explanations = []
        confidence_results = []

        # Create method-specific subdirectory with timestamp and seed
        method_clean = (
            method_name.replace("(", "")
            .replace(")", "")
            .replace(" ", "_")
            .replace("-", "")
        )
        method_dir_name = f"{method_clean}_{ts}"
        if seed_val is not None:
            method_dir_name = f"{method_dir_name}_seed{seed_val}"
        method_graphs_dir = graphs_dir / method_dir_name
        method_graphs_dir.mkdir(parents=True, exist_ok=True)
        print(f"\nProcessing {method_name}...", flush=True)
        print(f"  Calculating metrics for {graphs_to_process} graphs (max_explanation_samples={max_explanation_samples})...", flush=True)
        print(
            f"  Will save visualizations for first {min(MAX_VISUALIZATIONS, graphs_to_process)} graphs", flush=True
        )
        print(f"  Saving to: {method_graphs_dir}", flush=True)

        # PHASE 1: Calculate metrics for limited number of graphs
        # NOTE: For chord detection, we use edge scores directly:
        # 1. Explain edges to get edge importance scores (undirected)
        # 2. Identify chord edge from graph.chord_edge attribute
        # 3. Map chord edge endpoints to undirected edge index
        # 4. Check if chord edge is in top-K most important edges
        #
        # IMPORTANT: For FIDELITY metrics, we use edge-based fidelity
        # because removing/keeping specific EDGES is the correct perturbation for
        # edge explanation tasks. See compute_fidelity_sparsity_edge() usage below.
        for i, (graph, target_nodes) in enumerate(
            zip(chord_test_data_limited, chord_test_targets_limited)
        ):
            # Get chord edge endpoints [u, v] from graph attribute
            chord_edge_nodes = get_chord_edge_endpoints(graph)
            if not chord_edge_nodes or len(chord_edge_nodes) < 2:
                print(f"Warning: Graph {i} has no valid chord edge, skipping")
                continue

            # Map chord edge to undirected index for evaluation
            chord_u_idx = chord_edge_to_undirected_index(graph, chord_edge_nodes)

            try:
                # Run explainer (edge scores)
                if is_qlime:
                    # QLIME returns detailed results
                    # num_remove=1 (single-edge ablation) avoids the higher-order
                    # confound that breaks chord detection in triangles: removing a
                    # triangle chord together with an adjacent apex edge does NOT
                    # flip the prediction, so num_remove>=2 mis-attributes the
                    # chord's importance to its apex edges. See verify_*.py.
                    explanation_results = explainer.explain_edges(
                        graph, device, num_samples=200, num_remove=num_remove
                    )
                    if (
                        explanation_results is None
                        or "mean_scores" not in explanation_results
                    ):
                        print(
                            f"Warning: QLIME returned invalid results for {method_name} on graph {i}"
                        )
                        continue
                    scores_edge = explanation_results["mean_scores"]

                    # Ensure it's a numpy array
                    if isinstance(scores_edge, dict):
                        scores_edge = np.array(list(scores_edge.values()))
                    elif not isinstance(scores_edge, np.ndarray):
                        scores_edge = np.array(scores_edge)

                    if scores_edge.ndim > 1:
                        scores_edge = scores_edge.flatten()
                else:
                    explanation_results = None
                    # num_remove=1: see note above (triangle-chord confound).
                    scores_edge = explainer.explain_edges(
                        graph, device, num_samples=200, num_remove=num_remove
                    )
                    scores_edge = (
                        scores_edge.cpu().numpy()
                        if hasattr(scores_edge, "cpu")
                        else np.array(scores_edge)
                    )

                # Note: edge_scores are for UNDIRECTED edges (length = n_edges // 2)
                # The conversion to node scores and fidelity calculation handle this properly

                # Convert edge scores to node scores (like StGraphLIME paper)
                scores_node = edge_score2node_score(graph, scores_edge)
                scores_node = (
                    scores_node.cpu().numpy()
                    if hasattr(scores_node, "cpu")
                    else np.array(scores_node)
                )

                # Check if both chord edge nodes are in top-K
                if scores_node.max() == 0.0:
                    acc1 = 0.0
                    acc2 = 0.0
                    acc3 = 0.0
                    acc5 = 0.0
                    acc10 = 0.0
                else:
                    top_nodes1 = scores_node.argsort()[::-1][:1]
                    top_nodes2 = scores_node.argsort()[::-1][:2]
                    top_nodes3 = scores_node.argsort()[::-1][:3]
                    top_nodes5 = scores_node.argsort()[::-1][:5]
                    top_nodes10 = scores_node.argsort()[::-1][:10]

                    # Accuracy: both chord edge nodes in top-K
                    acc1 = float(
                        chord_edge_nodes[0] in top_nodes1 and chord_edge_nodes[1] in top_nodes1
                    )
                    acc2 = float(
                        chord_edge_nodes[0] in top_nodes2 and chord_edge_nodes[1] in top_nodes2
                    )
                    acc3 = float(
                        chord_edge_nodes[0] in top_nodes3 and chord_edge_nodes[1] in top_nodes3
                    )
                    acc5 = float(
                        chord_edge_nodes[0] in top_nodes5 and chord_edge_nodes[1] in top_nodes5
                    )
                    acc10 = float(
                        chord_edge_nodes[0] in top_nodes10
                        and chord_edge_nodes[1] in top_nodes10
                    )

                acc1_scores.append(acc1)
                acc2_scores.append(acc2)
                acc3_scores.append(acc3)
                acc5_scores.append(acc5)
                acc10_scores.append(acc10)

                # Store explanation for potential visualization
                all_explanations.append(
                    {
                        "graph": graph,
                        "target_nodes": target_nodes,
                        "chord_edge_nodes": chord_edge_nodes,
                        "scores_edge": scores_edge,
                        "scores_node": scores_node,
                        "explanation_results": explanation_results,
                    }
                )

                # Save explanation scores and full explainer results per graph so
                # every plot can be exactly recreated from saved numbers.
                try:
                    save_explanation_scores(
                        graph,
                        {"edge_scores": scores_edge, "node_scores": scores_node},
                        explanation_results,
                        method_name,
                        i,
                        target_nodes,
                        metrics_dir,
                    )
                except Exception as e_save:
                    print(
                        f"Warning: Could not save explanation scores for {method_name} on graph {i}: {e_save}"
                    )
                # Compute additional ensemble/confidence metrics per-graph (node-level SII)
                try:
                    if explanation_results and "individual_scores" in explanation_results:
                        indiv = explanation_results["individual_scores"]
                        if isinstance(indiv, list):
                            indiv = np.array(indiv)

                        if isinstance(indiv, np.ndarray) and indiv.ndim == 2:
                            # individual surrogate scores are per-edge; convert each to node-level
                            try:
                                node_indiv = np.stack(
                                    [edge_score2node_score(graph, row) for row in indiv]
                                )
                            except Exception:
                                # Fallback: if mapping fails, skip SII for this graph
                                node_indiv = None

                            if node_indiv is not None and node_indiv.size > 0:
                                # Compute TIP (k=1 and k=3) and IQR on node-level ensemble
                                tip1_node, iqr_node = compute_tip_iqr(node_indiv, 1)
                                tip3_node, _ = compute_tip_iqr(node_indiv, 3)

                                # Compute flip probabilities per-node (node removal mode)
                                try:
                                    fp_node = compute_flip_probabilities(model, graph, trials=20, mode="node")
                                except TypeError:
                                    # Older signature may not accept mode kwarg
                                    fp_node = compute_flip_probabilities(model, graph, trials=20)

                                # Build SII tuple per-node: (TIP_1, TIP_3, IQR, FP)
                                sii = [
                                    (
                                        float(tip1_node[v]),
                                        float(tip3_node[v]),
                                        float(iqr_node[v]),
                                        float(fp_node[v]),
                                    )
                                    for v in range(node_indiv.shape[1])
                                ]

                                sii_payload = {
                                    "graph_index": i,
                                    "method": method_name,
                                    "TIP_1_node": tip1_node.tolist(),
                                    "TIP_3_node": tip3_node.tolist(),
                                    "IQR_node": iqr_node.tolist(),
                                    "FP_node": fp_node.tolist(),
                                    "SII_node": sii,
                                }

                                save_metrics(
                                    sii_payload,
                                    f"chord_graph_{i}_{method_clean}_sii",
                                    metrics_dir,
                                )
                except Exception as e_metrics:
                    print(f"Warning computing per-graph SII for graph {i}, {method_name}: {e_metrics}")

                # Compute and save confidence metrics (consensus, relative_importance, etc.)
                try:
                    if explanation_results is not None:
                        conf_metrics = explainer.compute_confidence_metrics(
                            explanation_results, target_nodes
                        )
                        confidence_results.append(conf_metrics)

                        conf_fname = f"chord_graph_{i}_{method_clean}_confidence"
                        if seed_val is not None:
                            conf_fname = f"{conf_fname}_seed{seed_val}"
                        save_metrics(
                            {"graph_index": i, "method": method_name, **conf_metrics},
                            conf_fname,
                            metrics_dir,
                        )
                except Exception as e_conf:
                    print(f"Warning: Could not compute/save confidence metrics for graph {i}, {method_name}: {e_conf}")
                if (i + 1) % 10 == 0:
                    print(f"    Processed {i + 1}/{graphs_to_process} graphs...", flush=True)

            except Exception as e:
                print(f"Error in {method_name} for graph {i}: {e}")
                import traceback

                traceback.print_exc()
                continue

        print(f"  Completed metric calculation for {len(acc1_scores)} graphs", flush=True)

        # PHASE 2: Save visualizations for first MAX_VISUALIZATIONS graphs
        print(
            f"  Saving visualizations for first {min(MAX_VISUALIZATIONS, len(all_explanations))} graphs...", flush=True
        )
        for i, expl_data in enumerate(all_explanations[:MAX_VISUALIZATIONS]):
            try:
                graph = expl_data["graph"]
                target_nodes = expl_data["target_nodes"]
                chord_edge_nodes = expl_data["chord_edge_nodes"]
                scores_edge = expl_data["scores_edge"]
                scores_node = expl_data["scores_node"]  # Get pre-computed node scores
                explanation_results = expl_data["explanation_results"]

                # Visualization for each graph/method
                filename_base = f"graph_{i}_edge_scores"

                # Save edge-based visualization (colored edges) to method-specific directory
                # For edge visualization, we need to find the chord edge indices
                bridge_edge_idx = []
                if len(chord_edge_nodes) == 2:
                    edge_index_np = graph.edge_index.cpu().numpy()
                    for edge_idx in range(edge_index_np.shape[1]):
                        src, dst = (
                            edge_index_np[0, edge_idx],
                            edge_index_np[1, edge_idx],
                        )
                        if (src == chord_edge_nodes[0] and dst == chord_edge_nodes[1]) or (
                            src == chord_edge_nodes[1] and dst == chord_edge_nodes[0]
                        ):
                            bridge_edge_idx.append(edge_idx)

                save_graph_with_scores(
                    graph,
                    scores_edge,
                    "",
                    filename_base,
                    method_graphs_dir,
                    bridge_edge_idx,
                    rescale_scores,
                )

                # Also save node-based visualization using pre-computed node scores
                # This shows which nodes are important (bridge nodes should be highlighted)
                try:
                    filename_node = f"graph_{i}_node_scores"
                    # Use chord_edge_nodes for highlighting in node visualization
                    save_graph_with_scores(
                        graph,
                        scores_node,  # Use node scores directly
                        "",
                        filename_node,
                        method_graphs_dir,
                        chord_edge_nodes,  # Highlight chord edge nodes
                        rescale_scores,
                        visualize_as_nodes=True,
                    )
                except Exception as e:
                    print(
                        f"Warning: Could not create node-based visualization for graph {i}: {e}"
                    )

                # Save bar plots showing explanation scores in descending order
                # 1. Bar plot for edge scores
                try:
                    filename_edge_bar = f"graph_{i}_edge_scores_bar"
                    plot_edge_scores_bar(
                        scores_edge,
                        graph,
                        filename_edge_bar,
                        method_graphs_dir,
                        bridge_edge_idx,
                        rescale_scores,
                        score_type="edge",
                    )
                except Exception as e:
                    print(f"Warning: Could not create edge bar plot for graph {i}: {e}")

                # 2. Bar plot for node scores (use pre-computed node scores)
                try:
                    filename_node_bar = f"graph_{i}_node_scores_bar"
                    plot_edge_scores_bar(
                        scores_node,  # Use pre-computed node scores
                        graph,
                        filename_node_bar,
                        method_graphs_dir,
                        chord_edge_nodes,  # Highlight chord edge nodes
                        rescale_scores,
                        score_type="node",
                    )
                except Exception as e:
                    print(f"Warning: Could not create node bar plot for graph {i}: {e}")

                # 3. Plot uncertainty metrics if available (TIP, IQR, flip_prob from SII payload)
                try:
                    # Load saved SII metrics for this graph
                    import json
                    method_clean_inner = (
                        method_name.replace("(", "")
                        .replace(")", "")
                        .replace(" ", "_")
                        .replace("-", "")
                    )
                    sii_file = metrics_dir / f"chord_graph_{i}_{method_clean_inner}_sii.json"
                    if sii_file.exists():
                        with open(sii_file, 'r') as f:
                            sii_data = json.load(f)
                        
                        # Create uncertainty plots directory
                        uncertainty_dir = method_graphs_dir / "uncertainty"
                        plot_uncertainty_metrics_per_graph(
                            np.array(sii_data["TIP_1_node"]),
                            np.array(sii_data["IQR_node"]),
                            np.array(sii_data["FP_node"]),
                            i,
                            method_name,
                            uncertainty_dir,
                            chord_edge_nodes
                        )
                except Exception as e:
                    print(f"Warning: Could not create uncertainty plots for graph {i}: {e}")

                # 4. Plot confidence metrics if available
                try:
                    conf_file = metrics_dir / f"chord_graph_{i}_{method_clean_inner}_confidence.json"
                    if conf_file.exists():
                        with open(conf_file, 'r') as f:
                            conf_data = json.load(f)
                        
                        # Remove non-numeric keys
                        conf_metrics = {k: v for k, v in conf_data.items() 
                                      if k not in ['graph_index', 'method']}
                        
                        confidence_dir = method_graphs_dir / "confidence"
                        plot_confidence_metrics_per_graph(
                            conf_metrics,
                            i,
                            method_name,
                            confidence_dir
                        )
                except Exception as e:
                    print(f"Warning: Could not create confidence plots for graph {i}: {e}")

                # 5. Plot probability clouds (for QLIME methods with individual_scores)
                if is_qlime and explanation_results and "individual_scores" in explanation_results:
                    print(f"DEBUG: Starting probability cloud plotting for graph {i}")
                    print(f"DEBUG: is_qlime={is_qlime}, explanation_results keys={list(explanation_results.keys())}")
                    try:
                        # Convert individual edge scores to node scores for each surrogate
                        indiv_edge = explanation_results["individual_scores"]
                        print(f"DEBUG: indiv_edge type={type(indiv_edge)}, shape={indiv_edge.shape if hasattr(indiv_edge, 'shape') else 'N/A'}")
                        if isinstance(indiv_edge, np.ndarray) and indiv_edge.ndim == 2:
                            print(f"DEBUG: Converting {indiv_edge.shape[0]} surrogates to node scores")
                            # Convert each surrogate's edge scores to node scores
                            node_indiv = np.stack(
                                [edge_score2node_score(graph, row) for row in indiv_edge]
                            )
                            print(f"DEBUG: node_indiv shape={node_indiv.shape}")
                            
                            # Create node-level explanation results for probability cloud plotting
                            node_explanation_results = {
                                "individual_scores": node_indiv,
                                "mean_scores": scores_node,
                                "variance": np.var(node_indiv, axis=0),
                                "std_scores": np.std(node_indiv, axis=0),
                                "confidence_bounds": (
                                    np.percentile(node_indiv, 5, axis=0),
                                    np.percentile(node_indiv, 95, axis=0)
                                )
                            }
                            print(f"DEBUG: Calling plot_probability_clouds with node_explanation_results keys={list(node_explanation_results.keys())}")
                            
                            plot_probability_clouds(
                                graph,
                                node_explanation_results,
                                f"{method_name} - Graph {i}",
                                f"{method_clean_inner}_uncertainty_analysis_graph_{i}",
                                method_graphs_dir,
                                chord_edge_nodes,
                                confidence_level=0.9,
                                rescale_scores=rescale_scores
                            )
                            print(f"DEBUG: plot_probability_clouds completed successfully")
                    except Exception as e:
                        print(f"Warning: Could not create probability cloud plots for graph {i}: {e}")
                        import traceback
                        traceback.print_exc()
                else:
                    print(f"DEBUG: Skipping probability clouds - is_qlime={is_qlime}, has explanation_results={explanation_results is not None}, has individual_scores={'individual_scores' in explanation_results if explanation_results else False}")

                # Force matplotlib to save and close all figures immediately
                import matplotlib.pyplot as plt

                plt.close("all")

                # Save explanation scores and data for later analysis
                # Disabled due to disk space constraints
                # try:
                #     save_explanation_scores(
                #         graph,
                #         scores_edge,
                #         explanation_results,
                #         method_name,
                #         i,
                #         bridge_edge_idx,
                #         metrics_dir,
                #     )
                # except Exception as e_save:
                #     print(
                #         f"Warning: Could not save explanation scores for graph {i}: {e_save}"
                #     )

            except Exception as e:
                print(f"Error saving visualization for {method_name} graph {i}: {e}")
                import traceback

                traceback.print_exc()
                continue

        print(
            f"  Completed visualization saving for {min(MAX_VISUALIZATIONS, len(all_explanations))} graphs", flush=True
        )

        # Compute fidelity and sparsity for all explained graphs
        print(f"  Computing fidelity and sparsity metrics...", flush=True)
        fidelity_results = []
        for idx, expl_data in enumerate(all_explanations):
            try:
                graph = expl_data["graph"]
                scores_edge = expl_data["scores_edge"]
                scores_node = expl_data.get("scores_node")

                # For bridge detection, use EDGE-based fidelity (not node-based)
                # The key edge to identify is the bridge edge (k=1)
                # Using edge scores directly is the correct approach
                k_edges = 1  # For bridge graphs, there's exactly 1 critical edge

                # Compute edge-based fidelity/sparsity using edge scores
                fs_metrics = compute_fidelity_sparsity_edge(model, graph, scores_edge, k_edges)

                # Save per-graph fidelity details for reproducibility
                # Normalize chord edge nodes and compute matches robustly
                chord_nodes_raw = expl_data.get("chord_edge_nodes")
                chord_nodes = None
                try:
                    if chord_nodes_raw is not None:
                        chord_nodes = [int(x) for x in chord_nodes_raw]
                except Exception:
                    chord_nodes = None

                per_graph_fid = {
                    "graph_idx": int(idx),
                    "method": method_name,
                    "edge_scores": (scores_edge.tolist() if isinstance(scores_edge, np.ndarray) else scores_edge),
                    "fidelity": fs_metrics,
                    "topk_undirected_edges": fs_metrics.get("topk_undirected_edges"),
                    "chord_edge_nodes": chord_nodes,
                    "matches_chord": False,
                    "fidelity_type": "edge_based",
                    "k": k_edges,
                }

                # Determine whether selected top-k undirected edges correspond to the chord
                try:
                    topk = fs_metrics.get("topk_undirected_edges", [])
                    if chord_nodes and len(topk) > 0:
                        cset = set(chord_nodes)
                        def _norm_edge(e):
                            try:
                                return set(int(x) for x in e)
                            except Exception:
                                return set()

                        per_graph_fid["matches_chord"] = any(_norm_edge(e) == cset for e in topk)
                except Exception:
                    pass
                detailed_fname = f"{method_clean}_graph_{idx}_edge_fidelity"
                if seed_val is not None:
                    detailed_fname = f"{detailed_fname}_seed{seed_val}"
                save_metrics(per_graph_fid, detailed_fname, metrics_dir)

                fidelity_results.append(fs_metrics)
            except Exception as e:
                print(f"    Warning: Could not compute fidelity/sparsity for graph {idx}: {e}")
                continue

        # Aggregate and save fidelity/sparsity metrics
        if fidelity_results:
            avg_fid_plus = np.mean([r["fidelity_plus"] for r in fidelity_results])
            avg_fid_minus = np.mean([r["fidelity_minus"] for r in fidelity_results])
            avg_sparsity = np.mean([r["sparsity"] for r in fidelity_results])
            std_fid_plus = np.std([r["fidelity_plus"] for r in fidelity_results])
            std_fid_minus = np.std([r["fidelity_minus"] for r in fidelity_results])
            std_sparsity = np.std([r["sparsity"] for r in fidelity_results])

            fidelity_summary[method_name] = {
                "fidelity_plus_mean": float(avg_fid_plus),
                "fidelity_plus_std": float(std_fid_plus),
                "fidelity_minus_mean": float(avg_fid_minus),
                "fidelity_minus_std": float(std_fid_minus),
                "sparsity_mean": float(avg_sparsity),
                "sparsity_std": float(std_sparsity),
                "n_graphs": len(fidelity_results),
                "fidelity_type": "edge_based",  # Document the fidelity type used
                "k": k_edges,  # Document k value used
            }

            # Save detailed per-graph fidelity results
            detailed_fid_name = f"{method_clean}_edge_fidelity_detailed_{ts}"
            if seed_val is not None:
                detailed_fid_name = f"{detailed_fid_name}_seed{seed_val}"
            save_metrics(
                {
                    "per_graph_results": fidelity_results,
                    "summary": fidelity_summary[method_name],
                    "note": "Edge-based fidelity for bridge detection task",
                },
                detailed_fid_name,
                metrics_dir,
            )

            print(f"  Edge-based Fidelity & Sparsity (n={len(fidelity_results)}, k={k_edges}):")
            print(f"    Fidelity+:  {avg_fid_plus:.4f} ± {std_fid_plus:.4f} (higher is better)")
            print(f"    Fidelity-:  {avg_fid_minus:.4f} ± {std_fid_minus:.4f} (lower is better)")
            print(f"    Sparsity:   {avg_sparsity:.4f} ± {std_sparsity:.4f} (higher is better)")

        # Aggregate and save confidence metrics for this method (if any)
        if confidence_results:
            # Determine numeric keys and compute means/stds where possible
            import math

            agg = {}
            # Collect keys from first entry
            keys = list(confidence_results[0].keys())
            for k in keys:
                vals = [cr.get(k) for cr in confidence_results if cr.get(k) is not None]
                # Keep only numeric vals
                numeric = [v for v in vals if isinstance(v, (int, float, np.floating, np.integer)) and not (isinstance(v, float) and math.isnan(v))]
                if numeric:
                    agg[f"{k}_mean"] = float(np.mean(numeric))
                    agg[f"{k}_std"] = float(np.std(numeric))
                else:
                    # For non-numeric or missing values, store None or first value
                    first_vals = [cr.get(k) for cr in confidence_results]
                    agg[k] = first_vals[0] if first_vals else None

            conf_summary_name = f"{method_clean}_confidence_summary_{ts}"
            if seed_val is not None:
                conf_summary_name = f"{conf_summary_name}_seed{seed_val}"
            save_metrics(agg, conf_summary_name, metrics_dir)

        # For QLIME methods, compute TIP, IQR, and plot histograms
        if is_qlime and all_explanations:
            print(f"  Computing QLIME ensemble metrics (TIP, IQR)...")
            all_individual_scores = []
            all_tips = []
            all_iqrs = []

            for idx, expl_data in enumerate(all_explanations):
                try:
                    explanation_results = expl_data["explanation_results"]
                    if (
                        explanation_results
                        and "individual_scores" in explanation_results
                    ):
                        individual_scores = explanation_results["individual_scores"]

                        # individual_scores should be (n_surrogates, n_edges)
                        if (
                            isinstance(individual_scores, np.ndarray)
                            and individual_scores.ndim == 2
                        ):
                            n_edges = individual_scores.shape[1]
                            k = min(5, n_edges)

                            # Compute TIP and IQR for this graph
                            tip, iqr = compute_tip_iqr(individual_scores, k)
                            all_tips.append(tip)
                            all_iqrs.append(iqr)

                            # Store for histogram plotting
                            if idx < 3:  # Only store first 3 for plotting
                                all_individual_scores.append((idx, individual_scores))
                except Exception as e:
                    print(
                        f"    Warning: Could not compute TIP/IQR for graph {idx}: {e}"
                    )
                    continue

            # Aggregate TIP/IQR statistics
            if all_tips:
                # Compute statistics across all graphs
                all_tips_flat = np.concatenate(all_tips)
                all_iqrs_flat = np.concatenate(all_iqrs)

                tip_iqr_metrics = {
                    "tip_mean": float(all_tips_flat.mean()),
                    "tip_std": float(all_tips_flat.std()),
                    "tip_median": float(np.median(all_tips_flat)),
                    "tip_min": float(all_tips_flat.min()),
                    "tip_max": float(all_tips_flat.max()),
                    "iqr_mean": float(all_iqrs_flat.mean()),
                    "iqr_std": float(all_iqrs_flat.std()),
                    "iqr_median": float(np.median(all_iqrs_flat)),
                    "iqr_min": float(all_iqrs_flat.min()),
                    "iqr_max": float(all_iqrs_flat.max()),
                    "n_graphs": len(all_tips),
                    "n_edges_total": len(all_tips_flat),
                }

                # Save TIP/IQR metrics
                tip_iqr_name = f"{method_clean}_tip_iqr_{ts}"
                if seed_val is not None:
                    tip_iqr_name = f"{tip_iqr_name}_seed{seed_val}"
                save_metrics(tip_iqr_metrics, tip_iqr_name, metrics_dir)

                print(f"  TIP (Top-{k} Inclusion Probability):")
                print(
                    f"    Mean:   {tip_iqr_metrics['tip_mean']:.4f} ± {tip_iqr_metrics['tip_std']:.4f}"
                )
                print(f"    Median: {tip_iqr_metrics['tip_median']:.4f}")
                print(
                    f"    Range:  [{tip_iqr_metrics['tip_min']:.4f}, {tip_iqr_metrics['tip_max']:.4f}]"
                )
                print(f"  IQR (Interquartile Range):")
                print(
                    f"    Mean:   {tip_iqr_metrics['iqr_mean']:.4f} ± {tip_iqr_metrics['iqr_std']:.4f}"
                )
                print(f"    Median: {tip_iqr_metrics['iqr_median']:.4f}")
                print(
                    f"    Range:  [{tip_iqr_metrics['iqr_min']:.4f}, {tip_iqr_metrics['iqr_max']:.4f}]"
                )

            # Plot histograms for first few graphs
            if all_individual_scores:
                print(f"  Generating ensemble score histograms...")
                hist_dir = method_graphs_dir / "histograms"
                for graph_idx, individual_scores in all_individual_scores:
                    try:
                        plot_edge_histograms(
                            individual_scores,
                            hist_dir,
                            f"{method_clean}_graph{graph_idx}",
                        )
                    except Exception as e:
                        print(
                            f"    Warning: Could not plot histograms for graph {graph_idx}: {e}"
                        )
        
        # Generate summary uncertainty plots across all graphs
        print(f"  Generating uncertainty summary plots...")
        try:
            # Collect all TIP/IQR/flip_prob data from saved SII files
            all_tip_scores = []
            all_iqr_scores = []
            all_flip_probs = []
            
            import json
            for idx in range(min(graphs_to_process, len(all_explanations))):
                try:
                    sii_file = metrics_dir / f"chord_graph_{idx}_{method_clean}_sii.json"
                    if sii_file.exists():
                        with open(sii_file, 'r') as f:
                            sii_data = json.load(f)
                        all_tip_scores.append(np.array(sii_data["TIP_1_node"]))
                        all_iqr_scores.append(np.array(sii_data["IQR_node"]))
                        all_flip_probs.append(np.array(sii_data["FP_node"]))
                except Exception as e:
                    print(f"    Warning: Could not load SII data for graph {idx}: {e}")
                    continue
            
            if all_tip_scores:
                summary_dir = method_graphs_dir / "summary"
                plot_uncertainty_summary_across_graphs(
                    all_tip_scores,
                    all_iqr_scores,
                    all_flip_probs,
                    method_name,
                    summary_dir
                )
                print(f"    Saved uncertainty summary plots to {summary_dir}")
        except Exception as e:
            print(f"  Warning: Could not create uncertainty summary plots: {e}")
            import traceback
            traceback.print_exc()

        # Record metrics - exact counts and percentages
        if acc2_scores:
            total_graphs = len(acc1_scores)
            top1_count = int(sum(acc1_scores))
            top2_count = int(sum(acc2_scores))
            top3_count = int(sum(acc3_scores))
            top5_count = int(sum(acc5_scores))
            top10_count = int(sum(acc10_scores))

            results[method_name] = {
                "top1": float(np.mean(acc1_scores)),
                "top1_std": float(np.std(acc1_scores)),
                "top1_count": top1_count,
                "top1_total": total_graphs,
                "top2": float(np.mean(acc2_scores)),
                "top2_std": float(np.std(acc2_scores)),
                "top2_count": top2_count,
                "top2_total": total_graphs,
                "top3": float(np.mean(acc3_scores)),
                "top3_std": float(np.std(acc3_scores)),
                "top3_count": top3_count,
                "top3_total": total_graphs,
                "top5": float(np.mean(acc5_scores)),
                "top5_std": float(np.std(acc5_scores)),
                "top5_count": top5_count,
                "top5_total": total_graphs,
                "top10": float(np.mean(acc10_scores)),
                "top10_std": float(np.std(acc10_scores)),
                "top10_count": top10_count,
                "top10_total": total_graphs,
            }
            print(f"{method_name} Accuracy Results:")
            print(
                f"  Top-1: {top1_count}/{total_graphs} = {results[method_name]['top1']:.1%}"
            )
            print(
                f"  Top-2: {top2_count}/{total_graphs} = {results[method_name]['top2']:.1%}"
            )
            print(
                f"  Top-3: {top3_count}/{total_graphs} = {results[method_name]['top3']:.1%}"
            )
            print(
                f"  Top-5: {top5_count}/{total_graphs} = {results[method_name]['top5']:.1%}"
            )
            print(
                f"  Top-10: {top10_count}/{total_graphs} = {results[method_name]['top10']:.1%}"
            )
        else:
            print(f"Warning: No valid scores for {method_name}")

    # =================================================================
    # Random Baseline - treat as full method with all visualizations
    # =================================================================
    print("\nProcessing Random (Baseline)...", flush=True)
    method_name = "Random"
    method_dir_name = f"Random_{ts}"
    if seed_val is not None:
        method_dir_name = f"{method_dir_name}_seed{seed_val}"
    method_graphs_dir = graphs_dir / method_dir_name
    method_graphs_dir.mkdir(parents=True, exist_ok=True)
    print(f"  Saving to: {method_graphs_dir}", flush=True)

    acc1_scores = []
    acc2_scores = []
    acc3_scores = []
    acc5_scores = []
    acc10_scores = []
    all_random_explanations = []  # Store for fidelity computation
    
    for i, (graph, chord_edge_nodes) in enumerate(zip(chord_test_data_limited, chord_test_targets_limited)):
        try:
            # Generate random edge scores
            scores_edge = random_explainer(graph, "edges")
            
            # Convert to node scores for top-K accuracy
            scores_node = edge_score2node_score(graph, scores_edge)
            
            # Compute top-K accuracy metrics
            acc1 = top_k_accuracy(scores_node, chord_edge_nodes, 1)
            acc2 = top_k_accuracy(scores_node, chord_edge_nodes, 2)
            acc3 = top_k_accuracy(scores_node, chord_edge_nodes, 3)
            acc5 = top_k_accuracy(scores_node, chord_edge_nodes, 5)
            acc10 = top_k_accuracy(scores_node, chord_edge_nodes, 10)
            
            acc1_scores.append(acc1)
            acc2_scores.append(acc2)
            acc3_scores.append(acc3)
            acc5_scores.append(acc5)
            acc10_scores.append(acc10)
            
            # Store explanation data for fidelity computation
            all_random_explanations.append({
                "graph": graph,
                "scores_edge": scores_edge,
                "scores_node": scores_node,
                "chord_nodes": chord_edge_nodes,
            })
            
            # Save visualizations for first MAX_VISUALIZATIONS graphs
            if i < MAX_VISUALIZATIONS:
                # Edge scores bar chart
                plot_edge_scores_bar(
                    graph,
                    scores_edge,
                    f"Random_edge_scores_graph_{i}",
                    method_graphs_dir,
                    chord_edge_nodes,
                    rescale_scores=rescale_scores,
                )
                
                # Node scores heatmap
                save_graph_with_scores(
                    graph,
                    scores_node,
                    "",
                    f"Random_node_scores_graph_{i}",
                    method_graphs_dir,
                    chord_edge_nodes,
                    rescale_scores,
                )
                
                # Save explanation scores for reproducibility
                save_explanation_scores(
                    graph,
                    scores_edge,
                    None,  # No detailed results for random
                    "Random",
                    i,
                    chord_edge_nodes,
                    metrics_dir,
                )
        except Exception as e:
            print(f"Error processing Random baseline for graph {i}: {e}")
            import traceback
            traceback.print_exc()
    
    # Compute fidelity and sparsity for Random baseline
    print(f"  Computing fidelity and sparsity metrics for Random...", flush=True)
    random_fidelity_results = []
    for i, (graph, chord_edge_nodes) in enumerate(zip(chord_test_data_limited, chord_test_targets_limited)):
        try:
            # Get the saved scores from all_random_explanations
            scores_edge = all_random_explanations[i]["scores_edge"]
            k_edges = 1  # For chord graphs, there's exactly 1 critical edge
            
            # Compute edge-based fidelity/sparsity
            fs_metrics = compute_fidelity_sparsity_edge(model, graph, scores_edge, k_edges)
            
            # Save per-graph fidelity details
            chord_nodes = [int(x) for x in chord_edge_nodes] if chord_edge_nodes is not None else None
            per_graph_fid = {
                "graph_idx": int(i),
                "method": "Random",
                "edge_scores": (scores_edge.tolist() if isinstance(scores_edge, np.ndarray) else scores_edge),
                "fidelity": fs_metrics,
                "topk_undirected_edges": fs_metrics.get("topk_undirected_edges"),
                "chord_nodes": chord_nodes,
                "matches_chord": False,
                "fidelity_type": "edge_based",
                "k": k_edges,
            }
            
            # Determine whether selected top-k undirected edges correspond to the chord
            try:
                topk = fs_metrics.get("topk_undirected_edges", [])
                if chord_nodes and len(topk) > 0:
                    cset = set(chord_nodes)
                    def _norm_edge(e):
                        try:
                            return set(int(x) for x in e)
                        except Exception:
                            return set()
                    per_graph_fid["matches_chord"] = any(_norm_edge(e) == cset for e in topk)
            except Exception:
                pass
            
            detailed_fname = f"Random_graph_{i}_edge_fidelity"
            if seed_val is not None:
                detailed_fname = f"{detailed_fname}_seed{seed_val}"
            save_metrics(per_graph_fid, detailed_fname, metrics_dir)
            
            random_fidelity_results.append(fs_metrics)
        except Exception as e:
            print(f"    Warning: Could not compute fidelity/sparsity for Random graph {i}: {e}")
            continue
    
    # Record Random baseline metrics
    if acc2_scores:
        total_graphs = len(acc1_scores)
        top1_count = int(sum(acc1_scores))
        top2_count = int(sum(acc2_scores))
        top3_count = int(sum(acc3_scores))
        top5_count = int(sum(acc5_scores))
        top10_count = int(sum(acc10_scores))
        
        results["Random"] = {
            "top1": float(np.mean(acc1_scores)),
            "top1_std": float(np.std(acc1_scores)),
            "top1_count": top1_count,
            "top1_total": total_graphs,
            "top2": float(np.mean(acc2_scores)),
            "top2_std": float(np.std(acc2_scores)),
            "top2_count": top2_count,
            "top2_total": total_graphs,
            "top3": float(np.mean(acc3_scores)),
            "top3_std": float(np.std(acc3_scores)),
            "top3_count": top3_count,
            "top3_total": total_graphs,
            "top5": float(np.mean(acc5_scores)),
            "top5_std": float(np.std(acc5_scores)),
            "top5_count": top5_count,
            "top5_total": total_graphs,
            "top10": float(np.mean(acc10_scores)),
            "top10_std": float(np.std(acc10_scores)),
            "top10_count": top10_count,
            "top10_total": total_graphs,
        }
        print(f"Random Accuracy Results:")
        print(f"  Top-1: {top1_count}/{total_graphs} = {results['Random']['top1']:.1%}")
        print(f"  Top-2: {top2_count}/{total_graphs} = {results['Random']['top2']:.1%}")
        print(f"  Top-3: {top3_count}/{total_graphs} = {results['Random']['top3']:.1%}")
        print(f"  Top-5: {top5_count}/{total_graphs} = {results['Random']['top5']:.1%}")
        print(f"  Top-10: {top10_count}/{total_graphs} = {results['Random']['top10']:.1%}")
        
        # Add fidelity/sparsity metrics to Random results
        if random_fidelity_results:
            avg_fid_plus = np.mean([r["fidelity_plus"] for r in random_fidelity_results])
            avg_fid_minus = np.mean([r["fidelity_minus"] for r in random_fidelity_results])
            avg_sparsity = np.mean([r["sparsity"] for r in random_fidelity_results])
            std_fid_plus = np.std([r["fidelity_plus"] for r in random_fidelity_results])
            std_fid_minus = np.std([r["fidelity_minus"] for r in random_fidelity_results])
            std_sparsity = np.std([r["sparsity"] for r in random_fidelity_results])
            
            fidelity_summary["Random"] = {
                "fidelity_plus_mean": float(avg_fid_plus),
                "fidelity_plus_std": float(std_fid_plus),
                "fidelity_minus_mean": float(avg_fid_minus),
                "fidelity_minus_std": float(std_fid_minus),
                "sparsity_mean": float(avg_sparsity),
                "sparsity_std": float(std_sparsity),
                "n_graphs": len(random_fidelity_results),
                "fidelity_type": "edge_based",
                "k": 1,
            }
            
            print(f"Random Fidelity/Sparsity Results:")
            print(f"  Fidelity+: {avg_fid_plus:.4f} ± {std_fid_plus:.4f}")
            print(f"  Fidelity-: {avg_fid_minus:.4f} ± {std_fid_minus:.4f}")
            print(f"  Sparsity: {avg_sparsity:.4f} ± {std_sparsity:.4f}")
            
            # Save detailed per-graph fidelity results
            detailed_fid_name = f"Random_edge_fidelity_detailed_{ts}"
            if seed_val is not None:
                detailed_fid_name = f"{detailed_fid_name}_seed{seed_val}"
            save_metrics(
                {
                    "per_graph_results": random_fidelity_results,
                    "summary": fidelity_summary["Random"],
                    "method": "Random",
                },
                detailed_fid_name,
                metrics_dir,
            )
    
    # Save accuracy/results with timestamp and seed in filename
    acc_name = f"chord_eqgc_edge_accuracy_results_{ts}"
    if seed_val is not None:
        acc_name = f"{acc_name}_seed{seed_val}"
    save_metrics(results, acc_name, metrics_dir)

    # Save fidelity summary if we have it
    if fidelity_summary:
        fid_name = f"chord_eqgc_edge_fidelity_summary_{ts}"
        if seed_val is not None:
            fid_name = f"{fid_name}_seed{seed_val}"
        save_metrics(
            {
                "methods": fidelity_summary,
                "fidelity_type": "edge_based",
                "description": "Edge-based fidelity for bridge edge detection. Fidelity+ measures prediction drop when removing top-k edges (higher=better). Fidelity- measures prediction drop when keeping only top-k edges (lower=better).",
            },
            fid_name,
            metrics_dir,
        )


    # Compute quantum flip probabilities for test graphs
    print("\nComputing quantum flip probabilities for edge perturbations...")
    flip_probs_all = []
    # Respect both max_explanation_samples and internal limit
    flip_prob_limit = min(10, graphs_to_process)  # Limit to first 10 graphs or max_explanation_samples

    for i, graph in enumerate(chord_test_data_limited[:flip_prob_limit]):
        try:
            fp = compute_flip_probabilities(model, graph, trials=20)
            flip_probs_all.append(
                {
                    "graph_idx": i,
                    "flip_probabilities": fp.tolist(),
                    "mean_fp": float(fp.mean()),
                    "std_fp": float(fp.std()),
                    "max_fp": float(fp.max()),
                    "min_fp": float(fp.min()),
                    "n_edges": len(fp),
                }
            )

            if i == 0:
                # Save first graph as example
                print(f"  Graph 0 flip probabilities:")
                print(f"    Mean: {fp.mean():.4f} ± {fp.std():.4f}")
                print(f"    Max:  {fp.max():.4f}")
                print(f"    Min:  {fp.min():.4f}")

        except Exception as e:
            print(f"  Warning: Could not compute flip probabilities for graph {i}: {e}")
            continue

    # Save aggregated flip probability statistics
    if flip_probs_all:
        all_means = [r["mean_fp"] for r in flip_probs_all]
        all_maxs = [r["max_fp"] for r in flip_probs_all]

        flip_prob_summary = {
            "per_graph_results": flip_probs_all,
            "aggregate_mean": float(np.mean(all_means)),
            "aggregate_std": float(np.std(all_means)),
            "aggregate_max": float(np.max(all_maxs)),
            "n_graphs": len(flip_probs_all),
            "trials_per_edge": 20,
        }

        fp_name = f"chord_eqgc_flip_probabilities_{ts}"
        if seed_val is not None:
            fp_name = f"{fp_name}_seed{seed_val}"
        save_metrics(flip_prob_summary, fp_name, metrics_dir)

        print(f"\nFlip Probability Summary (n={len(flip_probs_all)} graphs):")
        print(
            f"  Mean across graphs: {flip_prob_summary['aggregate_mean']:.4f} ± {flip_prob_summary['aggregate_std']:.4f}"
        )
        print(f"  Maximum observed:   {flip_prob_summary['aggregate_max']:.4f}")

    # Save dataset statistics (mirrors run_eqgc.py behavior)
    dataset_stats = {
        "train_data_size": len(train_data),
        "test_data_size": len(test_data),
        "train_chord_count": int(train_chord_count),
        "train_cycle_count": int(train_cycle_count),
        "test_chord_count": int(test_chord_count),
        "test_cycle_count": int(test_cycle_count),
        "max_nodes": int(max_nodes),
        "epochs": int(epochs),
        "model_type": "EQGC",
    }
    ds_name = f"chord_eqgc_dataset_statistics_{ts}"
    if seed_val is not None:
        ds_name = f"{ds_name}_seed{seed_val}"
    save_metrics(dataset_stats, ds_name, metrics_dir)

    # Save a combined payload for experiment reproducibility
    combined_payload = {
        "results": results,
        "dataset_stats": dataset_stats,
        "experiment_config": {
            "epochs": int(epochs),
            "device": str(device),
            "n_surrogates": int(n_surrogates),
            "group_lam": float(group_lam),
            "fused_mu": float(fused_mu),
            "rescale_scores": bool(rescale_scores),
            "num_remove": int(num_remove),
        },
    }
    combined_name = f"chord_combined_experimental_results_{ts}"
    if seed_val is not None:
        combined_name = f"{combined_name}_seed{seed_val}"
    save_metrics(combined_payload, combined_name, metrics_dir)

    # Save graph data summary so plotting code can be reproduced later
    try:
        # include timestamp/seed in case name so saved files are unique
        case_name_for_save = f"Chord Edge {ts}"
        if seed_val is not None:
            case_name_for_save = f"{case_name_for_save} seed{seed_val}"
        save_graph_data_summary(
            test_data, test_targets, metrics_dir, case_name_for_save
        )
    except Exception as e:
        print(f"Warning: failed to save graph data summary: {e}")

    # Create method comparison plots
    print("\n" + "=" * 80)
    print("Creating method comparison plots...")
    print("=" * 80)
    try:
        comparison_filename = f"chord_edge_method_comparison_{ts}"
        if seed_val is not None:
            comparison_filename = f"{comparison_filename}_seed{seed_val}"
        # Save comparison plots in the same directory as graphs
        create_method_comparison_plot(results, graphs_dir.parent, comparison_filename)
    except Exception as e:
        print(f"Warning: Could not create comparison plots: {e}")
        import traceback

        traceback.print_exc()

    # Create summary accuracy plots (matching node experiments)
    print("\nCreating summary accuracy plots...")
    try:
        summary_plots_dir = graphs_dir.parent / "summary_plots"
        summary_plots_dir.mkdir(parents=True, exist_ok=True)
        
        import matplotlib.pyplot as plt
        setup_plotting_style()
        
        # Extract all accuracy metrics
        methods = list(results.keys())
        top1_accs = [results[m].get("top1", 0) for m in methods]
        top2_accs = [results[m].get("top2", 0) for m in methods]
        top3_accs = [results[m].get("top3", 0) for m in methods]
        top5_accs = [results[m].get("top5", 0) for m in methods]
        
        # Assign colors
        colors = []
        for method in methods:
            if "StGraphLIME" in method:
                colors.append("steelblue")
            elif "QGLIME (Logistic)" in method:
                colors.append("orange")
            elif "QGLIME (HSIC-L1)" in method or "HSIC-L1" in method:
                colors.append("darkorange")
            elif "QGLIME (HSIC-Group)" in method or "HSIC-Group" in method:
                colors.append("orangered")
            elif "QGLIME (HSIC-Fused)" in method or "HSIC-Fused" in method:
                colors.append("coral")
            else:
                colors.append("gray")
        
        # Plot 1: Top-1 Accuracy
        fig, ax = plt.subplots(figsize=(max(10, len(methods) * 0.8), 6))
        x_pos = np.arange(len(methods))
        bars = ax.bar(x_pos, top1_accs, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
        ax.set_ylabel('Top-1 Accuracy (Both Chord Edge Nodes)', fontsize=14, fontweight='bold')
        ax.set_xlabel('Method', fontsize=14, fontweight='bold')
        ax.set_title(f'Chord Edge: Top-1 Accuracy Comparison', fontsize=16, fontweight='bold')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(methods, rotation=45, ha='right', fontsize=11)
        ax.set_ylim(0, 1.0)
        ax.grid(axis='y', alpha=0.3)
        
        for bar, acc in zip(bars, top1_accs):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2.0, height + 0.02,
                   f'{acc:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(summary_plots_dir / f"chord_edge_top1_{ts}_seed{seed_val}.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # Plot 2: Top-2 Accuracy
        fig, ax = plt.subplots(figsize=(max(10, len(methods) * 0.8), 6))
        bars = ax.bar(x_pos, top2_accs, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
        ax.set_ylabel('Top-2 Accuracy (Both Chord Edge Nodes)', fontsize=14, fontweight='bold')
        ax.set_xlabel('Method', fontsize=14, fontweight='bold')
        ax.set_title(f'Chord Edge: Top-2 Accuracy Comparison', fontsize=16, fontweight='bold')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(methods, rotation=45, ha='right', fontsize=11)
        ax.set_ylim(0, 1.0)
        ax.grid(axis='y', alpha=0.3)
        
        for bar, acc in zip(bars, top2_accs):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2.0, height + 0.02,
                   f'{acc:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(summary_plots_dir / f"chord_edge_top2_{ts}_seed{seed_val}.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # Plot 3: Top-3 Accuracy
        fig, ax = plt.subplots(figsize=(max(10, len(methods) * 0.8), 6))
        bars = ax.bar(x_pos, top3_accs, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
        ax.set_ylabel('Top-3 Accuracy (Both Chord Edge Nodes)', fontsize=14, fontweight='bold')
        ax.set_xlabel('Method', fontsize=14, fontweight='bold')
        ax.set_title(f'Chord Edge: Top-3 Accuracy Comparison', fontsize=16, fontweight='bold')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(methods, rotation=45, ha='right', fontsize=11)
        ax.set_ylim(0, 1.0)
        ax.grid(axis='y', alpha=0.3)
        
        for bar, acc in zip(bars, top3_accs):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2.0, height + 0.02,
                   f'{acc:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(summary_plots_dir / f"chord_edge_top3_{ts}_seed{seed_val}.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # Plot 4: Top-5 Accuracy
        fig, ax = plt.subplots(figsize=(max(10, len(methods) * 0.8), 6))
        bars = ax.bar(x_pos, top5_accs, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
        ax.set_ylabel('Top-5 Accuracy (Both Chord Edge Nodes)', fontsize=14, fontweight='bold')
        ax.set_xlabel('Method', fontsize=14, fontweight='bold')
        ax.set_title(f'Chord Edge: Top-5 Accuracy Comparison', fontsize=16, fontweight='bold')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(methods, rotation=45, ha='right', fontsize=11)
        ax.set_ylim(0, 1.0)
        ax.grid(axis='y', alpha=0.3)
        
        for bar, acc in zip(bars, top5_accs):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2.0, height + 0.02,
                   f'{acc:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(summary_plots_dir / f"chord_edge_top5_{ts}_seed{seed_val}.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # Plot 5: Comprehensive comparison (all metrics)
        fig, ax = plt.subplots(figsize=(max(12, len(methods) * 1.2), 7))
        x_pos = np.arange(len(methods))
        width = 0.2
        
        bars1 = ax.bar(x_pos - 1.5*width, top1_accs, width, label='Top-1', color='skyblue', alpha=0.9, edgecolor='black')
        bars2 = ax.bar(x_pos - 0.5*width, top2_accs, width, label='Top-2', color='lightcoral', alpha=0.9, edgecolor='black')
        bars3 = ax.bar(x_pos + 0.5*width, top3_accs, width, label='Top-3', color='lightgreen', alpha=0.9, edgecolor='black')
        bars4 = ax.bar(x_pos + 1.5*width, top5_accs, width, label='Top-5', color='gold', alpha=0.9, edgecolor='black')
        
        ax.set_ylabel('Accuracy', fontsize=14, fontweight='bold')
        ax.set_xlabel('Method', fontsize=14, fontweight='bold')
        ax.set_title(f'Chord Edge: Comprehensive Accuracy Comparison', fontsize=16, fontweight='bold')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(methods, rotation=45, ha='right', fontsize=11)
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=12, loc='upper left')
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(summary_plots_dir / f"chord_edge_accuracy_{ts}_seed{seed_val}.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Summary plots saved to {summary_plots_dir}")
        
    except Exception as e:
        print(f"Warning: Could not create summary plots: {e}")
        import traceback
        traceback.print_exc()

    print("\n=== Chord Edge Explanation Completed ===")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EQGC Chord Edge Explanation")
    parser.add_argument(
        "--epochs", type=int, default=40, help="Number of training epochs"
    )
    parser.add_argument("--seed", type=int, default=46, help="Random seed")
    parser.add_argument("--perturbation", default="random", choices=["random", "independent"],
                        help="random = remove exactly num_remove edges (paper); independent = "
                             "each edge removed w.p. num_remove/n_edges (same expected count; "
                             "the experimental protocol)")
    parser.add_argument("--include_logistic", action="store_true",
                        help="also run QGLIME (Logistic) (surrogate-linearity ablation)")
    parser.add_argument(
        "--n_surrogates",
        type=int,
        default=25,
        help="Number of surrogate models for QLIME explanations",
    )
    parser.add_argument(
        "--l1_lam", type=float, default=1e-7, help="Lambda for L1 lasso"
    )
    parser.add_argument(
        "--group_lam", type=float, default=1e-2, help="Lambda for group/fused lasso"
    )
    parser.add_argument(
        "--fused_mu", type=float, default=1e-2, help="Mu for fused lasso"
    )
    parser.add_argument("--device", type=str, default="cuda:0", help="Device to use")
    parser.add_argument(
        "--model_path",
        type=str,
        default=str(Path(__file__).resolve().parents[2] / "scripts/edge/chord/chord_results_20260103_202718_seed49/chord_model_20260103_202718_seed49.pt"),
        help="Path to a saved chord model checkpoint. If not provided, will train a new one.",
    )
    # Note: Edge perturbations always use random edge removal
    # (no --perturbation option since create_edge_perturbations() only supports random)
    parser.add_argument("--max_explanation_samples", type=int, default=10)
    parser.add_argument(
        "--num_remove",
        type=int,
        default=1,
        help="Edges removed per perturbation sample. Default 1 (single-edge "
        "ablation) to avoid the triangle-chord confound that breaks chord "
        "detection at num_remove>=2.",
    )
    parser.add_argument("--rescale_scores", action="store_true")
    parser.add_argument(
        "--data_dir",
        type=str,
        default=str(Path(__file__).resolve().parents[2] / "scripts/edge/chord/chord_data"),
        help="Directory containing chord_train_dataset.pt and chord_test_dataset.pt",
    )
    args = parser.parse_args()
    globals()["_PERTURBATION"] = (PerturbationType.INDEPENDENT if args.perturbation == "independent"
                                  else PerturbationType.RANDOM)
    globals()["_INCLUDE_LOGISTIC"] = bool(args.include_logistic)
    set_reproducibility(seed=args.seed)
    setup_plotting_style()
    device = torch.device(args.device)

    # Create a timestamp for directory naming
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    seed_str = f"seed{args.seed}" if args.seed is not None else "noseed"

    # Setup directories with shared timestamped parent
    parent_results_dir = Path("../../../final_results") / f"final_results_{timestamp}"
    chord_resultsdir = parent_results_dir / "edge" / "chord"
    chord_resultsdir.mkdir(parents=True, exist_ok=True)
    chord_graphsdir = chord_resultsdir / "graph_imgs"
    chord_graphsdir.mkdir(exist_ok=True)
    chord_metricsdir = chord_resultsdir / "metrics"
    chord_metricsdir.mkdir(exist_ok=True)

    # Use provided model path if given AND it exists; otherwise train a new model
    # in this run (e.g. when the dataset changed and no matching checkpoint exists).
    model_path = args.model_path
    if not model_path or not Path(model_path).exists():
        if model_path:
            print(f"Model checkpoint not found ({model_path}); training a fresh model.")
        else:
            print("No model checkpoint provided; training a fresh model.")
        model_path = None

    run_chord_edge(
        device,
        chord_graphsdir,
        chord_metricsdir,
        epochs=args.epochs,
        model_checkpoint_path=model_path,
        max_explanation_samples=args.max_explanation_samples,
        n_surrogates=args.n_surrogates,
        l1_lam=args.l1_lam,
        group_lam=args.group_lam,
        fused_mu=args.fused_mu,
        rescale_scores=args.rescale_scores,
        data_dir=args.data_dir,
        num_remove=args.num_remove,
        seed=args.seed,
        timestamp=timestamp,
    )
