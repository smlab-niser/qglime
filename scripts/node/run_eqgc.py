import re
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import random
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    log_loss,
    confusion_matrix,
)

# Local imports
from data import (
    create_wheel_graph,
    create_cycle_graph,
    create_mixed_graph,
    create_two_connected_wheel_graph,
    create_two_connected_cycle_graph,
)
from models import EQGCModel
from explainers import QLIMEExplainer, StGraphLIME, random_explainer, PerturbationType
from utils import (
    set_reproducibility,
    top_k_accuracy,
    both_nodes_accuracy,
    save_metrics,
    save_graph_with_scores,
    plot_top_k_scores,
    sample_and_save_graphs,
    save_test_graph_explanations,
    plot_probability_clouds,
    setup_plotting_style,
    save_explanation_scores,
    save_graph_data_summary,
    clean_method_name,
    compute_clipped_error_bars,
)
from base import RES_ROOT
from expl_node import extract_subgraph


def setup_device(device: str = "cuda:0"):
    """Setup device and print system information"""
    device = torch.device(device)
    print(f"Torch details {torch.__version__ = }")
    print(f"Using device: {device}")
    if device.type == "cuda":
        try:
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(
                f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB"
            )
        except Exception:
            pass
    return device


# ---- Helpers to interpret model outputs consistently (binary vs multi-class) ----
def logits_to_prob(logits: torch.Tensor) -> float:
    """Return positive-class probability from model output.

    If model returns a single logit, apply sigmoid.
    If it returns logits over >=2 classes, apply softmax and take class-1.
    """
    if logits.dim() == 0 or logits.shape[-1] == 1:
        logit = logits.view(-1)[0]
        return float(torch.sigmoid(logit).item())
    else:
        probs = torch.softmax(logits, dim=-1)
        return float(probs[..., 1].item())


def logits_to_pred(logits: torch.Tensor) -> int:
    """Return predicted class label from model output.

    If single-output, threshold sigmoid at 0.5; else argmax over classes.
    """
    if logits.dim() == 0 or logits.shape[-1] == 1:
        logit = logits.view(-1)[0]
        return int((torch.sigmoid(logit) >= 0.5).item())
    else:
        return int(torch.argmax(logits, dim=-1).item())


def get_logit_prob_pred(logits: torch.Tensor) -> tuple[float, float, int]:
    """Extract a scalar logit, positive-class probability, and predicted label.

    - For binary (single-logit): logit is the single output; prob = sigmoid(logit)
    - For multi-class: logit is the class-1 logit; prob = softmax(logits)[1]
    Returns (logit_value, prob_pos, pred_label)
    """
    if logits.dim() == 0 or logits.shape[-1] == 1:
        logit_t = logits.view(-1)[0]
        prob = torch.sigmoid(logit_t).item()
        pred = int((prob >= 0.5))
        return float(logit_t.item()), float(prob), pred
    else:
        # Use class-1 as the positive class by convention
        logit_val = float(logits[..., 1].item())
        probs = torch.softmax(logits, dim=-1)
        prob = float(probs[..., 1].item())
        pred = int(torch.argmax(logits, dim=-1).item())
        return logit_val, prob, pred


def print_eval_raw_scores(model, loader: DataLoader, header: str | None = None):
    """
    Print raw logits, probabilities, and predictions for a loader.

    Each line: index, y_true, pred, logit, p(y=1)

    """
    was_training = model.training
    model.eval()
    if header:
        print(header)
    print(f"{'Idx':>3}  {'y_true':>6}  {'pred':>4}  {'logit':>10}  {'p(y=1)':>10}")
    with torch.no_grad():
        for idx, batch in enumerate(loader):
            batch = batch.to(model.device)
            logits = model(batch)
            logit_val, prob_pos, pred = get_logit_prob_pred(logits)
            y_true = int(batch.y.item())
            print(
                f"{idx:>3}  {y_true:>6}  {pred:>4}  {logit_val:>10.6f}  {prob_pos:>10.6f}"
            )
    if was_training:
        model.train()


def visualize_results(
    case_1_1_results,
    case_1_2_results,
    results_dir,
    metrics_dir,
    exp_name,
    timestamp,
    device,
    epochs,
    args=None,
    perturbation_type=None,
):
    """
    Create 6 horizontal barplots with clipped error bars:
    - Case 1.1: Top1, Top3, Combined (Top1+Top3)
    - Case 1.2: Top2, Top6, Combined (Top2+Top6)

    """
    setup_plotting_style()

    summary_plots_dir = results_dir / "summary_plots"
    summary_plots_dir.mkdir(exist_ok=True)

    def single_barplot(methods, scores, errors, filename, xlabel):
        fig, ax = plt.subplots(figsize=(12, 9))  # 4:3 ratio
        y_pos = list(range(len(methods)))

        bars = ax.barh(y_pos, scores, color="skyblue", alpha=0.8)

        # compute clipped errors
        lower_errs, upper_errs, lolims, uplims = compute_clipped_error_bars(
            scores, errors
        )

        # overlay horizontal error bars
        ax.errorbar(
            scores,
            y_pos,
            xerr=[lower_errs, upper_errs],
            fmt="none",
            ecolor="black",
            capsize=5,
            xlolims=lolims,
            xuplims=uplims,
        )

        ax.set_yticks(y_pos)
        ax.set_yticklabels(methods)
        ax.set_xlabel(xlabel)
        ax.set_xlim(0, 1.0)
        ax.invert_yaxis()
        plt.tight_layout()
        plt.savefig(summary_plots_dir / filename, dpi=300, bbox_inches="tight")
        plt.close()

    def combined_barplot(
        methods, scores1, errors1, scores2, errors2, filename, label1, label2
    ):
        fig, ax = plt.subplots(figsize=(12, 9))  # 4:3 ratio
        y_pos = np.array(range(len(methods)))  # Convert to numpy array
        bar_height = 0.35

        # first metric
        ax.barh(
            y_pos - bar_height / 2,
            scores1,
            height=bar_height,
            color="skyblue",
            alpha=0.8,
            label=label1,
        )
        lower1, upper1, lolims1, uplims1 = compute_clipped_error_bars(scores1, errors1)
        ax.errorbar(
            scores1,
            y_pos - bar_height / 2,
            xerr=[lower1, upper1],
            fmt="none",
            ecolor="black",
            capsize=5,
            xlolims=lolims1,
            xuplims=uplims1,
        )

        # second metric
        ax.barh(
            y_pos + bar_height / 2,
            scores2,
            height=bar_height,
            color="salmon",
            alpha=0.8,
            label=label2,
        )
        lower2, upper2, lolims2, uplims2 = compute_clipped_error_bars(scores2, errors2)
        ax.errorbar(
            scores2,
            y_pos + bar_height / 2,
            xerr=[lower2, upper2],
            fmt="none",
            ecolor="black",
            capsize=5,
            xlolims=lolims2,
            xuplims=uplims2,
        )

        ax.set_yticks(y_pos)
        ax.set_yticklabels(methods)
        ax.set_xlabel("Accuracy")
        ax.set_xlim(0, 1.0)
        ax.legend()
        ax.invert_yaxis()
        plt.tight_layout()
        plt.savefig(summary_plots_dir / filename, dpi=300, bbox_inches="tight")
        plt.close()

    # -------- Case 1.1 --------
    if case_1_1_results:
        methods, top1, top1_err, top3, top3_err = [], [], [], [], []
        for method, result in case_1_1_results.items():
            if "EQGC" in method:
                methods.append(clean_method_name(method))
                top1.append(result.get("top1", 0))
                top1_err.append(result.get("top1_std", 0))
                top3.append(result.get("top3", 0))
                top3_err.append(result.get("top3_std", 0))

        if methods:
            single_barplot(
                methods, top1, top1_err, "case_1_1_top1.png", "Top-1 Accuracy"
            )
            single_barplot(
                methods, top3, top3_err, "case_1_1_top3.png", "Top-3 Accuracy"
            )
            combined_barplot(
                methods,
                top1,
                top1_err,
                top3,
                top3_err,
                "case_1_1_combined.png",
                "Top-1",
                "Top-3",
            )

    # -------- Case 1.2 --------
    if case_1_2_results:
        methods, top2, top2_err, top6, top6_err = [], [], [], [], []
        for method, result in case_1_2_results.items():
            if "EQGC" in method:
                methods.append(clean_method_name(method))
                top2.append(result.get("both_2", 0))
                top2_err.append(result.get("both_2_std", 0))
                top6.append(result.get("both_6", 0))
                top6_err.append(result.get("both_6_std", 0))

        if methods:
            single_barplot(
                methods, top2, top2_err, "case_1_2_top2.png", "Top-2 Accuracy"
            )
            single_barplot(
                methods, top6, top6_err, "case_1_2_top6.png", "Top-6 Accuracy"
            )
            combined_barplot(
                methods,
                top2,
                top2_err,
                top6,
                top6_err,
                "case_1_2_combined.png",
                "Top-2",
                "Top-6",
            )

    print(f"Saved 6 plots to {summary_plots_dir}")

    # Save combined results
    combined_results = {
        "case_1_1_results": case_1_1_results,
        "case_1_2_results": case_1_2_results,
        "experiment_config": {
            "epochs": epochs,
            "exp_name": exp_name,
            "timestamp": timestamp,
            "device": str(device),
            "cli_args": {
                "epochs": epochs,
                "case": getattr(args, "case", None) if args is not None else None,
                "seed": getattr(args, "seed", None) if args is not None else None,
                "n_runs": getattr(args, "n_runs", None) if args is not None else None,
                "perturbation": getattr(args, "perturbation", None)
                if args is not None
                else None,
                "device": getattr(args, "device", None) if args is not None else None,
                "model_path_1_1": getattr(args, "model_path_1_1", None)
                if args is not None
                else None,
                "model_path_1_2": getattr(args, "model_path_1_2", None)
                if args is not None
                else None,
                "max_explanation_samples": getattr(
                    args, "max_explanation_samples", None
                )
                if args is not None
                else None,
                "n_surrogates": getattr(args, "n_surrogates", None)
                if args is not None
                else None,
                "case_1_1_group_lam": getattr(args, "case_1_1_group_lam", None)
                if args is not None
                else None,
                "case_1_2_group_lam": getattr(args, "case_1_2_group_lam", None)
                if args is not None
                else None,
                "rescale_scores": getattr(args, "rescale_scores", None)
                if args is not None
                else None,
            },
            "perturbation_type": perturbation_type.value
            if perturbation_type is not None
            else None,
            "model_type": "EQGC",
        },
    }
    save_metrics(combined_results, "combined_experimental_results", metrics_dir)


def create_explanation_summary(case_1_1_results, case_1_2_results, results_dir):
    """Create summary plots comparing all explanation methods"""
    setup_plotting_style()

    # Create comprehensive comparison plots directory
    comprehensive_plots_dir = results_dir / "comprehensive_plots"
    comprehensive_plots_dir.mkdir(exist_ok=True)

    # Case 1.1 Analysis - Updated for EQGC
    if case_1_1_results:
        # Dynamically determine available StGraphLIME methods from actual results
        stgraphlime_methods = [
            method.replace("EQGC_", "")
            for method in case_1_1_results.keys()
            if method.startswith("EQGC_StGraphLIME")
        ]

        for i, stg_method in enumerate(stgraphlime_methods):
            plt.figure(figsize=(6, 4))
            key = f"EQGC_{stg_method}"
            if key in case_1_1_results:
                top1_score = case_1_1_results[key]["top1"]
                top3_score = case_1_1_results[key]["top3"]
            else:
                top1_score = 0
                top3_score = 0

            # Plot as single bars since there's no pooling
            width = 0.35

            plt.bar(-width / 2, top1_score, width, label="Top-1", alpha=0.7)
            plt.bar(width / 2, top3_score, width, label="Top-3", alpha=0.7)
            # plt.title(f"Case 1.1: {stg_method} (EQGC)")
            plt.ylabel("Accuracy")
            plt.xticks([0])
            plt.gca().set_xticklabels(["EQGC"])
            plt.ylim(0, 1.0)
            plt.legend()
            plt.tight_layout()

            # Save individual plot
            safe_method_name = (
                stg_method.replace(" ", "_").replace("(", "").replace(")", "").lower()
            )
            plt.savefig(
                comprehensive_plots_dir / f"case_1_1_{safe_method_name}.png",
                dpi=300,
                bbox_inches="tight",
            )
            plt.close()

    # Case 1.2 Analysis
    if case_1_2_results:
        # Case 1.2 now uses EQGC (no pooling)
        stgraphlime_methods = [
            "StGraphLIME (L1)",
            "StGraphLIME (Group)",
            "StGraphLIME (Fused)",
        ]

        for i, stg_method in enumerate(stgraphlime_methods):
            plt.figure(figsize=(6, 4))
            key = f"EQGC_{stg_method}"
            if key in case_1_2_results:
                both_2_score = case_1_2_results[key]["both_2"]
                both_6_score = case_1_2_results[key]["both_6"]
            else:
                both_2_score = 0
                both_6_score = 0

            # Plot as single bars since there's no pooling
            width = 0.35

            plt.bar(-width / 2, both_2_score, width, label="Both@2", alpha=0.7)
            plt.bar(width / 2, both_6_score, width, label="Both@6", alpha=0.7)
            # plt.title(f"Case 1.2: {stg_method} (EQGC)")
            plt.ylabel("Accuracy")
            plt.xticks([0])
            plt.gca().set_xticklabels(["EQGC"])
            plt.ylim(0, 1.0)
            plt.legend()
            plt.tight_layout()

            # Save individual plot
            safe_method_name = (
                stg_method.replace(" ", "_").replace("(", "").replace(")", "").lower()
            )
            plt.savefig(
                comprehensive_plots_dir / f"case_1_2_{safe_method_name}.png",
                dpi=300,
                bbox_inches="tight",
            )
            plt.close()

    print(f"Saved comprehensive analysis plots to {comprehensive_plots_dir}")


def train_model(
    model,
    train_loader,
    epochs: int = 100,
    lr: float = 0.01,
    loss_log_file: str | None = None,
    eval_loader=None,
):
    """
    Train model - works with both GIN and EQGC

    Args:
        loss_log_file: Optional file path to save loss history
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, 0.99)
    criterion = (
        nn.BCEWithLogitsLoss()
    )  # Using BCEWithLogitsLoss for 1-output (binary) setup
    model.train()

    # Initialize loss tracking variables
    previous_loss = 0
    initial_loss = 0
    loss_history = []  # Track loss for each epoch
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

            # Check for edge index validity
            # num_nodes = batch.x.size(0)
            # if batch.edge_index.numel() > 0:
            #     max_idx = batch.edge_index.max().item()
            #     min_idx = batch.edge_index.min().item()

            #     if not (max_idx < num_nodes and min_idx >= 0):
            #         print("DEBUG: Batch info:")
            #         print(f" batch.x.shape: {batch.x.shape}")
            #         print(f" batch.edge_index.shape: {batch.edge_index.shape}")
            #         print(f" batch.edge_index.min(): {min_idx}")
            #         print(f" batch.edge_index.max(): {max_idx}")
            #         print(f" num_nodes: {num_nodes}")
            #         if hasattr(batch, "batch"):
            #             print(f" batch.batch: {batch.batch}")
            #             print(f" batch.batch.shape: {batch.batch.shape}")

            #         problematic_edges = batch.edge_index[
            #             :, (batch.edge_index >= num_nodes).any(dim=0)
            #         ]
            #         print(f" Problematic edges (>= num_nodes): {problematic_edges}")
            #         raise AssertionError(
            #             f"Invalid edge_index: [{min_idx}, {max_idx}] vs num_nodes={num_nodes}"
            #         )

            logits = model(batch)  # raw logits

            # For single graph, add batch dimension for loss computation
            out = logits.unsqueeze(0)  # [1, num_outputs]

            # # FOR BCELOSS: Convert log-probs to probs and take positive-class probability
            # probs = out.exp()  # [1, num_classes]
            # pos_prob = probs[:, 1]  # [1]

            # # Targets for BCE should be float in [0, 1] with the same shape
            # target = batch.y
            # if target.dim() == 0:
            #     target = target.unsqueeze(0)
            # target = target.view(-1).to(dtype=torch.float32)

            # # Numerical safety: clamp probabilities away from 0/1
            # pos_prob = pos_prob.clamp(min=1e-7, max=1 - 1e-7)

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
            # Print raw eval scores (logits and probabilities)
            # if eval_loader is not None:
            #     print_eval_raw_scores(
            #         model,
            #         eval_loader,
            #         header=f"    Raw Eval Scores (Epoch {epoch + 1})",
            #     )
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

            # Print raw eval scores (logits and probabilities)
            # if eval_loader is not None:
            #     print_eval_raw_scores(
            #         model,
            #         eval_loader,
            #         header=f"    Raw Eval Scores (Epoch {epoch + 1})",
            #     )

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
    payload = torch.load(checkpoint_path, map_location=device)

    model_class = payload.get("model_class", "EQGCModel")
    state_dict = payload["state_dict"]
    extra = payload.get("extra", {})

    # Infer model configuration from state_dict
    if model_class == "EQGCModel":
        # Create model with same architecture
        n_layers = extra.get("n_layers", 2)  # NOTE: Default to 2
        mlp_hidden_dim = extra.get("mlp_hidden_dim", 32)
        mlp_n_outputs = extra.get("mlp_n_outputs", 1)
        init_u3 = extra.get("init_u3", False)
        qb_per_node = extra.get("qb_per_node", 1)
        quantum_shots = extra.get("quantum_shots", 2000)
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


def evaluate_binary_metrics(model: torch.nn.Module, loader: DataLoader) -> dict:
    """Compute binary classification metrics on a dataloader.

    Assumptions:
    - Works for single-logit (binary) or multi-class logits.
    - Positive class is index 1 for multi-class; for binary, sigmoid(logit).
    - RSO50 is defined as percentage of samples correctly classified with >= 0.5 margin from decision boundary.
    """
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    y_score: list[float] = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(model.device)
            logits = model(batch)
            score_pos = logits_to_prob(logits)
            pred = logits_to_pred(logits)
            y_true.append(int(batch.y.item()))
            y_pred.append(pred)
            y_score.append(score_pos)

    y_true_np = np.array(y_true)
    y_pred_np = np.array(y_pred)
    y_score_np = np.array(y_score)

    # Print y_true, y_pred, y_score for debugging
    # DEBUG: REMOVE:
    print(f"y_true: {y_true_np}")
    print(f"y_pred: {y_pred_np}")
    print(f"y_score: {y_score_np}")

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
        metrics["roc_auc"] = None
    try:
        metrics["pr_auc"] = float(average_precision_score(y_true_np, y_score_np))
    except Exception:
        metrics["pr_auc"] = None
    try:
        metrics["log_loss"] = float(
            log_loss(
                y_true_np, np.vstack([1 - y_score_np, y_score_np]).T, labels=[0, 1]
            )
        )
    except Exception:
        metrics["log_loss"] = None

    # Confusion matrix
    try:
        tn, fp, fn, tp = confusion_matrix(y_true_np, y_pred_np, labels=[0, 1]).ravel()
        metrics.update({"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)})
    except Exception:
        metrics.update({"tn": None, "fp": None, "fn": None, "tp": None})

    # RSO50: Percentage of samples correctly classified with >= 0.5 margin from decision boundary
    # For positive class (y=1): count if p >= 0.5 and prediction is correct
    # For negative class (y=0): count if p < 0.5 and prediction is correct
    rso50_count = 0
    min_margin = 0.5
    total_samples = len(y_true_np)

    for i in range(total_samples):
        y_true_val = y_true_np[i]
        p = y_score_np[i]  # probability of positive class

        if y_true_val == 1:  # positive class
            if p >= 0.5:
                rso50_count += 1
                min_margin = min(p - 0.5, min_margin)
        else:  # negative class
            if p < 0.5:
                rso50_count += 1
                min_margin = min(0.5 - p, min_margin)

    metrics["rso50"] = float(rso50_count / total_samples) if total_samples > 0 else 0.0
    metrics["min_margin"] = float(min_margin)

    return metrics


def compute_tip(individual_scores: np.ndarray, k: int) -> np.ndarray:
    """
    Compute TIP per node from ensemble scores.

    TIP[v] = fraction of surrogates where v is in top-k.

    """
    if individual_scores.ndim != 2:
        raise ValueError("individual_scores must be a 2D array (n_surrogates, n_nodes)")
    n_surrogates, n_nodes = individual_scores.shape
    k = max(1, min(k, n_nodes))
    tip = np.zeros(n_nodes, dtype=float)
    for s in range(n_surrogates):
        topk_idx = np.argsort(individual_scores[s])[-k:]
        tip[topk_idx] += 1.0
    tip /= max(1, n_surrogates)
    return tip


def compute_iqr(individual_scores: np.ndarray) -> np.ndarray:
    """
    Compute IQR (Q3 - Q1) per node across surrogate scores.

    """
    if individual_scores.ndim != 2:
        raise ValueError("individual_scores must be a 2D array (n_surrogates, n_nodes)")
    q75 = np.percentile(individual_scores, 75, axis=0)
    q25 = np.percentile(individual_scores, 25, axis=0)
    return q75 - q25


def compute_tip_iqr(
    individual_scores: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Backwards-compatible wrapper returning (TIP, IQR).
    """
    tip = compute_tip(individual_scores, k)
    iqr = compute_iqr(individual_scores)
    return tip, iqr


def compute_flip_probabilities(
    model: torch.nn.Module, data, trials: int = 20
) -> np.ndarray:
    """
    Compute flip probability per node by removing it and re-evaluating model over multiple trials.

    Assumptions:
    - Flip probability is the fraction of trials where predicted label differs from the original.
    - Each trial re-runs the model forward; stochasticity comes from quantum measurement shots.

    """
    model.eval()
    with torch.no_grad():
        # CHECK: Does FP fail with sample_in_eval=True?
        base_out = model(data, sample_in_eval=False)
        base_pred = logits_to_pred(base_out)

    n_nodes = data.x.size(0)
    fp = np.zeros(n_nodes, dtype=float)

    for v in range(n_nodes):
        # Remove just node v
        remaining = np.array([i for i in range(n_nodes) if i != v], dtype=int)
        if remaining.size == 0:
            fp[v] = 0.0
            continue
        sub_nodes, sub_edge_index = extract_subgraph(remaining, data.edge_index)
        sub_x = data.x[sub_nodes]
        sub_data = type(data)(x=sub_x, edge_index=sub_edge_index)
        # Copy label for evaluation consistency
        if hasattr(data, "y"):
            sub_data.y = data.y

        flips = 0
        with torch.no_grad():
            for _ in range(trials):
                # CHECK: Does FP fail with sample_in_eval=True?
                out = model(sub_data, sample_in_eval=True)
                pred = logits_to_pred(out)
                if pred != base_pred:
                    flips += 1
        fp[v] = flips / float(trials)

    return fp


def plot_node_histograms(individual_scores: np.ndarray, out_dir: Path, prefix: str):
    """Plot histogram of ensemble scores for each node."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n_surrogates, n_nodes = individual_scores.shape
    for v in range(n_nodes):
        plt.figure(figsize=(8, 6))
        plt.hist(individual_scores[:, v], bins=10, color="steelblue", alpha=0.8)
        plt.title(f"Node {v} Score Dist. (n={n_surrogates})")
        plt.xlabel("Surrogate score")
        plt.ylabel("Count")
        save_path = out_dir / f"{prefix}_node{v:02d}_hist.png"
        plt.tight_layout()
        plt.savefig(save_path, dpi=200)
        plt.close()


def compute_fidelity_sparsity(
    model: torch.nn.Module,
    data,
    scores: np.ndarray,
    k: int,
) -> dict:
    """
    Compute Fidelity+/-, Sparsity for one graph given a score vector.

    """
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

    n_nodes = data.x.size(0)

    # Ensure we have the right number of elements for the graph
    if len(scores) != n_nodes:
        if len(scores) == 1:
            # Single score - broadcast to all nodes
            scores = np.full(n_nodes, scores[0])
        else:
            print(
                f"Warning: scores length ({len(scores)}) doesn't match node count ({n_nodes})"
            )
            # Pad or truncate as needed
            if len(scores) < n_nodes:
                scores = np.pad(scores, (0, n_nodes - len(scores)))
            else:
                scores = scores[:n_nodes]

    k = max(1, min(k, n_nodes))
    topk_idx = np.argsort(scores)[-k:]
    mask_keep = np.zeros(n_nodes, dtype=bool)
    mask_keep[topk_idx] = True
    keep_nodes = np.where(mask_keep)[0]
    remove_nodes = np.where(~mask_keep)[0]

    with torch.no_grad():
        p_base = logits_to_prob(model(data))

    # Keep top-k only
    sub_nodes_keep, sub_edge_keep = extract_subgraph(keep_nodes, data.edge_index)
    sub_x_keep = data.x[sub_nodes_keep]
    g_keep = type(data)(x=sub_x_keep, edge_index=sub_edge_keep)
    if hasattr(data, "y"):
        g_keep.y = data.y
    with torch.no_grad():
        p_keep = logits_to_prob(model(g_keep))

    # Remove top-k (keep complement)
    if remove_nodes.size == 0:
        p_remove = p_base
    else:
        sub_nodes_rem, sub_edge_rem = extract_subgraph(remove_nodes, data.edge_index)
        sub_x_rem = data.x[sub_nodes_rem]
        g_rem = type(data)(x=sub_x_rem, edge_index=sub_edge_rem)
        if hasattr(data, "y"):
            g_rem.y = data.y
        with torch.no_grad():
            p_remove = logits_to_prob(model(g_rem))

    # fidelity_plus = p_keep - p_base # NOTE: OG Code - inverted (sign and meaning)
    # fidelity_minus = p_base - p_remove # NOTE: OG Code - inverted (sign and meaning)
    fidelity_plus = p_base - p_remove
    fidelity_minus = p_base - p_keep

    tau = 0.1 * (float(scores.max()) if scores.size > 0 else 0.0)
    selected = int((scores >= tau).sum())
    sparsity = 1.0 - (selected / float(n_nodes))

    return {
        "fidelity_plus": float(fidelity_plus),
        "fidelity_minus": float(fidelity_minus),
        "sparsity": float(sparsity),
        "p_base": float(p_base),
        "p_keep": float(p_keep),
        "p_remove": float(p_remove),
        "k": int(k),
        "n_nodes": int(n_nodes),
    }


def evaluate_model(model, test_loader):
    """Evaluate model accuracy"""
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for batch in test_loader:
            # Move batch to device
            batch = batch.to(model.device)

            logits = model(batch)
            pred = logits_to_pred(logits)
            correct += int(pred == int(batch.y.item()))
            total += 1

    return correct / total


def run_case_1_1(
    device,
    case_1_1_graphs_dir,
    case_1_1_metrics_dir,
    train_data_orders: list = [6, 7, 8, 10, 11],  # Cycles & Wheels (with +1 hub node)
    test_data_orders: list = [5, 9, 12, 13],  # Wheels
    epochs: int = 40,
    perturbation_type: PerturbationType = PerturbationType.RANDOM,
    model_checkpoint_path: str | Path | None = None,
    max_explanation_samples: int = 10,
    n_surrogates: int = 10,
    case_1_1_group_lam: float = 1e-2,
    rescale_scores: bool = False,
):
    """
    Case 1.1: One Node Target (Wheel vs Cycle)

    Args:
        device: Compute device for model training and evaluation
        case_1_1_graphs_dir: Directory to save graph visualizations
        case_1_1_metrics_dir: Directory to save metrics and results
        train_data_orders: List of node counts for training graphs
        test_data_orders: List of node counts for test graphs
        epochs: Number of training epochs
        perturbation_type: Strategy for graph perturbations in explanations
        model_checkpoint_path: Optional path to saved model checkpoint. If provided, loads model instead of training.

    """
    print("\n=== Case 1.1: One Node Target (Wheel vs Cycle) with EQGC ===")

    # ACC_SKIP_THRESH = 0.0

    # Generate dataset
    train_data = []
    test_data = []

    # Training data
    for n in train_data_orders:  # Cycle graphs
        for j in range(10):
            data, _ = create_cycle_graph(n, device=device)
            data.y = torch.tensor(0, device=device, dtype=torch.long)  # Cycle = 0
            train_data.append(data)

    for n in [i + 1 for i in train_data_orders]:  # Wheel graphs
        for j in range(10):
            data, _ = create_wheel_graph(n, device=device)
            data.y = torch.tensor(1, device=device, dtype=torch.long)  # Wheel = 1
            train_data.append(data)

    # Test data
    test_graphs = []
    test_targets = []

    for n in test_data_orders:  # Wheel graphs
        for j in range(10):
            data, hub = create_wheel_graph(n, device=device)
            data.y = torch.tensor(1, device=device, dtype=torch.long)
            test_data.append(data)
            test_graphs.append(data)
            test_targets.append([hub] if hub is not None else [])

    # Ensure node feature tensors have consistent feature dimension
    all_graphs = train_data + test_data

    # CHANGED: Calculate max_nodes for EQGC
    max_nodes = max(g.x.size(0) for g in all_graphs)
    print(f"Maximum nodes in dataset: {max_nodes}")

    # Validate graphs
    def validate_graph(graph, graph_type, index):
        num_nodes = graph.x.size(0)
        if graph.edge_index.numel() > 0:
            max_idx = graph.edge_index.max().item()
            min_idx = graph.edge_index.min().item()
            if not (max_idx < num_nodes and min_idx >= 0):
                print(f"Invalid {graph_type} graph at index {index}:")
                print(f" num_nodes: {num_nodes}")
                print(f" edge_index range: [{min_idx}, {max_idx}]")
                print(f" edge_index shape: {graph.edge_index.shape}")
                raise ValueError(f"Graph validation failed for {graph_type}[{index}]")

    print("Validating training graphs...")
    for i, graph in enumerate(train_data):
        validate_graph(graph, "train", i)
    print("Validating test graphs...")
    for i, graph in enumerate(test_data):
        validate_graph(graph, "test", i)
    print("All graphs validated successfully.")

    # Save sample graphs
    sample_and_save_graphs(
        train_data,
        test_data,
        case_1_1_graphs_dir,
        # num_samples=max(len(train_data), len(test_data)),  # NOTE: Use to plot all graphs and exit
        num_samples=5,
        case_prefix="Case 1.1",
    )
    # exit()  # NOTE: Use to plot all graphs and exit

    # Create data loaders
    train_loader = DataLoader(train_data, batch_size=1, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=1, shuffle=False)

    results = {}

    print("\nTesting EQGC...")

    # Load or create model
    if model_checkpoint_path is not None:
        model, checkpoint_extra = load_model_checkpoint(model_checkpoint_path, device)
        print(
            f"Loaded model trained for {checkpoint_extra.get('epochs', 'unknown')} epochs"
        )
        # Skip training since we loaded a checkpoint
    else:
        print("No checkpoint provided, creating and training new model...")
        model = EQGCModel(
            n_layers=2,
            qb_per_node=1,
            init_u3=False,  # NOTE: Needs feat len = 2
            mlp_hidden_dim=32,
            mlp_n_outputs=1,
            device=device,
            quantum_shots=2000,
        ).to(device)

        # Train model with loss tracking
        loss_log_file = case_1_1_metrics_dir / "training_loss_case_1_1.json"
        train_model(
            model,
            train_loader,
            epochs=epochs,
            loss_log_file=str(loss_log_file),
            eval_loader=test_loader,
        )

        # Save checkpoint
        save_model_checkpoint(
            model,
            out_dir=case_1_1_metrics_dir,
            filename="eqgc_model_case_1_1.pt",
            extra={
                "epochs": epochs,
                "train_orders": train_data_orders,
                "test_orders": test_data_orders,
                # NOTE: Model non-agnostic
                "n_layers": model.n_layers,
                "mlp_hidden_dim": model.mlp_hidden_dim,
                "mlp_n_outputs": model.mlp_n_outputs,
                "init_u3": model.init_u3,
                "qb_per_node": model.qb_per_node,
                "quantum_shots": model.quantum_shots,
            },
        )

    # Evaluate model (accuracy + extended metrics)
    accuracy = evaluate_model(model, test_loader)
    print(f"EQGC Model accuracy: {accuracy:.3f}")
    # Print final raw test scores (logits and probabilities)
    print_eval_raw_scores(model, test_loader, header="Final Test Raw Scores (Case 1.1)")
    binary_metrics = evaluate_binary_metrics(model, test_loader)
    save_metrics(binary_metrics, "case_1_1_eqgc_binary_metrics", case_1_1_metrics_dir)

    # assert accuracy < ACC_SKIP_THRESH, (
    #     "EQGC model accuracy too low, skipping explanation."
    # )

    # Test explanation methods
    methods = {
        # CHECK: Uncomment after fix # FIXME:
        # "StGraphLIME (Fused)": StGraphLIME(
        #     model,
        #     "fused",
        #     lam=1.0,  # TODOLATER: # FIXME: Later - lam vals + edges=not None
        #     mu=1.0,
        #     perturbation_type=perturbation_type,
        # ),
        "QGLIME (Logistic)": QLIMEExplainer(
            model=model,
            surrogate_type="logistic",
            perturbation_type=perturbation_type,
            n_surrogates=n_surrogates,
            confidence_level=0.9,
        ),
        "QGLIME (HSIC-L1)": QLIMEExplainer(
            model=model,
            surrogate_type="hsic_l1",
            lam=1e-6,
            perturbation_type=perturbation_type,
            n_surrogates=n_surrogates,
            confidence_level=0.9,
        ),
        "QGLIME (HSIC-Group)": QLIMEExplainer(
            model=model,
            surrogate_type="hsic_group",
            lam=case_1_1_group_lam,
            perturbation_type=perturbation_type,
            n_surrogates=n_surrogates,
            confidence_level=0.9,
        ),
        "StGraphLIME (L1)": StGraphLIME(
            model,
            "l1",
            lam=1e-6,  # NOTE: From original STGLIME paper for 1_1
            perturbation_type=perturbation_type,
        ),
        "StGraphLIME (Group)": StGraphLIME(
            model,
            "group",
            lam=1e-2,  # NOTE: From original STGLIME paper for 1_1
            perturbation_type=perturbation_type,
        ),
        # CHECK: Uncomment after fix # FIXME:
        # "QLIME (HSIC-Fused)": QLIMEExplainer(
        #     model=model,
        #     surrogate_type="hsic_fused",
        #     lam=1.0,
        #     mu=1.0,
        #     n_surrogates=n_surrogates,
        #     confidence_level=0.9,
        # ),
    }

    # Generate explanation visualizations
    save_test_graph_explanations(
        test_graphs,
        test_targets,
        methods,
        case_1_1_graphs_dir,
        "Case 1.1 EQGC",
        device,
        num_samples=3,
        rescale_scores=rescale_scores,
    )

    # For fidelity/sparsity aggregation across methods
    fidelity_summary: dict[str, dict[str, float]] = {}

    # Sample up to max_explanation_samples graphs for detailed explanation visualization
    valid_graph_indices = [
        i for i, target_nodes in enumerate(test_targets) if len(target_nodes) > 0
    ]

    if len(valid_graph_indices) > max_explanation_samples:
        explanation_indices = random.sample(
            valid_graph_indices, max_explanation_samples
        )
    else:
        explanation_indices = valid_graph_indices

    print(
        f"Selected {len(explanation_indices)} graphs out of {len(valid_graph_indices)} valid graphs for detailed explanation"
    )
    print(f"Explanation graph indices: {explanation_indices}")

    for method_name, explainer in methods.items():
        top1_scores = []
        top3_scores = []
        sample_count = 0
        is_qlime = method_name.startswith("QGLIME")
        # For global fidelity metrics (averaged over test graphs)
        fidelity_plus_list = []
        fidelity_minus_list = []
        sparsity_list = []

        # Compute explanation accuracy only on sampled graphs
        for i, (graph, target_nodes) in enumerate(zip(test_graphs, test_targets)):
            if len(target_nodes) == 0:
                continue

            # Only process graphs selected for explanation
            if i not in explanation_indices:
                continue

            try:
                if is_qlime:
                    # QLIME returns detailed results
                    try:
                        explanation_results = explainer.explain_nodes(
                            graph, device, num_samples=200, num_remove=2
                        )

                        if (
                            explanation_results is None
                            or "mean_scores" not in explanation_results
                        ):
                            print(
                                f"Warning: QLIME returned invalid results for {method_name}"
                            )
                            continue

                        scores = explanation_results["mean_scores"]

                        # Ensure scores is a numpy array
                        if isinstance(scores, dict):
                            # If scores is a dict, convert values to array
                            scores = np.array(list(scores.values()))
                        elif not isinstance(scores, np.ndarray):
                            scores = np.array(scores)

                        # Ensure it's 1D and valid
                        if scores.ndim > 1:
                            scores = scores.flatten()

                        # Check if we have valid scores
                        if len(scores) == 0:
                            print(f"Warning: Empty scores array for {method_name}")
                            continue

                    except Exception as qlime_error:
                        print(f"Error in QLIME {method_name}: {qlime_error}")
                        continue

                    # Compute confidence metrics for QLIME
                    confidence_metrics = explainer.compute_confidence_metrics(
                        explanation_results, target_nodes
                    )

                    # Save confidence metrics
                    if sample_count == 0:  # Save once per method
                        conf_filename = f"case_1_1_eqgc_{method_name.lower().replace(' ', '_').replace('(', '').replace(')', '')}_confidence_metrics"
                        save_metrics(
                            confidence_metrics, conf_filename, case_1_1_metrics_dir
                        )

                    # Additional structural uncertainty metrics (TIP, IQR, FP, SII)
                    try:
                        indiv = explanation_results.get("individual_scores")
                        if isinstance(indiv, list):
                            indiv = np.array(indiv)
                        if (
                            isinstance(indiv, np.ndarray)
                            and indiv.ndim == 2
                            and indiv.shape[1] == graph.x.size(0)
                        ):
                            IQR = compute_iqr(indiv)
                            TIP_1 = compute_tip(indiv, k=1)
                            TIP_3 = compute_tip(indiv, k=3)
                            FP = compute_flip_probabilities(model, graph, trials=20)
                            SII = [
                                (
                                    float(TIP_1[v]),
                                    float(TIP_3[v]),
                                    float(IQR[v]),
                                    float(FP[v]),
                                )
                                for v in range(graph.x.size(0))
                            ]

                            # Save per-graph SII JSON
                            sii_payload = {
                                "graph_index": i,
                                "method": method_name,
                                "TIP_1": TIP_1.tolist(),
                                "TIP_3": TIP_3.tolist(),
                                "IQR": IQR.tolist(),
                                "FP": FP.tolist(),
                                "SII": SII,
                            }
                            save_metrics(
                                sii_payload,
                                f"case_1_1_graph_{i}_{method_name.lower().replace(' ', '_').replace('(', '').replace(')', '')}_sii",
                                case_1_1_metrics_dir,
                            )

                            # Per-node histograms
                            hist_dir = (
                                case_1_1_graphs_dir
                                / "node_score_hists"
                                / method_name.replace(" ", "_")
                                .replace("(", "")
                                .replace(")", "")
                            )
                            plot_node_histograms(
                                indiv, hist_dir, prefix=f"case1_1_graph{i}"
                            )

                            # Heatmaps for TIP / IQR / FP
                            save_graph_with_scores(
                                graph,
                                TIP_1,
                                # f"Case 1.1 EQGC: {method_name} - TIP_1 Heatmap (Graph {i})",
                                "",
                                f"case_1_1_{method_name.replace(' ', '_').replace('(', '').replace(')', '')}_TIP_1_graph_{i}",
                                case_1_1_graphs_dir,
                                target_nodes,
                                rescale_scores,
                            )
                            save_graph_with_scores(
                                graph,
                                TIP_3,
                                # f"Case 1.1 EQGC: {method_name} - TIP_3 Heatmap (Graph {i})",
                                "",
                                f"case_1_1_{method_name.replace(' ', '_').replace('(', '').replace(')', '')}_TIP_3_graph_{i}",
                                case_1_1_graphs_dir,
                                target_nodes,
                                rescale_scores,
                            )
                            save_graph_with_scores(
                                graph,
                                IQR,
                                # f"Case 1.1 EQGC: {method_name} - IQR Heatmap (Graph {i})",
                                "",
                                f"case_1_1_{method_name.replace(' ', '_').replace('(', '').replace(')', '')}_IQR_graph_{i}",
                                case_1_1_graphs_dir,
                                target_nodes,
                                rescale_scores,
                            )
                            save_graph_with_scores(
                                graph,
                                FP,
                                # f"Case 1.1 EQGC: {method_name} - Flip Probability Heatmap (Graph {i})",
                                "",
                                f"case_1_1_{method_name.replace(' ', '_').replace('(', '').replace(')', '')}_FP_graph_{i}",
                                case_1_1_graphs_dir,
                                target_nodes,
                                rescale_scores,
                            )
                    except Exception as e_metrics:
                        print(
                            f"Warning computing SII metrics for graph {i}, {method_name}: {e_metrics}"
                        )
                else:
                    # Regular explainer
                    scores = explainer.explain_nodes(
                        graph, device, num_samples=200, num_remove=2
                    )

                    # Ensure scores is a numpy array for consistency
                    if hasattr(scores, "cpu"):  # PyTorch tensor
                        scores = scores.cpu().numpy()
                    elif not isinstance(scores, np.ndarray):
                        scores = np.array(scores)

                top1_acc = top_k_accuracy(scores, target_nodes, 1)
                top3_acc = top_k_accuracy(scores, target_nodes, 3)
                top1_scores.append(top1_acc)
                top3_scores.append(top3_acc)

                # Fidelity/Sparsity for this graph and method
                try:
                    k_budget = min(3, graph.x.size(0))
                    fs = compute_fidelity_sparsity(model, graph, scores, k=k_budget)
                    fidelity_plus_list.append(fs["fidelity_plus"])
                    fidelity_minus_list.append(fs["fidelity_minus"])
                    sparsity_list.append(fs["sparsity"])
                except Exception as e_fs:
                    print(
                        f"Warning: fidelity/sparsity failed on graph {i} for {method_name}: {e_fs}"
                    )

                # Generate detailed visualizations
                method_clean = (
                    method_name.replace("(", "").replace(")", "").replace(" ", "_")
                )

                # Save visualizations
                # title = f"Case 1.1 EQGC: {method_name} - Node Importance Scores (Graph {i})"
                title = ""
                filename = f"case_1_1_eqgc_{method_clean}_node_importance_graph_{i}"

                if is_qlime:
                    # Save probability cloud visualization for QLIME
                    # title_cloud = f"Case 1.1 EQGC: {method_name} - Uncertainty Analysis & Probability Clouds (Graph {i})"
                    title_cloud = ""
                    filename_cloud = (
                        f"case_1_1_eqgc_{method_clean}_uncertainty_analysis_graph_{i}"
                    )
                    plot_probability_clouds(
                        graph,
                        explanation_results,
                        title_cloud,
                        filename_cloud,
                        case_1_1_graphs_dir,
                        target_nodes,
                        rescale_scores=rescale_scores,
                    )

                save_graph_with_scores(
                    graph,
                    scores,
                    title,
                    filename,
                    case_1_1_graphs_dir,
                    target_nodes,
                    rescale_scores,
                )

                # title = f"Case 1.1 EQGC: {method_name} - Top-10 Most Important Nodes (Graph {i})"
                title = ""
                filename = f"case_1_1_eqgc_{method_clean}_top10_ranking_graph_{i}"

                plot_top_k_scores(
                    scores,
                    title,
                    filename,
                    case_1_1_graphs_dir,
                    k=10,
                    target_nodes=target_nodes,
                    rescale_scores=rescale_scores,
                )

                # Save explanation scores and graph data for later plot recreation
                save_explanation_scores(
                    graph,
                    scores,
                    explanation_results if is_qlime else None,
                    method_name,
                    i,
                    target_nodes,
                    case_1_1_metrics_dir,
                )

                sample_count += 1

            except Exception as e:
                print(f"Error in {method_name}: {e}")
                import traceback

                traceback.print_exc()
                continue

        if top1_scores:
            key = f"EQGC_{method_name}"
            results[key] = {
                "top1": np.mean(top1_scores),
                "top3": np.mean(top3_scores),
                "top1_std": np.std(top1_scores),
                "top3_std": np.std(top3_scores),
            }

        # Save aggregated fidelity/sparsity for this method
        if fidelity_plus_list:
            fid_payload = {
                "fidelity_plus_mean": float(np.mean(fidelity_plus_list)),
                "fidelity_plus_std": float(np.std(fidelity_plus_list)),
                "fidelity_minus_mean": float(np.mean(fidelity_minus_list))
                if fidelity_minus_list
                else None,
                "fidelity_minus_std": float(np.std(fidelity_minus_list))
                if fidelity_minus_list
                else None,
                "sparsity_mean": float(np.mean(sparsity_list))
                if sparsity_list
                else None,
                "sparsity_std": float(np.std(sparsity_list)) if sparsity_list else None,
            }
            fidelity_summary[method_name] = fid_payload

        # Add baselines (only on sampled graphs)
        random_top1 = []
        random_top3 = []

        for i, (graph, target_nodes) in enumerate(zip(test_graphs, test_targets)):
            if len(target_nodes) == 0:
                continue

            # Only compute baseline for sampled graphs
            if i not in explanation_indices:
                continue

            # Random baseline
            random_scores = random_explainer(graph, "nodes")
            random_top1.append(top_k_accuracy(random_scores, target_nodes, 1))
            random_top3.append(top_k_accuracy(random_scores, target_nodes, 3))

        results["EQGC_Random"] = {
            "top1": np.mean(random_top1),
            "top3": np.mean(random_top3),
            "top1_std": np.std(random_top1),
            "top3_std": np.std(random_top3),
        }

    # Save results
    save_metrics(results, "case_1_1_eqgc_accuracy_results", case_1_1_metrics_dir)
    if fidelity_summary:
        save_metrics(
            fidelity_summary, "case_1_1_eqgc_fidelity_sparsity", case_1_1_metrics_dir
        )

    # Save dataset statistics
    dataset_stats = {
        "train_data_size": len(train_data),
        "test_data_size": len(test_data),
        "train_cycles": sum(1 for d in train_data if d.y.item() == 0),
        "train_wheels": sum(1 for d in train_data if d.y.item() == 1),
        "test_wheels": len(test_data),
        # "input_dim": input_dim,
        "max_nodes": max_nodes,
        "epochs": epochs,
        "model_type": "EQGC",
    }

    save_metrics(
        dataset_stats, "case_1_1_eqgc_dataset_statistics", case_1_1_metrics_dir
    )

    # Save graph data summary for plot recreation
    save_graph_data_summary(test_graphs, test_targets, case_1_1_metrics_dir, "Case 1.1")

    # Display results
    print("\n=== Case 1.1 EQGC Results ===")
    print(f"{'Method':<25} {'Top-1 Acc':<12} {'Top-3 Acc':<12}")
    print("-" * 50)
    for method, scores in results.items():
        print(
            f"{method:<25} {scores['top1']:.3f}±{scores['top1_std']:.3f} {scores['top3']:.3f}±{scores['top3_std']:.3f}"
        )

    return results


def run_case_1_2(
    device,
    case_1_2_graphs_dir,
    case_1_2_metrics_dir,
    # Ranges for n1 and n2 (training: n1+n2 ≤ 12, testing: n1+n2 ≤ 16, n≥5 for clear hubs)
    train_data_orders: list = [4, 6, 7],
    test_data_orders: list = [5, 8],
    epochs=40,
    perturbation_type: PerturbationType = PerturbationType.RANDOM,
    model_checkpoint_path: str | Path | None = None,
    max_explanation_samples: int = 10,
    n_surrogates: int = 25,
    case_1_2_group_lam: float = 1e-2,
    rescale_scores: bool = False,
):
    """
    Case 1.2: Two Nodes Target with EQGC

    Args:
        train_data_orders (list) : for training data component sizes
        test_data_orders (list) : for testing data component sizes
        Total nodes: training n1+n2 ≤ 12, testing n1+n2 ≤ 16
        perturbation_type: Strategy for graph perturbations in explanations
        model_checkpoint_path: Optional path to saved model checkpoint. If provided, loads model instead of training.

    """
    print("\n=== Case 1.2: Two Nodes Target with EQGC ===")

    # Generate dataset
    train_data = []
    test_data = []

    # Training data with specified ranges
    for n1 in train_data_orders:
        for n2 in train_data_orders:
            for j in range(10):  # Multiple samples per configuration
                # Ensure total nodes don't exceed 12 for training
                if n1 + n2 > 12:
                    continue

                # Two-connected-wheel (positive class - has 2 hub nodes)
                data, _ = create_two_connected_wheel_graph(
                    n1, n2, device=device, randomize_hubs=False
                )
                data.y = torch.tensor(1, device=device, dtype=torch.long)  # Wheel = 1
                train_data.append(data)

                # Two-connected-cycle (negative class - no hub nodes)
                data, _ = create_two_connected_cycle_graph(n1, n2, device=device)
                data.y = torch.tensor(0, device=device, dtype=torch.long)  # Cycle = 0
                train_data.append(data)

                # Mixed graph (positive class - has 1 hub node, but still target class)
                data, _ = create_mixed_graph(
                    n1, n2, device=device, randomize_hubs=False
                )
                data.y = torch.tensor(
                    1, device=device, dtype=torch.long
                )  # Mixed = 1 (has hub)
                train_data.append(data)

    # Test data - focus on two-connected-wheel graphs (target class)
    test_graphs = []
    test_targets = []
    for n1 in test_data_orders:
        for n2 in test_data_orders:
            for j in range(10):  # Multiple samples per configuration
                # Ensure total nodes don't exceed 16 for testing
                if n1 + n2 > 16:
                    continue

                data, hubs = create_two_connected_wheel_graph(
                    n1, n2, device=device, randomize_hubs=False
                )
                data.y = torch.tensor(1, device=device, dtype=torch.long)  # Wheel = 1
                test_data.append(data)
                test_graphs.append(data)
                test_targets.append(hubs if hubs else [])

    # Calculate max_nodes and validate qubit constraints
    all_graphs = train_data + test_data
    max_nodes = max(g.x.size(0) for g in all_graphs)
    print(f"Maximum nodes in Case 1.2 dataset: {max_nodes}")
    print(f"Total nodes allowed: training ≤ 12, testing ≤ 16 (actual max: {max_nodes})")

    # Validate that we stay within the node limits
    if max_nodes > 16:
        raise ValueError(f"Graph size {max_nodes} exceeds maximum limit of 16 nodes!")

    # Validate graphs (similar to case 1.1)
    def validate_graph(graph, graph_type, index):
        num_nodes = graph.x.size(0)
        if graph.edge_index.numel() > 0:
            max_idx = graph.edge_index.max().item()
            min_idx = graph.edge_index.min().item()
            if not (max_idx < num_nodes and min_idx >= 0):
                print(f"Invalid {graph_type} graph at index {index}:")
                print(f" num_nodes: {num_nodes}")
                print(f" edge_index range: [{min_idx}, {max_idx}]")
                print(f" edge_index shape: {graph.edge_index.shape}")
                raise ValueError(f"Graph validation failed for {graph_type}[{index}]")

    print("Validating training graphs...")
    for i, graph in enumerate(train_data):
        validate_graph(graph, "train", i)
    print("Validating test graphs...")
    for i, graph in enumerate(test_data):
        validate_graph(graph, "test", i)
    print("All graphs validated successfully.")

    print(f"Training dataset size: {len(train_data)}")
    print(f"Test dataset size: {len(test_data)}")
    print(
        f"Training data ranges: n1,n2 ∈ [{train_data_orders[0]}, {train_data_orders[1]})"
    )
    print(f"Test data ranges: n1,n2 ∈ [{test_data_orders[0]}, {test_data_orders[1]})")

    # Save sample graphs
    sample_and_save_graphs(
        train_data,
        test_data,
        case_1_2_graphs_dir,
        # num_samples=max(len(train_data), len(test_data)),  # NOTE: Use to plot all graphs and exit
        case_prefix="Case 1.2",
    )
    # exit()  # NOTE: Use to plot all graphs and exit

    # Create data loaders
    train_loader = DataLoader(train_data, batch_size=1, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=1, shuffle=False)

    results = {}

    # ACC_SKIP_THRESH = 0.0  # Threshold for skipping explanation generation

    print("\nTesting EQGC...")

    # Load or create model
    if model_checkpoint_path is not None:
        model, checkpoint_extra = load_model_checkpoint(model_checkpoint_path, device)
        print(
            f"Loaded model trained for {checkpoint_extra.get('epochs', 'unknown')} epochs"
        )
        # Skip training since we loaded a checkpoint
    else:
        print("No checkpoint provided, creating and training new model...")
        model = EQGCModel(
            n_layers=2,
            qb_per_node=1,
            init_u3=False,  # NOTE: Needs feat len = 2
            mlp_hidden_dim=32,
            mlp_n_outputs=1,
            device=device,
            quantum_shots=2000,
        ).to(device)

        # Train model with loss tracking
        loss_log_file = case_1_2_metrics_dir / "training_loss_case_1_2.json"
        train_model(
            model,
            train_loader,
            epochs=epochs,
            loss_log_file=str(loss_log_file),
            eval_loader=test_loader,
        )

        # Save checkpoint
        save_model_checkpoint(
            model,
            out_dir=case_1_2_metrics_dir,
            filename="eqgc_model_case_1_2.pt",
            extra={
                "epochs": epochs,
                "train_orders": train_data_orders,
                "test_orders": test_data_orders,
                # NOTE: Model non-agnostic
                "n_layers": model.n_layers,
                "mlp_hidden_dim": model.mlp_hidden_dim,
                "mlp_n_outputs": model.mlp_n_outputs,
                "init_u3": model.init_u3,
                "qb_per_node": model.qb_per_node,
                "quantum_shots": model.quantum_shots,
            },
        )

    # Evaluate model (accuracy + extended metrics)
    accuracy = evaluate_model(model, test_loader)
    print(f"EQGC Model accuracy: {accuracy:.3f}")
    # Print final raw test scores (logits and probabilities)
    print_eval_raw_scores(model, test_loader, header="Final Test Raw Scores (Case 1.2)")
    binary_metrics = evaluate_binary_metrics(model, test_loader)
    save_metrics(binary_metrics, "case_1_2_eqgc_binary_metrics", case_1_2_metrics_dir)

    # if accuracy < ACC_SKIP_THRESH:
    #     print(
    #         f"EQGC model accuracy {accuracy:.3f} below threshold {ACC_SKIP_THRESH}, skipping explanation."
    #     )
    #     return {}

    # Test explanation methods
    methods = {
        # CHECK: Uncomment after fix # FIXME:
        # "StGraphLIME (Fused)": StGraphLIME(
        #     model=model,
        #     regularization="fused",
        #     lam=1.0,  # TODOLATER: # FIXME: Later - lam vals + edges=not None
        #     mu=1e-7,
        #     perturbation_type=perturbation_type,
        # ),
        "QGLIME (Logistic)": QLIMEExplainer(
            model=model,
            surrogate_type="logistic",
            perturbation_type=perturbation_type,
            n_surrogates=n_surrogates,
            confidence_level=0.9,
        ),
        "QGLIME (HSIC-L1)": QLIMEExplainer(
            model=model,
            surrogate_type="hsic_l1",
            lam=1e-6,
            perturbation_type=perturbation_type,
            n_surrogates=n_surrogates,
            confidence_level=0.9,
        ),
        "QGLIME (HSIC-Group)": QLIMEExplainer(
            model=model,
            surrogate_type="hsic_group",
            lam=case_1_2_group_lam,
            perturbation_type=perturbation_type,
            n_surrogates=n_surrogates,
            confidence_level=0.9,
        ),
        "StGraphLIME (L1)": StGraphLIME(
            model=model,
            regularization="l1",
            lam=1e-8,  # NOTE: From original STGLIME paper for 1_2
            perturbation_type=perturbation_type,
        ),
        "StGraphLIME (Group)": StGraphLIME(
            model=model,
            regularization="group",
            lam=1e-7,  # NOTE: From original STGLIME paper for 1_2
            perturbation_type=perturbation_type,
        ),
        # CHECK: Uncomment after fix # FIXME:
        # "QLIME (HSIC-Fused)": QLIMEExplainer(
        #     model=model,
        #     surrogate_type="hsic_fused",
        #     lam=1.0,
        #     mu=1.0,
        #     perturbation_type=perturbation_type,
        #     n_surrogates=n_surrogates,
        #     confidence_level=0.9,
        #     verbose=False,
        # ),
    }

    # Generate explanation visualizations
    save_test_graph_explanations(
        test_graphs,
        test_targets,
        methods,
        case_1_2_graphs_dir,
        "Case 1.2 EQGC",
        device,
        num_samples=3,
        rescale_scores=rescale_scores,
    )

    fidelity_summary_1_2: dict[str, dict[str, float]] = {}

    # Sample up to max_explanation_samples graphs for detailed explanation visualization
    valid_graph_indices = [
        i for i, target_nodes in enumerate(test_targets) if len(target_nodes) == 2
    ]

    if len(valid_graph_indices) > max_explanation_samples:
        explanation_indices = random.sample(
            valid_graph_indices, max_explanation_samples
        )
    else:
        explanation_indices = valid_graph_indices

    print(
        f"Case 1.2: Selected {len(explanation_indices)} graphs out of {len(valid_graph_indices)} valid graphs for detailed explanation"
    )
    print(f"Case 1.2: Explanation graph indices: {explanation_indices}")

    for method_name, explainer in methods.items():
        both_2_scores = []
        both_6_scores = []
        one_2_scores = []
        one_6_scores = []
        sample_count = 0  # To track if we saved confidence metrics (once per method)
        is_qlime = method_name.startswith("QGLIME")
        fidelity_plus_list = []
        fidelity_minus_list = []
        sparsity_list = []

        # Compute explanation accuracy only on sampled graphs
        for i, (graph, target_nodes) in enumerate(zip(test_graphs, test_targets)):
            if len(target_nodes) != 2:
                continue

            # Only process graphs selected for explanation
            if i not in explanation_indices:
                continue

            try:
                if is_qlime:
                    # QLIME returns detailed results
                    try:
                        explanation_results = explainer.explain_nodes(
                            graph, device, num_samples=200, num_remove=4
                        )

                        if (
                            explanation_results is None
                            or "mean_scores" not in explanation_results
                        ):
                            print(
                                f"Warning: QLIME returned invalid results for {method_name}"
                            )
                            continue

                        scores = explanation_results["mean_scores"]

                        # Ensure scores is a numpy array
                        if isinstance(scores, dict):
                            print(f"Warning: scores is dict with keys: {scores.keys()}")
                            # If scores is a dict, convert values to array
                            scores = np.array(list(scores.values()))
                        elif not isinstance(scores, np.ndarray):
                            scores = np.array(scores)

                        # Ensure it's 1D and valid
                        if scores.ndim > 1:
                            scores = scores.flatten()

                        # Check if we have valid scores
                        if len(scores) == 0:
                            print(f"Warning: Empty scores array for {method_name}")
                            continue

                    except Exception as qlime_error:
                        print(f"Error in QLIME {method_name}: {qlime_error}")
                        continue

                    # Compute confidence metrics for QLIME
                    confidence_metrics = explainer.compute_confidence_metrics(
                        explanation_results, target_nodes
                    )

                    # Save confidence metrics (once per method)
                    if sample_count == 0:  # Save once per method
                        conf_filename = f"case_1_2_eqgc_{method_name.lower().replace(' ', '_').replace('(', '').replace(')', '')}_confidence_metrics"
                        save_metrics(
                            confidence_metrics, conf_filename, case_1_2_metrics_dir
                        )

                    # Additional SII metrics for Case 1.2
                    try:
                        indiv = explanation_results.get("individual_scores")
                        if isinstance(indiv, list):
                            indiv = np.array(indiv)
                        if (
                            isinstance(indiv, np.ndarray)
                            and indiv.ndim == 2
                            and indiv.shape[1] == graph.x.size(0)
                        ):
                            IQR = compute_iqr(indiv)
                            TIP_2 = compute_tip(indiv, k=2)
                            TIP_6 = compute_tip(indiv, k=6)
                            FP = compute_flip_probabilities(model, graph, trials=20)
                            SII = [
                                (
                                    float(TIP_2[v]),
                                    float(TIP_6[v]),
                                    float(IQR[v]),
                                    float(FP[v]),
                                )
                                for v in range(graph.x.size(0))
                            ]

                            # Save per-graph SII JSON
                            sii_payload = {
                                "graph_index": i,
                                "method": method_name,
                                "TIP_2": TIP_2.tolist(),
                                "TIP_6": TIP_6.tolist(),
                                "IQR": IQR.tolist(),
                                "FP": FP.tolist(),
                                "SII": SII,
                            }
                            save_metrics(
                                sii_payload,
                                f"case_1_2_graph_{i}_{method_name.lower().replace(' ', '_').replace('(', '').replace(')', '')}_sii",
                                case_1_2_metrics_dir,
                            )

                            hist_dir = (
                                case_1_2_graphs_dir
                                / "node_score_hists"
                                / method_name.replace(" ", "_")
                                .replace("(", "")
                                .replace(")", "")
                            )
                            plot_node_histograms(
                                indiv, hist_dir, prefix=f"case1_2_graph{i}"
                            )

                            save_graph_with_scores(
                                graph,
                                TIP_2,
                                # f"Case 1.2 EQGC: {method_name} - TIP_2 Heatmap (Graph {i})",
                                "",
                                f"case_1_2_{method_name.replace(' ', '_').replace('(', '').replace(')', '')}_TIP_2_graph_{i}",
                                case_1_2_graphs_dir,
                                target_nodes,
                                rescale_scores,
                            )
                            save_graph_with_scores(
                                graph,
                                TIP_6,
                                # f"Case 1.2 EQGC: {method_name} - TIP_6 Heatmap (Graph {i})",
                                "",
                                f"case_1_2_{method_name.replace(' ', '_').replace('(', '').replace(')', '')}_TIP_6_graph_{i}",
                                case_1_2_graphs_dir,
                                target_nodes,
                                rescale_scores,
                            )
                            save_graph_with_scores(
                                graph,
                                IQR,
                                # f"Case 1.2 EQGC: {method_name} - IQR Heatmap (Graph {i})",
                                "",
                                f"case_1_2_{method_name.replace(' ', '_').replace('(', '').replace(')', '')}_IQR_graph_{i}",
                                case_1_2_graphs_dir,
                                target_nodes,
                                rescale_scores,
                            )
                            save_graph_with_scores(
                                graph,
                                FP,
                                # f"Case 1.2 EQGC: {method_name} - Flip Probability Heatmap (Graph {i})",
                                "",
                                f"case_1_2_{method_name.replace(' ', '_').replace('(', '').replace(')', '')}_FP_graph_{i}",
                                case_1_2_graphs_dir,
                                target_nodes,
                                rescale_scores,
                            )
                    except Exception as e_metrics:
                        print(
                            f"Warning computing SII metrics for graph {i}, {method_name}: {e_metrics}"
                        )
                else:
                    # Regular explainer
                    scores = explainer.explain_nodes(
                        graph, device, num_samples=200, num_remove=4
                    )

                    # Ensure scores is a numpy array for consistency
                    if hasattr(scores, "cpu"):  # PyTorch tensor
                        scores = scores.cpu().numpy()
                    elif not isinstance(scores, np.ndarray):
                        scores = np.array(scores)

                both_2_scores.append(both_nodes_accuracy(scores, target_nodes, 2))
                both_6_scores.append(both_nodes_accuracy(scores, target_nodes, 6))
                one_2_scores.append(
                    min(1.0, top_k_accuracy(scores, target_nodes, 2) * 2)
                )
                one_6_scores.append(
                    min(1.0, top_k_accuracy(scores, target_nodes, 6) * 2)
                )

                # Fidelity/Sparsity
                try:
                    k_budget = min(3, graph.x.size(0))
                    fs = compute_fidelity_sparsity(model, graph, scores, k=k_budget)
                    fidelity_plus_list.append(fs["fidelity_plus"])
                    fidelity_minus_list.append(fs["fidelity_minus"])
                    sparsity_list.append(fs["sparsity"])
                except Exception as e_fs:
                    print(
                        f"Warning: fidelity/sparsity failed on graph {i} for {method_name}: {e_fs}"
                    )

                # Generate detailed visualizations
                method_clean = (
                    method_name.replace("(", "").replace(")", "").replace(" ", "_")
                )

                # Save visualizations
                # title = f"Case 1.2 EQGC: {method_name} - Node Importance Scores (Graph {i})"
                title = ""
                filename = f"case_1_2_eqgc_{method_clean}_node_importance_graph_{i}"

                if is_qlime:
                    # Save probability cloud visualization for QLIME
                    # title_cloud = f"Case 1.2 EQGC: {method_name} - Uncertainty Analysis & Probability Clouds (Graph {i})"
                    title_cloud = ""
                    filename_cloud = (
                        f"case_1_2_eqgc_{method_clean}_uncertainty_analysis_graph_{i}"
                    )
                    plot_probability_clouds(
                        graph,
                        explanation_results,
                        title_cloud,
                        filename_cloud,
                        case_1_2_graphs_dir,
                        target_nodes,
                        rescale_scores=rescale_scores,
                    )

                save_graph_with_scores(
                    graph,
                    scores,
                    title,
                    filename,
                    case_1_2_graphs_dir,
                    target_nodes,
                    rescale_scores,
                )

                # title = f"Case 1.2 EQGC: {method_name} - Top-10 Most Important Nodes (Graph {i + 1})"
                title = ""
                filename = f"case_1_2_eqgc_{method_clean}_top10_ranking_graph_{i}"

                plot_top_k_scores(
                    scores,
                    title,
                    filename,
                    case_1_2_graphs_dir,
                    k=10,
                    target_nodes=target_nodes,
                    rescale_scores=rescale_scores,
                )

                # Save explanation scores and graph data for later plot recreation
                save_explanation_scores(
                    graph,
                    scores,
                    explanation_results if is_qlime else None,
                    method_name,
                    i,
                    target_nodes,
                    case_1_2_metrics_dir,
                )

                sample_count += 1

            except Exception as e:
                print(f"Error in {method_name}: {e}")
                import traceback

                traceback.print_exc()
                continue

        if both_2_scores:
            key = f"EQGC_{method_name}"
            results[key] = {
                "both_2": np.mean(both_2_scores),
                "both_6": np.mean(both_6_scores),
                "one_2": np.mean(one_2_scores),
                "one_6": np.mean(one_6_scores),
                "both_2_std": np.std(both_2_scores),
                "both_6_std": np.std(both_6_scores),
                "one_2_std": np.std(one_2_scores),
                "one_6_std": np.std(one_6_scores),
            }

        if fidelity_plus_list:
            fid_payload = {
                "fidelity_plus_mean": float(np.mean(fidelity_plus_list)),
                "fidelity_plus_std": float(np.std(fidelity_plus_list)),
                "fidelity_minus_mean": float(np.mean(fidelity_minus_list))
                if fidelity_minus_list
                else None,
                "fidelity_minus_std": float(np.std(fidelity_minus_list))
                if fidelity_minus_list
                else None,
                "sparsity_mean": float(np.mean(sparsity_list))
                if sparsity_list
                else None,
                "sparsity_std": float(np.std(sparsity_list)) if sparsity_list else None,
            }
            fidelity_summary_1_2[method_name] = fid_payload

        # Add baselines (only on sampled graphs)
        random_both_2 = []
        random_both_6 = []
        random_one_2 = []
        random_one_6 = []

        for i, (graph, target_nodes) in enumerate(zip(test_graphs, test_targets)):
            if len(target_nodes) != 2:
                continue

            # Only compute baseline for sampled graphs
            if i not in explanation_indices:
                continue

            # Random baseline
            random_scores = random_explainer(graph, "nodes")
            random_both_2.append(both_nodes_accuracy(random_scores, target_nodes, 2))
            random_both_6.append(both_nodes_accuracy(random_scores, target_nodes, 6))
            random_one_2.append(
                min(1.0, top_k_accuracy(random_scores, target_nodes, 2) * 2)
            )
            random_one_6.append(
                min(1.0, top_k_accuracy(random_scores, target_nodes, 6) * 2)
            )

        if random_both_2:  # Only add if we have data
            results["EQGC_Random"] = {
                "both_2": np.mean(random_both_2),
                "both_6": np.mean(random_both_6),
                "one_2": np.mean(random_one_2),
                "one_6": np.mean(random_one_6),
                "both_2_std": np.std(random_both_2),
                "both_6_std": np.std(random_both_6),
                "one_2_std": np.std(random_one_2),
                "one_6_std": np.std(random_one_6),
            }

    # Save results
    save_metrics(results, "case_1_2_eqgc_accuracy_results", case_1_2_metrics_dir)
    if fidelity_summary_1_2:
        save_metrics(
            fidelity_summary_1_2,
            "case_1_2_eqgc_fidelity_sparsity",
            case_1_2_metrics_dir,
        )

    # Save dataset statistics
    dataset_stats = {
        "train_data_size": len(train_data),
        "test_data_size": len(test_data),
        "train_two_wheels": sum(1 for d in train_data if d.y.item() == 1),
        "train_two_cycles": sum(1 for d in train_data if d.y.item() == 0),
        "test_two_wheels": len(test_data),
        "max_nodes": max_nodes,
        "epochs": epochs,
        "model_type": "EQGC",
    }

    save_metrics(
        dataset_stats, "case_1_2_eqgc_dataset_statistics", case_1_2_metrics_dir
    )

    # Save graph data summary for plot recreation
    save_graph_data_summary(test_graphs, test_targets, case_1_2_metrics_dir, "Case 1.2")

    # Display results
    print("\n=== Case 1.2 EQGC Results ===")
    print(f"{'Method':<25} {'Both@2':<8} {'Both@6':<8} {'One@2':<8} {'One@6':<8}")
    print("-" * 60)
    for method, scores in results.items():
        print(
            f"{method:<25} {scores['both_2']:.3f} {scores['both_6']:.3f} {scores['one_2']:.3f} {scores['one_6']:.3f}"
        )

    return results


def extract_seed_from_model_path(model_path: str | Path) -> int | None:
    """
    Extract seed from model path.

    Expected pattern: .../xeqgc_YYYYMMDD_HHMMSS_seedN_caseX_X_perturbation/case_X_X/eqgc_model_case_X_X.pt
    Returns the seed number or None if not found.

    """
    path_str = str(model_path)

    # Look for seed pattern in path
    match = re.search(r"seed(\d+)", path_str)
    if match:
        return int(match.group(1))
    return None


def extract_case_from_model_path(model_path: str | Path) -> str | None:
    """
    Extract case from model path.

    Expected patterns:
    - .../case_1_1/eqgc_model_case_1_1.pt -> "1.1"
    - .../case_1_2/eqgc_model_case_1_2.pt -> "1.2"

    Returns the case string or None if not found.
    """
    path_str = str(model_path)

    # Look for case pattern in path
    match = re.search(r"case_1_([12])", path_str)
    if match:
        case_num = match.group(1)
        return f"1.{case_num}"
    return None


def extract_perturbation_type_from_model_path(model_path: str | Path) -> str | None:
    """
    Extract perturbation type from model path.

    Expected patterns:
    - .../_random/... -> "random"
    - .../_random_walk/... -> "random_walk"

    Returns the perturbation type string or None if not found.

    """
    path_str = str(model_path)

    # Look for perturbation type pattern in path
    if "_random_walk" in path_str:
        return "random_walk"
    elif "_random" in path_str:
        return "random"
    return None


def setup_directories_from_model_path(
    model_path: str | Path, case: str, perturbation_type=None
) -> tuple[Path, Path, Path, Path, Path, Path, Path, str]:
    """
    Setup directories based on existing model path.
    Creates gen_exps directory structure within the original model's results directory.

    Args:
        model_path: Path to the model checkpoint
        case: Case identifier ("1.1", "1.2", or "both")

    Returns:
        Same tuple as setup_directories()
    """
    model_path = Path(model_path)

    # Find the original results directory (go up until we find the xeqgc_* directory)
    current = model_path.parent
    while current.name != "/" and not current.name.startswith("xeqgc_"):
        current = current.parent

    if not current.name.startswith("xeqgc_"):
        raise ValueError(
            f"Could not find original results directory from model path: {model_path}"
        )

    # Create final_save structure
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    gen_exp_name = f"case_{case.replace('.', '_')}"
    if perturbation_type is not None:
        gen_exp_name += f"_{perturbation_type.value}"
    # Optional run tag (e.g. the lambda of a sweep run) so concurrent or repeated
    # runs never share a folder; unset -> folder name exactly as before.
    if os.environ.get("EQGC_RUN_TAG"):
        gen_exp_name += f"_{os.environ['EQGC_RUN_TAG']}"
    
    # Create parent results directory with timestamp
    parent_results_dir = Path("../../final_results") / f"final_results_{timestamp}"
    results_dir = parent_results_dir / "node" / gen_exp_name
    graphs_dir = results_dir / "graph_imgs"
    metrics_dir = results_dir

    # Create separate subdirectories for each case
    case_1_1_graphs_dir = graphs_dir / "case_1_1"
    case_1_2_graphs_dir = graphs_dir / "case_1_2"
    case_1_1_metrics_dir = metrics_dir / "case_1_1"
    case_1_2_metrics_dir = metrics_dir / "case_1_2"

    # Create directories
    results_dir.mkdir(parents=True, exist_ok=True)
    graphs_dir.mkdir(parents=True, exist_ok=True)
    case_1_1_graphs_dir.mkdir(parents=True, exist_ok=True)
    case_1_2_graphs_dir.mkdir(parents=True, exist_ok=True)
    case_1_1_metrics_dir.mkdir(parents=True, exist_ok=True)
    case_1_2_metrics_dir.mkdir(parents=True, exist_ok=True)

    print("Using model-based directory structure:")
    print(f"Original model dir: {current}")
    print(f"Results will be saved to: {results_dir}")
    print(f"Selected case(s): {case}")
    if case in ["1.1", "both"]:
        print(f"Case 1.1 graphs: {case_1_1_graphs_dir}")
        print(f"Case 1.1 metrics: {case_1_1_metrics_dir}")
    if case in ["1.2", "both"]:
        print(f"Case 1.2 graphs: {case_1_2_graphs_dir}")
        print(f"Case 1.2 metrics: {case_1_2_metrics_dir}")

    return (
        results_dir,
        graphs_dir,
        metrics_dir,
        case_1_1_graphs_dir,
        case_1_2_graphs_dir,
        case_1_1_metrics_dir,
        case_1_2_metrics_dir,
        timestamp,
    )


def setup_directories(exp_name, seed=None, case=None, perturbation_type=None):
    """Setup results directories (uses base.RES_ROOT)."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    postfix = f"{exp_name}_{timestamp}"
    if seed is not None:
        postfix += f"_seed{seed}"
    if case is not None:
        postfix += f"_case{case.replace('.', '_')}"
    if perturbation_type is not None:
        postfix += f"_{perturbation_type.value}"
    # Use final_save structure instead of RES_ROOT
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = Path("./final_results") / "node" / postfix / timestamp
    graphs_dir = results_dir / "graph_imgs"
    metrics_dir = results_dir

    # Create separate subdirectories for each case
    case_1_1_graphs_dir = graphs_dir / "case_1_1"
    case_1_2_graphs_dir = graphs_dir / "case_1_2"
    case_1_1_metrics_dir = metrics_dir / "case_1_1"
    case_1_2_metrics_dir = metrics_dir / "case_1_2"

    # Create directories
    results_dir.mkdir(parents=True, exist_ok=True)
    graphs_dir.mkdir(parents=True, exist_ok=True)
    case_1_1_graphs_dir.mkdir(parents=True, exist_ok=True)
    case_1_2_graphs_dir.mkdir(parents=True, exist_ok=True)
    case_1_1_metrics_dir.mkdir(parents=True, exist_ok=True)
    case_1_2_metrics_dir.mkdir(parents=True, exist_ok=True)

    print(f"Results will be saved to: {results_dir}")
    print(f"Case 1.1 graphs: {case_1_1_graphs_dir}")
    print(f"Case 1.2 graphs: {case_1_2_graphs_dir}")
    print(f"Case 1.1 metrics: {case_1_1_metrics_dir}")
    print(f"Case 1.2 metrics: {case_1_2_metrics_dir}")

    return (
        results_dir,
        graphs_dir,
        metrics_dir,
        case_1_1_graphs_dir,
        case_1_2_graphs_dir,
        case_1_1_metrics_dir,
        case_1_2_metrics_dir,
        timestamp,
    )


def setup_explanation_directories(model_dir, case=None, perturbation_type=None):
    """Setup gen_exps directories for explanations after training."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    gen_exp_name = f"case_{case.replace('.', '_')}" if case else "explanations"
    if perturbation_type is not None:
        gen_exp_name += f"_{perturbation_type.value}"
    # Optional run tag (e.g. the lambda of a sweep run) so concurrent or repeated
    # runs never share a folder; unset -> folder name exactly as before.
    if os.environ.get("EQGC_RUN_TAG"):
        gen_exp_name += f"_{os.environ['EQGC_RUN_TAG']}"

    # Create parent results directory with timestamp
    parent_results_dir = Path("../../final_results") / f"final_results_{timestamp}"
    results_dir = parent_results_dir / "node" / gen_exp_name
    graphs_dir = results_dir / "graph_imgs"
    metrics_dir = results_dir

    # Create separate subdirectories for each case
    case_1_1_graphs_dir = graphs_dir / "case_1_1"
    case_1_2_graphs_dir = graphs_dir / "case_1_2"
    case_1_1_metrics_dir = metrics_dir / "case_1_1"
    case_1_2_metrics_dir = metrics_dir / "case_1_2"

    # Create directories
    results_dir.mkdir(parents=True, exist_ok=True)
    graphs_dir.mkdir(parents=True, exist_ok=True)
    case_1_1_graphs_dir.mkdir(parents=True, exist_ok=True)
    case_1_2_graphs_dir.mkdir(parents=True, exist_ok=True)
    case_1_1_metrics_dir.mkdir(parents=True, exist_ok=True)
    case_1_2_metrics_dir.mkdir(parents=True, exist_ok=True)

    print("Setup explanation directories:")
    print(f"Results will be saved to: {results_dir}")
    print(f"Case 1.1 graphs: {case_1_1_graphs_dir}")
    print(f"Case 1.2 graphs: {case_1_2_graphs_dir}")
    print(f"Case 1.1 metrics: {case_1_1_metrics_dir}")
    print(f"Case 1.2 metrics: {case_1_2_metrics_dir}")

    return (
        results_dir,
        graphs_dir,
        metrics_dir,
        case_1_1_graphs_dir,
        case_1_2_graphs_dir,
        case_1_1_metrics_dir,
        case_1_2_metrics_dir,
        timestamp,
    )


# Baseline comparison visualization for EQGC results
def create_baseline_comparison(case_1_1_results, case_1_2_results, results_dir):
    """Create detailed baseline comparison plots for EQGC experiments"""
    setup_plotting_style()

    # Create baseline_plots directory
    baseline_plots_dir = results_dir / "baseline_plots"
    baseline_plots_dir.mkdir(exist_ok=True)

    # Case 1.1 baseline comparison
    if case_1_1_results:
        plt.figure(figsize=(8, 6))
        methods = []
        scores = []
        colors = []

        for method, result in case_1_1_results.items():
            if "EQGC" in method:
                clean_method = method.replace("EQGC_", "")
                methods.append(clean_method)
                scores.append(result["top1"])

                # Assign colors based on specific method patterns to avoid conflicts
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
                    colors.append("coral")  # fallback for other QLIME variants
                else:
                    colors.append("gray")

        bars = plt.bar(list(range(len(methods))), scores, color=colors, alpha=0.7)
        # plt.title("Case 1.1: All Methods (EQGC)")
        plt.ylabel("Top-1 Accuracy")
        plt.xticks(list(range(len(methods))))
        plt.gca().set_xticklabels(methods, rotation=45, ha="right")
        plt.ylim(0, 1.0)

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
        plt.savefig(
            baseline_plots_dir / "case_1_1_baseline_comparison.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

    # Case 1.2 baseline comparison
    if case_1_2_results:
        plt.figure(figsize=(8, 6))
        methods = []
        scores = []
        colors = []

        for method, result in case_1_2_results.items():
            if "EQGC" in method:  # Remove the "max" filter since we don't use pooling
                clean_method = method.replace("EQGC_", "")
                methods.append(clean_method)
                scores.append(result["both_2"])

                # Assign colors based on specific method patterns to avoid conflicts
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
                    colors.append("coral")  # fallback for other QLIME variants
                else:
                    colors.append("gray")

        bars = plt.bar(list(range(len(methods))), scores, color=colors, alpha=0.7)
        # plt.title("Case 1.2: All Methods (EQGC)")
        plt.ylabel("Top-2 Accuracy")
        plt.xticks(list(range(len(methods))))
        plt.gca().set_xticklabels(methods, rotation=45, ha="right")
        plt.ylim(0, 1.0)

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
        plt.savefig(
            baseline_plots_dir / "case_1_2_baseline_comparison.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

    print(f"Saved baseline comparison plots to {baseline_plots_dir}")


def plot_training_loss_curves(case_1_1_metrics_dir, case_1_2_metrics_dir, results_dir):
    """Plot training loss curves for both cases"""
    import json
    import matplotlib.pyplot as plt

    plt.figure(figsize=(12, 5))

    # Load and plot Case 1.1 loss
    case_1_1_loss_file = case_1_1_metrics_dir / "training_loss_case_1_1.json"
    if case_1_1_loss_file.exists():
        try:
            with open(case_1_1_loss_file, "r") as f:
                case_1_1_data = json.load(f)

            plt.subplot(1, 2, 1)
            plt.plot(
                case_1_1_data["epochs"],
                case_1_1_data["loss_history"],
                "b-",
                linewidth=2,
                label="Case 1.1",
            )
            plt.title("Case 1.1: Training Loss")
            plt.xlabel("Epoch")
            plt.ylabel("Loss")  # Batch-wise Average Loss
            plt.grid(True, alpha=0.3)
            plt.legend()

            # Add improvement text
            # improvement = case_1_1_data.get("improvement_percentage", 0)
            # plt.text(
            #     0.05,
            #     0.95,
            #     f"Total Improvement: {improvement:.2f}%",
            #     transform=plt.gca().transAxes,
            #     verticalalignment="top",
            #     bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7),
            # )

        except Exception as e:
            print(f"Could not plot Case 1.1 loss: {e}")

    # Load and plot Case 1.2 loss
    case_1_2_loss_file = case_1_2_metrics_dir / "training_loss_case_1_2.json"
    if case_1_2_loss_file.exists():
        try:
            with open(case_1_2_loss_file, "r") as f:
                case_1_2_data = json.load(f)

            plt.subplot(1, 2, 2)
            plt.plot(
                case_1_2_data["epochs"],
                case_1_2_data["loss_history"],
                "r-",
                linewidth=2,
                label="Case 1.2",
            )
            plt.title("Case 1.2: Training Loss")
            plt.xlabel("Epoch")
            plt.ylabel("Loss")  # Batch-wise Average Loss
            plt.grid(True, alpha=0.3)
            plt.legend()

            # Add improvement text
            # improvement = case_1_2_data.get("improvement_percentage", 0)
            # plt.text(
            #     0.05,
            #     0.95,
            #     f"Total Improvement: {improvement:.2f}%",
            #     transform=plt.gca().transAxes,
            #     verticalalignment="top",
            #     bbox=dict(boxstyle="round,pad=0.3", facecolor="lightcoral", alpha=0.7),
            # )

        except Exception as e:
            print(f"Could not plot Case 1.2 loss: {e}")

    plt.tight_layout()
    loss_plot_path = results_dir / "eqgc_training_loss_curves.png"
    plt.savefig(loss_plot_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved training loss curves to {loss_plot_path}")


if __name__ == "__main__":
    # Add argument parsing for perturbation type
    parser = argparse.ArgumentParser(
        description="EQGC Node Hub Detection with StGraphLIME"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=150,
        help="Number of training epochs (default: 150)",
    )
    parser.add_argument(
        "--case", type=str, default="1.1", help="Case to run (1.1, 1.2, or both)"
    )
    parser.add_argument(
        "--seed", type=int, default=46, help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--n_runs",
        type=int,
        default=1,
        help="Number of independent runs. Each run uses seed = seed + i",
    )
    parser.add_argument(
        "--perturbation",
        type=str,
        default=None,
        choices=["random", "random_walk", "independent"],
        help="Perturbation strategy for explanations",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Device to use (e.g., 'cuda:0' or 'cpu')",
    )
    # Model checkpoint paths
    parser.add_argument(
        "--model_path_1_1",
        type=str,
        default=None,
        help="Path to saved model checkpoint for Case 1.1. If provided, loads model instead of training.",
    )
    parser.add_argument(
        "--model_path_1_2",
        type=str,
        default=None,
        help="Path to saved model checkpoint for Case 1.2. If provided, loads model instead of training.",
    )
    parser.add_argument(
        "--max_explanation_samples",
        type=int,
        default=10,
        help="Maximum number of graphs to use for detailed explanation analysis (default: 10)",
    )
    parser.add_argument(
        "--n_surrogates",
        type=int,
        default=25,
        help="Number of surrogate models for QLIME explanations (default: 25)",
    )
    parser.add_argument(
        "--case_1_1_group_lam",
        type=float,
        default=1e-2,
        help="Lambda parameter for QLIME HSIC-Group method in Case 1.1 (default: 1e-2)",
    )
    parser.add_argument(
        "--case_1_2_group_lam",
        type=float,
        default=1e-2,
        help="Lambda parameter for QLIME HSIC-Group method in Case 1.2 (default: 1e-2)",
    )

    def parse_rescale_scores(value):
        try:
            int_val = int(value)
            if int_val not in [0, 1]:
                raise argparse.ArgumentTypeError(
                    f"rescale_scores must be 0 or 1, got {value}"
                )
            return bool(int_val)
        except ValueError:
            raise argparse.ArgumentTypeError(
                f"rescale_scores must be 0 or 1, got {value}"
            )

    parser.add_argument(
        "--rescale_scores",
        type=parse_rescale_scores,
        default=0,
        help="Enable rescaling of explanation scores to [0,1] range for visualization. Use 1 for enabled (default), 0 for disabled.",
    )

    args = parser.parse_args()

    # Auto-configure from model paths if provided
    model_path_provided = (
        args.model_path_1_1 is not None or args.model_path_1_2 is not None
    )

    if model_path_provided:
        print("Model checkpoint(s) detected - auto-configuring parameters...")

        # Extract seed and case from the first available model path
        primary_model_path = args.model_path_1_1 or args.model_path_1_2

        # Auto-determine seed
        extracted_seed = extract_seed_from_model_path(primary_model_path)
        if extracted_seed is not None:
            args.seed = extracted_seed
            print(f"Auto-detected seed: {args.seed}")
        else:
            print(
                f"Warning: Could not extract seed from {primary_model_path}, using provided seed: {args.seed}"
            )

        # Auto-determine case
        if args.model_path_1_1 and args.model_path_1_2:
            args.case = "both"
            print("Auto-detected case: both (both model paths provided)")
        elif args.model_path_1_1:
            extracted_case = extract_case_from_model_path(args.model_path_1_1)
            if extracted_case == "1.1":
                args.case = "1.1"
                print(
                    "Auto-detected case: 1.1 (Case 1.2 disabled - no model path provided)"
                )
            else:
                print(
                    f"Warning: Expected case 1.1 but extracted {extracted_case}, using case: 1.1"
                )
                args.case = "1.1"
                print("Case 1.2 disabled - no model path provided")
        elif args.model_path_1_2:
            extracted_case = extract_case_from_model_path(args.model_path_1_2)
            if extracted_case == "1.2":
                args.case = "1.2"
                print(
                    "Auto-detected case: 1.2 (Case 1.1 disabled - no model path provided)"
                )
            else:
                print(
                    f"Warning: Expected case 1.2 but extracted {extracted_case}, using case: 1.2"
                )
                args.case = "1.2"
                print("Case 1.1 disabled - no model path provided")

        # Auto-determine perturbation type
        extracted_perturbation = extract_perturbation_type_from_model_path(
            primary_model_path
        )
        # An explicitly requested scheme wins (e.g. re-explaining a published
        # model with --perturbation independent); auto-detect only if unset.
        if args.perturbation is not None:
            print(f"Perturbation type (explicit): {args.perturbation}")
        elif extracted_perturbation is not None:
            args.perturbation = extracted_perturbation
            print(f"Auto-detected perturbation type: {args.perturbation}")
        else:
            print(
                f"Warning: Could not extract perturbation type from {primary_model_path}, using provided/default: {args.perturbation}"
            )

        # Disable n_runs when model paths are provided
        args.n_runs = 1
        print("Auto-configured n_runs: 1 (disabled for model loading)")

    if args.perturbation is None:
        args.perturbation = "random"   # historical default
    # Convert perturbation argument to enum
    if args.perturbation == "independent":
        perturbation_type = PerturbationType.INDEPENDENT
    elif args.perturbation == "random":
        perturbation_type = PerturbationType.RANDOM
    elif args.perturbation == "random_walk":
        perturbation_type = PerturbationType.RANDOM_WALK
    else:
        raise ValueError(f"Unknown perturbation type: {args.perturbation}")

    # Run Config
    EPOCHS = args.epochs
    EXP_NAME = "xeqgc"
    TRAIN_DATA_ORDERS_1_1 = [6, 7, 8, 10, 11]  # Cycles & Wheels (with +1 hub node)
    TEST_DATA_ORDERS_1_1 = [5, 9, 12, 13]  # Wheels
    # NOTE: ensure n1+n2 ≤ 12 for training, n≥5 for clear hubs
    TRAIN_DATA_ORDERS_1_2 = [4, 6, 7]  # NOTE: With [4, 6, 7] - ~76 GiB VRAM
    # NOTE: ensure n1+n2 ≤ 16 for testing, n≥5 for clear hubs
    TEST_DATA_ORDERS_1_2 = [5, 8]  # CHECK: VRAM in eval

    print("StGraphLIME Node Hub Detection with EQGC")
    print("=" * 50)
    print(f"Perturbation strategy: {args.perturbation}")
    print(f"Base seed: {args.seed}")
    print(f"n_runs: {args.n_runs}")
    print(f"Cases to run: {args.case}")
    print(f"Score rescaling: {'enabled' if args.rescale_scores else 'disabled'}")
    if model_path_provided:
        print("Mode: Loading from checkpoints")
        if args.model_path_1_1:
            print(f"  Case 1.1 model: {args.model_path_1_1}")
        if args.model_path_1_2:
            print(f"  Case 1.2 model: {args.model_path_1_2}")
    else:
        print("Mode: Training new models")

    # Setup device once
    device = setup_device(args.device)

    # Setup plotting style
    setup_plotting_style()

    for run_idx in range(args.n_runs):
        SEED = args.seed + run_idx
        # Set reproducibility per run
        set_reproducibility(seed=SEED)

        print("\n" + "-" * 60)
        print(f"Starting run {run_idx + 1}/{args.n_runs} with seed {SEED}")
        print("-" * 60)

        # Setup directories per run
        if model_path_provided:
            # Use model-based directory structure - handle each case individually
            if args.model_path_1_1 and args.model_path_1_2:
                # Both models provided - use the first one as primary for directory structure
                primary_model_path = args.model_path_1_1
            elif args.model_path_1_1:
                # Only Case 1.1 model provided
                primary_model_path = args.model_path_1_1
            else:
                # Only Case 1.2 model provided
                primary_model_path = args.model_path_1_2

            (
                results_dir,
                graphs_dir,
                metrics_dir,
                case_1_1_graphs_dir,
                case_1_2_graphs_dir,
                case_1_1_metrics_dir,
                case_1_2_metrics_dir,
                timestamp,
            ) = setup_directories_from_model_path(
                primary_model_path, args.case, perturbation_type
            )
        else:
            # Use standard directory structure (seed-specific)
            (
                results_dir,
                graphs_dir,
                metrics_dir,
                case_1_1_graphs_dir,
                case_1_2_graphs_dir,
                case_1_1_metrics_dir,
                case_1_2_metrics_dir,
                timestamp,
            ) = setup_directories(
                EXP_NAME, seed=SEED, case=args.case, perturbation_type=perturbation_type
            )

        # Run experiments based on case argument
        case_1_1_results = {}
        case_1_2_results = {}

        if args.case in ["1.1", "both"]:
            case_1_1_results = run_case_1_1(
                device,
                case_1_1_graphs_dir,
                case_1_1_metrics_dir,
                train_data_orders=TRAIN_DATA_ORDERS_1_1,
                test_data_orders=TEST_DATA_ORDERS_1_1,
                epochs=EPOCHS,
                perturbation_type=perturbation_type,
                model_checkpoint_path=args.model_path_1_1,
                max_explanation_samples=args.max_explanation_samples,
                n_surrogates=args.n_surrogates,
                case_1_1_group_lam=args.case_1_1_group_lam,
                rescale_scores=args.rescale_scores,
            )

        if args.case in ["1.2", "both"]:
            # Run Case 1.2 (training: n1+n2 ≤ 12, testing: n1+n2 ≤ 16)
            case_1_2_results = run_case_1_2(
                device,
                case_1_2_graphs_dir,
                case_1_2_metrics_dir,
                train_data_orders=TRAIN_DATA_ORDERS_1_2,
                test_data_orders=TEST_DATA_ORDERS_1_2,
                epochs=EPOCHS,
                perturbation_type=perturbation_type,
                model_checkpoint_path=args.model_path_1_2,
                max_explanation_samples=args.max_explanation_samples,
                n_surrogates=args.n_surrogates,
                case_1_2_group_lam=args.case_1_2_group_lam,
                rescale_scores=args.rescale_scores,
            )

        # Generate visualizations only if we have results
        if case_1_1_results or case_1_2_results:
            visualize_results(
                case_1_1_results,
                case_1_2_results,
                results_dir,
                metrics_dir,
                EXP_NAME,
                timestamp,
                device,
                EPOCHS,
                args,
                perturbation_type,
            )

            # Generate additional analysis
            create_explanation_summary(case_1_1_results, case_1_2_results, results_dir)
            create_baseline_comparison(case_1_1_results, case_1_2_results, results_dir)

            # Plot training loss curves
            plot_training_loss_curves(
                case_1_1_metrics_dir, case_1_2_metrics_dir, results_dir
            )

        print(
            f"\nRun {run_idx + 1}/{args.n_runs} complete using {args.perturbation} perturbation strategy."
        )
        print(f"Results saved to: {results_dir}")
        print(f"Experiment name: {EXP_NAME}")
        print(f"Timestamp: {timestamp}")
        print(f"Device: {device}")
        print(f"Epochs: {EPOCHS}")
        print(f"Perturbation type: {perturbation_type.value}")
        print(f"Score rescaling: {'enabled' if args.rescale_scores else 'disabled'}")
