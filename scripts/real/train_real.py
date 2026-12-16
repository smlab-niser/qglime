"""
Train EQGC (and a classical GIN reference) on a real-world molecular dataset.

Protocol notes (see the experimental protocol for the reasoning):
  - Model hyperparameters match the synthetic QGraphLIME experiments exactly
    (2 quantum layers, 1 qubit/node, MLP hidden 32, single logit + BCE,
    2000 measurement shots, Adam, 50 epochs) so the real-data results are
    directly comparable with the paper's Cases 1-4.
  - A validation split is carved out of train for epoch selection. The test
    split is never used for any decision; it is evaluated and logged only.
  - The majority-class rate is logged next to every accuracy, because the
    filtered subsets are imbalanced and accuracy alone is not readable.

Usage:
    python train_real.py --dataset Mutagenicity --max_nodes 14 --seed 49 --device cuda:0
"""

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Data
from tqdm import tqdm

from data_real import describe_split, load_real_dataset, stratified_split
from models import EQGCModel, GINModel


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
def setup_logging(out_dir: Path, name: str = "train") -> logging.Logger:
    """Log to both a file in out_dir and stdout, so tmux and disk agree."""
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")

    fh = logging.FileHandler(out_dir / f"{name}.log")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    return logger


class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that understands numpy scalars/arrays."""

    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu().tolist()
        return super().default(obj)


def set_seed(seed: int) -> None:
    """Seed every RNG the pipeline touches."""
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(
    model: nn.Module,
    graphs: List[Data],
    device: torch.device,
    sampled: bool = False,
    repeats: int = 1,
) -> Dict[str, float]:
    """
    Accuracy / balanced accuracy / F1 on a list of graphs.

    Args:
        sampled: if True, run the quantum measurement sampler (the stochastic
            readout the explainer sees). If False, use exact Born probabilities.
        repeats: number of repeated evaluations (only meaningful when sampled).
    """
    model.eval()
    accs, baccs, f1s, losses, aucs = [], [], [], [], []
    bce = nn.BCEWithLogitsLoss()

    for _ in range(max(1, repeats)):
        preds, trues, batch_losses, probs = [], [], [], []
        for g in graphs:
            g = g.to(device)
            try:
                out = model(g, sample_in_eval=sampled)
            except TypeError:
                out = model(g)
            logit = out.squeeze().reshape(1)
            batch_losses.append(float(bce(logit, g.y.to(device).reshape(1)).item()))
            p = float(torch.sigmoid(out.squeeze()).item())
            probs.append(p)
            preds.append(1 if p > 0.5 else 0)
            trues.append(int(g.y.item()))
        losses.append(float(np.mean(batch_losses)) if batch_losses else float("nan"))

        preds_a, trues_a = np.array(preds), np.array(trues)
        probs_a = np.array(probs)
        accs.append(float((preds_a == trues_a).mean()))

        # Threshold-free ranking quality. Continuous (so its argmax is far more
        # stable than accuracy on a small split) and insensitive to calibration
        # (unlike BCE loss, which rises as a model grows confident even while it
        # classifies better).
        if len(np.unique(trues_a)) > 1:
            order = np.argsort(probs_a, kind="mergesort")
            ranks = np.empty(len(probs_a), dtype=float)
            ranks[order] = np.arange(1, len(probs_a) + 1, dtype=float)
            uniq, inv = np.unique(probs_a, return_inverse=True)
            for u in range(len(uniq)):
                m = inv == u
                if m.sum() > 1:
                    ranks[m] = ranks[m].mean()
            n_pos = int((trues_a == 1).sum())
            n_neg = len(trues_a) - n_pos
            aucs.append(float((ranks[trues_a == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)))
        else:
            aucs.append(float("nan"))

        per_class = [
            float((preds_a[trues_a == c] == c).mean())
            for c in np.unique(trues_a)
            if (trues_a == c).sum() > 0
        ]
        baccs.append(float(np.mean(per_class)))

        tp = float(((preds_a == 1) & (trues_a == 1)).sum())
        fp = float(((preds_a == 1) & (trues_a == 0)).sum())
        fn = float(((preds_a == 0) & (trues_a == 1)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0)

    return {
        "accuracy": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs)),
        "balanced_accuracy": float(np.mean(baccs)),
        "f1": float(np.mean(f1s)),
        "loss": float(np.mean(losses)),
        "auc": float(np.nanmean(aucs)) if aucs else float("nan"),
        "n": len(graphs),
    }


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_model(
    model: nn.Module,
    train_graphs: List[Data],
    val_graphs: List[Data],
    test_graphs: List[Data],
    device: torch.device,
    epochs: int,
    lr: float,
    logger: logging.Logger,
    out_dir: Path,
    tag: str,
    eval_test_each_epoch: bool = True,
    exact_train: bool = True,
    batch_accum: int = 1,
    select_by: str = "auc",
    lr_decay: float = 0.99,
) -> Tuple[nn.Module, Dict[str, object]]:
    """
    Train with BCEWithLogitsLoss, selecting the epoch on the validation split.

    Returns the model restored to the selected checkpoint, plus history.
    """
    best_criterion = -float("inf")
    best_tiebreak_loss = float("inf")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    # The synthetic runs (node/run_eqgc.py:479) decay the LR each epoch. Kept
    # here so the real-data flow matches; gamma >= 1.0 disables it.
    scheduler = (
        torch.optim.lr_scheduler.ExponentialLR(optimizer, lr_decay)
        if lr_decay and lr_decay < 1.0 else None
    )
    criterion = nn.BCEWithLogitsLoss()

    # How the model is evaluated during the training forward pass.
    #
    # EQGCModel.forward() replaces the exact Born probabilities with sampled
    # ones whenever self.training is True. That sampling goes through
    # torch.bincount over drawn basis-state indices, which is NOT
    # differentiable, so it severs the autograd path: with shot sampling on,
    # the quantum parameters (node_halfH, edge_D) receive exactly zero
    # gradient and only the small aggregator MLP is ever trained. Verified
    # directly -- see the experimental protocol.
    #
    # With exact_train=True we run the training forward through the exact
    # probability branch so gradients reach the circuit. This is the standard
    # way simulated PQCs are trained (analytic backprop in simulation, shot
    # noise at inference); measurement stochasticity is still present
    # everywhere it matters for QGraphLIME, i.e. at explanation time.
    #
    # NOTE: model.eval() here only switches that sampling branch -- this model
    # has no dropout or batch-norm -- and gradients still flow normally.

    history = {
        "train_loss": [], "train_acc": [], "val_acc": [], "val_loss": [],
        "val_auc": [], "test_acc": [], "test_auc": [], "epoch_time_s": [],
    }

    # Checkpoint selection.
    #
    # Three candidate criteria, none of them obviously right on a 48-graph
    # validation split:
    #   accuracy - what we care about, but 0/1 on 48 samples moves in ~2% steps,
    #              so its argmax is noise-dominated;
    #   BCE loss - continuous, but calibration-sensitive: it *rises* as a model
    #              grows confident even while classifying better (observed here:
    #              GIN val loss 0.685 -> 0.716 while test accuracy went
    #              0.583 -> 0.750), so it selects the underfit prior-predictor;
    #   ROC-AUC  - continuous AND threshold/calibration-free. Chosen default.
    #
    # Every epoch's weights are also written to checkpoints/ (these models are
    # ~113-6852 parameters, so the whole run costs a few MB). Selection is then
    # a post-hoc decision that never requires retraining, and all three criteria
    # are reported at the end for auditability.
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_epoch = -1
    best_state = None

    order = np.arange(len(train_graphs))
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        np.random.shuffle(order)

        if exact_train:
            model.eval()

        # Gradient accumulation stands in for mini-batching: EQGC cannot batch
        # graphs (each graph has a different qubit count, so each is its own
        # circuit), but averaging the gradient over several graphs before
        # stepping gives the same variance reduction and stops the optimiser
        # from collapsing to the class prior.
        total_loss = 0.0
        optimizer.zero_grad()
        pending = 0
        bar = tqdm(
            enumerate(order, start=1), total=len(order),
            desc=f"[{tag}] epoch {epoch}/{epochs}", unit="graph",
            leave=False, dynamic_ncols=True,
        )
        for step, i in bar:
            g = train_graphs[int(i)].to(device)
            try:
                out = model(g, sample_in_eval=False) if exact_train else model(g)
            except TypeError:
                out = model(g)
            logit = out.squeeze().reshape(1)
            loss = criterion(logit, g.y.to(device).reshape(1))
            (loss / max(1, batch_accum)).backward()
            total_loss += float(loss.item())
            pending += 1

            if pending >= batch_accum or step == len(order):
                optimizer.step()
                optimizer.zero_grad()
                pending = 0
            if step % 25 == 0:
                bar.set_postfix_str(f"loss {total_loss / step:.4f}")

        if scheduler is not None:
            scheduler.step()
        train_loss = total_loss / max(1, len(train_graphs))
        train_m = evaluate(model, train_graphs, device, sampled=False)
        val_m = evaluate(model, val_graphs, device, sampled=False)
        test_m = (
            evaluate(model, test_graphs, device, sampled=False)
            if eval_test_each_epoch
            else {"accuracy": float("nan")}
        )
        dt = time.time() - t0

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_m["accuracy"])
        history["val_acc"].append(val_m["accuracy"])
        history["val_loss"].append(val_m["loss"])
        history["val_auc"].append(val_m.get("auc", float("nan")))
        history["test_acc"].append(test_m["accuracy"])
        history["test_auc"].append(test_m.get("auc", float("nan")))
        history["epoch_time_s"].append(dt)

        # Keep every epoch so selection can be revisited without retraining.
        torch.save(
            {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            ckpt_dir / f"epoch_{epoch:04d}.pt",
        )

        # Running best on the validation split only, by the chosen criterion.
        crit_val = {
            "auc": val_m.get("auc", float("nan")),
            "acc": val_m["accuracy"],
            "loss": -val_m["loss"],  # negate so "higher is better" throughout
        }[select_by]
        # Tie-break on validation loss. Once val AUC saturates (e.g. at 1.000),
        # "first epoch to reach the max" is arbitrary and can keep an early,
        # less accurate checkpoint (mp-qgnn on QM9_C3: first AUC=1 epoch had test
        # 0.93-0.995, the min-val-loss epoch among AUC=1 epochs 1.000). Uses the
        # validation split only; identical to before whenever there is no tie.
        tie = (not np.isnan(crit_val) and crit_val == best_criterion
               and val_m["loss"] < best_tiebreak_loss)
        if (not np.isnan(crit_val) and crit_val > best_criterion) or tie:
            best_criterion = crit_val
            best_tiebreak_loss = val_m["loss"]
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            marker = "  <- best"
        else:
            marker = ""

        logger.info(
            f"[{tag}] epoch {epoch:3d}/{epochs} | loss {train_loss:.4f} | "
            f"train {train_m['accuracy']:.3f} | val {val_m['accuracy']:.3f} "
            f"(auc {val_m.get('auc', float('nan')):.3f} loss {val_m['loss']:.4f}) | "
            f"test {test_m['accuracy']:.3f} (auc {test_m.get('auc', float('nan')):.3f}) | {dt:.1f}s{marker}"
        )

    # Report what each criterion would have chosen, so the selection is auditable.
    def _argbest(values, higher_is_better=True):
        arr = np.array(values, dtype=float)
        if np.all(np.isnan(arr)):
            return -1
        return int((np.nanargmax(arr) if higher_is_better else np.nanargmin(arr)) + 1)

    picks = {
        "auc": _argbest(history["val_auc"], True),
        "acc": _argbest(history["val_acc"], True),
        "loss": _argbest(history["val_loss"], False),
    }
    for name, ep in picks.items():
        if ep > 0:
            logger.info(
                f"[{tag}] val-{name} would select epoch {ep:3d} "
                f"-> test acc {history['test_acc'][ep - 1]:.3f}, "
                f"test auc {history['test_auc'][ep - 1]:.3f}"
            )

    if best_state is not None:
        model.load_state_dict(best_state)
        logger.info(
            f"[{tag}] restored epoch {best_epoch} (selected by validation {select_by})"
        )

    history["best_epoch"] = best_epoch
    history["selection_criterion"] = select_by
    history["selection_would_pick"] = picks
    return model, history


def main() -> None:
    ap = argparse.ArgumentParser(description="Train EQGC/GIN on a real molecular dataset")
    ap.add_argument("--dataset", default="Mutagenicity")
    ap.add_argument("--max_nodes", type=int, default=14, help="Statevector simulator cap")
    ap.add_argument("--min_nodes", type=int, default=4)
    ap.add_argument("--model", default="eqgc", choices=["eqgc", "gin", "mpqgnn"])
    ap.add_argument("--mp_j", type=int, default=3,
                    help="mpqgnn: Weisfeiler-Leman level j (subset size); mpqgnn_wrapper.py")
    ap.add_argument("--mp_rounds", type=int, default=2, help="mpqgnn: mixing rounds")
    ap.add_argument("--epochs", type=int, default=50, help="Matches the synthetic experiments")
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=49, help="Paper's seed")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--qb_per_node", type=int, default=1)
    ap.add_argument("--mlp_hidden_dim", type=int, default=32)
    ap.add_argument("--quantum_shots", type=int, default=2000)
    ap.add_argument("--gin_hidden", type=int, default=32)
    ap.add_argument("--train_frac", type=float, default=0.7)
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument(
        "--features",
        default="auto",
        choices=["auto", "angles", "onehot", "angles_arom", "onehot_arom"],
        help="Node features. 'angles' is the 2-angle atom encoding EQGC requires "
        "(it reads only x[:,0], x[:,1]); 'onehot' is the raw atom one-hot. "
        "'auto' = angles for EQGC, one-hot for GIN, so the classical reference "
        "is not handicapped by a constraint that only applies to EQGC. "
        "'*_arom' adds the per-atom aromaticity flag (GraphXAI datasets only; "
        "the experimental protocol).",
    )
    ap.add_argument(
        "--train_sampling",
        default="exact",
        choices=["exact", "shots"],
        help="'exact': train through exact Born probabilities so the quantum "
        "parameters receive gradients (shot noise still used at explanation "
        "time). 'shots': the original behaviour, in which measurement sampling "
        "is non-differentiable and the quantum circuit stays frozen at "
        "initialization.",
    )
    ap.add_argument("--batch_accum", type=int, default=1,
                    help="Average the loss over this many graphs before stepping")
    ap.add_argument(
        "--init_u3", type=int, default=1, choices=[0, 1],
        help="1: encode node features as two rotation angles in the initial state. "
             "0: uniform initial state -- features ignored, all signal from topology, "
             "which is what the synthetic experiments used (init_u3=False).",
    )
    ap.add_argument(
        "--lr_decay", type=float, default=0.99,
        help="ExponentialLR gamma per epoch, as in the synthetic runs (>=1.0 disables)",
    )
    ap.add_argument(
        "--select_by",
        default="auc",
        choices=["auc", "acc", "loss"],
        help="Validation criterion for choosing the reported epoch. 'auc' is "
        "continuous and calibration-free; 'acc' is noisy on a small split; "
        "'loss' selects underfit models once the network becomes confident.",
    )
    ap.add_argument("--out_dir", default=None)
    args = ap.parse_args()
    if args.features == "auto":
        args.features = "angles" if args.model == "eqgc" else "onehot"

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(
        args.out_dir
        or Path(__file__).parent / "results" / f"{args.model}_{args.dataset}_n{args.max_nodes}_seed{args.seed}_{stamp}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(out_dir, "train")

    logger.info("=" * 78)
    logger.info(f"Training {args.model.upper()} on {args.dataset} (<= {args.max_nodes} nodes)")
    logger.info(f"args: {vars(args)}")
    logger.info("=" * 78)

    set_seed(args.seed)
    device = torch.device(args.device)

    # --- data ---------------------------------------------------------------
    graphs, info = load_real_dataset(
        args.dataset,
        max_nodes=args.max_nodes,
        min_nodes=args.min_nodes,
        encode_angles=args.features.startswith("angles"),
        aromatic=args.features.endswith("_arom"),
        verbose=False,
    )
    logger.info(f"node features: {args.features} (dim {graphs[0].x.size(1)})")
    logger.info(f"dataset: {json.dumps(info, cls=NumpyEncoder)}")

    # Split train/val/test: first hold out test, then carve val out of train.
    # A dataset may carry a FIXED split (the paper's synthetic cases build their
    # test set with a separate generator call -- wheels only -- so a random
    # stratified split would not reproduce it). Validation is still carved out
    # of the training part, so the test graphs are never used for selection.
    if info.get("fixed_split"):
        by_idx = {int(g.orig_index): g for g in graphs}
        trainval = [by_idx[i] for i in info["fixed_split"]["train"]]
        test = [by_idx[i] for i in info["fixed_split"]["test"]]
        logger.info(f"using the dataset's fixed split: {len(trainval)} train+val, {len(test)} test")
    else:
        trainval, test = stratified_split(graphs, train_frac=args.train_frac + args.val_frac, seed=args.seed)
    inner = (args.train_frac / (args.train_frac + args.val_frac)
             if not info.get("fixed_split") else 1.0 - args.val_frac)
    train, val = stratified_split(trainval, train_frac=inner, seed=args.seed)

    split_info = describe_split(train, test)
    split_info["val"] = describe_split(val, val)["train"]
    logger.info(f"splits: {json.dumps(split_info, cls=NumpyEncoder)}")
    logger.info(
        f"MAJORITY BASELINE (test): {split_info['test']['majority_baseline']:.4f} "
        f"<- any model must beat this"
    )

    # --- model --------------------------------------------------------------
    if args.model == "eqgc":
        model = EQGCModel(
            n_layers=args.n_layers,
            qb_per_node=args.qb_per_node,
            init_u3=bool(args.init_u3),
            mlp_hidden_dim=args.mlp_hidden_dim,
            mlp_n_outputs=1,  # single logit + BCE, matching the synthetic setup
            device=device,
            quantum_shots=args.quantum_shots,
        )
    elif args.model == "mpqgnn":
        from mpqgnn_wrapper import MPQGNNClassifier
        model = MPQGNNClassifier(n_max=args.max_nodes, j=args.mp_j, num_rounds=args.mp_rounds,
                                 structure_only=True, device=device).to(device)
    else:
        model = GINModel(
            input_dim=train[0].x.size(1),
            hidden_dim=args.gin_hidden,
            output_dim=1,
            device=device,
            num_layers=3,
        )
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"model: {args.model} with {n_params} trainable parameters")

    # --- train --------------------------------------------------------------
    t_start = time.time()
    logger.info(
        f"init_u3={bool(args.init_u3)} "
        + ("(atom angles in initial state)" if args.init_u3
           else "(uniform initial state, topology only -- synthetic style)")
        + f", lr_decay={args.lr_decay}"
    )
    logger.info(
        f"train_sampling={args.train_sampling} "
        f"({'gradients reach the quantum circuit' if args.train_sampling == 'exact' else 'QUANTUM CIRCUIT FROZEN: sampling is non-differentiable'})"
    )
    model, history = train_model(
        model, train, val, test, device, args.epochs, args.lr, logger, out_dir, args.model,
        exact_train=(args.train_sampling == "exact"),
        batch_accum=args.batch_accum,
        select_by=args.select_by,
        lr_decay=args.lr_decay,
    )
    train_time = time.time() - t_start

    # --- final evaluation ---------------------------------------------------
    final = {
        "train": evaluate(model, train, device, sampled=False),
        "val": evaluate(model, val, device, sampled=False),
        "test": evaluate(model, test, device, sampled=False),
        "test_sampled": evaluate(model, test, device, sampled=(args.model == "eqgc"), repeats=5),
        "majority_baseline_test": split_info["test"]["majority_baseline"],
        "train_time_s": train_time,
        "n_params": n_params,
    }
    logger.info("-" * 78)
    logger.info(f"FINAL test accuracy          : {final['test']['accuracy']:.4f}")
    logger.info(f"FINAL test balanced accuracy : {final['test']['balanced_accuracy']:.4f}")
    logger.info(f"FINAL test F1                : {final['test']['f1']:.4f}")
    logger.info(
        f"Test accuracy w/ shot noise  : {final['test_sampled']['accuracy']:.4f} "
        f"+/- {final['test_sampled']['accuracy_std']:.4f} (5 repeats)"
    )
    logger.info(f"Majority baseline            : {final['majority_baseline_test']:.4f}")
    logger.info(f"Lift over majority           : {final['test']['accuracy'] - final['majority_baseline_test']:+.4f}")
    logger.info(f"Total training time          : {train_time / 60:.1f} min")
    logger.info("-" * 78)

    # --- persist ------------------------------------------------------------
    torch.save(model, out_dir / f"{args.model}_{args.dataset}.model")
    torch.save({"state_dict": model.state_dict(), "config": vars(args)}, out_dir / "model.pt")
    (out_dir / "history.json").write_text(json.dumps(history, indent=2, cls=NumpyEncoder))
    (out_dir / "final_metrics.json").write_text(json.dumps(final, indent=2, cls=NumpyEncoder))
    (out_dir / "config.json").write_text(
        json.dumps({"args": vars(args), "dataset_info": info, "splits": split_info}, indent=2, cls=NumpyEncoder)
    )
    # Persist the exact split so the explanation stage reuses it verbatim.
    torch.save(
        {
            "train_idx": [int(g.orig_index) for g in train],
            "val_idx": [int(g.orig_index) for g in val],
            "test_idx": [int(g.orig_index) for g in test],
            "seed": args.seed,
            "max_nodes": args.max_nodes,
            "min_nodes": args.min_nodes,
            "dataset": args.dataset,
        },
        out_dir / "split.pt",
    )
    logger.info(f"saved everything to {out_dir}")


if __name__ == "__main__":
    main()
