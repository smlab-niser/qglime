"""
Do the published synthetic EQGC models actually separate the two classes?

The synthetic experiments (node/run_eqgc.py) evaluate on test sets that contain
ONLY the positive class (Case 1: 40 wheels; Case 2: two-connected wheels), so
the logged test accuracy of 1.0 is also what a constant "always positive"
predictor scores. That design is correct for *explanation* evaluation -- only
positive graphs have a hub to recover -- but it cannot show the model
discriminates.

This script reloads the published models and scores them two ways:

  original   : the original single-class test set (reproduces the logged 1.0)
  mixed      : the same graph sizes with the negative class added, so both
               classes appear at identical node counts and the model cannot
               separate them by size alone

It uses the ORIGINAL node/ code (models.py, data.py), imported by path, so
nothing in node/ is modified and the models run exactly as they were trained.

Usage:
    python eval_mixed_test.py --device cuda:0
"""

import argparse
import importlib.util
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
NODE = HERE.parent / "node"
RESULTS = HERE.parent.parent.parent / "results" / "DONOTDELETE_main_results"

# Import the ORIGINAL node/ modules without touching sys.path order elsewhere.
sys.path.insert(0, str(NODE))
_models = importlib.util.spec_from_file_location("node_models", NODE / "models.py")
node_models = importlib.util.module_from_spec(_models)
_models.loader.exec_module(node_models)
_data = importlib.util.spec_from_file_location("node_data", NODE / "data.py")
node_data = importlib.util.module_from_spec(_data)
_data.loader.exec_module(node_data)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_model(path: Path, device: torch.device) -> Tuple[torch.nn.Module, dict]:
    """Rebuild exactly as node/run_eqgc.py:load_model_checkpoint does."""
    payload = torch.load(path, map_location=device, weights_only=False)
    extra = payload.get("extra", {})
    model = node_models.EQGCModel(
        n_layers=extra.get("n_layers", 2),
        qb_per_node=extra.get("qb_per_node", 1),
        init_u3=extra.get("init_u3", False),
        mlp_hidden_dim=extra.get("mlp_hidden_dim", 32),
        mlp_n_outputs=extra.get("mlp_n_outputs", 1),
        device=device,
        quantum_shots=extra.get("quantum_shots", 2000),
    ).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, extra


# ---------------------------------------------------------------------------
# Test sets
# ---------------------------------------------------------------------------
def case_1_1_sets(device, orders=(5, 9, 12, 13), per=10):
    """Original: wheels only. Mixed: wheels + cycles at identical node counts."""
    original, mixed = [], []
    for n in orders:
        for _ in range(per):
            w, _ = node_data.create_wheel_graph(n, device=device)
            w.y = torch.tensor(1, device=device)
            original.append(w)
            mixed.append(w)
            c, _ = node_data.create_cycle_graph(n, device=device)
            c.y = torch.tensor(0, device=device)
            mixed.append(c)
    return original, mixed


def case_1_2_sets(device, orders=(5, 8), per=10, max_total=16):
    """Original: two-connected wheels only. Mixed: + two-connected cycles."""
    original, mixed = [], []
    for n1 in orders:
        for n2 in orders:
            if n1 + n2 > max_total:
                continue
            for _ in range(per):
                w, _ = node_data.create_two_connected_wheel_graph(
                    n1, n2, device=device, randomize_hubs=False
                )
                w.y = torch.tensor(1, device=device)
                original.append(w)
                mixed.append(w)
                c, _ = node_data.create_two_connected_cycle_graph(n1, n2, device=device)
                c.y = torch.tensor(0, device=device)
                mixed.append(c)
    return original, mixed


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict(model, graphs, sampled: bool) -> np.ndarray:
    """
    Score graphs one at a time.

    The dense node layer builds a 2^n x 2^n operator per graph: 32 GB at n=16.
    PyTorch's caching allocator keeps freed blocks reserved, so after a few
    large graphs it can report tens of GB 'reserved but unallocated' and fail to
    find a contiguous 32 GB (observed: 24 GB reserved, 10 GB free). Releasing
    the cache after each graph returns that memory. This changes nothing about
    what the model computes.
    """
    probs = []
    for g in graphs:
        out = model(g, sample_in_eval=sampled)
        probs.append(float(torch.sigmoid(out.squeeze()).item()))
        del out
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return np.array(probs)


def auc(y: np.ndarray, p: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p))
    ranks[order] = np.arange(1, len(p) + 1)
    for u in np.unique(p):
        m = p == u
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    npos = int((y == 1).sum())
    nneg = len(y) - npos
    return float((ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def score(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    pred = (p > 0.5).astype(int)
    out = {"n": int(len(y)), "accuracy": float((pred == y).mean())}
    for c in (0, 1):
        m = y == c
        out[f"acc_class{c}"] = float((pred[m] == c).mean()) if m.any() else float("nan")
    present = [out[f"acc_class{c}"] for c in (0, 1) if (y == c).any()]
    out["balanced_accuracy"] = float(np.mean(present))
    out["auc"] = auc(y, p)
    out["frac_predicted_positive"] = float(pred.mean())
    out["prob_mean"] = float(p.mean())
    out["prob_std"] = float(p.std())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Mixed-class check of the published synthetic models")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=49)
    ap.add_argument("--per", type=int, default=10, help="graphs per size per class")
    ap.add_argument("--shot_repeats", type=int, default=5)
    ap.add_argument("--out_dir", default=str(HERE / "results"))
    ap.add_argument("--only", default="",
                    help="only evaluate runs whose name contains this string")
    args = ap.parse_args()

    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = sorted(r for r in RESULTS.glob("xeqgc_*") if args.only in r.name)
    report_path = out_dir / "mixed_test_report.json"
    # Keep results from earlier invocations so a rerun of one case does not
    # discard the others.
    report: Dict[str, dict] = (
        json.loads(report_path.read_text()) if report_path.exists() else {}
    )
    lines: List[str] = []
    lines.append("# Do the published synthetic EQGC models separate the classes?\n")
    lines.append(
        "`original` reproduces the paper's single-class test set; `mixed` adds the negative "
        "class at identical node counts. A constant 'always positive' predictor scores "
        "1.000 on `original` and 0.500 balanced accuracy on `mixed`.\n"
    )

    for run in runs:
        ckpts = list(run.rglob("eqgc_model_case_*.pt"))
        if not ckpts:
            continue
        ckpt = ckpts[0]
        case = "1_1" if "case_1_1" in ckpt.name else "1_2"
        try:
            model, extra = load_model(ckpt, device)
        except Exception as e:
            print(f"\n=== {run.name}: LOAD FAILED {type(e).__name__}: {e}")
            continue

        set_seed(args.seed)
        original, mixed = case_1_1_sets(device, per=args.per) if case == "1_1" \
            else case_1_2_sets(device, per=args.per)

        y_o = np.array([int(g.y.item()) for g in original])
        y_m = np.array([int(g.y.item()) for g in mixed])

        res = {"case": case, "checkpoint": str(ckpt), "extra": extra,
               "max_nodes": int(max(g.num_nodes for g in mixed))}
        try:
            res["original_exact"] = score(y_o, predict(model, original, sampled=False))
            res["mixed_exact"] = score(y_m, predict(model, mixed, sampled=False))
            shot = [score(y_m, predict(model, mixed, sampled=True)) for _ in range(args.shot_repeats)]
            res["mixed_shots"] = {
                k: float(np.nanmean([s[k] for s in shot])) for k in shot[0]
            }
            res["mixed_shots"]["accuracy_std"] = float(np.std([s["accuracy"] for s in shot]))
        except torch.OutOfMemoryError as e:
            print(f"\n=== {run.name}: OOM on a {res['max_nodes']}-node graph -- {str(e)[:120]}")
            res["error"] = f"OOM at {res['max_nodes']} nodes"
            report[run.name] = res
            report_path.write_text(json.dumps(report, indent=2))
            del model
            torch.cuda.empty_cache()
            continue
        report[run.name] = res
        # Save after every model, so a later failure cannot lose earlier results.
        report_path.write_text(json.dumps(report, indent=2))
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        o, m, s = res["original_exact"], res["mixed_exact"], res["mixed_shots"]
        print(f"\n=== {run.name}  (case {case}, init_u3={extra.get('init_u3')}) ===")
        print(f"  original single-class : acc {o['accuracy']:.3f}  (n={o['n']})")
        print(f"  mixed, exact readout  : acc {m['accuracy']:.3f}  bal-acc {m['balanced_accuracy']:.3f}  "
              f"auc {m['auc']:.3f}  class0 {m['acc_class0']:.3f}  class1 {m['acc_class1']:.3f}  "
              f"predicted-positive {m['frac_predicted_positive']:.2f}  (n={m['n']})")
        print(f"  mixed, shot readout   : acc {s['accuracy']:.3f} +/- {s['accuracy_std']:.3f}  "
              f"bal-acc {s['balanced_accuracy']:.3f}")

    # Markdown table
    lines.append("| Run | Case | Original acc | Mixed acc | Mixed bal-acc | Mixed AUC | Class-0 acc | Class-1 acc | Frac. predicted positive |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for name, r in sorted(report.items()):
        if "error" in r:
            lines.append(f"| `{name}` | {r['case']} | {r['error']} | | | | | | |")
            continue
        o, m = r["original_exact"], r["mixed_exact"]
        lines.append(
            f"| `{name}` | {r['case']} | {o['accuracy']:.3f} | {m['accuracy']:.3f} | "
            f"**{m['balanced_accuracy']:.3f}** | {m['auc']:.3f} | {m['acc_class0']:.3f} | "
            f"{m['acc_class1']:.3f} | {m['frac_predicted_positive']:.2f} |"
        )
    lines.append("\nConstant 'always positive' reference: original 1.000, mixed balanced accuracy 0.500, class-0 accuracy 0.000.")

    report_path.write_text(json.dumps(report, indent=2))
    (out_dir / "mixed_test_report.md").write_text("\n".join(lines) + "\n")
    print(f"\nwrote {out_dir / 'mixed_test_report.md'}")


if __name__ == "__main__":
    main()
