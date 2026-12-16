"""
Collect every trained real-data model into one comparison table.

Reports each run next to the two reference points that make its accuracy
readable: the majority-class rate (the floor any model must beat) and the
classical baselines. Also prints, per run, which epoch each validation
criterion would have selected, so the reported number is auditable.

Usage:
    python summarize_models.py [--results_dir results] [--out summary_models.md]
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional


def load_run(run_dir: Path) -> Optional[Dict[str, object]]:
    """Read one training run; returns None if it has not finished."""
    final_p = run_dir / "final_metrics.json"
    cfg_p = run_dir / "config.json"
    hist_p = run_dir / "history.json"
    if not (final_p.exists() and cfg_p.exists()):
        return None

    final = json.loads(final_p.read_text())
    cfg = json.loads(cfg_p.read_text())
    hist = json.loads(hist_p.read_text()) if hist_p.exists() else {}
    args = cfg.get("args", {})

    return {
        "name": run_dir.name,
        "model": args.get("model", "?"),
        "layers": args.get("n_layers"),
        "lr": args.get("lr"),
        "accum": args.get("batch_accum", 1),
        "features": args.get("features", "?"),
        "train_sampling": args.get("train_sampling", "?"),
        "epochs": args.get("epochs"),
        "seed": args.get("seed"),
        "n_params": final.get("n_params"),
        "best_epoch": hist.get("best_epoch"),
        "selection": hist.get("selection_criterion", "?"),
        "would_pick": hist.get("selection_would_pick", {}),
        "test_acc": final.get("test", {}).get("accuracy"),
        "test_bacc": final.get("test", {}).get("balanced_accuracy"),
        "test_auc": final.get("test", {}).get("auc"),
        "test_f1": final.get("test", {}).get("f1"),
        "test_acc_shots": final.get("test_sampled", {}).get("accuracy"),
        "test_acc_shots_std": final.get("test_sampled", {}).get("accuracy_std"),
        "val_acc": final.get("val", {}).get("accuracy"),
        "majority": final.get("majority_baseline_test"),
        "train_time_min": (final.get("train_time_s") or 0) / 60.0,
        "history": hist,
    }


def fmt(x: Optional[float], nd: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Summarize trained real-data models")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--out", default="summary_models.md")
    args = ap.parse_args()

    results_dir = Path(args.results_dir)
    runs: List[Dict[str, object]] = []
    pending: List[str] = []
    for d in sorted(results_dir.iterdir()):
        if not d.is_dir():
            continue
        r = load_run(d)
        if r:
            runs.append(r)
        elif (d / "train.log").exists():
            pending.append(d.name)

    if not runs:
        print("No finished runs yet." + (f" In progress: {', '.join(pending)}" if pending else ""))
        return

    majority = next((r["majority"] for r in runs if r["majority"] is not None), None)

    lines: List[str] = []
    lines.append("# Real-data models: Mutagenicity (<= 14 nodes)\n")
    lines.append(
        "Test split is never used for model selection; the reported epoch is chosen on "
        "validation ROC-AUC (see the experimental protocol).\n"
    )
    if majority is not None:
        lines.append(f"**Majority-class baseline (test): {majority:.4f}** - the floor any model must beat.\n")
    lines.append("")
    lines.append("| Run | Model | Params | Sel. epoch | Test acc | Test bal-acc | Test AUC | Test F1 | Acc w/ shot noise | Lift over majority |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")

    for r in sorted(runs, key=lambda x: -(x["test_acc"] or 0)):
        lift = (r["test_acc"] - r["majority"]) if (r["test_acc"] is not None and r["majority"] is not None) else None
        shots = (
            f"{fmt(r['test_acc_shots'])} +/- {fmt(r['test_acc_shots_std'])}"
            if r["test_acc_shots"] is not None else "n/a"
        )
        lines.append(
            f"| `{r['name']}` | {r['model']} | {r['n_params']} | {r['best_epoch']} | "
            f"**{fmt(r['test_acc'])}** | {fmt(r['test_bacc'])} | {fmt(r['test_auc'])} | "
            f"{fmt(r['test_f1'])} | {shots} | {'n/a' if lift is None else f'{lift:+.3f}'} |"
        )

    lines.append("\n## Selection audit\n")
    lines.append("Which epoch each validation criterion would have chosen, and the test result it implies.\n")
    lines.append("| Run | by val AUC | by val acc | by val loss |")
    lines.append("|---|---|---|---|")
    for r in sorted(runs, key=lambda x: x["name"]):
        hist = r["history"]
        cells = []
        for crit in ("auc", "acc", "loss"):
            ep = (r["would_pick"] or {}).get(crit)
            if ep and hist.get("test_acc") and 0 < ep <= len(hist["test_acc"]):
                cells.append(f"ep {ep} -> acc {hist['test_acc'][ep - 1]:.3f}")
            else:
                cells.append("n/a")
        lines.append(f"| `{r['name']}` | {cells[0]} | {cells[1]} | {cells[2]} |")

    lines.append("\n## Reference points\n")
    lines.append("| Method | Test accuracy | Notes |")
    lines.append("|---|---|---|")
    if majority is not None:
        lines.append(f"| Majority class | {majority:.3f} | predicts the frequent label always |")
    lines.append("| Logistic regression (atom-count descriptors) | 0.646 | AUC 0.681; 80/20 split, see protocol 3.2 |")
    lines.append("| Random forest (atom-count descriptors) | 0.740 | AUC 0.780; shows the task carries signal |")
    for r in runs:
        if r["model"] == "gin":
            lines.append(f"| GIN (classical GNN, one-hot) | {fmt(r['test_acc'])} | AUC {fmt(r['test_auc'])}; same split |")
            break

    if pending:
        lines.append(f"\n_Runs still in progress: {', '.join(pending)}_")

    text = "\n".join(lines) + "\n"
    Path(args.out).write_text(text)
    print(text)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
