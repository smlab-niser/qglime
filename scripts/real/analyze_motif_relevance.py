"""
Motif recovery restricted to graphs where the motif actually drives the model.

Why this exists
---------------
Scoring an explainer by how well it recovers the NO2/NH2 motif silently assumes
the model *uses* that motif. On the size-filtered Mutagenicity subset it largely
does not: the motif appears in 21 % of one class and 18 % of the other, and a
classical GIN at 0.740 test accuracy yields chance-level motif recovery for every
explainer. Penalising an explainer for not
highlighting evidence the model demonstrably ignores measures the dataset, not
the method.

This script splits the explained graphs by whether the motif is *causally*
relevant to the model -- whether removing the motif elements actually moves the
prediction -- using the per-element occlusion signal already recorded during
explanation (`delta_p_gt_mean` vs `delta_p_all_mean`). No extra model queries.

A graph counts as motif-relevant when the mean |delta p| over motif elements is
at least `--ratio` times the mean over all elements (default 1.0, i.e. the motif
is at least as influential as an average element).

Usage:
    python analyze_motif_relevance.py <explanation_dir> [--ratio 1.0]
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description="Motif recovery on causally-relevant graphs")
    ap.add_argument("explanation_dir")
    ap.add_argument("--ratio", type=float, default=1.0,
                    help="Motif counts as relevant when mean|dp| over motif elements "
                         ">= ratio * mean|dp| over all elements")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ed = Path(args.explanation_dir)
    records: List[dict] = json.loads((ed / "records.json").read_text())
    records = [r for r in records if "error" not in r and r.get("auc") is not None]
    if not records:
        raise SystemExit("no records with ground-truth AUC in that directory")

    # Relevance is a property of (graph, level) -- identical for every method,
    # because it comes from the model's own occlusion response.
    relevance: Dict[tuple, bool] = {}
    ratios: Dict[tuple, float] = {}
    for r in records:
        key = (r["graph"], r["level"])
        gt = r.get("delta_p_gt_mean")
        allm = r.get("delta_p_all_mean")
        if gt is None or allm is None:
            continue
        ratio = (gt / allm) if allm > 0 else 0.0
        ratios[key] = ratio
        relevance[key] = ratio >= args.ratio

    if not relevance:
        raise SystemExit(
            "records carry no delta_p fields -- re-run explain_real.py with the "
            "current version, which records the occlusion probability shift."
        )

    lines: List[str] = []
    lines.append("# Motif recovery vs. motif causal relevance\n")
    lines.append(f"Source: `{ed}`\n")
    lines.append(
        f"A graph is *motif-relevant* when the mean |delta p| over its motif elements is at "
        f"least {args.ratio:g}x the mean over all elements, i.e. removing the motif moves the "
        f"model's prediction at least as much as removing an average element.\n"
    )
    lines.append(
        "Sample sizes here are small; treat the split as descriptive evidence about the "
        "dataset rather than a powered comparison between methods.\n"
    )

    for level in sorted({r["level"] for r in records}):
        keys = [k for k in relevance if k[1] == level]
        n_rel = sum(1 for k in keys if relevance[k])
        lines.append(f"\n## {level}-level\n")
        lines.append(
            f"{n_rel} of {len(keys)} explained graphs are motif-relevant "
            f"(mean ratio {np.mean([ratios[k] for k in keys]):.2f}).\n"
        )
        if n_rel == 0:
            lines.append(
                "\n**No graph passes the relevance test.** The model's predictions do not "
                "depend on the NO2/NH2 motif in this subset, so motif recovery cannot "
                "measure explanation quality here; report fidelity/sparsity instead.\n"
            )
            continue

        by_method: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
        for r in records:
            if r["level"] != level:
                continue
            key = (r["graph"], r["level"])
            if key not in relevance:
                continue
            bucket = "relevant" if relevance[key] else "irrelevant"
            by_method[r["method"]][bucket].append(float(r["auc"]))

        lines.append(
            "\n> **Caveat — the Occlusion row is partly circular.** The relevance filter is "
            "defined from |delta p|, and the Occlusion baseline ranks elements by exactly that "
            "signal, so it is selected to look good on the motif-relevant subset. Comparisons "
            "among the other methods (HSIC variants, StGraphLIME, Logistic, Random) are "
            "unaffected; read Occlusion here as an upper reference for how recoverable the "
            "motif is at all, not as a competing explainer.\n"
        )
        lines.append("| Method | AUC (motif-relevant) | n | AUC (motif ignored) | n |")
        lines.append("|---|---|---|---|---|")
        for method in sorted(by_method, key=lambda m: -np.mean(by_method[m]["relevant"] or [0])):
            rel = by_method[method]["relevant"]
            irr = by_method[method]["irrelevant"]
            lines.append(
                f"| {method} | {np.mean(rel):.3f} | {len(rel)} | "
                f"{(f'{np.mean(irr):.3f}' if irr else 'n/a')} | {len(irr)} |"
            )

    text = "\n".join(lines) + "\n"
    out = Path(args.out or ed / "motif_relevance.md")
    out.write_text(text)
    print(text)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
