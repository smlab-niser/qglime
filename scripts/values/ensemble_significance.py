"""
Ensemble confidence of QGraphLIME (TIP, IQR, 90% intervals) on the four cases, from the
per-surrogate scores saved by the exact-protocol runs (5 explanation seeds each). Nothing
is recomputed; only the saved `individual_scores` (B x a, one row per surrogate) and the
ground-truth `target_indices` of every explained graph are read.

Per graph and seed, with k = |T| (1 in Cases 1, 3, 4; 2 in Case 2):
  TIP_T     mean over targets of the fraction of surrogates that rank the target in their top k
  TIP_max   the largest TIP@k among the non-target elements
  rIQR_T    IQR / median of a target's scores across the ensemble (median over targets)
  Sep90     1 if every target's 90% ensemble interval [q05, q95] lies entirely above the
            interval of every non-target element, else 0
Aggregation: mean over seeds per graph, then mean +/- s.d. over graphs. Significance of
TIP_T > TIP_max: one-sided Wilcoxon signed-rank test over the graphs (seed-averaged).

Usage:  python ensemble_significance.py            (writes values/results/ensemble_significance.{md,json})
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "baselines/results"
SEEDS = (46, 47, 48, 49, 50)
CASES = {"case1": "exact_eqgc_s{s}", "case2": "exact_eqgc_s{s}",
         "case3": "exact2k_eqgc_s{s}", "case4": "exactind_eqgc_s{s}"}
METHODS = ("QGLIME (HSIC-L1)", "QGLIME (HSIC-Group)")


def per_graph(S: np.ndarray, T: list[int]) -> dict:
    B, a = S.shape
    k = len(T)
    top = np.argsort(-S, axis=1, kind="stable")[:, :k]
    tip = np.array([(top == i).any(axis=1).mean() for i in range(a)])
    nt = [i for i in range(a) if i not in T]
    q05, q25, q50, q75, q95 = np.percentile(S, [5, 25, 50, 75, 95], axis=0)
    riqr = [(q75[t] - q25[t]) / abs(q50[t]) if q50[t] != 0 else np.inf for t in T]
    sep = all(q05[t] > q95[j] for t in T for j in nt)
    return dict(tip_t=float(tip[T].mean()), tip_max=float(tip[nt].max()),
                riqr_t=float(np.median(riqr)), sep90=float(sep))


def main():
    out = {}
    for case, pat in CASES.items():
        runs = [json.loads((RES / f"baselines_{case}_{pat.format(s=s)}.json").read_text()) for s in SEEDS]
        n_graphs = len(runs[0]["graphs"])
        assert all(len(r["graphs"]) == n_graphs for r in runs)
        out[case] = {}
        for m in METHODS:
            rows = []                                     # [graph][seed] -> dict
            for gi in range(n_graphs):
                seed_rows = []
                for r in runs:
                    g = r["graphs"][gi]
                    seed_rows.append(per_graph(np.asarray(g["individual_scores"][m], float), list(g["target_indices"])))
                rows.append({k: float(np.mean([d[k] for d in seed_rows])) for k in seed_rows[0]})
            agg = {k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]))) for k in rows[0]}
            diff = np.array([r["tip_t"] - r["tip_max"] for r in rows])
            p = float(wilcoxon(diff, alternative="greater").pvalue) if np.any(diff != 0) else 1.0
            agg["n_graphs"] = n_graphs
            agg["graphs_tip_t_gt_max"] = int((diff > 0).sum())
            agg["wilcoxon_p"] = p
            out[case][m] = agg
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results/ensemble_significance.json").write_text(json.dumps(out, indent=1))
    lines = ["| case | method | graphs | TIP_T | TIP_max non-target | graphs TIP_T > TIP_max | Wilcoxon p | rIQR_T | Sep90 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for c, d in out.items():
        for m, a in d.items():
            f = lambda k: f"{a[k][0]:.3f} ± {a[k][1]:.3f}"
            lines.append(f"| {c} | {m} | {a['n_graphs']} | {f('tip_t')} | {f('tip_max')} | "
                         f"{a['graphs_tip_t_gt_max']}/{a['n_graphs']} | {a['wilcoxon_p']:.1e} | {f('riqr_t')} | {f('sep90')} |")
    (HERE / "results/ensemble_significance.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
