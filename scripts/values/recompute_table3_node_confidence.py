"""
Recompute the node-level ensemble confidence metrics from the saved per-graph
surrogate scores.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
RUNS = {
    "case1": SCRIPTS / "node/final_results/node/xeqgc_20260104_232922_seed49_case1_1_random/20260104_232922/case_1_1",
    "case2": SCRIPTS / "node/final_results/node/xeqgc_20260105_004735_seed49_case1_2_random/20260105_004735/case_1_2",
}
PREFIX = {"case1": "case_1_1", "case2": "case_1_2"}
METHODS = {"hsic-l1": "QGLIME (HSIC-L1)", "hsic-group": "QGLIME (HSIC-Group)",
           "logistic": "QGLIME (Logistic)"}
PRINTED = {("case1", "hsic-l1"): (1.0, 7.690), ("case1", "hsic-group"): (1.0, 8.456),
           ("case2", "hsic-l1"): (0.240, 0.834), ("case2", "hsic-group"): (0.180, 0.426)}


def original_explainer_class():
    sys.path.insert(0, str(SCRIPTS / "node"))
    spec = importlib.util.spec_from_file_location("orig_node_explainers", SCRIPTS / "node/explainers.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    sys.path.remove(str(SCRIPTS / "node"))
    return m.QLIMEExplainer


def main():
    QL = original_explainer_class()
    rows, summary = [], {}
    for case, run in RUNS.items():
        for key, name in METHODS.items():
            saved_file = run / f"{PREFIX[case]}_eqgc_qglime_{key}_confidence_metrics.json"
            saved = json.loads(saved_file.read_text()) if saved_file.exists() else None
            per = []
            for fp in sorted(run.glob(f"explanation_data_qglime_{key}_graph_*.json"),
                             key=lambda p: int(p.stem.split("_")[-1])):
                d = json.loads(fp.read_text())
                res = {k: np.asarray(d[k], float) for k in
                       ("mean_scores", "variance", "std_scores", "individual_scores")}
                res["surrogate_accuracies"] = d.get("surrogate_accuracies") or []
                tn = [int(t) for t in d["target_nodes"]]
                # the ORIGINAL method; it does not use `self`
                cm = QL.compute_confidence_metrics(None, res, tn)
                per.append({"case": case, "method": name, "graph": int(d["graph_idx"]),
                            "consensus": float(cm["consensus"]),
                            "relative_importance": float(cm["relative_importance"])})
            if not per:
                continue
            # gate: which graph reproduces the saved single-graph file, exactly?
            match = None
            if saved is not None:
                for r in per:
                    if (abs(r["consensus"] - saved["consensus"]) < 1e-12 and
                            abs(r["relative_importance"] - saved["relative_importance"]) < 1e-9):
                        match = r["graph"]; break
            rows += per
            c = np.array([r["consensus"] for r in per]); ri = np.array([r["relative_importance"] for r in per])
            summary[(case, key)] = {
                "method": name, "n_graphs": len(per),
                "saved_single_graph": (saved["consensus"], saved["relative_importance"]) if saved else None,
                "reproduced_on_graph": match,
                "consensus_mean": float(c.mean()), "consensus_sd": float(c.std()),
                "ri_mean": float(ri.mean()), "ri_sd": float(ri.std()), "ri_median": float(np.median(ri)),
                "printed": PRINTED.get((case, key))}

    out = HERE / "results"
    with (out / "table3_node_confidence_all_graphs.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    (out / "table3_node_confidence_all_graphs.json").write_text(json.dumps(
        {"per_graph": rows, "summary": {f"{c}|{k}": v for (c, k), v in summary.items()}},
        indent=2, default=float))

    L = ["# Table 3, Cases 1–2: Consensus and R.I. over all explained graphs", "",
         "Recomputed with the original `QLIMEExplainer.compute_confidence_metrics` "
         "(node/explainers.py) on every graph the original runs saved. The reported values "
         "come from the first explained graph only (`if sample_count == 0`); the gate column "
         "shows the saved graph the recomputation reproduces exactly.", "",
         "| case | method | graphs | printed (1 graph) | reproduced exactly on graph | Consensus, all graphs | R.I. mean ± sd | R.I. median |",
         "|---|---|---|---|---|---|---|---|"]
    ok = True
    for (case, key), s in summary.items():
        pr = s["printed"]
        prs = f"{pr[0]} / {pr[1]}" if pr else "—"
        rep = s["reproduced_on_graph"]
        if s["saved_single_graph"] is not None and rep is None:
            ok = False
        L.append(f"| {case} | {s['method']} | {s['n_graphs']} | {prs} | "
                 f"{rep if rep is not None else 'NO MATCH'} | "
                 f"{s['consensus_mean']:.3f} ± {s['consensus_sd']:.3f} | "
                 f"{s['ri_mean']:.3f} ± {s['ri_sd']:.3f} | {s['ri_median']:.3f} |")
    L += ["", "Consensus column = mean ± sd over graphs. R.I. is a ratio of means and can be "
          "heavy-tailed; the median is given beside the mean."]
    (out / "table3_node_confidence_all_graphs.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\ngate (saved single-graph value reproduced exactly): {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
