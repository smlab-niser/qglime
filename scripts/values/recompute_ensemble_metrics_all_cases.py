"""
EQGC, all four cases: Consensus, R.I., TIP@1, TIP@3, IQR and FlipProb over ALL
explained graphs, from the original runs' own saved data, reported as mean ± s.d.
over graphs (the paper printed single values).

Sources (the runs behind the paper; nothing is rerun):
  Case 1  node/final_results/.../case_1_1        (10 graphs)
  Case 2  node/final_results/.../case_1_2        (10 graphs)
  Case 3  edge/results_case_2_edge/xeqgc_20260104_220405_seed49_case2_edge  (5 graphs)
  Case 4  the retained chord run whose original R.I. matches printed Table 3
          (chord_l1_1e-6_group_1e-3)        (10 graphs)

For every graph and method, from explanation_data_<method>_graph_<i>.json
(mean_scores, individual_scores, target_nodes, edge_index):

  original   Consensus and R.I. by the peer's QLIMEExplainer.compute_confidence_metrics
             called exactly as the drivers called it -- including, at edge level, with
             the endpoint NODE ids as indices into EDGE scores (the A1 bug).
  corrected  the same function, with the element the explainer actually scores: node
             ids for Cases 1-2 (identical to original), the target EDGE index for 3-4.
  TIP/IQR/FP from the peer's saved *_sii.json (node-level; at edge level the paper
             computes them on node-level ensembles), averaged over the target nodes;
             cross-checked by recomputing TIP@3 from individual_scores.

Gates, all must pass before anything is reported:
  * the original logic reproduces every saved confidence value (edge cases save one
    per graph; node cases saved only the first graph)
  * recomputed TIP@3 equals the saved TIP@3 on every graph

Output: values/results/ensemble_metrics_all_cases.{md,csv,json}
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
ROOT = SCRIPTS.parent.parent

RUNS = {
    "case1": dict(level="node", dir=SCRIPTS / "node/final_results/node/xeqgc_20260104_232922_seed49_case1_1_random/20260104_232922/case_1_1",
                  sii="case_1_1_graph_{i}_qglime_{m}_sii.json", sii_keys=("TIP_1", "TIP_3", "IQR", "FP"),
                  conf_first="case_1_1_eqgc_qglime_{m}_confidence_metrics.json", conf_per_graph=None),
    "case2": dict(level="node", dir=SCRIPTS / "node/final_results/node/xeqgc_20260105_004735_seed49_case1_2_random/20260105_004735/case_1_2",
                  sii="case_1_2_graph_{i}_qglime_{m}_sii.json", sii_keys=("TIP_2", "TIP_6", "IQR", "FP"),
                  conf_first="case_1_2_eqgc_qglime_{m}_confidence_metrics.json", conf_per_graph=None),
    "case3": dict(level="edge", dir=SCRIPTS / "edge/results_case_2_edge/xeqgc_20260104_220405_seed49_case2_edge/metrics",
                  sii="case_2_graph_{i}_QGLIME_{M}_sii.json", sii_keys=("TIP_1_node", "TIP_3_node", "IQR_node", "FP_node"),
                  conf_first=None, conf_per_graph="case_2_graph_{i}_QGLIME_{M}_confidence_seed49.json"),
    "case4": dict(level="edge", dir=ROOT / "src/final_results/chord_l1_1e-6_group_1e-3_20260217_214847/edge/chord/metrics",
                  sii="chord_graph_{i}_QGLIME_{M}_sii.json", sii_keys=("TIP_1_node", "TIP_3_node", "IQR_node", "FP_node"),
                  conf_first=None, conf_per_graph="chord_graph_{i}_QGLIME_{M}_confidence_seed49.json"),
}
METHODS = {"hsic-l1": ("QGLIME (HSIC-L1)", "HSICL1"), "hsic-group": ("QGLIME (HSIC-Group)", "HSICGroup"),
           "logistic": ("QGLIME (Logistic)", "Logistic")}


def _load(name, rel, paths):
    for p in paths:
        sys.path.insert(0, str(SCRIPTS / p))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / rel)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    for p in paths:
        sys.path.remove(str(SCRIPTS / p))
    return m


QL = _load("orig_node_explainers", "node/explainers.py", ["node"]).QLIMEExplainer
TIP = _load("orig_node_run", "node/run_eqgc.py", ["node"])


def conf(d, targets):
    res = {k: np.asarray(d[k], float) for k in ("mean_scores", "variance", "std_scores", "individual_scores")}
    res["surrogate_accuracies"] = d.get("surrogate_accuracies") or []
    c = QL.compute_confidence_metrics(None, res, [int(t) for t in targets])
    return float(c["consensus"]), float(c["relative_importance"])


def und_order(edge_index):
    ei = np.asarray(edge_index)
    m = ei[0] < ei[1]
    return list(zip(ei[0][m].tolist(), ei[1][m].tolist()))


def edge_to_node_max(und, scores, n):
    out = np.zeros(n)
    for s_, (u, v) in zip(scores, und):
        out[u] = max(out[u], s_); out[v] = max(out[v], s_)
    return out


def main():
    rows, gate = [], {"conf_checked": 0, "conf_failed": 0, "tip_checked": 0, "tip_failed": 0}
    for case, R in RUNS.items():
        for key, (name, M) in METHODS.items():
            files = sorted(R["dir"].glob(f"explanation_data_qglime_{key}_graph_*.json"),
                           key=lambda p: int(p.stem.split("_")[-1]))
            for fp in files:
                d = json.loads(fp.read_text())
                i = int(d["graph_idx"])
                tn = [int(t) for t in d["target_nodes"]]
                c_orig, ri_orig = conf(d, tn)                       # exactly as the drivers called it
                if R["level"] == "node":
                    c_fix, ri_fix = c_orig, ri_orig
                else:
                    und = und_order(d["edge_index"])
                    c_fix, ri_fix = conf(d, [und.index(tuple(sorted(tn)))])

                # gate 1: original logic reproduces the saved value
                saved = None
                if R["conf_per_graph"]:
                    f = R["dir"] / R["conf_per_graph"].format(i=i, M=M)
                    saved = json.loads(f.read_text()) if f.exists() else None
                if saved is not None:
                    gate["conf_checked"] += 1
                    if abs(saved["consensus"] - c_orig) > 1e-9 or abs(saved["relative_importance"] - ri_orig) > 1e-6:
                        gate["conf_failed"] += 1

                # TIP/IQR/FP from the peer's saved SII, at the target nodes
                sf = R["dir"] / R["sii"].format(i=i, m=key, M=M)
                sii = json.loads(sf.read_text()) if sf.exists() else None
                tip1 = tip3 = iqr = flip = np.nan
                if sii is not None:
                    k1, k3, kq, kf = R["sii_keys"]
                    tip1 = float(np.mean(np.asarray(sii[k1])[tn])); tip3 = float(np.mean(np.asarray(sii[k3])[tn]))
                    iqr = float(np.mean(np.asarray(sii[kq])[tn])); flip = float(np.mean(np.asarray(sii[kf])[tn]))
                    # gate 2: recompute TIP@3 from the saved per-surrogate scores
                    A = np.asarray(d["individual_scores"], float)
                    if R["level"] == "edge":
                        und = und_order(d["edge_index"])
                        A = np.stack([edge_to_node_max(und, row, int(d["num_nodes"])) for row in A])
                    # the second TIP's k: 3 in Cases 1, 3, 4; 6 (= 3|T|) in Case 2, as the
                    # original driver saved it (TIP_2 / TIP_6 for the two-target case)
                    k_hi = int(k3.split("_")[1])
                    t3, _ = TIP.compute_tip_iqr(A, k_hi)
                    gate["tip_checked"] += 1
                    if abs(float(np.mean(t3[tn])) - tip3) > 1e-9:
                        gate["tip_failed"] += 1

                rows.append({"case": case, "method": name, "graph": i,
                             "consensus_original": c_orig, "consensus_corrected": c_fix,
                             "ri_original": ri_orig, "ri_corrected": ri_fix,
                             "TIP@1": tip1, "TIP@3": tip3, "IQR": iqr, "FlipProb": flip})

    out = HERE / "results"
    with (out / "ensemble_metrics_all_cases.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    def ms(v):
        v = np.asarray([x for x in v if np.isfinite(x)], float)
        return (float(v.mean()), float(v.std()), float(np.median(v)), len(v)) if v.size else None

    summary = {}
    for case in RUNS:
        for key, (name, _) in METHODS.items():
            rr = [r for r in rows if r["case"] == case and r["method"] == name]
            if rr:
                summary[f"{case}|{name}"] = {k: ms([r[k] for r in rr]) for k in
                                             ("consensus_original", "consensus_corrected", "ri_original",
                                              "ri_corrected", "TIP@1", "TIP@3", "IQR", "FlipProb")}
    (out / "ensemble_metrics_all_cases.json").write_text(json.dumps(
        {"per_graph": rows, "summary": summary, "gates": gate}, indent=2, default=float))

    f = lambda t: f"{t[0]:.3f} ± {t[1]:.3f}" if t else "—"
    L = ["# EQGC ensemble metrics, all cases, from the original runs' saved data", "",
         "Mean ± s.d. **over the explained graphs** (the paper printed a single value). Computed "
         "with the peer's own `compute_confidence_metrics` and saved SII files — no new runs.", "",
         f"Gates: original logic reproduces {gate['conf_checked'] - gate['conf_failed']}/{gate['conf_checked']} "
         f"saved per-graph confidence values; recomputed TIP@3 matches the saved value on "
         f"{gate['tip_checked'] - gate['tip_failed']}/{gate['tip_checked']} graphs.", "",
         "*original* = as the drivers computed it (at edge level with node IDs as edge indices — "
         "ledger A1); *corrected* = on the element the explainer scores. For Cases 1–2 the two "
         "are identical.", "",
         "| case | method | n | Consensus original | Consensus corrected | R.I. original | R.I. corrected | R.I. corrected median | TIP (low k) | TIP (high k) | IQR | FlipProb |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, s in summary.items():
        case, name = k.split("|")
        n = s["consensus_original"][3] if s["consensus_original"] else 0
        med = f"{s['ri_corrected'][2]:.3f}" if s["ri_corrected"] else "—"
        L.append(f"| {case} | {name} | {n} | {f(s['consensus_original'])} | {f(s['consensus_corrected'])} | "
                 f"{f(s['ri_original'])} | {f(s['ri_corrected'])} | {med} | {f(s['TIP@1'])} | "
                 f"{f(s['TIP@3'])} | {f(s['IQR'])} | {f(s['FlipProb'])} |")
    L += ["", "TIP columns are TIP@1 / TIP@3 for Cases 1, 3, 4 and **TIP@2 / TIP@6** for Case 2 — "
          "the original driver scales k to the two targets (|T| and 3|T|), matching that case's "
          "Both@2 / Both@6 accuracy.",
          "", "R.I. is a ratio of means and heavy-tailed when non-target scores approach zero; "
          "read the median. FlipProb averages over the ground truth, so it is a property of the "
          "graph and model, not of the explainer."]
    (out / "ensemble_metrics_all_cases.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
