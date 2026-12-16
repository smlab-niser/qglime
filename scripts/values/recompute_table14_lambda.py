"""
Table 14 (HSIC-Group regularization sweep, Cases 1-2) from the ORIGINAL sweep runs' saved
files: results/DONOTDELETE_main_results/xeqgc_20251002_175605_seed49_case1_1_random/
gen_exps/case_both_random/<ts>_QLIME_Group_lam<lambda>_post_rescale/.

  Fid+, Fid-, Sparsity   read from <case>_eqgc_fidelity_sparsity.json (the saved keys
                         fidelity_plus_* / fidelity_minus_* -- the printed table has these two
                         columns swapped in every row)
  Consensus, R.I.        the original QLIMEExplainer.compute_confidence_metrics
                         (node/explainers.py) on EVERY saved graph (explanation_data_*), not the
                         first graph only; gate: the recomputation must reproduce the saved
                         single-graph confidence file exactly on one graph

Nothing is rerun. Output: values/results/table14_lambda_sweep.{json,md}
"""
from __future__ import annotations

import glob
import json
import re
from pathlib import Path

import numpy as np

from recompute_table3_node_confidence import original_explainer_class

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent
SWEEP = ROOT / "results/DONOTDELETE_main_results/xeqgc_20251002_175605_seed49_case1_1_random/gen_exps/case_both_random"


def main():
    QL = original_explainer_class()
    rows, gate_ok = [], True
    dirs = sorted(SWEEP.glob("*_QLIME_Group_lam*_post_rescale"),
                  key=lambda p: -float(re.search(r"lam([0-9.]+)", p.name).group(1)))
    for d in dirs:
        lam = float(re.search(r"lam([0-9.]+)", d.name).group(1))
        for case in ("case_1_1", "case_1_2"):
            fs = json.loads((d / case / f"{case}_eqgc_fidelity_sparsity.json").read_text())["QGLIME (HSIC-Group)"]
            saved = json.loads((d / case / f"{case}_eqgc_qglime_hsic-group_confidence_metrics.json").read_text())
            per = []
            for fp in sorted((d / case).glob("explanation_data_qglime_hsic-group_graph_*.json"),
                             key=lambda p: int(p.stem.split("_")[-1])):
                e = json.loads(fp.read_text())
                res = {k: np.asarray(e[k], float) for k in ("mean_scores", "variance", "individual_scores")}
                # this older run saved the variance but not std_scores; Consensus and R.I. do not
                # use it, and the gate below checks the result against the saved values exactly
                res["std_scores"] = np.asarray(e["std_scores"], float) if "std_scores" in e else np.sqrt(res["variance"])
                res["surrogate_accuracies"] = e.get("surrogate_accuracies") or []
                cm = QL.compute_confidence_metrics(None, res, [int(t) for t in e["target_nodes"]])
                per.append((float(cm["consensus"]), float(cm["relative_importance"])))
            match = any(abs(c - saved["consensus"]) < 1e-12 and abs(r - saved["relative_importance"]) < 1e-9
                        for c, r in per)
            gate_ok &= match
            c = np.array([p[0] for p in per]); r = np.array([p[1] for p in per])
            rows.append({"lambda": lam, "case": case, "n_graphs": len(per),
                         "fid_plus": fs["fidelity_plus_mean"], "fid_plus_sd": fs["fidelity_plus_std"],
                         "fid_minus": fs["fidelity_minus_mean"], "fid_minus_sd": fs["fidelity_minus_std"],
                         "sparsity": fs["sparsity_mean"], "sparsity_sd": fs["sparsity_std"],
                         "consensus_mean": float(c.mean()), "consensus_sd": float(c.std()),
                         "ri_median": float(np.median(r)), "ri_mean": float(r.mean()),
                         "saved_single_graph": [saved["consensus"], saved["relative_importance"]],
                         "gate_reproduced": match})
    out = HERE / "results"
    (out / "table14_lambda_sweep.json").write_text(json.dumps(rows, indent=2))
    L = ["# Table 14 from the original sweep runs", "",
         f"Gate (original confidence function reproduces the saved single-graph value on one graph): "
         f"{'PASS' if gate_ok else 'FAIL'}", "",
         "| case | λ | graphs | Fid+ | Fid- | Sparsity | Consensus (all graphs) | R.I. median (all graphs) | printed-style single graph |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['case']} | {r['lambda']:g} | {r['n_graphs']} | {r['fid_plus']:.3f} ± {r['fid_plus_sd']:.3f} | "
                 f"{r['fid_minus']:.3f} ± {r['fid_minus_sd']:.3f} | {r['sparsity']:.3f} ± {r['sparsity_sd']:.3f} | "
                 f"{r['consensus_mean']:.3f} ± {r['consensus_sd']:.3f} | {r['ri_median']:.2f} | "
                 f"{r['saved_single_graph'][0]:.2f} / {r['saved_single_graph'][1]:.2f} |")
    (out / "table14_lambda_sweep.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
