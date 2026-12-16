"""
Stage 2: every paper metric for explanation scores produced by the hardware pipeline,
whether those scores came from the budget sweep (ideal simulator) or from the device.

Scores in, metrics out, with the paper's own functions (via paper_exact_metrics):
  accuracy      Case 1 One@1, One@3; Case 2 Both@2, Both@6, One@2, One@6;
                Case 3 Both@2, Both@5 (edge -> node by max, both endpoints in top-k)
  GT-AUC        kept for reference
  Fid+, Fid-, Sparsity   the paper's compute_fidelity_sparsity(_edge), k = min(3, n)
                or 1, evaluated with the exact EQGC model -- i.e. how faithful the
                (simulated or hardware-derived) explanation is to the model. Fidelity
                measured ON the device is hw_fidelity.py's job and is reported there.
  Consensus, R.I.  compute_confidence_metrics' formulas, on the explained element
  TIP, IQR      compute_tip_iqr on the node-level ensemble; k = 2 / 6 in Case 2
  FlipProb      compute_flip_probabilities on the graph (property of the graph, not
                of the explainer)
  Empty         max |score| < 1e-8

Input : a JSON list of records {case, level, n_nodes, edges, target_nodes,
        target_elems, methods: {name: {per_surrogate, mean}}, ...} -- as written by
        hw/budget_sweep.py and hw/hw_scores_export.py
Output: <input>_paper_metrics.{json,md}

Usage (qgxai env):  python hw_paper_metrics.py ../hw/results/budget_sweep_scores.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_exact_metrics as PE                                   # noqa: E402

LOWK = {"case2": (2, 6)}


def metrics_for(rec, model, device):
    case, level = rec["case"], rec["level"]
    G, und = PE.rebuild({"edges": rec["edges"], "n_nodes": rec["n_nodes"]}, device)
    n = rec["n_nodes"]
    tn, te = rec["target_nodes"], rec["target_elems"]
    fpn = np.asarray(PE.P_NODE.compute_flip_probabilities(model, G, trials=20), float)
    flip = float(fpn[tn].mean())
    out = {}
    for m, v in rec["methods"].items():
        s = np.asarray(v["mean"], float)
        r = PE.accuracy(case, s, tn, G)
        auc_sorted = np.argsort(-s)
        pos = set(te)
        ranks = [i for i, e in enumerate(auc_sorted) if e in pos]
        n_neg = len(s) - len(pos)
        r["GT-AUC"] = (float(np.mean([sum(1 for j in range(len(s)) if j not in pos and s[j] < s[t]) +
                                      0.5 * sum(1 for j in range(len(s)) if j not in pos and s[j] == s[t])
                                      for t in te]) / n_neg) if n_neg else float("nan"))
        if level == "node":
            fs = PE.P_NODE.compute_fidelity_sparsity(model, G, s, k=min(3, n))
        else:
            fs = PE.P_EDGE.compute_fidelity_sparsity_edge(model, G, s, k=1)
        r["Fid+"], r["Fid-"], r["Sparsity"] = fs["fidelity_plus"], fs["fidelity_minus"], fs["sparsity"]
        r["Empty"] = float(np.abs(s).max() < 1e-8)
        ind = v.get("per_surrogate")
        r.update(PE.confidence(s, ind, te))
        if ind is not None and len(ind) > 1:
            A = np.asarray(ind, float)
            if level == "edge":
                A = np.stack([np.asarray(PE.P_EDGE.edge_score2node_score(G, row), float) for row in A])
            klo, khi = LOWK.get(case, (1, 3))
            tlo, iqr = PE.P_NODE.compute_tip_iqr(A, klo)
            thi, _ = PE.P_NODE.compute_tip_iqr(A, khi)
            r[f"TIP@{klo}"], r[f"TIP@{khi}"] = float(tlo[tn].mean()), float(thi[tn].mean())
            r["IQR"] = float(iqr[tn].mean())
        r["FlipProb"] = flip
        out[m] = r
    return out


def main():
    src = Path(sys.argv[1]).resolve()
    recs = json.loads(src.read_text())
    device = torch.device("cpu")
    models, results = {}, []
    for rec in recs:
        c = rec["case"]
        if c not in models:
            models[c] = PE.load_model("eqgc", c, device)
        tag = rec.get("tag") or f"S={rec.get('S')} x M={rec.get('M')}"
        results.append({"case": c, "tag": tag, "S": rec.get("S"), "M": rec.get("M"),
                        "source": rec.get("source", "simulator"),
                        "circuits_on_hw": rec.get("circuits_on_hw"),
                        "qpu_seconds_estimate": rec.get("qpu_seconds_estimate"),
                        "metrics": metrics_for(rec, models[c], device)})
        print(f"  {c} {tag}: done", flush=True)
    stem = src.with_suffix("")
    Path(f"{stem}_paper_metrics.json").write_text(json.dumps(results, indent=1, default=float))

    L = [f"# Paper metrics — {src.name}", "",
         "Every metric computed with the paper's own functions (see hw_paper_metrics.py). "
         "Fid± use the exact EQGC model on the explanation's scores.", ""]
    for c in sorted({r["case"] for r in results}):
        rr = [r for r in results if r["case"] == c]
        keys = []
        for r in rr:
            for mv in r["metrics"].values():
                for k in mv:
                    if k not in keys:
                        keys.append(k)
        esc = lambda x: str(x).replace("|", "\\|")
        L += [f"## {c}", "", "| budget | source | QPU s (est.) | method | " + " | ".join(esc(k) for k in keys) + " |",
              "|---|---|---|---|" + "---|" * len(keys)]
        for r in rr:
            for m, mv in r["metrics"].items():
                cells = [f"{mv[k]:.3f}" if isinstance(mv.get(k), float) and np.isfinite(mv.get(k)) else
                         ("—" if k not in mv else str(mv[k])) for k in keys]
                L.append(f"| {r['tag']} | {r['source']} | {r.get('qpu_seconds_estimate') or ''} | {m} | "
                         + " | ".join(cells) + " |")
        L += [""]
    Path(f"{stem}_paper_metrics.md").write_text("\n".join(L) + "\n")
    print(f"saved {stem}_paper_metrics.{{json,md}}")


if __name__ == "__main__":
    main()
