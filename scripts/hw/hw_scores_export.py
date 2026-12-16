"""
Stage 1 for a HARDWARE Phase-B run: fit the surrogates on the device's outputs and
export per-surrogate scores in the same format as budget_sweep.py, so stage 2
(values/hw_paper_metrics.py) scores hardware and simulation with identical code.

From one hw_case*_B_*.json (masks + every circuit's probability on the device, on an
ideal simulator with the same shot count, and exactly), three records are produced:

  ibm_kingston     surrogates fitted on the device's probabilities
  aer_same_shots   the same circuits on an ideal simulator, same shots (paired control)
  exact            the same circuits, exact probabilities (no shot noise)

Occlusion is included per source: |p(original) - p(graph without element)| from the
single-element occlusion circuits run in the same job.

Usage (ibmq env):  python hw_scores_export.py results/hw_case2_B_<stamp>.json [...]
Output: results/hw_scores_<stamps>.json
"""
import json, sys
from pathlib import Path
import numpy as np, torch

SCRIPTS = Path(__file__).resolve().parent.parent
for p in (SCRIPTS / "node", SCRIPTS / "hw", SCRIPTS / "real"):
    sys.path.insert(0, str(p))
from run_hw_eqgc import undirected_edges, LEVEL, test_graphs                   # noqa: E402
from analyze_hw_explanations import fit_scores                                 # noqa: E402
from explainers import _create_node_groups                                     # noqa: E402

SOURCES = {"ibm_kingston": "prob_hw", "aer_same_shots": "prob_sim_shots", "exact": "prob_exact"}


def export(fp):
    d = json.loads(Path(fp).read_text())
    case, level = d["case"], d["level"]
    S, M = d["budget"]["surrogates"], d["budget"]["perturbations"]
    g0 = test_graphs(case, 8, int(d.get("seed", 49)))[0]             # the explained graph
    n0 = int(g0.x.size(0)); edges = undirected_edges(g0.edge_index)
    n_items = n0 if level == "node" else len(edges)
    tnodes = [int(t) for t in getattr(g0, "targets", [])]
    telems = tnodes if level == "node" else [i for i, e in enumerate(edges) if set(e) == set(tnodes)]
    masks = np.asarray(d["masks"]["perturbation_rows"], float)
    assert masks.shape == (S * M, n_items), (masks.shape, S * M, n_items)
    R = d["records"]
    assert len(R) == 1 + S * M + n_items, (len(R), 1 + S * M + n_items)
    ei = torch.tensor([[a for a, b in edges] + [b for a, b in edges],
                       [b for a, b in edges] + [a for a, b in edges]], dtype=torch.long)
    groups = (_create_node_groups(n0, ei) if level == "node"
              else [[j for j, e2 in enumerate(edges) if set(e2) & set(e1)] for e1 in edges])
    out = []
    for src, key in SOURCES.items():
        p0 = float(R[0][key])
        ys = np.array([float(R[1 + i][key]) for i in range(S * M)])
        per = [fit_scores(masks[i*M:(i+1)*M], ys[i*M:(i+1)*M], groups) for i in range(S)]
        methods = {}
        for mk in ("HSIC-L1", "HSIC-Group", "Logistic"):
            P = np.array([b[mk] for b in per], float)
            methods[f"QGLIME ({mk})"] = {"per_surrogate": P.tolist(), "mean": P.mean(0).tolist()}
            if mk != "Logistic":
                methods[f"StGraphLIME ({mk.split('-')[1]})"] = {"per_surrogate": [P[0].tolist()],
                                                              "mean": P[0].tolist()}
        occl = [abs(p0 - float(R[1 + S * M + j][key])) for j in range(n_items)]
        methods["Occlusion"] = {"per_surrogate": None, "mean": occl}
        out.append({"case": case, "level": level, "S": S, "M": M, "shots": d["shots"],
                    "tag": f"S={S} x M={M}", "source": src, "hw_file": Path(fp).name,
                    "qpu_seconds_charged": d.get("qpu_seconds_charged"),
                    "n_nodes": n0, "edges": [list(e) for e in edges],
                    "target_nodes": tnodes, "target_elems": telems,
                    "circuits_on_hw": len(R), "qpu_seconds_estimate": d.get("qpu_seconds_charged"),
                    "methods": methods})
    return out


if __name__ == "__main__":
    files = sys.argv[1:]
    res = []
    for f in files:
        res += export(f)
    stamps = "_".join(Path(f).stem.replace("hw_", "") for f in files)
    outp = Path("results") / f"hw_scores_{stamps}.json"
    outp.write_text(json.dumps(res, indent=1))
    print(f"saved {outp} ({len(res)} records)")
