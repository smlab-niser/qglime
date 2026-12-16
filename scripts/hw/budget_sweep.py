"""
Stage 1 of the budget decision: which perturbation budget recovers the target on the
SAME graph the hardware explained, in an ideal simulator with the hardware's own
shot count -- before spending QPU time on it.

For each case and each budget (S surrogates x M perturbations) this runs exactly the
hardware pipeline -- same graph (run_hw_eqgc.test_graphs), same independent-removal
masks, same circuits (build_circuit), same 1024-shot sampling (Aer), same surrogate
fits (analyze_hw_explanations.fit_scores) -- and saves the per-surrogate scores.

Stage 2 (values/hw_paper_metrics.py, qgxai env) computes every paper metric from the
saved scores with the paper's own functions, so the sweep and the hardware runs are
scored by identical code.

Also records the QPU cost a budget would need on ibm_kingston: 1 + S*M + a circuits
(original + perturbations + single-element occlusion), measured at ~0.3 s/circuit
at 1024 shots in the earlier Phase-B runs (24-26 s for 81-86 circuits).

Usage (ibmq env):  python budget_sweep.py
Output: results/budget_sweep_scores.json
"""
import json, sys, time
from pathlib import Path
import numpy as np, torch

SCRIPTS = Path(__file__).resolve().parent.parent
for p in (SCRIPTS / "node", SCRIPTS / "hw", SCRIPTS / "real"):
    sys.path.insert(0, str(p))
from eqgc_qiskit import load_published_model, counts_to_logit                 # noqa: E402
from run_hw_eqgc import (MODELS, LEVEL, test_graphs, undirected_edges,        # noqa: E402
                         independent_node_masks, independent_edge_masks,
                         subgraph_from_mask, simulate_counts)
from analyze_hw_explanations import fit_scores                                 # noqa: E402
from explainers import _create_node_groups                                     # noqa: E402

BUDGETS = [(3, 25), (5, 25), (5, 50), (8, 50), (10, 50), (10, 75), (25, 200)]
SEC_PER_CIRCUIT = 26.0 / 86.0          # measured, Phase B at 1024 shots


def sweep_case(case, shots=1024, seed=49):
    level = LEVEL[case]; k = 2 if level == "node" else 3        # as run_hw_eqgc
    model, _ = load_published_model(MODELS[case])
    g0 = test_graphs(case, 8, seed)[0]                           # the hardware graph
    n0 = int(g0.x.size(0)); edges = undirected_edges(g0.edge_index)
    n_items = n0 if level == "node" else len(edges)
    ei = torch.tensor([[a for a, b in edges] + [b for a, b in edges],
                       [b for a, b in edges] + [a for a, b in edges]], dtype=torch.long)
    groups = (_create_node_groups(n0, ei) if level == "node"
              else [[j for j, e2 in enumerate(edges) if set(e2) & set(e1)] for e1 in edges])
    tnodes = [int(t) for t in getattr(g0, "targets", [])]
    telems = tnodes if level == "node" else [i for i, e in enumerate(edges) if set(e) == set(tnodes)]
    out = []
    for S, M in BUDGETS:
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)                        # same masks as hardware at 3x25
        masks = (independent_node_masks(n0, k, S * M, rng) if level == "node"
                 else independent_edge_masks(n_items, k, S * M, rng))
        ys = []
        for m in masks:
            gp, n = subgraph_from_mask(g0, m, level)
            ys.append(float(torch.sigmoid(torch.tensor(
                counts_to_logit(model, simulate_counts(model, gp, n, shots, seed), n)))))
        ys = np.array(ys)
        per = [fit_scores(masks[i*M:(i+1)*M], ys[i*M:(i+1)*M], groups) for i in range(S)]
        methods = {}
        for key in ("HSIC-L1", "HSIC-Group", "Logistic"):
            P = np.array([b[key] for b in per], float)
            methods[f"QGLIME ({key})"] = {"per_surrogate": P.tolist(), "mean": P.mean(0).tolist()}
            if key != "Logistic":
                methods[f"StGraphLIME ({key.split('-')[1]})"] = {"per_surrogate": [P[0].tolist()],
                                                                 "mean": P[0].tolist()}
        n_circ = 1 + S * M + n_items
        out.append({"case": case, "level": level, "S": S, "M": M, "shots": shots,
                    "n_nodes": n0, "edges": [list(e) for e in edges],
                    "target_nodes": tnodes, "target_elems": telems,
                    "circuits_on_hw": n_circ, "qpu_seconds_estimate": round(n_circ * SEC_PER_CIRCUIT, 1),
                    "methods": methods, "seconds": round(time.perf_counter() - t0, 1)})
        print(f"{case} S={S:2d} M={M:3d}: {S*M:5d} perturbations, ~{n_circ} circuits, "
              f"~{n_circ*SEC_PER_CIRCUIT:.0f} QPU s  ({time.perf_counter()-t0:.0f}s sim)", flush=True)
    return out


if __name__ == "__main__":
    res = []
    for case in ("case1", "case2", "case3"):
        res += sweep_case(case)
        Path("results").mkdir(exist_ok=True)
        Path("results/budget_sweep_scores.json").write_text(json.dumps(res, indent=1))
    print("saved results/budget_sweep_scores.json")
