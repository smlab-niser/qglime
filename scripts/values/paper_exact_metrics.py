"""
The paper's metrics, computed with the paper's own code, for both QGNNs.

Every metric here is produced by calling the function the paper's drivers call --
imported from the original files, not re-implemented -- so the definitions cannot
drift:

  accuracy, node cases   edge/utils.py  top_k_accuracy, both_nodes_accuracy
      Case 1: One@1, One@3                 top_k_accuracy(scores, T, k)
      Case 2: Both@2, Both@6               both_nodes_accuracy(scores, T, k)
              One@2,  One@6                min(1, top_k_accuracy(scores, T, k) * 2)
                                           (node/run_eqgc.py:2131-2137)
  accuracy, edge cases   Case 3/4: Both@2, Both@5 -- edge scores converted to node
                         scores with edge_score2node_score (MAX over incident edges),
                         then both endpoint nodes in the top-k NODES
                         (edge/chord/run_eqgc_edge_chord.py)
  Fid+, Fid-, Sparsity   node: node/run_eqgc.py compute_fidelity_sparsity, k = min(3, n)
                         edge: edge/utils.py compute_fidelity_sparsity_edge, k = 1
  Consensus, R.I.        the formulas of real/explainers.py compute_confidence_metrics
                         (Consensus: per target, fraction of surrogates with it in their
                         top min(3, a); R.I.: target mean / non-target mean), applied to
                         the element the explainer actually scores. At edge level that
                         is the target EDGE -- the original drivers passed endpoint NODE
                         ids here.
  TIP@1, TIP@3, IQR      node/run_eqgc.py compute_tip_iqr; at edge level on the
                         node-level ensemble (edge_score2node_score per surrogate), with
                         the endpoint nodes as targets -- exactly as edge/run_eqgc_edge.py
  FlipProb               node/run_eqgc.py compute_flip_probabilities (node removal),
                         averaged over target nodes; identical for every explainer

Consensus, TIP and IQR need a surrogate ensemble, so they exist only for the
QGraphLIME variants. R.I. is computed for every method from its scores.

Aggregation: per (QGNN, case, method, metric), the mean over the 10 explained graphs
within each seed, then mean and between-seed s.d. over the 5 seeds (46-50). A value
is also recorded per graph, so nothing has to be recomputed to re-aggregate.

Inputs : baselines/results/baselines_<case>_<qgnn>_s<seed>.json
Outputs: values/results/paper_exact/<qgnn>_<case>.{json,md,tex}, all.csv

Usage:
    python paper_exact_metrics.py [--qgnn mpqgnn] [--device cpu]
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
BL = SCRIPTS / "baselines" / "results"
OUT = HERE / "results" / "paper_exact"
SEEDS = [46, 47, 48, 49, 50]
CASES = ["case1", "case2", "case3", "case4"]
LEVEL = {"case1": "node", "case2": "node", "case3": "edge", "case4": "edge"}
OURS = ["QGLIME (HSIC-L1)", "QGLIME (HSIC-Group)", "QGLIME (Logistic)"]
EQGC_MODELS = {
    "case1": "node/final_results/node/xeqgc_20260104_232922_seed49_case1_1_random/20260104_232922/case_1_1/eqgc_model_case_1_1.pt",
    "case2": "node/final_results/node/xeqgc_20260105_004735_seed49_case1_2_random/20260105_004735/case_1_2/eqgc_model_case_1_2.pt",
    "case3": "../final_results/case3_current_model.pt",
    "case4": "../final_results/case4_current_model.pt",
}


def _load(name, rel, extra_paths):
    """Import one of the paper's own files under a unique module name."""
    added = []
    for e in extra_paths:
        p = str(SCRIPTS / e)
        if p not in sys.path:
            sys.path.insert(0, p); added.append(p)
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    for p in added:
        sys.path.remove(p)
    return m


P_NODE = _load("paper_node_run", "node/run_eqgc.py", ["node"])
P_EDGE = _load("paper_edge_utils", "edge/utils.py", ["edge"])

# the models need their own packages importable (EQGC classes, the mp-qgnn adapter)
for _p in ("node", "real", "hw", "baselines"):
    if str(SCRIPTS / _p) not in sys.path:
        sys.path.append(str(SCRIPTS / _p))


def rebuild(rec, device):
    """The explained graph, with undirected edges in SORTED order.

    The saved scores are in sorted (u, v) order (the runner canonicalises every
    method), and the paper's edge functions read undirected edges as the fr < to
    columns of edge_index in column order -- so edge_index is built with exactly
    those columns first. Features: ones. EQGC (init_u3=False) is verified
    feature-blind and mp-qgnn runs structure-only, so this is the model's input.
    """
    und = [tuple(e) for e in rec["edges"]]
    src = [u for u, v in und] + [v for u, v in und]
    dst = [v for u, v in und] + [u for u, v in und]
    return Data(x=torch.ones(rec["n_nodes"], 1, device=device),
                edge_index=torch.tensor([src, dst], dtype=torch.long, device=device)), und


def load_model(qgnn, case, device):
    if qgnn == "eqgc":
        # the published checkpoints -- the same paths as baselines/run_baselines_cases.MODELS
        # (not imported from there: the paper's node driver, loaded above, has already
        # claimed the module name `utils`, which the runner needs to mean real/utils)
        from eqgc_qiskit import load_published_model
        m, _ = load_published_model(SCRIPTS / EQGC_MODELS[case], device)   # absolute paths override SCRIPTS
        m.device = device; m.quantum_circuit.device = device
        m.aggregator.device = device
    else:
        c = case[-1]
        path = SCRIPTS / "real/results" / f"syn_case{c}_mpqgnn_j1_s49" / f"mpqgnn_Syn_Case{c}.model"
        m = torch.load(path, weights_only=False, map_location=device)
        m.device = device
    return m.to(device).eval()


def accuracy(case, scores, targets_nodes, G):
    s = np.asarray(scores, float)
    T = [int(t) for t in targets_nodes]
    if case == "case1":
        return {"One@1": P_EDGE.top_k_accuracy(s, T, 1), "One@3": P_EDGE.top_k_accuracy(s, T, 3)}
    if case == "case2":
        return {"Both@2": P_EDGE.both_nodes_accuracy(s, T, 2),
                "Both@6": P_EDGE.both_nodes_accuracy(s, T, 6),
                "One@2": min(1.0, P_EDGE.top_k_accuracy(s, T, 2) * 2),
                "One@6": min(1.0, P_EDGE.top_k_accuracy(s, T, 6) * 2)}
    ns = np.asarray(P_EDGE.edge_score2node_score(G, s), float)      # MAX over incident edges
    out = {}
    for k in (2, 5):
        if ns.max() == 0.0:
            out[f"Both@{k}"] = 0.0
        else:
            top = ns.argsort()[::-1][:k]
            out[f"Both@{k}"] = float(T[0] in top and T[1] in top)
    return out


def confidence(mean_scores, individual, target_elems):
    """compute_confidence_metrics' formulas, on the element the explainer scores."""
    ms = np.asarray(mean_scores, float)
    out = {}
    non = [i for i in range(ms.size) if i not in target_elems]
    out["R.I."] = float(ms[target_elems].mean() / ((ms[non].mean() if non else 0.0) + 1e-10))
    if individual is not None and len(individual) > 1:
        A = np.asarray(individual, float)
        k = min(3, ms.size)
        cons = []
        for t in target_elems:
            cons.append(np.mean([t in np.argsort(row)[-k:] for row in A]))
        out["Consensus"] = float(np.mean(cons))
    return out


# graphs per complete run: the exact-protocol runs use the originals' own graph sets
N_GRAPHS = {"": {c: 10 for c in ("case1", "case2", "case3", "case4")},
            "exact_": {"case1": 10, "case2": 10, "case3": 5, "case4": 10},
            "exactind_": {"case1": 10, "case2": 10, "case3": 5, "case4": 10},
            "exact10g_": {"case1": 10, "case2": 10, "case3": 10, "case4": 10}}   # Case 3 on the 10 explained graphs
PREFIX = ""


def evaluate(qgnn, case, seed, model, device):
    fp = BL / f"baselines_{case}_{PREFIX}{qgnn}_s{seed}.json"
    if not fp.exists():
        return None
    d = json.loads(fp.read_text())
    if len(d["graphs"]) < N_GRAPHS.get(PREFIX, N_GRAPHS["exact10g_"] if ("10g" in PREFIX or "2k" in PREFIX or "mpqT" in PREFIX or "mlp" in PREFIX) else N_GRAPHS["exact_"])[case]:
        return None
    level = LEVEL[case]
    per = {}
    for rec in d["graphs"]:
        G, und = rebuild(rec, device)
        n = rec["n_nodes"]
        tnodes = [int(t) for t in rec["targets"]]
        telems = rec["target_indices"]                  # node ids, or the target edge index
        # flip probability: a property of the graph, not of the explainer
        fpn = np.asarray(P_NODE.compute_flip_probabilities(model, G, trials=20), float)
        flip = float(fpn[tnodes].mean())
        for m, sc in rec["scores"].items():
            s = np.asarray(sc, float)
            r = accuracy(case, s, tnodes, G)
            if level == "node":
                fs = P_NODE.compute_fidelity_sparsity(model, G, s, k=min(3, n))
            else:
                fs = P_EDGE.compute_fidelity_sparsity_edge(model, G, s, k=1)
            r["Fid+"], r["Fid-"], r["Sparsity"] = fs["fidelity_plus"], fs["fidelity_minus"], fs["sparsity"]
            # Sparsity is relative to the maximum score, so an explanation that is pure
            # solver noise (e.g. every coefficient ~1e-11) scores as fully dense. Flag it.
            r["Empty"] = float(np.abs(s).max() < 1e-8)
            ind = (rec.get("individual_scores") or {}).get(m)
            r.update(confidence(s, ind, telems))
            if ind is not None and len(ind) > 1:
                A = np.asarray(ind, float)
                if level == "edge":                     # node-level ensemble, as the paper does
                    A = np.stack([np.asarray(P_EDGE.edge_score2node_score(G, row), float) for row in A])
                # the paper's TIP k: 1 and 3, except Case 2 where the original driver uses
                # |T| and 3|T| = 2 and 6 (it saved TIP_2 / TIP_6 for the two-target case)
                klo, khi = (2, 6) if case == "case2" else (1, 3)
                tlo, iqr = P_NODE.compute_tip_iqr(A, klo)
                thi, _ = P_NODE.compute_tip_iqr(A, khi)
                r[f"TIP@{klo}"] = float(tlo[tnodes].mean())
                r[f"TIP@{khi}"] = float(thi[tnodes].mean())
                r["IQR"] = float(iqr[tnodes].mean())
            r["FlipProb"] = flip
            per.setdefault(m, []).append(r)
    return per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qgnn", choices=["eqgc", "mpqgnn", "both"], default="both")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--cases", default="case1,case2,case3,case4",
                    help="comma list; a subset writes all_<cases>.csv instead of all.csv")
    ap.add_argument("--eqgc-model", action="append", default=[], metavar="CASE=PATH",
                    help="score with this EQGC checkpoint for CASE (the model the run explained)")
    ap.add_argument("--tag-prefix", default="",
                    help="exact_ = the exact-protocol runs (baselines_<case>_exact_<qgnn>_s<seed>.json), "
                         "written to results/paper_exact_exactprotocol/")
    a = ap.parse_args()
    global PREFIX, OUT
    PREFIX = a.tag_prefix
    for spec in a.eqgc_model:
        c_, p_ = spec.split("=", 1)
        EQGC_MODELS[c_] = str(Path(p_).resolve())
    if PREFIX == "exact_":
        OUT = HERE / "results" / "paper_exact_exactprotocol"
    elif PREFIX == "exactind_":             # exact protocol, independent removal (Case-4 check)
        OUT = HERE / "results" / "paper_exact_exactprotocol_independent"
    elif PREFIX:                            # any other run family, e.g. lamsweep0.01_
        OUT = HERE / "results" / f"paper_exact_{PREFIX.rstrip('_')}"
    device = torch.device(a.device)
    OUT.mkdir(parents=True, exist_ok=True)
    qgnns = ["eqgc", "mpqgnn"] if a.qgnn == "both" else [a.qgnn]
    flat = []

    for qgnn in qgnns:
        for case in [c for c in CASES if c in a.cases.split(",")]:
            model = load_model(qgnn, case, device)
            by_seed = {}
            for seed in SEEDS:
                r = evaluate(qgnn, case, seed, model, device)
                if r is not None:
                    by_seed[seed] = r
            if not by_seed:
                print(f"{qgnn} {case}: no complete runs yet"); continue

            methods = list(next(iter(by_seed.values())).keys())
            metrics = []
            for m in methods:
                for row in by_seed[next(iter(by_seed))][m]:
                    for k in row:
                        if k not in metrics:
                            metrics.append(k)
            table = {}
            for m in methods:
                table[m] = {}
                for k in metrics:
                    seed_means = []
                    for s, per in by_seed.items():
                        v = [row.get(k) for row in per[m]]
                        v = [x for x in v if x is not None and np.isfinite(x)]
                        if v:
                            seed_means.append(float(np.mean(v)))
                    if seed_means:
                        table[m][k] = {"mean": float(np.mean(seed_means)),
                                       "sd_between_seeds": float(np.std(seed_means)),
                                       "per_seed": seed_means}
                        flat.append({"qgnn": qgnn, "case": case, "method": m, "metric": k,
                                     "mean": float(np.mean(seed_means)),
                                     "sd_between_seeds": float(np.std(seed_means)),
                                     "n_seeds": len(seed_means)})

            (OUT / f"{qgnn}_{case}.json").write_text(json.dumps(
                {"qgnn": qgnn, "case": case, "seeds": sorted(by_seed), "graphs_per_seed": N_GRAPHS.get(PREFIX, N_GRAPHS["exact10g_"] if ("10g" in PREFIX or "2k" in PREFIX or "mpqT" in PREFIX or "mlp" in PREFIX) else N_GRAPHS["exact_"])[case], "runs": f"{PREFIX}{qgnn}",
                 "table": {m: {k: v["mean"] for k, v in t.items()} for m, t in table.items()},
                 "detail": table,
                 "per_graph": {str(s): per for s, per in by_seed.items()}}, indent=2, default=float))

            esc = lambda x: str(x).replace("|", "\\|")
            L = [f"### {qgnn} — {case} ({LEVEL[case]} level), {len(by_seed)} seeds × {N_GRAPHS.get(PREFIX, N_GRAPHS["exact10g_"] if ("10g" in PREFIX or "2k" in PREFIX or "mpqT" in PREFIX or "mlp" in PREFIX) else N_GRAPHS["exact_"])[case]} graphs"
                 + (" (exact protocol)" if PREFIX else ""), "",
                 "Mean over seeds of the per-seed mean over graphs; ± is the between-seed s.d. "
                 "Every metric uses the paper's own function (see the script's docstring).", "",
                 "| method | " + " | ".join(esc(k) for k in metrics) + " |",
                 "|---|" + "---|" * len(metrics)]
            for m in methods:
                cells = []
                for k in metrics:
                    v = table[m].get(k)
                    cells.append(f"{v['mean']:.3f} ± {v['sd_between_seeds']:.3f}" if v else "n/a")
                L.append(f"| {m} | " + " | ".join(cells) + " |")
            (OUT / f"{qgnn}_{case}.md").write_text("\n".join(L) + "\n")
            print(f"{qgnn} {case}: {len(by_seed)} seeds -> {OUT / f'{qgnn}_{case}.md'}", flush=True)

    if flat:
        sub = sorted(a.cases.split(",")) != sorted(CASES)
        csv_name = f"all_{a.qgnn}_{'_'.join(a.cases.split(','))}.csv" if sub else "all.csv"
        with (OUT / csv_name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(flat[0].keys())); w.writeheader(); w.writerows(flat)


if __name__ == "__main__":
    main()
