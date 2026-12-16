"""
Sources of variability in the QGraphLIME ensemble.

Each QGraphLIME surrogate is fitted on its own perturbations AND its own shot-sampled
outputs, so the dispersion across the ensemble mixes two sources. This script separates
them, on the published EQGC models, the explained graphs and the settings of Table 2:

  full         fresh perturbations per surrogate, outputs from s shots   (the paper)
  measurement  ONE fixed perturbation set per graph, fresh s-shot outputs per surrogate
               -> dispersion due to quantum measurement only
  perturbation fresh perturbations per surrogate, exact (infinite-shot) outputs
               -> dispersion due to perturbation sampling only

Every perturbed graph's circuit is evaluated once: the exact output is the aggregator
applied to the Born probabilities, and each shot-limited output is the aggregator applied
to the empirical frequencies of s i.i.d. shots drawn from them (what EQGCModel.forward does
with sample_in_eval=True). `full` and `perturbation` use the same perturbations, so they
differ only in shot noise.

Per graph and surrogate, reported (mean +/- s.d. over graphs):
  var_ratio   total variance across surrogates (sum over elements) relative to `full`
  iqr_target  ensemble IQR of the target element(s), as in Section 4
  cons        Consensus of the target element(s), as in Section 5.3

Output: results/variance_split_<case>.json
Usage (qgxai env):  python variance_split.py --case case1 --device cuda:0
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
for _p in (SCRIPTS / "node", SCRIPTS / "real", SCRIPTS / "hw", SCRIPTS / "baselines"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from explainers import (PerturbationType, QLIMEExplainer,                    # noqa: E402
                        create_node_perturbations, _edge_perturb)
import run_baselines_cases as RB                                              # noqa: E402

# Settings per case: r, s, lambda (L1 / Group); m = 200, B = 25 everywhere.
# Cases 1-3 remove exactly r elements; Case 4 removes each edge with probability r / |E|.
SETTINGS = {
    "case1": dict(level="node", r=2, shots=2000, l1=1e-6, group=1e-2, pt=PerturbationType.RANDOM),
    "case2": dict(level="node", r=4, shots=2000, l1=1e-6, group=1e-2, pt=PerturbationType.RANDOM),
    "case3": dict(level="edge", r=3, shots=2000, l1=1e-7, group=1e-2, pt=PerturbationType.RANDOM),
    "case4": dict(level="edge", r=2, shots=2000, l1=1e-6, group=1e-3, pt=PerturbationType.INDEPENDENT),
}


def outputs(model, graphs, shots, n_draws, gen):
    """Exact output and n_draws independent s-shot outputs for every graph (one circuit run each)."""
    exact, sampled = [], []
    with torch.no_grad():
        for g in graphs:
            probs = model.quantum_circuit(g).flatten().float()
            probs = torch.clamp(probs, min=0); probs = probs / probs.sum()
            exact.append(float(torch.sigmoid(model.aggregator(probs)).squeeze()))
            idx = torch.multinomial(probs.expand(n_draws, -1), shots, replacement=True, generator=gen)
            freq = torch.zeros(n_draws, probs.numel(), device=probs.device)
            freq.scatter_add_(1, idx, torch.ones_like(idx, dtype=freq.dtype)); freq /= shots
            sampled.append([float(torch.sigmoid(model.aggregator(f)).squeeze()) for f in freq])
    return np.array(exact), np.array(sampled)          # (m+1,), (m+1, n_draws)


def perturb(g, cfg, m):
    if cfg["level"] == "node":
        return create_node_perturbations(g, perturbation_type=cfg["pt"], num_remove=cfg["r"], num_samples=m)
    return _edge_perturb(g, num_remove=cfg["r"], num_samples=m,
                         independent=(cfg["pt"] == PerturbationType.INDEPENDENT))


def fit(expl, g, level, feats, y):
    y = np.asarray(y, float).reshape(-1, 1)
    s = (expl._train_surrogate_model(g, feats, y) if level == "node"
         else expl._train_edge_surrogate(g, feats, y))[0]
    return np.nan_to_num(np.asarray(s, float).ravel())


def summarize(A, tgt, k):
    """A: (B, a) surrogate scores."""
    q75, q25 = np.percentile(A, 75, axis=0), np.percentile(A, 25, axis=0)
    topk = np.argsort(-A, axis=1)[:, :k]
    cons = np.mean([[t in row for row in topk] for t in tgt])
    return dict(total_var=float(A.var(axis=0).sum()), iqr_target=float(np.mean((q75 - q25)[tgt])),
                iqr_all=float(np.mean(q75 - q25)), cons=float(cons))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True, choices=list(SETTINGS))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--B", type=int, default=25)
    ap.add_argument("--m", type=int, default=200)
    ap.add_argument("--seed", type=int, default=49)
    ap.add_argument("--max-nodes", type=int, default=13,
                    help="skip graphs above this size (n = 16 needs ~73 GiB per evaluation)")
    a = ap.parse_args()
    cfg = SETTINGS[a.case]; dev = torch.device(a.device)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    import random as _r; _r.seed(a.seed)
    gen = torch.Generator(device=dev); gen.manual_seed(a.seed)

    from eqgc_qiskit import load_published_model
    model, _ = load_published_model(RB.MODELS[a.case], dev)
    model.device = dev; model.quantum_circuit.device = dev; model.aggregator.device = dev
    model.to(dev).eval(); model.quantum_shots = cfg["shots"]
    graphs = RB.paper_graphs(a.case, dev)
    surr = {"HSIC-L1": QLIMEExplainer(model=model, surrogate_type="hsic_l1", lam=cfg["l1"],
                                      perturbation_type=cfg["pt"], n_surrogates=a.B),
            "HSIC-Group": QLIMEExplainer(model=model, surrogate_type="hsic_group", lam=cfg["group"],
                                         perturbation_type=cfg["pt"], n_surrogates=a.B)}
    print(f"{a.case}: {len(graphs)} graphs, {cfg}, B={a.B}, m={a.m}", flush=True)

    rows = []
    for gi, g in enumerate(graphs):
        n = int(g.x.size(0))
        if n > a.max_nodes:
            print(f"  graph {gi}: n={n} skipped (memory)", flush=True)
            rows.append({"graph": gi, "n_nodes": n, "skipped": "memory"}); continue
        t0 = time.time()
        tgt = RB.target_indices(g, cfg["level"])
        k = 3 if cfg["level"] == "node" else 1
        k = min(k, n) if cfg["level"] == "node" else k
        # fixed perturbation set (measurement-only condition)
        fg, ff = perturb(g, cfg, a.m)
        _, fs = outputs(model, fg, cfg["shots"], a.B, gen)
        # fresh perturbation sets (full and perturbation-only conditions, paired)
        fresh = []
        for b in range(a.B):
            pg, pf = perturb(g, cfg, a.m)
            ex, sm = outputs(model, pg, cfg["shots"], 1, gen)
            fresh.append((np.asarray(pf, float), ex, sm[:, 0]))
        row = {"graph": gi, "n_nodes": n, "targets": [int(t) for t in tgt]}
        for name, expl in surr.items():
            S = {"full": np.array([fit(expl, g, cfg["level"], f, y) for f, _, y in fresh]),
                 "perturbation": np.array([fit(expl, g, cfg["level"], f, ex) for f, ex, _ in fresh]),
                 "measurement": np.array([fit(expl, g, cfg["level"], np.asarray(ff, float), fs[:, b])
                                          for b in range(a.B)])}
            res = {c: summarize(A, tgt, k) for c, A in S.items()}
            for c in res:
                res[c]["var_ratio"] = res[c]["total_var"] / max(res["full"]["total_var"], 1e-30)
            row[name] = res
        rows.append(row)
        print(f"  graph {gi} (n={n}) {time.time()-t0:.0f}s  " + "  ".join(
            f"{nm}: meas {row[nm]['measurement']['var_ratio']:.3f} pert {row[nm]['perturbation']['var_ratio']:.3f}"
            for nm in surr), flush=True)

    agg = {}
    ok = [r for r in rows if "skipped" not in r]
    for nm in surr:
        agg[nm] = {c: {k_: [float(np.mean([r[nm][c][k_] for r in ok])), float(np.std([r[nm][c][k_] for r in ok]))]
                       for k_ in ("var_ratio", "iqr_target", "iqr_all", "cons")}
                   for c in ("full", "measurement", "perturbation")}
    out = HERE / "results" / f"variance_split_{a.case}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"case": a.case, "settings": {k_: str(v) for k_, v in cfg.items()},
                               "B": a.B, "m": a.m, "seed": a.seed, "n_graphs": len(ok),
                               "aggregate_mean_sd_over_graphs": agg, "per_graph": rows}, indent=1))
    print(json.dumps(agg, indent=1))


if __name__ == "__main__":
    main()
