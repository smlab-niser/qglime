"""
DKW bound on the ensemble size B, measured on disjoint sub-ensembles of a cached
surrogate pool, corrected for multiple comparisons over nodes and for the finite
reference pool.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

SCRIPTS = Path(__file__).resolve().parent.parent
for _p in (SCRIPTS / "node", SCRIPTS / "real", SCRIPTS / "hw"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import data as node_data                                              # noqa: E402
from eqgc_qiskit import load_published_model                          # noqa: E402
from explainers import (PerturbationType, create_node_perturbations,  # noqa: E402
                        _predict_graphs, _create_node_groups)
import hsic as H                                                      # noqa: E402

MODELS = {
    "case1": SCRIPTS / "node/final_results/node/xeqgc_20260104_232922_seed49_case1_1_random/20260104_232922/case_1_1/eqgc_model_case_1_1.pt",
}


def build_pool(model, graph, P, m, s, device, surrogate, groups, cache: Path):
    """P independent surrogate score vectors [P, n]; cached."""
    if cache.exists():
        d = np.load(cache)
        if d["scores"].shape[0] >= P:
            print(f"   pool loaded from {cache} ({d['scores'].shape[0]} surrogates)")
            return d["scores"][:P]
    n = int(graph.x.size(0))
    model.quantum_shots = s
    out, t0 = [], time.perf_counter()
    for i in range(P):
        graphs, F = create_node_perturbations(graph, PerturbationType.INDEPENDENT,
                                              num_remove=2, num_samples=m)
        y = _predict_graphs(model, graphs, device).flatten()
        Xl = [F[:, v].reshape(-1, 1) for v in range(n)]
        if surrogate == "hsic_l1":
            sc = H.HSICLasso(lam=1e-6).fit(Xl, y, kernel_type="delta")
        else:
            sc = H.HSICGroupLasso(lam=1e-2, groups=groups).fit(Xl, y, kernel_type="delta")
        out.append(np.nan_to_num(np.asarray(sc, float)))
        if (i + 1) % 25 == 0:
            el = time.perf_counter() - t0
            print(f"   surrogate {i+1}/{P} ({el:.0f}s, {el/(i+1):.2f}s each)", flush=True)
            np.savez(cache, scores=np.asarray(out))
    arr = np.asarray(out)
    np.savez(cache, scores=arr)
    return arr


def ks(sample: np.ndarray, reference: np.ndarray) -> float:
    """sup_x |F_sample(x) - F_reference(x)| on the pooled support."""
    grid = np.unique(np.concatenate([sample, reference]))
    fa = np.searchsorted(np.sort(sample), grid, side="right") / sample.size
    fb = np.searchsorted(np.sort(reference), grid, side="right") / reference.size
    return float(np.abs(fa - fb).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="case1", choices=list(MODELS))
    ap.add_argument("--pool", type=int, default=600)
    ap.add_argument("--m", type=int, default=200)
    ap.add_argument("--shots", type=int, default=2000)
    ap.add_argument("--nodes", type=int, default=9, help="wheel size")
    ap.add_argument("--surrogate", default="hsic_group", choices=["hsic_l1", "hsic_group"])
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--device", default="cuda:1")
    a = ap.parse_args()

    device = torch.device(a.device)
    model, _ = load_published_model(MODELS[a.case], device)
    model.device = device; model.quantum_circuit.device = device
    model.aggregator.device = device; model.to(device).eval()
    graph, hub = node_data.create_wheel_graph(a.nodes, device=device)
    groups = _create_node_groups(int(graph.x.size(0)), graph.edge_index)

    Path("results").mkdir(exist_ok=True)
    cache = Path(f"results/dkw_pool_{a.case}_n{a.nodes}_{a.surrogate}_m{a.m}.npz")
    print(f"building pool of {a.pool} independent surrogates (m={a.m}, s={a.shots}) ...", flush=True)
    pool = build_pool(model, graph, a.pool, a.m, a.shots, device, a.surrogate, groups, cache)
    P, n = pool.shape
    print(f"pool ready: {P} surrogates x {n} nodes")

    # Two corrections are needed before the measured KS may be compared with the
    # bound, and without them the test looks as though DKW fails ~25% of the time:
    #
    #  (a) MULTIPLE COMPARISONS. DKW holds per CDF with probability 1-delta. We
    #      take the max over the graph's n nodes, so the relevant failure
    #      probability is 1-(1-delta)^n (37% at n=9, delta=0.05) -- which is
    #      exactly the violation rate a naive comparison shows. The max over n
    #      nodes must be compared against the union-bounded
    #      eps_union = sqrt(ln(2n/delta) / 2B).
    #  (b) FINITE REFERENCE. The reference is a pool of P surrogates, not the true
    #      CDF, so sup|F_B - F_pool| <= sup|F_B - F| + sup|F_pool - F| and the
    #      second term is itself up to eps(P, delta). The comparable threshold is
    #      therefore eps_union + eps_pool.
    #
    # Per-node violation rates against the plain per-CDF bound are also reported,
    # since that is the quantity delta actually refers to.
    rows = []
    for B in (5, 10, 25, 50, 100, 200):
        if B > P // 2:
            continue
        n_groups = P // B
        per_group_max, per_node_all = [], []
        for gidx in range(n_groups):
            sub = pool[gidx * B:(gidx + 1) * B]
            kss = [ks(sub[:, v], pool[:, v]) for v in range(n)]
            per_node_all.extend(kss)
            per_group_max.append(max(kss))
        eps_dkw = float(np.sqrt(np.log(2 / a.delta) / (2 * B)))
        eps_union = float(np.sqrt(np.log(2 * n / a.delta) / (2 * B)))
        eps_pool = float(np.sqrt(np.log(2 / a.delta) / (2 * P)))
        thresh = eps_union + eps_pool
        arr = np.asarray(per_group_max)
        nodes = np.asarray(per_node_all)
        rows.append({
            "B": B, "n_disjoint_subensembles": n_groups, "n_nodes": int(n),
            "ks_median": float(np.median(arr)), "ks_max": float(arr.max()),
            "ks_q95": float(np.percentile(arr, 95)),
            "dkw_eps_at_delta": eps_dkw,
            "dkw_eps_union_over_nodes": eps_union,
            "reference_pool_eps": eps_pool,
            "comparable_threshold": thresh,
            "violations_naive": int((arr > eps_dkw).sum()),
            "violations_corrected": int((arr > thresh).sum()),
            "per_node_violation_rate": float((nodes > eps_dkw).mean()),
            "per_node_expected_rate_delta": a.delta,
            "holds": bool((arr <= thresh).all()),
        })
        print(f"B={B:4d} | {n_groups:3d} sub-ens | KS max {arr.max():.3f} | "
              f"eps {eps_dkw:.3f} union {eps_union:.3f} +pool -> {thresh:.3f} | "
              f"viol naive {int((arr > eps_dkw).sum())}/{n_groups} "
              f"corrected {int((arr > thresh).sum())}/{n_groups} | "
              f"per-node rate {float((nodes > eps_dkw).mean()):.3f} (delta={a.delta})", flush=True)

    payload = {"case": a.case, "nodes": a.nodes, "hub": int(hub), "surrogate": a.surrogate,
               "pool": P, "m": a.m, "shots": a.shots, "delta": a.delta,
               "device": str(device), "rows": rows,
               "dkw_required_B": {f"eps={e}": int(np.ceil(np.log(2 / a.delta) / (2 * e ** 2)))
                                  for e in (0.2, 0.1, 0.05)},
               "note": "DKW bounds the ensemble size B (statistical), not the computational cost. "
                       "The max over n nodes needs a union bound (eps_union) and the reference CDF "
                       "is a finite pool (eps_pool); comparable_threshold = eps_union + eps_pool. "
                       "A naive max-vs-eps comparison appears to fail ~1-(1-delta)^n of the time."}
    out = Path(f"results/dkw_{a.case}_n{a.nodes}_{a.surrogate}.json")
    out.write_text(json.dumps(payload, indent=2))
    print(f"DKW-required B: {payload['dkw_required_B']}")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
