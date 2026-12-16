"""
Hardware-relevant circuit cost of a QGraphLIME explanation.

The simulation timings in bench_complexity.py say what an explanation costs on a
GPU. They say nothing about what it costs on a QPU, where the currency is not
seconds but circuit depth and two-qubit gates. This script measures that, for
the same published Case-1 EQGC model and the same circuits that actually ran on
ibm_kingston in the hardware section.

Two transpilations are reported per graph, because either one alone is
misleading:

  all-to-all   basis gates only (cz, rz, sx, x), no coupling map. A connectivity-
               free LOWER BOUND: what the circuit costs if any pair of qubits
               could interact.
  kingston     the real 156-qubit Heron coupling map and basis, via the local
               `fake_kingston` snapshot of the device the hardware runs used.
               Includes routing (SWAP) overhead, which is the honest number.

No network access and no QPU time are needed: FakeKingston is a stored snapshot.

Three measurements:
  1 scaling with n        wheel graphs, n = 4..16, full (unperturbed) circuit
  2 per-explanation cost  the m perturbed subgraphs of ONE explanation, so the
                          reported total is sum over circuits, not n_max times B*m
  3 depth vs layers       the model has n_layers; depth should grow linearly in it

The transpiler is stochastic, so every circuit is transpiled --seeds times and
the median is reported with its IQR.

Usage (CPU only, no GPU contention):
    conda activate ibmq && python bench_circuit_counts.py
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
from eqgc_qiskit import build_circuit, load_published_model           # noqa: E402
from explainers import PerturbationType, create_node_perturbations    # noqa: E402

from qiskit import transpile                                          # noqa: E402

MODEL = SCRIPTS / "node/final_results/node/xeqgc_20260104_232922_seed49_case1_1_random/20260104_232922/case_1_1/eqgc_model_case_1_1.pt"
BASIS = ["cz", "rz", "sx", "x"]          # ibm_kingston (Heron) basis


def _stats(circ_list):
    """Median and IQR of depth / gate counts over repeated transpilations."""
    out = {}
    for key in ("depth", "cz", "1q", "total"):
        v = np.array([c[key] for c in circ_list], dtype=float)
        out[f"{key}_median"] = float(np.median(v))
        out[f"{key}_iqr"] = float(np.percentile(v, 75) - np.percentile(v, 25))
    return out


def _measure(qc, backend, seeds):
    """Transpile `seeds` times; per-run depth and gate counts."""
    runs = []
    for sd in range(seeds):
        kw = dict(optimization_level=3, seed_transpiler=sd)
        t = (transpile(qc, backend=backend, **kw) if backend is not None
             else transpile(qc, basis_gates=BASIS, **kw))
        ops = t.count_ops()
        cz = int(ops.get("cz", 0) + ops.get("ecr", 0))
        one_q = int(sum(v for k, v in ops.items() if k in ("rz", "sx", "x")))
        runs.append({"depth": int(t.depth()), "cz": cz, "1q": one_q,
                     "total": int(sum(ops.values()))})
    return _stats(runs)


def logical_counts(qc):
    """Pre-transpilation structure: what the model itself specifies."""
    ops = qc.count_ops()
    return {"logical_depth": int(qc.depth()),
            "logical_2q_blocks": int(ops.get("diagonal", 0)),
            "logical_1q_unitaries": int(ops.get("unitary", 0)),
            "n_qubits": int(qc.num_qubits)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-qubits", type=int, default=16)
    ap.add_argument("--seeds", type=int, default=3, help="transpiler repeats")
    ap.add_argument("--m", type=int, default=200, help="perturbations for the per-explanation cost")
    ap.add_argument("--B", type=int, default=25, help="surrogates, for the totals")
    ap.add_argument("--pert-qubits", type=int, default=9)
    ap.add_argument("--out", default="results/bench_circuit_counts.json")
    a = ap.parse_args()

    device = torch.device("cpu")
    model, _ = load_published_model(MODEL, device)
    model.to(device).eval()
    n_layers = int(model.quantum_circuit.n_layers)

    try:
        from qiskit_ibm_runtime.fake_provider import FakeKingston
        backend = FakeKingston()
        bname = backend.name
    except Exception as e:                       # never silently substitute a device
        backend, bname = None, None
        print(f"WARNING: fake_kingston unavailable ({e}); coupling-map numbers skipped")

    out = {"model": str(MODEL), "n_layers": n_layers, "basis": BASIS,
           "backend": bname, "seeds": a.seeds, "rows": [], "perturbation_cost": {},
           "note": "all-to-all = basis-only transpile (lower bound); "
                   "kingston = real coupling map incl. routing SWAPs"}

    # ---- 1. scaling with n ------------------------------------------------
    print(f"scaling with n (layers={n_layers}, backend={bname}):", flush=True)
    for n in range(4, a.max_qubits + 1):
        g, _ = node_data.create_wheel_graph(n, device=device)
        qc = build_circuit(model, g.edge_index, n, measure=True)
        t0 = time.perf_counter()
        row = {"n_qubits": n,
               "n_edges_undirected": int(g.edge_index.size(1) // 2),
               **logical_counts(qc),
               "all_to_all": _measure(qc, None, a.seeds)}
        if backend is not None:
            row["kingston"] = _measure(qc, backend, a.seeds)
        row["transpile_seconds"] = time.perf_counter() - t0
        out["rows"].append(row)
        k = row.get("kingston", {})
        print(f"  n={n:2d} |E|={row['n_edges_undirected']:3d} | logical depth {row['logical_depth']:4d}"
              f" | all-to-all depth {row['all_to_all']['depth_median']:6.0f} cz {row['all_to_all']['cz_median']:6.0f}"
              + (f" | kingston depth {k['depth_median']:6.0f} cz {k['cz_median']:6.0f}" if k else ""),
              flush=True)
        Path(a.out).parent.mkdir(exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=2))

    # ---- 2. cost of ONE real explanation ----------------------------------
    # The perturbed subgraphs are smaller than the full graph, so the cost of an
    # explanation is the SUM over the actual circuits, not m times the full-graph cost.
    n = a.pert_qubits
    g, _ = node_data.create_wheel_graph(n, device=device)
    graphs, _F = create_node_perturbations(g, PerturbationType.INDEPENDENT,
                                           num_remove=2, num_samples=a.m)
    print(f"\nper-explanation cost: {len(graphs)} perturbed subgraphs of a {n}-node wheel", flush=True)
    per = []
    for i, pg in enumerate(graphs):
        nn = int(pg.x.size(0))
        if nn == 0:
            continue
        qc = build_circuit(model, pg.edge_index, nn, measure=True)
        r = {"n_qubits": nn, "n_edges_undirected": int(pg.edge_index.size(1) // 2),
             "all_to_all": _measure(qc, None, 1)}
        if backend is not None:
            r["kingston"] = _measure(qc, backend, 1)
        per.append(r)
        if (i + 1) % 50 == 0:
            print(f"   {i+1}/{len(graphs)}", flush=True)

    def summarise(key):
        d = np.array([p[key]["depth_median"] for p in per])
        c = np.array([p[key]["cz_median"] for p in per])
        return {"depth_median": float(np.median(d)), "depth_max": float(d.max()),
                "cz_median": float(np.median(c)), "cz_max": float(c.max()),
                "cz_sum_one_surrogate": float(c.sum()),
                "cz_sum_full_explanation_B": float(c.sum() * a.B)}

    out["perturbation_cost"] = {
        "graph_qubits": n, "m": a.m, "B": a.B, "n_circuits_measured": len(per),
        "qubits_median": float(np.median([p["n_qubits"] for p in per])),
        "all_to_all": summarise("all_to_all"),
        **({"kingston": summarise("kingston")} if backend is not None else {}),
        "note": "cz_sum_full_explanation_B = B * (sum over the m perturbed circuits); "
                "flip-probability circuits (T*a) are extra and are counted in bench_complexity",
    }
    Path(a.out).write_text(json.dumps(out, indent=2))
    pc = out["perturbation_cost"]
    src = pc.get("kingston", pc["all_to_all"])
    print(f"\nmedian perturbed circuit: {pc['qubits_median']:.0f} qubits, "
          f"depth {src['depth_median']:.0f}, cz {src['cz_median']:.0f}")
    print(f"one surrogate (m={a.m}): {src['cz_sum_one_surrogate']:,.0f} cz gates; "
          f"full ensemble (B={a.B}): {src['cz_sum_full_explanation_B']:,.0f}")
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
