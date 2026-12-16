"""
Computational complexity of QGraphLIME, measured.

Stage-wise timing, memory and hardware-relevant counters for the published EQGC
model, sweeping ONE factor at a time around a default configuration:

  q  qubits (= nodes)      wheel graphs, n = 6..16
  m  perturbations/surrogate
  B  surrogates
  s  measurement shots
  |E| edges at fixed n     (cycle < wheel < denser)

Four stages are timed separately:
  1 perturbation generation
  2 QGNN evaluation (simulation)
  3 surrogate fitting (HSIC-L1 / HSIC-Group / logistic)
  4 aggregation + flip-probability interventions

Counters that carry over to a QPU: distinct circuits B*m + T*a and total shots
s*(B*m + T*a).

Nothing in node/ or edge/ is modified; their code is imported read-only. The
model is the published Case-1 checkpoint, and the explainer classes are the same
ones every reported result used (real/explainers.py).

Each configuration is repeated --repeats times; median and IQR are reported, as
a warm-up run is discarded. Results are appended to results/bench_<tag>.json
after every configuration, so a killed run loses nothing.

Usage (tmux):
    python bench_complexity.py --sweep qubits --device cuda:2
    python bench_complexity.py --sweep m --device cuda:2
"""

from __future__ import annotations

import argparse
import json
import time
import tracemalloc
from pathlib import Path

import numpy as np
import torch

import sys
SCRIPTS = Path(__file__).resolve().parent.parent
for _p in (SCRIPTS / "node", SCRIPTS / "real", SCRIPTS / "hw"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import data as node_data                                              # noqa: E402
from eqgc_qiskit import load_published_model                          # noqa: E402
from explainers import (PerturbationType, create_node_perturbations,  # noqa: E402
                        _predict_graphs, _create_node_groups)
import hsic as H                                                      # noqa: E402
from expl_node import extract_subgraph                                # noqa: E402
from torch_geometric.data import Data                                 # noqa: E402
from sklearn.linear_model import LogisticRegression                    # noqa: E402

MODEL = SCRIPTS / "node/final_results/node/xeqgc_20260104_232922_seed49_case1_1_random/20260104_232922/case_1_1/eqgc_model_case_1_1.pt"
DEFAULTS = {"q": 9, "m": 200, "B": 25, "s": 2000, "T": 20, "graph": "wheel"}


def make_graph(kind: str, n: int, device):
    """Graphs at fixed n with different |E|."""
    if kind == "wheel":
        g, _ = node_data.create_wheel_graph(n, device=device)
    elif kind == "cycle":
        g, _ = node_data.create_cycle_graph(n, device=device)
    elif kind == "dense":                      # cycle + chords: |E| ~ 2n
        g, _ = node_data.create_cycle_graph(n, device=device)
        ei = g.edge_index.cpu().numpy().tolist()
        extra = [(i, (i + 2) % n) for i in range(n)]
        src = ei[0] + [a for a, b in extra] + [b for a, b in extra]
        dst = ei[1] + [b for a, b in extra] + [a for a, b in extra]
        g.edge_index = torch.tensor([src, dst], dtype=torch.long, device=device)
    else:
        raise ValueError(kind)
    return g


def gpu_contention(device) -> dict:
    """Other processes on this GPU: timings are only meaningful on an idle device.

    Measured on this machine: one model evaluation costs 14 ms on an idle GPU and
    640-800 ms on a GPU shared with two other users' jobs, so contention is
    recorded with every row and any contended row must be discarded.
    """
    if device.type != "cuda":
        return {"other_processes": 0, "other_process_mib": 0}
    import subprocess, os
    try:
        idx = device.index or 0
        bus = subprocess.run(["nvidia-smi", "--query-gpu=pci.bus_id", "--format=csv,noheader",
                              "-i", str(idx)], capture_output=True, text=True).stdout.strip()
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_bus_id,pid,used_memory",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        me = os.getpid()
        others = [l for l in out.strip().splitlines()
                  if l.strip().startswith(bus) and int(l.split(",")[1].strip()) != me]
        return {"other_processes": len(others),
                "other_process_mib": sum(int(l.split(",")[2]) for l in others),
                **host_load()}
    except Exception as e:
        return {"other_processes": -1, "contention_error": str(e)[:80], **host_load()}


def host_load() -> dict:
    """CPU load, because not every stage runs on the GPU.

    The surrogate fit is a cvxpy solve and the perturbation generation is numpy;
    both are host-bound. Re-measuring s=1000 on a GPU with no other CUDA process
    came out 22% SLOWER than the original measurement that the GPU guard had
    rejected, with the fit stage up 28% -- the variance was host-side, invisible
    to a GPU-only check. Recording load makes that visible instead of silently
    polluting a fitted exponent.
    """
    import os
    try:
        l1, l5, l15 = os.getloadavg()
        n = os.cpu_count() or 1
        return {"loadavg_1m": round(l1, 2), "loadavg_5m": round(l5, 2),
                "cpu_count": n, "load_per_cpu": round(l1 / n, 3)}
    except Exception:
        return {}


def time_one(model, graph, m, B, s, T, device, fit_methods=("hsic_l1", "hsic_group", "logistic")):
    """One full explanation; per-stage seconds, memory and counters."""
    n = int(graph.x.size(0))
    model.quantum_shots = s
    groups = _create_node_groups(n, graph.edge_index)
    sync = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else (lambda: None)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t_pert = t_eval = t_fit = t_agg = 0.0
    n_circuits = 0
    fit_failures: list = []
    per_surrogate_scores = {k: [] for k in fit_methods}

    for _ in range(B):
        t0 = time.perf_counter()
        graphs, F = create_node_perturbations(graph, PerturbationType.INDEPENDENT,
                                              num_remove=2, num_samples=m)
        sync(); t_pert += time.perf_counter() - t0

        t0 = time.perf_counter()
        y = _predict_graphs(model, graphs, device).flatten()
        sync(); t_eval += time.perf_counter() - t0
        n_circuits += len(graphs)

        Xl = [F[:, i].reshape(-1, 1) for i in range(n)]
        for meth in fit_methods:
            t0 = time.perf_counter()
            try:
                if meth == "hsic_l1":
                    sc = H.HSICLasso(lam=1e-6).fit(Xl, y, kernel_type="delta")
                elif meth == "hsic_group":
                    sc = H.HSICGroupLasso(lam=1e-2, groups=groups).fit(Xl, y, kernel_type="delta")
                else:
                    yb = (y > 0.5).astype(int)
                    sc = (np.abs(LogisticRegression(C=1e5, max_iter=1000).fit(F, yb).coef_[0])
                          if len(np.unique(yb)) == 2 else np.zeros(n))
            except Exception as e:      # a failed fit must never kill a sweep
                sc = np.zeros(n)
                fit_failures.append(f"{meth}:{type(e).__name__}")
            t_fit += time.perf_counter() - t0
            per_surrogate_scores[meth].append(np.nan_to_num(np.asarray(sc, float)))

    # stage 4: aggregation (TIP/IQR/consensus) + flip-probability interventions
    t0 = time.perf_counter()
    for meth in fit_methods:
        A = np.asarray(per_surrogate_scores[meth])
        _ = A.mean(0), np.percentile(A, 75, axis=0) - np.percentile(A, 25, axis=0)
        _ = [np.argsort(-row)[:3] for row in A]
    sync(); t_agg_scores = time.perf_counter() - t0

    t0 = time.perf_counter()
    base = float(torch.sigmoid(model(graph.to(device), sample_in_eval=True).squeeze()))
    flips = np.zeros(n)
    for v in range(n):
        keep = np.array([i for i in range(n) if i != v])
        nodes, ei = extract_subgraph(keep, graph.edge_index)
        gp = Data(x=graph.x[nodes], edge_index=ei)
        ps = _predict_graphs(model, [gp] * T, device).flatten()
        flips[v] = float(np.mean((ps > 0.5) != (base > 0.5)))
        n_circuits += T
    sync(); t_flip = time.perf_counter() - t0
    t_agg = t_agg_scores + t_flip

    out = {
        "n_qubits": n, "n_edges_undirected": int(graph.edge_index.size(1) // 2),
        "m": m, "B": B, "s": s, "T": T,
        "t_perturb_s": t_pert, "t_eval_s": t_eval, "t_fit_s": t_fit,
        "t_aggregate_s": t_agg_scores, "t_flip_s": t_flip, "t_total_s": t_pert + t_eval + t_fit + t_agg,
        "distinct_circuits": n_circuits,          # B*(m+1) + T*a
        "total_shots": n_circuits * s,
        "theory_circuits_Bm_plus_Ta": B * m + T * n,
        "fit_failures": len(fit_failures), "fit_failure_kinds": sorted(set(fit_failures)),
    }
    if device.type == "cuda":
        out["peak_gpu_bytes"] = int(torch.cuda.max_memory_allocated(device))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True, choices=["qubits", "m", "B", "s", "edges"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--max-qubits", type=int, default=14)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N grid points (smoke test)")
    a = ap.parse_args()
    device = torch.device(a.device)
    model, _ = load_published_model(MODEL, device)
    model.device = device
    model.quantum_circuit.device = device
    model.aggregator.device = device
    model.to(device).eval()

    grid = {
        "qubits": [("q", v) for v in range(6, a.max_qubits + 1)],
        "m": [("m", v) for v in (25, 50, 100, 200, 400, 800)],
        "B": [("B", v) for v in (1, 5, 10, 25, 50, 100)],
        "s": [("s", v) for v in (1, 10, 100, 1000, 2000, 10000)],
        "edges": [("graph", v) for v in ("cycle", "wheel", "dense")],
    }[a.sweep]

    if a.limit:
        grid = grid[:a.limit]
    tag = a.tag or a.sweep
    out_path = Path("results"); out_path.mkdir(exist_ok=True)
    fp = out_path / f"bench_{tag}.json"
    rows = json.loads(fp.read_text()) if fp.exists() else []

    # Resume: a grid point already measured is not repeated, so a killed or
    # crashed sweep can be relaunched with the same command and only the
    # missing points are run. Existing rows are never overwritten.
    done = {(r["varied"], r["value"]) for r in rows}

    for key, val in grid:
        if (key, val) in done:
            print(f"[{a.sweep}] {key}={val}: already measured, skipping", flush=True)
            continue
        cfg = dict(DEFAULTS); cfg[key] = val
        try:
            g = make_graph(cfg["graph"], cfg["q"], device)
            reps = []
            for r in range(a.repeats + 1):      # first run is warm-up
                tracemalloc.start()
                row = time_one(model, g, cfg["m"], cfg["B"], cfg["s"], cfg["T"], device)
                cur, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
                row["peak_python_bytes"] = int(peak)
                if r > 0:
                    reps.append(row)
        except Exception as e:                  # e.g. CUDA OOM at large n
            tracemalloc.stop() if tracemalloc.is_tracing() else None
            if device.type == "cuda":
                torch.cuda.empty_cache()
            rows.append({"sweep": a.sweep, "varied": key, "value": val, **{k: cfg[k] for k in cfg},
                         "repeats": 0, "device": str(device),
                         "failed": f"{type(e).__name__}: {str(e)[:200]}"})
            fp.write_text(json.dumps(rows, indent=2))
            print(f"[{a.sweep}] {key}={val}: FAILED {type(e).__name__}: {str(e)[:120]}", flush=True)
            continue
        agg = {"sweep": a.sweep, "varied": key, "value": val, **{k: cfg[k] for k in cfg},
               "repeats": len(reps), "device": str(device), **gpu_contention(device)}
        for k in ("t_perturb_s", "t_eval_s", "t_fit_s", "t_aggregate_s", "t_flip_s", "t_total_s",
                  "peak_gpu_bytes", "peak_python_bytes"):
            vals = [r[k] for r in reps if k in r]
            if vals:
                agg[f"{k}_median"] = float(np.median(vals))
                agg[f"{k}_iqr"] = float(np.percentile(vals, 75) - np.percentile(vals, 25))
        for k in ("n_qubits", "n_edges_undirected", "distinct_circuits", "total_shots",
                  "theory_circuits_Bm_plus_Ta"):
            agg[k] = reps[0][k]
        rows.append(agg)
        fp.write_text(json.dumps(rows, indent=2))
        print(f"[{a.sweep}] {key}={val}: total {agg['t_total_s_median']:.2f}s "
              f"(eval {agg['t_eval_s_median']:.2f}, fit {agg['t_fit_s_median']:.2f}, "
              f"flip {agg['t_flip_s_median']:.2f}) | circuits {agg['distinct_circuits']} "
              f"| shots {agg['total_shots']:,} "
              + (f"| gpu {agg.get('peak_gpu_bytes_median', 0)/2**20:.0f} MiB" if device.type == "cuda" else ""),
              flush=True)
    print(f"saved {fp}")


if __name__ == "__main__":
    main()
