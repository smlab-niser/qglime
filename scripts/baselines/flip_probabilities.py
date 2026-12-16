"""
Flip probabilities (Section "Evaluation Metrics") of every element of the explained graphs,
for the EQGC checkpoints and graphs of the exact-protocol runs.

For each graph element i, FP_i is the fraction of T = 20 shot-sampled evaluations in which
removing i alone changes the predicted label (utils.compute_occlusion_stats, the same call
the runner uses for the occlusion baseline). The model, graphs and shot counts are those of
run_baselines_cases.py --exact. Edge-level values are per undirected edge (max over the two
directions, as in the runner).

Usage:  python flip_probabilities.py --case case1 --device cuda:0
Output: results/flip_probabilities_<case>.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import run_baselines_cases as R
from utils import compute_occlusion_stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True, choices=list(R.MODELS))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--seed", type=int, default=49)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = torch.device(a.device)
    level = R.LEVEL[a.case]
    hp = dict(R.PAPER_HP[a.case]); hp.update(R.EXACT_HP_OVERRIDE.get(a.case, {}))
    from eqgc_qiskit import load_published_model
    model, _ = load_published_model(R.MODELS[a.case], device)
    model.device = device; model.quantum_circuit.device = device
    model.aggregator.device = device; model.to(device).eval()
    model.quantum_shots = hp["shots"]
    out = []
    for gi, g in enumerate(R.paper_graphs(a.case, device)):
        occ = compute_occlusion_stats(model, g, trials=a.trials, mode=level)
        fp = np.asarray(occ["flip_prob"], float)
        if level == "edge":
            und = R.undirected(g.edge_index)
            ei = g.edge_index.cpu().numpy(); m_ = {}
            for k in range(ei.shape[1]):
                key = (min(int(ei[0, k]), int(ei[1, k])), max(int(ei[0, k]), int(ei[1, k])))
                m_[key] = max(m_.get(key, 0.0), float(fp[k]))
            fp = np.array([m_[e] for e in und])
        t = R.target_indices(g, level)
        out.append({"graph_index": gi, "target_indices": [int(x) for x in t], "flip_prob": fp.tolist(),
                    "p_base": float(occ["p_base"])})
        print(f"graph {gi}: FP(targets) {[round(float(fp[i]), 2) for i in t]}  "
              f"max FP(non-targets) {max([fp[i] for i in range(len(fp)) if i not in t], default=0):.2f}", flush=True)
    (Path(__file__).resolve().parent / "results").mkdir(exist_ok=True)
    (Path(__file__).resolve().parent / "results" / f"flip_probabilities_{a.case}.json").write_text(json.dumps(
        {"case": a.case, "level": level, "shots": hp["shots"], "trials": a.trials, "graphs": out}, indent=1))


if __name__ == "__main__":
    main()
