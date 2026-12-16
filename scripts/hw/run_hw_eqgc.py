"""
EQGC on real IBM hardware: model validation and a reduced-budget explanation.

The circuit is the trained model (verify_circuit.py: Hamming-weight histograms
agree to 1.8e-6, logits to 1.1e-5, every predicted label agrees), so what runs
on the QPU is the paper's model, not a re-implementation.

Two phases, per case:

  A. PREDICTION. Run the trained circuit for `--n-test` test graphs. Compare the
     hardware readout with (i) the exact statevector and (ii) an ideal
     shot-noise simulation with the same shot count, so device error is
     separated from sampling error.

  B. EXPLANATION (reduced budget). For one graph: build ONE set of perturbations
     (independent removal, the protocol of the experimental protocol)
     and evaluate it twice -- on hardware and on the ideal simulator. The same
     surrogates are then fitted to both, so any difference in the explanation
     comes from the device alone. Budget knobs: `--surrogates`, `--perturbations`.
     The paper uses 25 x 200 = 5000 circuits per graph per method, which is far
     beyond the 600 s/month Open-plan budget; this runs a small fraction and
     says so.

Everything is written to results/hw_<case>_<timestamp>.json: backend, calibration
snapshot, transpiled depth and gate counts per circuit, raw bitstring counts,
logits, the perturbation matrix, surrogate scores, ground truth, metrics and the
QPU seconds charged -- enough to re-plot or re-analyse without the QPU.

Usage:
    python run_hw_eqgc.py --case case1 --dry-run        # cost, no QPU time
    python run_hw_eqgc.py --case case1 --phase A
    python run_hw_eqgc.py --case case1 --phase B --surrogates 3 --perturbations 25
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

SCRIPTS = Path(__file__).resolve().parent.parent
for _p in (SCRIPTS / "node", SCRIPTS / "hw", SCRIPTS / "real"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eqgc_qiskit import load_published_model, build_circuit, counts_to_logit  # noqa: E402

MODELS = {
    "case1": SCRIPTS / "node/final_results/node/xeqgc_20260104_232922_seed49_case1_1_random/20260104_232922/case_1_1/eqgc_model_case_1_1.pt",
    "case2": SCRIPTS / "node/final_results/node/xeqgc_20260105_004735_seed49_case1_2_random/20260105_004735/case_1_2/eqgc_model_case_1_2.pt",
    "case3": SCRIPTS / "edge/results_case_2_edge/xeqgc_20260104_220405_seed49_case2_edge/metrics/eqgc_model_case_2_edge_20260104_220405_seed49.pt",
}
LEVEL = {"case1": "node", "case2": "node", "case3": "edge"}


# --------------------------------------------------------------------------- data
def test_graphs(case: str, n_max: int, seed: int = 49, mixed: bool = False):
    """The case's own test graphs, with ground-truth targets.

    The paper's synthetic test sets hold ONLY the positive class, so accuracy on
    them cannot show discrimination. `mixed=True` adds the
    negative class at the same node counts -- cycles (case 1), two-connected
    cycles (case 2), bridge-free two-cycle graphs (case 3) -- which is what makes
    a hardware accuracy number meaningful.
    """
    import data as node_data
    dev = torch.device("cpu")
    out = []
    if case == "case1":                       # wheels; target = the hub node
        for n in (5, 9, 12, 13):
            for _ in range(3):
                g, hub = node_data.create_wheel_graph(n, device=dev)
                g.y = torch.tensor([1], dtype=torch.long)     # wheel = class 1 (run_eqgc.py)
                g.targets = [int(hub)]
                out.append(g)
    elif case == "case2":                     # two-connected wheels; two hubs
        for a, b in ((5, 5), (5, 8), (8, 5)):
            for _ in range(3):
                g, hubs = node_data.create_two_connected_wheel_graph(
                    a, b, device=dev, randomize_hubs=False)
                g.y = torch.tensor([1], dtype=torch.long)     # two-wheel = class 1
                g.targets = [int(h) for h in (hubs or [])]
                out.append(g)
    else:                                     # bridge graphs; target = bridge edge
        import importlib.util
        spec = importlib.util.spec_from_file_location("edge_data", SCRIPTS / "edge" / "data.py")
        ed = importlib.util.module_from_spec(spec); spec.loader.exec_module(ed)
        _, te, _, tt = ed.gen_stratified_data(train_node_counts=[6], test_node_counts=[9, 11, 12],
                                              samples_per_config=3, seed=seed, verbose=False)
        for g, t in zip(te, tt):
            if int(g.y.item()) == 1:          # bridge graphs only (they carry the target)
                g.targets = [int(v) for v in t]
                out.append(g)
    if mixed:
        neg = []
        if case == "case1":
            for n in (5, 9, 12, 13):
                for _ in range(3):
                    g, _u = node_data.create_cycle_graph(n, device=dev)
                    g.y = torch.tensor([0], dtype=torch.long); g.targets = []
                    neg.append(g)
        elif case == "case2":
            for a, b in ((5, 5), (5, 8), (8, 5)):
                for _ in range(3):
                    g, _u = node_data.create_two_connected_cycle_graph(a, b, device=dev)
                    g.y = torch.tensor([0], dtype=torch.long); g.targets = []
                    neg.append(g)
        else:
            import importlib.util
            spec = importlib.util.spec_from_file_location("edge_data", SCRIPTS / "edge" / "data.py")
            ed = importlib.util.module_from_spec(spec); spec.loader.exec_module(ed)
            # The bridge driver's TEST split holds bridge graphs only ("Test set
            # contains ONLY bridge graphs", run_eqgc_edge.py), so the negative
            # class (two cycles, no bridge) comes from the train split.
            tr, te, _, tt = ed.gen_stratified_data(
                train_node_counts=[9, 11, 12], test_node_counts=[9, 11, 12],
                samples_per_config=3, seed=seed, verbose=False)
            for g in list(te) + list(tr):
                if int(g.y.item()) == 0:
                    g.targets = []
                    neg.append(g)
        neg.sort(key=lambda g: int(g.x.size(0)))
        out.sort(key=lambda g: int(g.x.size(0)))
        half = max(1, n_max // 2)
        return out[:half] + neg[:n_max - half]
    out.sort(key=lambda g: int(g.x.size(0)))  # smallest first: least device noise
    return out[:n_max]


def undirected_edges(edge_index) -> list:
    ei = edge_index.cpu().numpy()
    return sorted({(min(int(a), int(b)), max(int(a), int(b)))
                   for a, b in zip(ei[0], ei[1]) if a != b})


# ------------------------------------------------------------------- perturbations
def independent_node_masks(n: int, k: int, m: int, rng) -> np.ndarray:
    """m presence rows; each node dropped independently w.p. k/n; >=1 node kept."""
    q = min(k, n - 1) / float(n)
    rows = []
    while len(rows) < m:
        r = (rng.random(n) >= q).astype(float)
        if r.sum() == 0:
            r[rng.integers(n)] = 1.0
        rows.append(r)
    return np.array(rows)


def independent_edge_masks(n_edges: int, k: int, m: int, rng) -> np.ndarray:
    q = min(k, max(0, n_edges - 1)) / float(n_edges)
    rows = []
    while len(rows) < m:
        r = (rng.random(n_edges) >= q).astype(float)
        if r.sum() == 0:
            r[rng.integers(n_edges)] = 1.0
        rows.append(r)
    return np.array(rows)


def subgraph_from_mask(g, mask: np.ndarray, level: str):
    """Perturbed graph + the node count its circuit needs."""
    from torch_geometric.data import Data
    und = undirected_edges(g.edge_index)
    if level == "node":
        keep = np.where(mask == 1)[0]
        remap = {int(v): i for i, v in enumerate(keep)}
        edges = [(remap[a], remap[b]) for a, b in und if a in remap and b in remap]
        n = len(keep)
    else:
        keep_e = [und[i] for i in np.where(mask == 1)[0]]
        edges, n = keep_e, int(g.x.size(0))
    if not edges:
        ei = torch.zeros((2, 0), dtype=torch.long)
    else:
        ei = torch.tensor([[a for a, b in edges] + [b for a, b in edges],
                           [b for a, b in edges] + [a for a, b in edges]], dtype=torch.long)
    return Data(x=torch.ones(max(n, 1), 1), edge_index=ei), max(n, 1)


# ------------------------------------------------------------------------ backends
def simulate_counts(model, graph, n, shots, rng_seed):
    """Ideal simulator with the same shot count (sampling noise, no device error)."""
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    qc = build_circuit(model, graph.edge_index, n, measure=True)
    sim = AerSimulator(seed_simulator=rng_seed)
    return sim.run(transpile(qc, sim), shots=shots).result().get_counts()


def exact_logit(model, graph) -> float:
    with torch.no_grad():
        return float(model(graph, sample_in_eval=False).squeeze())


# ---------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True, choices=list(MODELS))
    ap.add_argument("--phase", default="A", choices=["A", "B"])
    ap.add_argument("--backend", default="ibm_kingston")
    ap.add_argument("--shots", type=int, default=1024)
    ap.add_argument("--n-test", type=int, default=8, help="phase A: test graphs")
    ap.add_argument("--surrogates", type=int, default=3, help="phase B: QGLIME surrogates")
    ap.add_argument("--perturbations", type=int, default=25, help="phase B: per surrogate")
    ap.add_argument("--num-remove", type=int, default=None, help="expected removals (default: 2 node / 3 edge)")
    ap.add_argument("--seed", type=int, default=49)
    ap.add_argument("--mixed", action="store_true",
                    help="phase A: include the negative class (the paper's test sets are "
                         "single-class, so accuracy on them is not discriminative)")
    ap.add_argument("--dry-run", action="store_true", help="print the circuit budget and exit")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    level = LEVEL[a.case]
    k = a.num_remove if a.num_remove is not None else (2 if level == "node" else 3)
    model, extra = load_published_model(MODELS[a.case])
    graphs = test_graphs(a.case, a.n_test, a.seed, mixed=a.mixed)
    rng = np.random.default_rng(a.seed)

    # ---- plan (no QPU time yet)
    if a.phase == "A":
        plan = [(g, int(g.x.size(0))) for g in graphs]
        plan_desc = f"phase A: {len(plan)} test graphs"
    else:
        g0 = graphs[0]
        n0 = int(g0.x.size(0))
        n_elem = n0 if level == "node" else len(undirected_edges(g0.edge_index))
        masks = (independent_node_masks(n0, k, a.surrogates * a.perturbations, rng)
                 if level == "node" else
                 independent_edge_masks(n_elem, k, a.surrogates * a.perturbations, rng))
        occl = np.ones((n_elem, n_elem)) - np.eye(n_elem)      # single-element occlusion
        allm = np.vstack([np.ones((1, n_elem)), masks, occl])  # original + perturbations + occlusion
        plan = [subgraph_from_mask(g0, m, level) for m in allm]
        plan_desc = (f"phase B on graph with {n0} nodes / {n_elem} {level}s: "
                     f"1 original + {len(masks)} perturbations ({a.surrogates} surrogates x "
                     f"{a.perturbations}) + {n_elem} occlusion")
    print(f"{a.case}: {plan_desc} -> {len(plan)} circuits x {a.shots} shots")
    print(f"   measured cost ~0.75 s/circuit at 1024 shots -> ~{0.75 * len(plan) * a.shots / 1024:.0f} s QPU")
    if a.dry_run:
        return

    # ---- hardware
    from qiskit import transpile
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
    token = os.environ.get("IBMQ_TOKEN")
    if not token:
        raise SystemExit("set IBMQ_TOKEN in the environment (never store it in a file)")
    svc = QiskitRuntimeService(channel="ibm_quantum_platform", token=token)
    bk = svc.backend(a.backend)
    usage_before = svc.usage()["usage_consumed_seconds"]

    circuits, meta = [], []
    for item in plan:
        g, n = item if isinstance(item, tuple) else (item, int(item.x.size(0)))
        qc = build_circuit(model, g.edge_index, n, measure=True)
        t = transpile(qc, backend=bk, optimization_level=3, seed_transpiler=a.seed)
        ops = t.count_ops()
        circuits.append(t)
        meta.append({"n_qubits": n, "depth": t.depth(), "cz": int(ops.get("cz", 0)),
                     "sx": int(ops.get("sx", 0)), "rz": int(ops.get("rz", 0)),
                     "n_edges_undirected": len(undirected_edges(g.edge_index))})

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    jobs, t0 = [], time.time()
    for i in range(0, len(circuits), 300):              # backend max 300 circuits/job
        job = SamplerV2(mode=bk).run(circuits[i:i + 300], shots=a.shots)
        print(f"   submitted job {job.job_id()} ({len(circuits[i:i+300])} circuits)")
        jobs.append(job)
    results = []
    for job in jobs:
        results.extend(list(job.result()))
    wall = time.time() - t0
    usage_after = svc.usage()["usage_consumed_seconds"]

    # ---- readout: hardware, ideal shot simulation, exact
    records = []
    for idx, (item, res, mt) in enumerate(zip(plan, results, meta)):
        g, n = item if isinstance(item, tuple) else (item, int(item.x.size(0)))
        counts = res.data.c.get_counts()
        hw_logit = counts_to_logit(model, counts, n)
        sim_counts = simulate_counts(model, g, n, a.shots, a.seed + idx)
        sim_logit = counts_to_logit(model, sim_counts, n)
        ex = exact_logit(model, g)
        records.append({
            "index": idx, **mt,
            "counts_hw": counts, "counts_sim": sim_counts,
            "logit_hw": hw_logit, "logit_sim_shots": sim_logit, "logit_exact": ex,
            "prob_hw": float(torch.sigmoid(torch.tensor(hw_logit))),
            "prob_sim_shots": float(torch.sigmoid(torch.tensor(sim_logit))),
            "prob_exact": float(torch.sigmoid(torch.tensor(ex))),
        })

    payload = {
        "case": a.case, "level": level, "phase": a.phase, "mixed_classes": bool(a.mixed),
        "backend": bk.name, "shots": a.shots, "seed": a.seed,
        "model_path": str(MODELS[a.case]), "architecture": {k2: extra[k2] for k2 in
            ("n_layers", "qb_per_node", "mlp_hidden_dim", "mlp_n_outputs")},
        "timestamp_utc": stamp, "wall_seconds": wall,
        "qpu_seconds_charged": usage_after - usage_before,
        "usage_after": usage_after, "job_ids": [j.job_id() for j in jobs],
        "budget": {"surrogates": a.surrogates, "perturbations": a.perturbations,
                   "num_remove_expected": k,
                   "paper_budget": "25 surrogates x 200 perturbations = 5000 circuits/graph/method"},
        "records": records,
    }
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    raw_path = out / f"hw_{a.case}_{a.phase}_{stamp}_raw.json"
    raw_path.write_text(json.dumps(payload, indent=2))   # hardware data is safe from here on

    def _label(g):
        y = getattr(g, "y", None)
        return int(y.item()) if y is not None else None

    if a.phase == "A":
        payload["graph_targets"] = [list(getattr(g, "targets", [])) for g in graphs]
        payload["labels"] = [_label(g) for g in graphs]
    else:
        g0 = graphs[0]
        payload["explained_graph"] = {
            "n_nodes": int(g0.x.size(0)), "edges": undirected_edges(g0.edge_index),
            "targets": list(getattr(g0, "targets", [])),
            "label": _label(g0),
        }
        payload["masks"] = {"perturbation_rows": masks.tolist(),
                            "occlusion_rows": occl.tolist()}
    path = out / f"hw_{a.case}_{a.phase}_{stamp}.json"
    path.write_text(json.dumps(payload, indent=2))
    print(f"   QPU seconds charged: {payload['qpu_seconds_charged']} "
          f"(total used {usage_after}/600) | wall {wall:.0f}s")
    raw_path.unlink(missing_ok=True)          # superseded by the complete file
    print(f"   saved {path}")


if __name__ == "__main__":
    main()
