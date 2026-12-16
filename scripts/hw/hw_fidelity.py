"""
Fidelity+ / Fidelity- on hardware for the Phase-B explanations.

For each method's top-k elements (k = |ground truth|), the model is run on the
KEEP graph (only those elements) and the REMOVE graph (everything else), exactly
as utils.compute_node_fidelity_sparsity / compute_fidelity_sparsity_edge define
it, and with the same predicted-class convention (old_layout.predicted_class_fidelity):
    Fid+ = p_base - p_remove,  Fid- = p_base - p_keep, both w.r.t. the predicted class.
Identical top-k sets across methods are de-duplicated so the QPU is not paid twice.
Each keep/remove pair is also simulated noiselessly at the same shot count.
"""
import json, os, sys, glob
from pathlib import Path
import numpy as np, torch

SCRIPTS = Path(__file__).resolve().parent.parent
for p in (SCRIPTS / "node", SCRIPTS / "hw"):
    sys.path.insert(0, str(p))
from eqgc_qiskit import load_published_model, build_circuit, counts_to_logit   # noqa: E402
from run_hw_eqgc import MODELS, LEVEL, subgraph_from_mask, simulate_counts     # noqa: E402
from qiskit import transpile                                                    # noqa: E402
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2                   # noqa: E402
from torch_geometric.data import Data                                            # noqa: E402

SHOTS, SEED = 1024, 49
svc = QiskitRuntimeService(channel="ibm_quantum_platform", token=os.environ["IBMQ_TOKEN"])
bk = svc.backend("ibm_kingston")
summary = json.load(open("results/hw_explanations_summary.json"))
before = svc.usage()["usage_consumed_seconds"]
out_all = {}

for case, r in summary.items():
    level = LEVEL[case]
    model, _ = load_published_model(MODELS[case])
    g = r["graph"]; edges = [tuple(e) for e in g["edges"]]
    n_items, n_nodes = r["n_items"], g["n_nodes"]
    k = max(1, len(r["target_indices"]))
    ei = torch.tensor([[a for a, b in edges] + [b for a, b in edges],
                       [b for a, b in edges] + [a for a, b in edges]], dtype=torch.long)
    g0 = Data(x=torch.ones(n_nodes, 1), edge_index=ei)

    masks, owners = {}, {}
    for name, sc in r["methods"].items():
        top = np.argsort(-np.asarray(sc["hw"], float), kind="stable")[:k]
        keep = np.zeros(n_items); keep[top] = 1.0
        for tag, m in (("keep", keep), ("remove", 1.0 - keep)):
            key = tuple(m.tolist())
            masks.setdefault(key, m)
            owners.setdefault(key, []).append((name, tag))

    keys = list(masks)
    circs, sims = [], []
    for key in keys:
        gp, n = subgraph_from_mask(g0, masks[key], level)
        circs.append(transpile(build_circuit(model, gp.edge_index, n, measure=True),
                               backend=bk, optimization_level=3, seed_transpiler=SEED))
        sims.append((gp, n))
    job = SamplerV2(mode=bk).run(circs, shots=SHOTS)
    print(f"{case}: {len(circs)} unique keep/remove circuits, job {job.job_id()}")
    res = list(job.result())

    p = {}
    for key, rr, (gp, n) in zip(keys, res, sims):
        p_hw = float(torch.sigmoid(torch.tensor(counts_to_logit(model, rr.data.c.get_counts(), n))))
        p_sim = float(torch.sigmoid(torch.tensor(counts_to_logit(
            model, simulate_counts(model, gp, n, SHOTS, SEED), n))))
        p[key] = (p_hw, p_sim)

    base_hw = float(torch.sigmoid(torch.tensor(counts_to_logit(
        model, None, n_nodes)))) if False else None
    # p_base comes from the Phase-B original-graph circuit already measured
    phaseB = json.load(open(sorted(glob.glob(f"results/hw_{case}_B_*.json"))[-1]))
    base_hw = float(torch.sigmoid(torch.tensor(phaseB["records"][0]["logit_hw"])))
    base_sim = float(torch.sigmoid(torch.tensor(phaseB["records"][0]["logit_sim_shots"])))

    case_out = {"k": k, "p_base_hw": base_hw, "p_base_sim": base_sim, "methods": {}}
    for name, sc in r["methods"].items():
        top = np.argsort(-np.asarray(sc["hw"], float), kind="stable")[:k]
        keep = np.zeros(n_items); keep[top] = 1.0
        kk, rk = tuple(keep.tolist()), tuple((1.0 - keep).tolist())
        ent = {}
        for src, base, idx in (("hw", base_hw, 0), ("sim", base_sim, 1)):
            p_keep, p_rem = p[kk][idx], p[rk][idx]
            fid_p, fid_m = base - p_rem, base - p_keep
            if base < 0.5:                       # predicted-class convention
                fid_p, fid_m = -fid_p, -fid_m
            ent[f"Fid+_{src}"] = fid_p; ent[f"Fid-_{src}"] = fid_m
            ent[f"p_keep_{src}"] = p_keep; ent[f"p_remove_{src}"] = p_rem
        ent["topk"] = top.tolist()
        case_out["methods"][name] = ent
    out_all[case] = case_out

after = svc.usage()["usage_consumed_seconds"]
out_all["qpu_seconds_charged"] = after - before
out_all["usage_after"] = after
Path("results/hw_fidelity.json").write_text(json.dumps(out_all, indent=2))
print(f"QPU seconds charged: {after - before} (total {after}/600) -> results/hw_fidelity.json")
