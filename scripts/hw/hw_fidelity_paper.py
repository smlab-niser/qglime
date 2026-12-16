"""
Fid+ / Fid- / Sparsity measured ON THE DEVICE for the new hardware explanations,
with the paper's own conventions.

The paper's drivers use k = min(3, n) at node level (node/run_eqgc.py:1494) and
k = 1 at edge level (edge/run_eqgc_edge.py, chord driver), keep = only the top-k
(node: induced subgraph on them; edge: only those edges, all nodes kept) and
remove = everything else. Fid+ = p_base - p_remove, Fid- = p_base - p_keep, with p
the predicted-class probability (here class 1: every explained graph is positive
on the device and in simulation). The older hw_fidelity.py used k = |T| and the
3 x 25 explanations; this one scores the 10 x 50 / 10 x 75 runs and follows the
paper's k.

Explanations come from hw_scores_<case>_*.json (source "ibm_kingston"): the
surrogates fitted on the DEVICE's outputs. Identical keep/remove sets across
methods are run once. Every circuit is also simulated at the same shot count and
evaluated exactly, so each hardware Fid has its paired ideal value.

Usage (ibmq env, IBMQ_TOKEN in the environment -- never in a file):
    python hw_fidelity_paper.py results/hw_scores_case3_10x50.json results/hw_scores_case2_10x75.json
Output: results/hw_fidelity_paper.json
"""
import json, os, sys, time
from pathlib import Path
import numpy as np, torch

SCRIPTS = Path(__file__).resolve().parent.parent
for p in (SCRIPTS / "node", SCRIPTS / "hw"):
    sys.path.insert(0, str(p))
from eqgc_qiskit import load_published_model, build_circuit, counts_to_logit   # noqa: E402
from run_hw_eqgc import MODELS, test_graphs, subgraph_from_mask, simulate_counts  # noqa: E402

SHOTS, SEED = 1024, 49


def main():
    from qiskit import transpile
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
    token = os.environ.get("IBMQ_TOKEN")
    if not token:
        raise SystemExit("set IBMQ_TOKEN in the environment (never store it in a file)")
    svc = QiskitRuntimeService(channel="ibm_quantum_platform", token=token)
    bk = svc.backend("ibm_kingston")
    before = svc.usage()["usage_consumed_seconds"]

    plan, index = [], []            # one entry per unique circuit
    cases = {}
    for f in sys.argv[1:]:
        recs = [r for r in json.loads(Path(f).read_text()) if r["source"] == "ibm_kingston"]
        r = recs[0]
        case, level, n = r["case"], r["level"], r["n_nodes"]
        g0 = test_graphs(case, 8, SEED)[0]
        a = n if level == "node" else len(r["edges"])
        k = min(3, n) if level == "node" else 1
        model, _ = load_published_model(MODELS[case])
        entry = {"case": case, "level": level, "k": k, "budget": r["tag"], "model": model,
                 "g0": g0, "methods": {}, "circ": {}}
        def add(mask):
            key = tuple(int(x) for x in mask)
            if key not in entry["circ"]:
                gp, nn = subgraph_from_mask(g0, np.asarray(mask, float), level)
                entry["circ"][key] = len(plan)
                plan.append((case, gp, nn))
            return entry["circ"][key]
        base = add(np.ones(a))
        for m, v in r["methods"].items():
            s = np.asarray(v["mean"], float)
            top = np.argsort(s)[-k:]                                   # the paper's selection
            keep = np.zeros(a); keep[top] = 1
            entry["methods"][m] = {"top": sorted(int(t) for t in top),
                                   "keep": add(keep), "remove": add(1 - keep),
                                   "sparsity": float(1.0 - (s >= 0.1 * s.max()).sum() / a)
                                   if s.max() > 0 else 0.0}
        entry["base"] = base
        cases[case] = entry

    circuits = []
    for case, gp, nn in plan:
        m = cases[case]["model"]
        qc = build_circuit(m, gp.edge_index, nn, measure=True)
        circuits.append(transpile(qc, backend=bk, optimization_level=3, seed_transpiler=SEED))
    print(f"{len(circuits)} unique keep/remove/base circuits", flush=True)
    if os.environ.get("DRY") == "1":
        for case, e in cases.items():
            print(f"  {case} k={e['k']}: " + "; ".join(f"{m.split('(')[-1].rstrip(')')} top{v['top']}"
                                                       for m, v in e["methods"].items()))
        return
    t0 = time.time()
    job = SamplerV2(mode=bk).run(circuits, shots=SHOTS)
    print(f"   submitted job {job.job_id()} ({len(circuits)} circuits)", flush=True)
    res = list(job.result())
    after = svc.usage()["usage_consumed_seconds"]

    probs = []
    for i, ((case, gp, nn), rr) in enumerate(zip(plan, res)):
        m = cases[case]["model"]
        hw = float(torch.sigmoid(torch.tensor(counts_to_logit(m, rr.data.c.get_counts(), nn))))
        sim = float(torch.sigmoid(torch.tensor(counts_to_logit(m, simulate_counts(m, gp, nn, SHOTS, SEED + i), nn))))
        with torch.no_grad():
            ex = float(torch.sigmoid(m(gp, sample_in_eval=False).squeeze()))
        probs.append({"hw": hw, "sim_shots": sim, "exact": ex})

    out = {"backend": "ibm_kingston", "shots": SHOTS, "job_id": job.job_id(),
           "qpu_seconds_charged": after - before, "usage_after": after,
           "wall_seconds": round(time.time() - t0, 1), "cases": {}}
    for case, e in cases.items():
        pb = probs[e["base"]]
        rows = {}
        for m, v in e["methods"].items():
            pk, pr = probs[v["keep"]], probs[v["remove"]]
            rows[m] = {"top_k": v["top"], "Sparsity": v["sparsity"],
                       **{f"Fid+_{s}": pb[s] - pr[s] for s in ("hw", "sim_shots", "exact")},
                       **{f"Fid-_{s}": pb[s] - pk[s] for s in ("hw", "sim_shots", "exact")},
                       **{f"p_keep_{s}": pk[s] for s in ("hw", "sim_shots", "exact")},
                       **{f"p_remove_{s}": pr[s] for s in ("hw", "sim_shots", "exact")}}
        out["cases"][case] = {"level": e["level"], "k": e["k"], "budget": e["budget"],
                              "p_base": pb, "methods": rows}
        print(f"{case} (k={e['k']}): p_base hw {pb['hw']:.3f} sim {pb['sim_shots']:.3f} exact {pb['exact']:.3f}")
        for m, v in rows.items():
            print(f"   {m:22s} Fid+ hw {v['Fid+_hw']:+.3f} sim {v['Fid+_sim_shots']:+.3f} exact {v['Fid+_exact']:+.3f} | "
                  f"Fid- hw {v['Fid-_hw']:+.3f} sim {v['Fid-_sim_shots']:+.3f} exact {v['Fid-_exact']:+.3f}")
    Path("results/hw_fidelity_paper.json").write_text(json.dumps(out, indent=1))
    print(f"QPU seconds charged: {out['qpu_seconds_charged']} (total used {after}/600)")
    print("saved results/hw_fidelity_paper.json")


if __name__ == "__main__":
    main()
