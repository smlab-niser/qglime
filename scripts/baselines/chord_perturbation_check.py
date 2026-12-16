"""
Case 4 (chord) diagnostic: does QGraphLIME recover the chord when the perturbation can
isolate it?

Model behaviour (measured, all 10 original graphs): p = 1.000 on the chord graph, 0.011 when
ONLY the chord is removed (a pure cycle remains), 0.988 when the chord is removed together
with any other edge (a path remains). With exactly r = 2 edges removed per perturbation the
chord is therefore never removed alone; for chords that close a triangle, the only flipping
pair is the two other triangle edges (their removal also leaves a pure cycle).

This script explains the paper's 10 original chord graphs with the paper's Case-4 settings
(B = 25, m = 200, 2000 shots, lambda L1 1e-6 / Group 1e-3, published checkpoint), comparing
  fixed       exactly r = 2 edges removed (the paper's scheme; control, must give 0.50)
  independent each edge removed independently with probability r/|E| (same expected count)
Accuracy is the paper's Both@2 / Both@5 (paper_exact_metrics.accuracy: edge -> node by max).

Usage (qgxai env): python chord_perturbation_check.py --seed 49 [--device cpu]
Output: results/chord_perturbation_check_s<seed>.json
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent
sys.argv_saved = sys.argv; sys.argv = [sys.argv[0]]
import run_baselines_cases as R                                               # noqa: E402
sys.argv = sys.argv_saved
from explainers import PerturbationType, QLIMEExplainer, StGraphLIME          # noqa: E402
sys.path.insert(0, str(HERE.parent / "values"))
import paper_exact_metrics as PE                                               # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=49)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--schemes", default="fixed,independent")
    a = ap.parse_args()
    dev = torch.device(a.device)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    import random; random.seed(a.seed)
    from eqgc_qiskit import load_published_model
    model, _ = load_published_model(R.MODELS["case4"], dev)
    model.device = dev; model.quantum_circuit.device = dev; model.aggregator.device = dev
    model.to(dev).eval(); model.quantum_shots = 2000
    HP = {"qg_l1": 1e-6, "qg_group": 1e-3, "st_l1": 1e-6, "st_group": 1e-3}
    graphs = R.paper_graphs("case4", dev)
    out = {"seed": a.seed, "settings": {"B": 25, "m": 200, "r": 2, "shots": 2000, **HP}, "graphs": []}
    for gi, g in enumerate(graphs):
        und = R.undirected(g.edge_index)
        G, _ = PE.rebuild({"edges": [list(e) for e in und], "n_nodes": int(g.x.size(0))}, dev)
        rec = {"graph": gi, "targets": g.targets, "methods": {}}
        for scheme in a.schemes.split(","):
            PT = PerturbationType.RANDOM if scheme == "fixed" else PerturbationType.INDEPENDENT
            for tag, kind, lam in (("QGLIME (HSIC-L1)", "hsic_l1", HP["qg_l1"]),
                                   ("QGLIME (HSIC-Group)", "hsic_group", HP["qg_group"]),
                                   ("StGraphLIME (L1)", "st_l1", HP["st_l1"]),
                                   ("StGraphLIME (Group)", "st_group", HP["st_group"])):
                t0 = time.perf_counter()
                if kind.startswith("st"):
                    ex = StGraphLIME(model, regularization=kind[3:], lam=lam, perturbation_type=PT)
                    sc = np.asarray(ex.explain_edges(g, dev, num_samples=200, num_remove=2), float)
                else:
                    ex = QLIMEExplainer(model=model, surrogate_type=kind, perturbation_type=PT,
                                        n_surrogates=25, confidence_level=0.9, lam=lam)
                    sc = np.asarray(ex.explain_edges(g, dev, num_samples=200, num_remove=2)["mean_scores"], float)
                # canonical sorted edge order, as the runner does
                from expl_edge import undirected_edge_pairs as _uep
                fr, to = _uep(g.edge_index)
                hp = [tuple(sorted((int(x), int(y)))) for x, y in zip(fr.tolist(), to.tolist())]
                sc = sc[[hp.index(tuple(e)) for e in und]]
                acc = PE.accuracy("case4", sc, [int(t) for t in g.targets], G)
                rec["methods"][f"{scheme} | {tag}"] = {"scores": sc.tolist(), **acc,
                                                       "seconds": time.perf_counter() - t0}
                print(f"g{gi} {scheme:11s} {tag:20s} Both@2={acc['Both@2']:.0f} Both@5={acc['Both@5']:.0f} "
                      f"({time.perf_counter()-t0:.0f}s)", flush=True)
        out["graphs"].append(rec)
        Path(HERE / "results" / f"chord_perturbation_check_s{a.seed}.json").write_text(json.dumps(out, indent=1))
    keys = out["graphs"][0]["methods"].keys()
    print("\nmean over graphs:")
    for k in keys:
        b2 = np.mean([r["methods"][k]["Both@2"] for r in out["graphs"]])
        b5 = np.mean([r["methods"][k]["Both@5"] for r in out["graphs"]])
        print(f"  {k:40s} Both@2 {b2:.2f}  Both@5 {b5:.2f}")


if __name__ == "__main__":
    main()
