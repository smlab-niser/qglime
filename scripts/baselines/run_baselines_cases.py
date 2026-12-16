"""
Run every explainer on the four synthetic cases from the trained checkpoints at matched
query budgets. Saves scores, per-surrogate scores, ground truth, query counts and timings.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

SCRIPTS = Path(__file__).resolve().parent.parent
for _p in (SCRIPTS / "node", SCRIPTS / "real", SCRIPTS / "hw"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import data as node_data                                                    # noqa: E402
from explainers import (PerturbationType, QLIMEExplainer, StGraphLIME,      # noqa: E402
                        random_explainer, _predict_graphs)
from baselines import (KernelSHAPExplainer, degree_explainer,               # noqa: E402
                       betweenness_explainer)
from qlime import qlime_explain                                            # noqa: E402
from gradient_explainers import (gnnexplainer, saliency,                   # noqa: E402
                                 integrated_gradients)
from soft_eqgc import (undirected_pairs, edge_scores_to_node_scores,       # noqa: E402
                       verify_against_discrete)
from utils import compute_occlusion_stats                                    # noqa: E402
from explain_real import roc_auc, gt_metrics                                 # noqa: E402

MODELS = {
    "case1": SCRIPTS / "node/final_results/node/xeqgc_20260104_232922_seed49_case1_1_random/20260104_232922/case_1_1/eqgc_model_case_1_1.pt",
    "case2": SCRIPTS / "node/final_results/node/xeqgc_20260105_004735_seed49_case1_2_random/20260105_004735/case_1_2/eqgc_model_case_1_2.pt",
    "case3": SCRIPTS.parent / "final_results/case3_current_model.pt",   # bridge model trained with 2000 shots (link to its run)
    "case4": SCRIPTS.parent / "final_results/case4_current_model.pt",
}
LEVEL = {"case1": "node", "case2": "node", "case3": "edge", "case4": "edge"}
NUM_REMOVE = {"case1": 2, "case2": 4, "case3": 3, "case4": 1}   # the drivers' own values

# The original paper runs' explanation hyperparameters, read from the drivers:
#   node/run_eqgc.py         Case 1: QGLIME L1 1e-6 (l.1240), Group 1e-2 (--case_1_1_group_lam
#                            default), StGraphLIME L1 1e-6 / Group 1e-2 (l.1256-1262), shots 2000
#                            Case 2: QGLIME L1 1e-6, Group 1e-2 (--case_1_2_group_lam default),
#                            StGraphLIME L1 1e-8 (l.1900) / Group 1e-7 (l.1906), shots 2000
#   edge/run_eqgc_edge.py    Case 3: l1_lam 1e-7, group_lam 1e-2 (l.351-352) for QGLIME and
#                            StGraphLIME alike, quantum_shots 500 (l.432)
#   edge/chord/run_eqgc_edge_chord.py  Case 4: l1_lam 1e-7, group_lam 1e-2 (l.432-433), shots 500
# All cases: B = 25 (--n_surrogates default), m = 200, confidence_level 0.9.
PAPER_HP = {
    "case1": {"shots": 2000, "qg_l1": 1e-6, "qg_group": 1e-2, "st_l1": 1e-6, "st_group": 1e-2},
    "case2": {"shots": 2000, "qg_l1": 1e-6, "qg_group": 1e-2, "st_l1": 1e-8, "st_group": 1e-7},
    "case3": {"shots": 2000, "qg_l1": 1e-7, "qg_group": 1e-2, "st_l1": 1e-7, "st_group": 1e-2},
    "case4": {"shots": 500,  "qg_l1": 1e-7, "qg_group": 1e-2, "st_l1": 1e-7, "st_group": 1e-2},
}

# --exact: reproduce the runs behind the paper's printed tables, not the driver defaults.
# Case 4 uses the settings saved with its run (HSIC-L1 1e-6, HSIC-Group 1e-3).
EXACT_HP_OVERRIDE = {
    "case4": {"qg_l1": 1e-6, "qg_group": 1e-3, "st_l1": 1e-6, "st_group": 1e-3, "shots": 2000},
}
# The Case-4 original run (17 Feb) used the chord driver of commit fd137e93: num_remove=2
# (run_eqgc_edge_chord.py:730/754 -- the June fix to 1 came later, see the chord memory /
# ledger A2) and the default checkpoint, whose saved extra sets quantum_shots=2000
# (load_model_checkpoint, l.382). Cases 1-3 already match their originals (2, 4, 3 removed;
# 2000, 2000, 500 shots).
EXACT_NUM_REMOVE = {"case4": 2}

# The original runs' own saved graphs (explanation_data_<method>_graph_<i>.json), in the
# order the originals explained them. Every method's file holds the identical graph.
ORIG_GRAPH_DIRS = {
    "case1": SCRIPTS / "node/final_results/node/xeqgc_20260104_232922_seed49_case1_1_random/20260104_232922/case_1_1",
    "case2": SCRIPTS / "node/final_results/node/xeqgc_20260105_004735_seed49_case1_2_random/20260105_004735/case_1_2",
    "case3": SCRIPTS.parent / "final_results/case3_current/edge/bridge/metrics",   # the 10 graphs explained by that run
    "case4": SCRIPTS.parent / "final_results/case4_current/edge/chord/metrics",
}


class _Tempered(torch.nn.Module):
    """Wraps a model so that it returns logit / T (see --output-temperature)."""
    def __init__(self, inner, T):
        super().__init__(); self.inner = inner; self.T = float(T)

    def forward(self, *args, **kw):
        return self.inner(*args, **kw) / self.T

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.inner, name)


def paper_graphs(case: str, device):
    """The exact graphs the paper's original run explained (Case 3: 5, others: 10)."""
    by_idx = {}
    for f in sorted(ORIG_GRAPH_DIRS[case].glob("explanation_data_*_graph_*.json")):
        e = json.loads(f.read_text())
        key = json.dumps([e["edge_index"], e["num_nodes"], e["target_nodes"], e["node_features"]])
        prev = by_idx.setdefault(int(e["graph_idx"]), key)
        if prev != key:
            raise SystemExit(f"{case}: graph {e['graph_idx']} differs between saved methods")
    if not by_idx:
        raise SystemExit(f"{case}: no saved original graphs in {ORIG_GRAPH_DIRS[case]}")
    out = []
    for gidx in sorted(by_idx):
        e = json.loads(by_idx[gidx])
        ei, n, tn, x = e
        g = Data(x=torch.tensor(x, dtype=torch.float32),
                 edge_index=torch.tensor(ei, dtype=torch.long),
                 y=torch.tensor([1]))                    # every explained graph is class 1
        g.targets = [int(t) for t in tn]
        g.tlevel = "node" if LEVEL[case] == "node" else "edge_endpoints"
        g.orig_graph_idx = gidx
        out.append(g.to(device))
    return out


def test_graphs(case: str, n_graphs: int, device, seed: int = 49):
    """The paper's own test graphs, with ground truth."""
    out = []
    if case == "case1":
        for n in (5, 9, 12, 13):
            for _ in range(3):
                g, hub = node_data.create_wheel_graph(n, device=device)
                g.targets = [int(hub)]; g.tlevel = "node"
                out.append(g)
    elif case == "case2":
        for a, b in ((5, 5), (5, 8), (8, 5)):
            for _ in range(4):
                g, hubs = node_data.create_two_connected_wheel_graph(
                    a, b, device=device, randomize_hubs=False)
                g.targets = [int(h) for h in (hubs or [])]; g.tlevel = "node"
                out.append(g)
    elif case == "case3":
        spec = importlib.util.spec_from_file_location("edge_data", SCRIPTS / "edge" / "data.py")
        ed = importlib.util.module_from_spec(spec); spec.loader.exec_module(ed)
        _, te, _, tt = ed.gen_stratified_data(train_node_counts=[6], test_node_counts=[9, 11, 12],
                                              samples_per_config=4, seed=seed, verbose=False)
        for g, t in zip(te, tt):
            if int(g.y.item()) == 1 and t:
                g.targets = [int(v) for v in t]; g.tlevel = "edge_endpoints"
                out.append(g.to(device))
    else:
        ds = torch.load(SCRIPTS / "edge/chord/chord_data/chord_test_dataset.pt", weights_only=False)
        for g in ds:
            if int(g.y.item()) == 1 and getattr(g, "chord_edge", None) is not None:
                g.targets = [int(v) for v in g.chord_edge.tolist()]; g.tlevel = "edge_endpoints"
                out.append(g.to(device))
    out.sort(key=lambda g: int(g.x.size(0)))
    return out[:n_graphs]


def undirected(edge_index):
    ei = edge_index.cpu().numpy()
    return sorted({(min(int(a), int(b)), max(int(a), int(b))) for a, b in zip(ei[0], ei[1]) if a != b})


def target_indices(g, level):
    """Ground-truth positions: node indices, or the edge index of the target pair."""
    t = list(getattr(g, "targets", []))
    if level == "node":
        return [int(v) for v in t]
    und = undirected(g.edge_index)
    if len(t) == 2 and tuple(sorted(t)) in und:
        return [und.index(tuple(sorted(t)))]
    return [i for i, e in enumerate(und) if set(e) & set(t)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True, choices=list(MODELS))
    ap.add_argument("--device", default="cuda:3")
    ap.add_argument("--n-graphs", type=int, default=10)
    ap.add_argument("--surrogates", type=int, default=25)
    ap.add_argument("--perturbations", type=int, default=200)
    ap.add_argument("--shots", type=int, default=2000)
    ap.add_argument("--flip-trials", type=int, default=20)
    ap.add_argument("--seed", type=int, default=49)
    ap.add_argument("--tag", default="", help="suffix for the output file")
    ap.add_argument("--gnn-epochs", type=int, default=100)
    ap.add_argument("--ig-steps", type=int, default=50)
    ap.add_argument("--qgnn", default="eqgc", choices=["eqgc", "mpqgnn"])
    ap.add_argument("--graph-seed", type=int, default=49,
                    help="EQGC: seed for the paper's test-graph generator (the paper used 49). "
                         "Kept fixed so --seed varies only the explainers' randomness.")
    ap.add_argument("--mp-j", type=int, default=1, help="mp-qgnn WL level")
    ap.add_argument("--uniform-hp", action="store_true",
                    help="use one set of lambdas/shots for every case (sensitivity analysis) "
                         "instead of the original paper's per-case values")
    ap.add_argument("--perturbation", default=None, choices=["independent", "random"],
                    help="independent = each element removed w.p. k/n (fix C1); random = remove "
                         "exactly num_remove elements, as the paper and its original runs")
    ap.add_argument("--exact", action="store_true",
                    help="reproduce the paper's original runs: --perturbation random, the originals' "
                         "own saved graphs, and the lambdas of the run behind each printed table")
    ap.add_argument("--num-remove", type=int, default=None,
                    help="override the elements removed per perturbation (applies to every "
                         "perturbation-based method in the run)")
    ap.add_argument("--qg-group-lam", type=float, default=None,
                    help="override the QGraphLIME HSIC-Group lambda (regularization sweep)")
    ap.add_argument("--st-lams", type=float, nargs=2, default=None, metavar=("L1", "GROUP"),
                    help="override the StGraphLIME L1 and Group lambdas (e.g. to match QGraphLIME's)")
    ap.add_argument("--output-temperature", type=float, default=1.0,
                    help="mp-qgnn only: explain logit/T instead of the logit (T = 1: unchanged). A monotone "
                         "rescaling that keeps the model's ranking of graphs but undoes sigmoid saturation; "
                         "every explainer sees the same rescaled model")
    ap.add_argument("--only", default=None,
                    help="comma list of method names to run (default: all), e.g. 'QGLIME (HSIC-Group)'")
    ap.add_argument("--model-path", default=None,
                    help="EQGC checkpoint to explain instead of MODELS[case] (to rerun a method on "
                         "the exact model of an earlier run)")
    ap.add_argument("--model-seed", type=int, default=49,
                    help="mp-qgnn trained-model seed (EQGC's published checkpoint is seed 49)")
    a = ap.parse_args()

    device = torch.device(a.device)
    if a.uniform_hp:
        HP = {"shots": a.shots, "qg_l1": 1e-6, "qg_group": 1e-2, "st_l1": 1e-6, "st_group": 1e-2}
    else:
        HP = dict(PAPER_HP[a.case])
        a.shots = HP["shots"]                       # the paper's per-case shot count
    if a.exact:
        if a.uniform_hp:
            raise SystemExit("--exact and --uniform-hp are contradictory")
        if a.perturbation is None:          # --exact keeps the paper's scheme unless told otherwise
            a.perturbation = "random"
        HP.update(EXACT_HP_OVERRIDE.get(a.case, {}))
        a.shots = HP["shots"]
    if a.qg_group_lam is not None:
        HP["qg_group"] = a.qg_group_lam
    if a.st_lams is not None:
        HP["st_l1"], HP["st_group"] = a.st_lams
    ONLY = set(s.strip() for s in a.only.split(",")) if a.only else None
    if a.perturbation is None:
        a.perturbation = "independent"      # previous default for non-exact runs
    PT = PerturbationType.RANDOM if a.perturbation == "random" else PerturbationType.INDEPENDENT
    print(f"perturbation: {a.perturbation}; graphs: "
          f"{'original runs saved graphs' if a.exact else 'paper generators, seed ' + str(a.graph_seed)}",
          flush=True)
    print(f"hyperparameters ({'uniform' if a.uniform_hp else 'original paper, per case'}): {HP}",
          flush=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    import random as _r; _r.seed(a.seed)
    level = LEVEL[a.case]
    nr = EXACT_NUM_REMOVE.get(a.case, NUM_REMOVE[a.case]) if a.exact else NUM_REMOVE[a.case]
    if a.num_remove is not None:
        nr = a.num_remove

    if a.qgnn == "eqgc":
        # the PUBLISHED checkpoint (seed 49); --seed varies explanation randomness only
        model_path = Path(a.model_path) if a.model_path else MODELS[a.case]
        # imported here, not at module level: it pulls in Qiskit, which mp-qgnn runs
        # do not need, and simultaneous Qiskit imports raced (4 of 5 launches failed)
        from eqgc_qiskit import load_published_model
        model, extra = load_published_model(model_path, device)
        model.device = device; model.quantum_circuit.device = device
        model.aggregator.device = device; model.to(device).eval()
        model.quantum_shots = a.shots
        graphs = (paper_graphs(a.case, device) if a.exact
                  else test_graphs(a.case, a.n_graphs, device, a.graph_seed))
    else:
        # mp-qgnn (authors' code, unmodified). SAME protocol as EQGC: its seed-49
        # model (EQGC's published checkpoint is also seed 49), the SAME test graphs
        # (the paper's generators with the paper's seed), the same explainers,
        # budgets and selection rule. --seed varies only the explainers' randomness.
        cnum = a.case[-1]
        mdir = SCRIPTS / "real" / "results" / f"syn_case{cnum}_mpqgnn_j{a.mp_j}_s{a.model_seed}"
        model_path = mdir / f"mpqgnn_Syn_Case{cnum}.model"
        if not model_path.exists():
            raise SystemExit(f"no trained mp-qgnn at {model_path}")
        model = torch.load(model_path, weights_only=False, map_location=device)
        model.device = device; model.to(device).eval()
        if a.output_temperature != 1.0:
            model = _Tempered(model, a.output_temperature).to(device).eval()
        model.quantum_shots = a.shots               # accepted and ignored: exact simulation
        graphs = (paper_graphs(a.case, device) if a.exact
                  else test_graphs(a.case, a.n_graphs, device, a.graph_seed))
        wrong = []
        for gi_, g_ in enumerate(graphs):
            with torch.no_grad():
                pp = float(torch.sigmoid(model(g_).squeeze()))
            if pp <= 0.5:                            # every explained graph is class 1
                wrong.append(gi_)
        extra = {"model_dir": str(mdir), "model_seed": a.model_seed,
                 "misclassified_graph_indices": wrong,
                 "accuracy_on_explained_graphs": 1.0 - len(wrong) / max(1, len(graphs))}
        print(f"  mp-qgnn accuracy on the explained graphs: "
              f"{extra['accuracy_on_explained_graphs']:.3f} (misclassified: {wrong})", flush=True)
    print(f"{a.case}: {len(graphs)} graphs, level={level}, num_remove={nr}, "
          f"B={a.surrogates}, m={a.perturbations}, shots={a.shots}", flush=True)

    qg_budget = a.surrogates * a.perturbations
    suffix = f"_{a.tag}" if a.tag else ""

    # The gradient explainers run on a continuous relaxation of edge presence.
    # It must reproduce the published model exactly at binary masks, or their
    # attributions describe a different model. Checked here, per case, before use.
    from soft_models import verify as _verify_relaxation
    relax_check = _verify_relaxation(model, graphs[0])
    print(f"  relaxation check: all-ones err {relax_check['all_ones_abs_err']:.2e}, "
          f"single-deletion max err {relax_check['single_deletion_max_abs_err']:.2e}, "
          f"passed={relax_check['passed']}", flush=True)
    if not relax_check["passed"]:
        raise SystemExit("continuous relaxation does not reproduce the published model; "
                         "refusing to run gradient explainers")

    rows = []
    for gi, g in enumerate(graphs):
        n = int(g.x.size(0))
        und = undirected(g.edge_index)
        a_elems = n if level == "node" else len(und)
        tgt = target_indices(g, level)
        try:
            with torch.no_grad():
                p_base = float(torch.sigmoid(model(g, sample_in_eval=False).squeeze()))
        except torch.cuda.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            print(f"  graph {gi+1} (n={n}): base prediction FAILED -- CUDA out of memory; "
                  f"graph recorded as failed", flush=True)
            rows.append({"graph_index": gi, "orig_graph_idx": getattr(g, "orig_graph_idx", None),
                         "n_nodes": n, "failed_graph": f"CUDA out of memory at n={n} (base prediction)"})
            continue
        methods, queries, times = {}, {}, {}

        # A method that does not fit in GPU memory (EQGC at n = 16 needs ~73 GiB for one
        # evaluation) is recorded as failed for this graph -- never substituted or imputed.
        failed = {}

        def _oom(name, e):
            torch.cuda.empty_cache()
            failed[name] = f"CUDA out of memory at n={n}: {str(e).splitlines()[0][:200]}"
            print(f"  graph {gi+1}: {name} FAILED -- {failed[name]}", flush=True)

        def run(name, fn, n_queries):
            if ONLY is not None and name not in ONLY:
                return
            t0 = time.perf_counter()
            try:
                raw = fn()
            except torch.cuda.OutOfMemoryError as e:
                _oom(name, e)
                return
            sc = np.nan_to_num(np.asarray(raw, dtype=float)).ravel()
            if sc.size != a_elems:                   # never silently pad or truncate
                raise SystemExit(f"{name} returned {sc.size} scores for {a_elems} elements "
                                 f"(graph {gi})")
            methods[name] = sc; queries[name] = n_queries
            times[name] = time.perf_counter() - t0

        run("Random", lambda: random_explainer(g, target=("nodes" if level == "node" else "edges")), 0)
        run("Degree", lambda: degree_explainer(g, target=("nodes" if level == "node" else "edges")), 0)
        run("Betweenness", lambda: betweenness_explainer(g, target=("nodes" if level == "node" else "edges")), 0)

        try:
            if ONLY is not None and "Occlusion" not in ONLY:
                raise LookupError("skipped")
            occ = compute_occlusion_stats(model, g, trials=a.flip_trials, mode=level)
        except LookupError:                     # excluded by --only
            occ = None
        except torch.cuda.OutOfMemoryError as e:
            occ = None
            _oom("Occlusion", e)
        dp = occ["delta_p"] if occ is not None else None
        if dp is not None and level == "edge" and dp.shape[0] == 2 * len(und):     # directed -> undirected
            m_ = {}
            ei = g.edge_index.cpu().numpy()
            for k in range(ei.shape[1]):
                key = (min(int(ei[0, k]), int(ei[1, k])), max(int(ei[0, k]), int(ei[1, k])))
                m_[key] = max(m_.get(key, 0.0), float(dp[k]))
            dp = np.array([m_[e] for e in und])
        if dp is not None:
            run("Occlusion", lambda: dp, a_elems * a.flip_trials)

        for tag, ns in (("KernelSHAP-matched", qg_budget), ("KernelSHAP-cheap", a.perturbations)):
            ks = KernelSHAPExplainer(model, n_samples=ns, seed=a.seed + gi)
            run(tag, lambda ks=ks: (ks.explain_nodes(g, device) if level == "node"
                                    else ks.explain_edges(g, device)), ns + 2)

        for tag, reg in (("StGraphLIME (L1)", "l1"), ("StGraphLIME (Group)", "group")):
            st = StGraphLIME(model, regularization=reg,
                             lam=HP["st_l1"] if reg == "l1" else HP["st_group"],
                             perturbation_type=PT)
            run(tag, lambda st=st: (st.explain_nodes(g, device, num_samples=a.perturbations, num_remove=nr)
                                    if level == "node" else
                                    st.explain_edges(g, device, num_samples=a.perturbations, num_remove=nr)),
                a.perturbations)

        for tag, st_type, lam in (("QGLIME (Logistic)", "logistic", None),
                                  ("QGLIME (HSIC-L1)", "hsic_l1", HP["qg_l1"]),
                                  ("QGLIME (HSIC-Group)", "hsic_group", HP["qg_group"])):
            kw = {"lam": lam} if lam is not None else {}
            q = QLIMEExplainer(model=model, surrogate_type=st_type,
                               perturbation_type=PT,
                               n_surrogates=a.surrogates, confidence_level=0.9, **kw)
            def _f(q=q):
                r = (q.explain_nodes(g, device, num_samples=a.perturbations, num_remove=nr)
                     if level == "node" else
                     q.explain_edges(g, device, num_samples=a.perturbations, num_remove=nr))
                _f.individual = np.asarray(r["individual_scores"], dtype=float)
                return r["mean_scores"]
            run(tag, _f, qg_budget)
            methods[tag + "__individual"] = getattr(_f, "individual", None)

        # ---- Q-LIME: locality-weighted ridge on the measured output, one surrogate
        ql = {}
        def _ql():
            r = qlime_explain(model, g, device, level, num_samples=a.perturbations,
                              num_remove=nr, seed=a.seed + gi,
                              independent=(PT == PerturbationType.INDEPENDENT))
            ql.update(r)
            return r["scores"]
        run("Q-LIME", _ql, a.perturbations)

        # ---- Q-LIME (ensemble): Q-LIME as published, an ensemble of B independent
        # Q-LIME surrogates, each on its own perturbations and its own shot-sampled
        # outputs (budget B*m, matched to QGraphLIME). Attribution = mean |coef|; the
        # per-surrogate scores give TIP / IQR / Consensus exactly as for QGraphLIME.
        def _qle():
            S = [qlime_explain(model, g, device, level, num_samples=a.perturbations,
                               num_remove=nr, seed=a.seed * 100000 + gi * 1000 + b + 1,
                               independent=(PT == PerturbationType.INDEPENDENT))["scores"]
                 for b in range(a.surrogates)]
            _qle.individual = np.asarray(S, dtype=float)
            return _qle.individual.mean(axis=0)
        run("Q-LIME (ensemble)", _qle, qg_budget)
        if "Q-LIME (ensemble)" in methods:
            methods["Q-LIME (ensemble)__individual"] = _qle.individual

        # ---- gradient family, through the verified continuous edge relaxation.
        # These attribute to EDGES; for node-level cases the node score is derived
        # from the incident edges and is labelled as derived.
        grad_cost, grad_edge_scores = {}, {}
        for tag, fn in (("GNNExplainer", lambda: gnnexplainer(model, g, epochs=a.gnn_epochs,
                                                              seed=a.seed + gi)),
                        ("Saliency", lambda: saliency(model, g)),
                        ("IntegratedGradients", lambda: integrated_gradients(model, g,
                                                                             steps=a.ig_steps))):
            if ONLY is not None and tag not in ONLY:
                continue
            try:
                res = fn()
            except torch.cuda.OutOfMemoryError as e:
                _oom(tag, e)
                continue
            grad_cost[tag] = {k: v for k, v in res.items() if k != "scores"}
            sc = np.asarray(res["scores"], dtype=float)
            grad_edge_scores[tag] = sc.tolist()          # keep the raw edge attributions
            if level == "node":
                # the paper's edge->node convention (edge/chord/utils.edge_score2node_score):
                # a node's score is the MAX over its incident edges -- not the sum, which
                # would largely re-express node degree
                ns = np.zeros(n)
                for s_, (u_, v_) in zip(sc, und):
                    ns[u_] = max(ns[u_], s_); ns[v_] = max(ns[v_], s_)
                sc = ns
            t0 = time.perf_counter()
            methods[tag] = sc
            queries[tag] = int(res["queries_simulated"])
            times[tag] = time.perf_counter() - t0

        # Canonical edge order. Most explainers enumerate undirected edges via
        # expl_edge.undirected_edge_pairs (edge_index column order); the ground truth
        # and the gradient/occlusion scores use sorted (u, v) order. Put every
        # method into sorted order here, so no method is scored against the wrong
        # edge (see fix_edge_order.py: 3/10 Case-4 graphs were affected).
        if level == "edge":
            from expl_edge import undirected_edge_pairs as _uep
            _fr, _to = _uep(g.edge_index)
            _hp = [tuple(sorted((int(x), int(y)))) for x, y in zip(_fr.tolist(), _to.tolist())]
            _pos = [_hp.index(tuple(e)) for e in und]
            if _pos != list(range(len(_pos))):
                for _m in ("Degree", "Betweenness", "KernelSHAP-matched", "KernelSHAP-cheap",
                           "StGraphLIME (L1)", "StGraphLIME (Group)", "QGLIME (Logistic)",
                           "QGLIME (HSIC-L1)", "QGLIME (HSIC-Group)", "Q-LIME",
                           "Q-LIME (ensemble)"):
                    if _m in methods:
                        methods[_m] = np.asarray(methods[_m])[_pos]
                    _k = _m + "__individual"
                    if methods.get(_k) is not None:
                        methods[_k] = np.asarray(methods[_k])[:, _pos]

        rec = {"graph_index": gi, "orig_graph_idx": getattr(g, "orig_graph_idx", None), "n_nodes": n, "n_edges": len(und), "level": level,
               "gradient_cost": grad_cost, "qlime_detail": ql.get("detail"),
               "gradient_edge_scores": grad_edge_scores,
               "node_from_edge_rule": "max over incident edges (paper's edge_score2node_score)",
               "derived_node_scores_from_edges": bool(level == "node"),
               "targets": list(getattr(g, "targets", [])), "target_indices": tgt,
               "p_base": p_base, "edges": und,
               "scores": {k: v.tolist() for k, v in methods.items() if not k.endswith("__individual")},
               "individual_scores": {k.replace("__individual", ""): (v.tolist() if v is not None else None)
                                     for k, v in methods.items() if k.endswith("__individual")},
               "queries": queries, "seconds": times, "failed_methods": failed,
               "metrics": {k: gt_metrics(v, tgt, a_elems)
                           for k, v in methods.items() if not k.endswith("__individual")}}
        rows.append(rec)
        best = sorted(((v.get("auc") if v.get("auc") is not None else 0.0, k)
                       for k, v in rec["metrics"].items()), reverse=True)[:3]
        print(f"  graph {gi+1}/{len(graphs)} (n={n}, |E|={len(und)}, targets={tgt}): "
              f"top3 by GT-AUC {[(k, round(s,2)) for s,k in best]}", flush=True)

        out = Path("results"); out.mkdir(exist_ok=True)
        payload = {"case": a.case, "level": level, "model": str(model_path),
                   "qgnn": a.qgnn, "seed": a.seed, "graph_seed": a.graph_seed,
                   "hyperparameters": HP, "hp_source": "uniform" if a.uniform_hp else "original paper drivers",
                   "model_info": extra if isinstance(extra, dict) else None,
                   "config": vars(a), "perturbation": a.perturbation,
                   "graph_source": "original runs' saved graphs" if a.exact else "paper generators",
                   "num_remove": nr, "qglime_query_budget": qg_budget,
                   "relaxation_check": relax_check,
                   "timestamp": datetime.now().isoformat(timespec="seconds"), "graphs": rows}
        (out / f"baselines_{a.case}{suffix}.json").write_text(json.dumps(payload, indent=2))
    print(f"saved results/baselines_{a.case}{suffix}.json")


if __name__ == "__main__":
    main()
