"""
The paper's explanation metrics, computed from saved explanation runs.

Definitions follow sections/5_methods.tex exactly:
  One@k   fraction of graphs with at least one target node in the top-k
  All@k   fraction of graphs with every target node in the top-k
          (the paper's Both@k for two targets)
  Fid+ / Fid-, Sparsity   as computed by the explanation run (predicted-class
          fidelity, see old_layout.predicted_class_fidelity)
  Cons    per target, fraction of surrogates ranking it in their top-k, averaged
          over targets (node/explainers.py compute_confidence_metrics, k = 3);
          for targets larger than 3 nodes k = |T|, since a top-3 list can hold at
          most 3 of them
  RI      mean ensemble score of target nodes / mean of non-target nodes
Each value is mean +/- std over explained graphs (seeds pooled), as in the
paper's tables.

Edge-level scores are converted to node importance first (utils.edge_score2node_score),
as the paper does for its edge cases, and evaluated against the node targets.

k values: the paper uses One@1, One@3 (single target) and Both@2, Both@6,
One@2, One@6 (two targets). With |T| target nodes these are One@1, One@3,
All@|T|, All@3|T|, One@|T|, One@3|T|; a k larger than the graph is capped
at the graph size and flagged, since it is then trivially satisfied.

Usage:
    python paper_metrics.py --runs results/bz14arom_eqgc_s46/explanations ... \
        --levels node feature edge --name benzene
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

from old_layout import method_clean, method_lower
from utils import edge_score2node_score

METHODS = ["Random", "Occlusion (flip)", "StGraphLIME (L1)", "StGraphLIME (Group)",
           "QGLIME (Logistic)", "QGLIME (HSIC-L1)", "QGLIME (HSIC-Group)"]


def _graph(rec):
    und = [tuple(b) for b in rec["bond_list"]]
    ei = torch.tensor([[u for u, v in und] + [v for u, v in und],
                       [v for u, v in und] + [u for u, v in und]], dtype=torch.long)
    return Data(x=torch.zeros(rec["n_nodes"], 1), edge_index=ei)


def _to_node(rec, scores):
    """Edge scores (explainer order: u<v, edge_index order) -> node scores."""
    g = _graph(rec)
    directed = np.zeros(g.edge_index.size(1))
    n_und = len(rec["bond_list"])
    directed[:n_und] = scores
    directed[n_und:] = scores
    return np.asarray(edge_score2node_score(g, directed), dtype=float)


def _topk(scores, k):
    return set(np.argsort(-np.asarray(scores, float), kind="stable")[:k].tolist())


def graph_metrics(scores, targets, n, individual=None):
    T = set(int(t) for t in targets)
    t = len(T)
    out = {}
    for name, k in (("One@1", 1), ("One@3", 3), (f"All@|T|", t), (f"All@3|T|", 3 * t),
                    ("One@|T|", t), ("One@3|T|", 3 * t)):
        kk = min(k, n)
        top = _topk(scores, kk)
        out[name] = float(len(top & T) == t) if name.startswith("All") else float(len(top & T) > 0)
        out[name + "_capped"] = k > n
    mean = np.asarray(scores, float)
    non = [i for i in range(n) if i not in T]
    out["RI"] = float(np.mean(mean[list(T)]) / (np.mean(mean[non]) + 1e-10)) if non else np.nan
    if individual is not None and len(individual) > 1:
        kc = 3 if t <= 3 else t
        out["Cons"] = float(np.mean([np.mean([v in _topk(row, min(kc, n)) for row in individual])
                                     for v in T]))
    else:
        out["Cons"] = np.nan
    return out


def uncertainty_on_targets(root, level, rec) -> dict:
    """The paper's per-element uncertainty metrics (section 4: TIP@1, TIP@3, IQR,
    flip probability), averaged over this graph's ground-truth elements.

    Read from the per-graph SII files the run already writes
    (`case_<case>_graph_<id>_<Method>_sii.json`). Targets are the ground-truth
    nodes, or -- at edge level -- the ground-truth edges' positions in the
    explainer's undirected order. Single-surrogate methods have no ensemble, so
    they stay NaN.
    """
    out = {k: np.nan for k in ("TIP@1", "TIP@3", "IQR", "FlipProb")}
    hits = sorted((root / level / "metrics").glob(
        f"*_graph_{rec['graph']}_{method_clean(rec['method'])}_sii.json"))
    if not hits:
        return out
    d = json.loads(hits[0].read_text())
    if level == "edge":
        pos = {tuple(b): i for i, b in enumerate(map(tuple, rec["bond_list"]))}
        tgt = [pos[tuple(e)] for e in map(tuple, rec["motif_edges"]) if tuple(e) in pos]
    else:
        tgt = [int(v) for v in rec["motif_nodes"]]
    for key, col in (("TIP_1", "TIP@1"), ("TIP_3", "TIP@3"), ("IQR", "IQR"), ("FP", "FlipProb")):
        arr = d.get(f"{key}_{level}") or d.get(f"{key}_node") or d.get(f"{key}_edge")
        if arr is None:
            continue
        arr = np.asarray(arr, dtype=float)
        sel = [t for t in tgt if t < arr.size]
        if sel:
            out[col] = float(np.mean(arr[sel]))
    return out


def collect(run_roots, level):
    rows = defaultdict(list)
    for root in map(Path, run_roots):
        recs = []
        for rf in sorted(root.glob("slices/*/records.json")):
            recs += [r for r in json.loads(rf.read_text())
                     if "error" not in r and r.get("level") == level]
        for r in recs:
            scores = np.asarray(r["scores"], float)
            indiv = None
            f = root / level / "metrics" / f"explanation_data_{method_lower(r['method'])}_graph_{r['graph']}.json"
            if f.exists():
                ind = json.loads(f.read_text()).get("individual_scores")
                if ind is not None and len(ind) > 1:
                    indiv = np.asarray(ind, float)
            n = r["n_nodes"]
            if level == "edge":
                scores = _to_node(r, scores)
                if indiv is not None:
                    indiv = np.stack([_to_node(r, row) for row in indiv])
            m = graph_metrics(scores, r["motif_nodes"], n, indiv)
            m.update(uncertainty_on_targets(root, level, r))
            m.update({"Fid+": r["fidelity_plus"], "Fid-": r["fidelity_minus"], "Sparsity": r["sparsity"],
                      "GT-AUC": r.get("auc") if r.get("auc") is not None else np.nan,
                      "run": str(root), "graph": r["graph"], "T": len(r["motif_nodes"])})
            rows[r["method"]].append(m)
    return rows


COLS = ["One@1", "One@3", "All@|T|", "One@|T|", "All@3|T|", "Fid+", "Fid-", "Sparsity", "Cons", "RI",
        "TIP@1", "TIP@3", "IQR", "FlipProb", "GT-AUC"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--levels", nargs="+", default=["node", "feature", "edge"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default="results/paper_metrics")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for lv in a.levels:
        rows = collect(a.runs, lv)
        if not rows:
            continue
        n = len(rows.get("Random", next(iter(rows.values()))))
        Ts = sorted({m["T"] for v in rows.values() for m in v})
        capped = any(m["All@3|T|_capped"] for v in rows.values() for m in v)
        md = [f"### {a.name} - {lv} level  (n = {n} explained graphs, seeds pooled; |T| in {Ts})",
              "", "| method | " + " | ".join(COLS) + " |", "|---|" + "---|" * len(COLS)]
        tex = [r"\begin{tabular}{l" + "c" * len(COLS) + "}", r"\toprule",
               "Method & " + " & ".join(c.replace("|T|", r"$|T|$").replace("@", "@") for c in COLS) + r" \\",
               r"\midrule"]
        csv = ["method," + ",".join(f"{c}_mean,{c}_std" for c in COLS)]
        for meth in METHODS:
            if meth not in rows:
                continue
            ms = rows[meth]
            vals = {c: np.array([m[c] for m in ms], float) for c in COLS}
            cell = lambda v: "n/a" if np.all(np.isnan(v)) else f"{np.nanmean(v):.2f} ± {np.nanstd(v):.2f}"
            md.append(f"| {meth} | " + " | ".join(cell(vals[c]) for c in COLS) + " |")
            tex.append(meth + " & " + " & ".join(
                "--" if np.all(np.isnan(vals[c])) else f"${np.nanmean(vals[c]):.2f} \\pm {np.nanstd(vals[c]):.2f}$"
                for c in COLS) + r" \\")
            csv.append(meth + "," + ",".join(f"{np.nanmean(vals[c]):.4f},{np.nanstd(vals[c]):.4f}" for c in COLS))
        tex += [r"\bottomrule", r"\end{tabular}"]
        if capped:
            md.append("\n_All@3|T| is capped at the graph size for some graphs (3|T| > n) and is then trivially 1._")
        md.append("_Cons: k = 3 for |T| <= 3 (as in the original code), else k = |T|. Cons is n/a for single-surrogate methods._")
        (out / f"{a.name}_{lv}.md").write_text("\n".join(md) + "\n")
        (out / f"{a.name}_{lv}.tex").write_text("\n".join(tex) + "\n")
        (out / f"{a.name}_{lv}.csv").write_text("\n".join(csv) + "\n")
        print("\n".join(md)); print()


if __name__ == "__main__":
    main()
