"""
Recompute every paper metric for Cases 1-4 from the saved per-graph scores through a
single pipeline, with each formula written out.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

SCRIPTS = Path(__file__).resolve().parent.parent
for _p in (SCRIPTS / "node", SCRIPTS / "real", SCRIPTS / "hw", SCRIPTS / "baselines"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eqgc_qiskit import load_published_model                      # noqa: E402
from expl_node import extract_subgraph                            # noqa: E402
from run_baselines_cases import MODELS, LEVEL                     # noqa: E402

BL = SCRIPTS / "baselines" / "results"
OUT = Path(__file__).resolve().parent / "results"


# --------------------------------------------------------------------- helpers
def rebuild_graph(rec, device):
    """The exact graph the scores were computed on.

    The saved record carries the undirected edge list and the node count. The
    published models have init_u3=False and are feature-blind (verified: random
    features change the output by exactly 0.0), so x = ones(n,1) reproduces the
    original input exactly.
    """
    und = [tuple(e) for e in rec["edges"]]
    src = [u for u, v in und] + [v for u, v in und]
    dst = [v for u, v in und] + [u for u, v in und]
    return Data(x=torch.ones(rec["n_nodes"], 1, device=device),
                edge_index=torch.tensor([src, dst], dtype=torch.long, device=device))


def p_of(model, g):
    with torch.no_grad():
        return float(torch.sigmoid(model(g, sample_in_eval=False).squeeze()))


def fidelity_node(model, g, scores, k):
    n = int(g.x.size(0))
    k = max(1, min(int(k), n))
    keep = np.sort(np.argsort(np.asarray(scores, float))[-k:])
    rem = np.sort(np.setdiff1d(np.arange(n), keep))
    p_base = p_of(model, g)
    nodes, ei = extract_subgraph(keep, g.edge_index)
    p_keep = p_of(model, Data(x=g.x[nodes], edge_index=ei))
    if rem.size == 0:
        p_remove = p_base
    else:
        nodes, ei = extract_subgraph(rem, g.edge_index)
        p_remove = p_of(model, Data(x=g.x[nodes], edge_index=ei))
    return p_base, p_keep, p_remove


def fidelity_edge(model, g, scores, k, und):
    """Edge level: every node is kept, only edges are dropped."""
    a = len(und)
    k = max(1, min(int(k), a))
    top = set(np.argsort(np.asarray(scores, float))[-k:].tolist())
    ei = g.edge_index.cpu().numpy()
    pos = {}
    for c in range(ei.shape[1]):
        key = (min(int(ei[0, c]), int(ei[1, c])), max(int(ei[0, c]), int(ei[1, c])))
        pos.setdefault(key, []).append(c)
    keep_cols, rem_cols = [], []
    for i, e in enumerate(und):
        (keep_cols if i in top else rem_cols).extend(pos.get(tuple(e), []))
    p_base = p_of(model, g)
    p_keep = p_of(model, Data(x=g.x.clone(), edge_index=g.edge_index[:, keep_cols]))
    p_remove = (p_base if not rem_cols else
                p_of(model, Data(x=g.x.clone(), edge_index=g.edge_index[:, rem_cols])))
    return p_base, p_keep, p_remove


def flip_prob(model, g, level, targets, und, trials):
    """Fraction of trials in which deleting an element flips the predicted label.

    The paper averages this over the GROUND-TRUTH elements, which makes it a
    property of the model and the task and identical for every explainer -- it
    shows the target elements are causally necessary, not that a given method
    found them. It is therefore also computed on each explainer's own top-k,
    where it does separate the methods.
    """
    base = p_of(model, g) > 0.5
    out = []
    for t in targets:
        if level == "node":
            keep = np.array([i for i in range(int(g.x.size(0))) if i != t])
            nodes, ei = extract_subgraph(keep, g.edge_index)
            gp = Data(x=g.x[nodes], edge_index=ei)
        else:
            e = tuple(und[t])
            ei = g.edge_index.cpu().numpy()
            cols = [c for c in range(ei.shape[1])
                    if (min(int(ei[0, c]), int(ei[1, c])), max(int(ei[0, c]), int(ei[1, c]))) != e]
            gp = Data(x=g.x.clone(), edge_index=g.edge_index[:, cols])
        hits = 0
        for _ in range(trials):
            with torch.no_grad():
                p = float(torch.sigmoid(model(gp, sample_in_eval=True).squeeze()))
            hits += int((p > 0.5) != base)
        out.append(hits / trials)
    return float(np.mean(out)) if out else np.nan


def topk(scores, k):
    return set(np.argsort(-np.asarray(scores, float), kind="stable")[:k].tolist())


def accuracy_metrics(scores, tgt, a):
    T = set(int(t) for t in tgt)
    t = len(T)
    out = {}
    for name, k, need_all in (("One@1", 1, False), ("One@3", 3, False),
                              ("All@|T|", t, True), ("One@|T|", t, False),
                              ("All@3|T|", 3 * t, True)):
        top = topk(scores, min(k, a))
        out[name] = float(len(top & T) == t) if need_all else float(len(top & T) > 0)
    sc = np.asarray(scores, float)
    non = [i for i in range(a) if i not in T]
    out["RI"] = float(sc[list(T)].mean() / (sc[non].mean() + 1e-10)) if non else np.nan
    return out


def ensemble_metrics(individual, tgt, a):
    """Cons, TIP@1, TIP@3 and IQR on the ground-truth elements."""
    out = {k: np.nan for k in ("Cons", "TIP@1", "TIP@3", "IQR")}
    if individual is None:
        return out
    A = np.asarray(individual, float)
    if A.ndim != 2 or A.shape[0] < 2:
        return out
    T = [int(t) for t in tgt]
    kc = 3 if len(T) <= 3 else len(T)
    tops = [topk(row, min(kc, a)) for row in A]
    out["Cons"] = float(np.mean([np.mean([v in s for s in tops]) for v in T]))
    for k, col in ((1, "TIP@1"), (3, "TIP@3")):
        ts = [topk(row, min(k, a)) for row in A]
        out[col] = float(np.mean([np.mean([v in s for s in ts]) for v in T]))
    out["IQR"] = float(np.mean([np.percentile(A[:, v], 75) - np.percentile(A[:, v], 25)
                                for v in T]))
    return out


METRIC_ORDER = ["One@1", "One@3", "All@|T|", "One@|T|", "All@3|T|",
                "Fid+", "Fid-", "Sparsity", "Cons", "RI", "TIP@1", "TIP@3", "IQR",
                "FlipProb(GT)", "FlipProb(top-k)"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=list(MODELS))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--trials", type=int, default=20, help="flip-probability trials")
    ap.add_argument("--shots", type=int, default=2000)
    ap.add_argument("--tag", default="", help="read baselines_<case>_<tag>.json")
    a = ap.parse_args()
    cases = list(MODELS) if a.all else [a.case]
    OUT.mkdir(exist_ok=True)
    device = torch.device(a.device)

    for case in cases:
        sfx = f"_{a.tag}" if a.tag else ""
        fp = BL / f"baselines_{case}{sfx}.json"
        if not fp.exists():
            print(f"{case}: {fp.name} not written yet, skipping"); continue
        d = json.loads(fp.read_text())
        level = LEVEL[case]
        model, _ = load_published_model(MODELS[case], device)
        if bool(getattr(model, "init_u3", False)):
            raise SystemExit(f"{case}: model has init_u3=True and DOES use node features; "
                             "rebuild_graph()'s ones(n,1) would not reproduce the input.")
        model.device = device; model.quantum_circuit.device = device
        model.aggregator.device = device; model.to(device).eval()
        model.quantum_shots = a.shots

        per_method = {}
        for gi, rec in enumerate(d["graphs"]):
            g = rebuild_graph(rec, device)
            und = [tuple(e) for e in rec["edges"]]
            a_elems = rec["n_nodes"] if level == "node" else len(und)
            tgt = rec["target_indices"]
            k = max(1, len(tgt))
            fp_val = flip_prob(model, g, level, tgt, und, a.trials)
            for meth, sc in rec["scores"].items():
                m = accuracy_metrics(sc, tgt, a_elems)
                m.update(ensemble_metrics(rec["individual_scores"].get(meth), tgt, a_elems))
                if level == "node":
                    pb, pk, pr = fidelity_node(model, g, sc, k)
                else:
                    pb, pk, pr = fidelity_edge(model, g, sc, k, und)
                m["Fid+"], m["Fid-"] = pb - pr, pb - pk
                s = np.asarray(sc, float)
                tau = 0.1 * (s.max() if s.size else 0.0)
                m["Sparsity"] = 1.0 - float((s >= tau).sum()) / a_elems
                m["FlipProb(GT)"] = fp_val
                m["FlipProb(top-k)"] = flip_prob(
                    model, g, level,
                    sorted(np.argsort(-np.asarray(sc, float), kind="stable")[:k].tolist()),
                    und, a.trials)
                m["_p_base"], m["_p_keep"], m["_p_remove"] = pb, pk, pr
                per_method.setdefault(meth, []).append(m)
            print(f"  {case} graph {gi+1}/{len(d['graphs'])} done", flush=True)

        n = len(d["graphs"])
        rows = []
        for meth, ms in per_method.items():
            r = {"method": meth, "queries": d["graphs"][0]["queries"][meth]}
            for k_ in METRIC_ORDER:
                v = np.array([x[k_] for x in ms], float)
                v = v[~np.isnan(v)]
                r[k_] = f"{v.mean():.3f} ± {v.std():.3f}" if v.size else "n/a"
                if k_ == "RI" and v.size:      # ratio of means: unbounded, heavy-tailed
                    r["RI (med)"] = f"{np.median(v):.3f}"
            rows.append(r)
        rows.sort(key=lambda r: -float(r["One@1"].split()[0]) if r["One@1"] != "n/a" else 0)

        hdr = ["method", "queries"] + METRIC_ORDER
        hdr.insert(hdr.index("RI") + 1, "RI (med)")
        # a literal '|' inside a cell (All@|T|) splits the row and misaligns the table
        esc = lambda x: str(x).replace("|", "\\|")
        L = [f"### {case} — {level} level (n = {n} explained graphs, "
             f"k = |T|, shots = {a.shots}, flip trials = {a.trials})", "",
             "| " + " | ".join(esc(h) for h in hdr) + " |", "|" + "---|" * len(hdr)]
        for r in rows:
            L.append("| " + " | ".join(esc(r.get(c, "")) for c in hdr) + " |")
        L += ["",
              "_Fid+ = p_base − p_remove (high is good); Fid− = p_base − p_keep (near 0 is good); "
              "both are differences of probabilities and so lie in [−1, 1]._",
              "_At node level keep/remove use the induced subgraph, at edge level only edges are "
              "dropped; node and edge Fid− are therefore not comparable._",
              "_Cons/TIP/IQR need an ensemble and are n/a for single-surrogate and "
              "query-free methods._",
              "_RI is a ratio of means, so it is unbounded and heavy-tailed when the "
              "off-target mean is near zero; the median is given beside it._",
              "_FlipProb(GT) is averaged over the ground-truth elements and is therefore "
              "identical for every explainer by construction — it measures the task, not "
              "the method. FlipProb(top-k) uses each explainer's own selection._"]
        (OUT / f"{case}{sfx}_recomputed.md").write_text("\n".join(L) + "\n")

        # LaTeX, for direct inclusion in the paper. Only the metrics the paper
        # actually prints go in the narrow table; the full set stays in the .md/.json.
        tex_cols = ["One@1", "One@3", "All@|T|", "Fid+", "Fid-", "Sparsity", "Cons", "RI (med)"]
        esc = {"One@1": "One@1", "One@3": "One@3", "All@|T|": "All@$|T|$",
               "Fid+": "Fid$+$", "Fid-": "Fid$-$", "Sparsity": "Sparsity",
               "Cons": "Cons.", "RI (med)": "R.I. (med)"}
        T = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{Case " + case[-1] + f": recomputed explanation metrics "
             f"($n={n}$ explained graphs, $B=25$ surrogates, $m=200$ perturbations, "
             f"$s={a.shots}$ shots, $k=|T|$). Values are mean $\\pm$ s.d. over graphs. "
             r"Fid$+ = p_{\mathrm{base}} - p_{\mathrm{remove}}$ (higher is better), "
             r"Fid$- = p_{\mathrm{base}} - p_{\mathrm{keep}}$ (nearer zero is better).}",
             r"\label{tab:" + case + "-recomputed}",
             r"\begin{tabular}{l r " + "c" * len(tex_cols) + "}", r"\toprule",
             "Method & Queries & " + " & ".join(esc[c] for c in tex_cols) + r" \\",
             r"\midrule"]
        for r in rows:
            cells = [str(r.get(c, "")).replace("±", r"$\pm$") for c in tex_cols]
            T.append(f"{r['method']} & {r['queries']:,} & " + " & ".join(cells) + r" \\")
        T += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        (OUT / f"{case}{sfx}_recomputed.tex").write_text("\n".join(T) + "\n")
        (OUT / f"{case}{sfx}_recomputed.json").write_text(json.dumps(
            {"case": case, "level": level, "n_graphs": n, "shots": a.shots,
             "flip_trials": a.trials, "model": str(MODELS[case]),
             "source": str(fp), "generated": datetime.now().isoformat(timespec="seconds"),
             "per_graph": {m: [{k: v for k, v in x.items()} for x in ms]
                           for m, ms in per_method.items()},
             "table": rows}, indent=2, default=float))
        print("\n".join(L))
        print(f"saved {OUT/f'{case}{sfx}_recomputed.md'}")


if __name__ == "__main__":
    main()
