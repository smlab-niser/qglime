"""
Explanations from hardware vs ideal simulation, on identical perturbations.

Phase B of run_hw_eqgc.py evaluated ONE perturbation set twice: on the QPU and
on a noiseless simulator with the same shot count. This script fits the same
surrogates to both sets of predictions, so every difference in the resulting
explanation is caused by device error, not by different samples.

Surrogates (the paper's, with the reduced budget the Open plan allows):
  QGLIME (HSIC-L1 / HSIC-Group / Logistic): mean over S surrogates, each fitted
      to its own block of M perturbations
  StGraphLIME (L1 / Group):                 a single surrogate on the first block
  Occlusion:                                |p(original) - p(element removed)|

Metrics against the case's ground truth (hub node / bridge edge): One@1, One@3,
All@|T| and ROC-AUC, for hardware and for simulation, plus the rank correlation
between the two score vectors.

Run in the qgxai environment (needs cvxpy/sklearn; no qiskit required):
    python analyze_hw_explanations.py results/hw_case1_B_*.json
"""

import glob
import json
import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parent.parent
for _p in (SCRIPTS / "real",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import hsic as H                                    # noqa: E402
from explainers import _create_node_groups          # noqa: E402
from explain_real import roc_auc                    # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
import torch                                        # noqa: E402


def fit_scores(F: np.ndarray, y: np.ndarray, groups, l1_lam=1e-6, group_lam=1e-2) -> dict:
    """All surrogates for one presence matrix F and one prediction vector y."""
    Xl = [F[:, i].reshape(-1, 1) for i in range(F.shape[1])]
    out = {}
    try:
        out["HSIC-L1"] = np.nan_to_num(np.asarray(H.HSICLasso(lam=l1_lam).fit(Xl, y, kernel_type="delta"), float))
    except Exception as e:
        out["HSIC-L1"] = np.zeros(F.shape[1]); out["HSIC-L1_error"] = f"{type(e).__name__}"
    try:
        out["HSIC-Group"] = np.nan_to_num(np.asarray(
            H.HSICGroupLasso(lam=group_lam, groups=groups).fit(Xl, y, kernel_type="delta"), float))
    except Exception as e:
        out["HSIC-Group"] = np.zeros(F.shape[1]); out["HSIC-Group_error"] = f"{type(e).__name__}"
    yb = (y > 0.5).astype(int)
    out["Logistic"] = (np.abs(LogisticRegression(C=1e5, max_iter=1000).fit(F, yb).coef_[0])
                       if len(np.unique(yb)) == 2 else np.zeros(F.shape[1]))
    return out


def ensemble_metrics(per_block_scores, mean_scores, targets, n_items, occl_flips=None) -> dict:
    """The paper's uncertainty/consensus metrics, from the S surrogate blocks.

    Cons  fraction of surrogates ranking each target in their top-k (k = 3 for
          |T| <= 3, as in node/explainers.py), averaged over targets
    TIP@1 / TIP@3  top-k inclusion probability of the targets across surrogates
    IQR   interquartile range of the target scores across surrogates
    RI    mean target score / mean non-target score
    FlipProb  fraction of single-element removals that flip the predicted label
          (from the occlusion circuits, so it costs no extra QPU time)
    With only S=3 surrogates (the QPU budget) TIP/IQR/Cons are coarse: they can
    take only the values 0, 1/3, 2/3, 1. Reported as measured.
    """
    T = [int(t) for t in targets]
    if not T:
        return {}
    A = np.asarray(per_block_scores, float)          # [S, n_items]
    out = {"n_surrogates": int(A.shape[0])}
    for k, key in ((1, "TIP@1"), (3, "TIP@3")):
        inc = [np.mean([int(t in set(np.argsort(-row, kind="stable")[:min(k, n_items)].tolist()))
                        for row in A]) for t in T]
        out[key] = float(np.mean(inc))
    out["Cons"] = out["TIP@3"] if len(T) <= 3 else float(np.mean(
        [np.mean([int(t in set(np.argsort(-row, kind="stable")[:len(T)].tolist())) for row in A]) for t in T]))
    q75, q25 = np.percentile(A[:, T], 75, axis=0), np.percentile(A[:, T], 25, axis=0)
    out["IQR"] = float(np.mean(q75 - q25))
    m = np.asarray(mean_scores, float)
    non = [i for i in range(n_items) if i not in T]
    out["RI"] = float(np.mean(m[T]) / (np.mean(m[non]) + 1e-10)) if non else float("nan")
    tau = 0.1 * (float(m.max()) if m.size else 0.0)
    out["Sparsity"] = float(1.0 - (m >= tau).sum() / float(n_items))
    if occl_flips is not None:
        out["FlipProb"] = float(np.mean([occl_flips[t] for t in T]))
    return out


def gt_metrics(scores: np.ndarray, targets, n_items: int) -> dict:
    T = set(int(t) for t in targets)
    if not T:
        return {}
    order = np.argsort(-np.asarray(scores, float), kind="stable")
    top = lambda k: set(order[:min(k, n_items)].tolist())
    return {
        "One@1": float(len(top(1) & T) > 0),
        "One@3": float(len(top(3) & T) > 0),
        f"All@|T|": float(len(top(len(T)) & T) == len(T)),
        "GT-AUC": roc_auc(np.asarray(scores, float), sorted(T), n_items),
    }


def analyse(path: Path) -> dict:
    d = json.loads(path.read_text())
    level, case = d["level"], d["case"]
    S, M = d["budget"]["surrogates"], d["budget"]["perturbations"]
    g = d["explained_graph"]
    n_nodes, edges = g["n_nodes"], [tuple(e) for e in g["edges"]]
    n_items = n_nodes if level == "node" else len(edges)
    masks = np.array(d["masks"]["perturbation_rows"])
    occl = np.array(d["masks"]["occlusion_rows"])
    rec = d["records"]

    # record order: [original] + perturbations + occlusion rows
    p = {src: np.array([float(torch.sigmoid(torch.tensor(r[f"logit_{src}"]))) for r in rec])
         for src in ("hw", "sim_shots")}
    ei = torch.tensor([[a for a, b in edges] + [b for a, b in edges],
                       [b for a, b in edges] + [a for a, b in edges]], dtype=torch.long)
    groups = _create_node_groups(n_nodes, ei) if level == "node" else None
    if groups is None:      # edge level: group by shared endpoint, as the edge explainer does
        groups = [[j for j, e2 in enumerate(edges) if set(e2) & set(e1)] for e1 in edges]

    targets = g["targets"]
    if level == "edge" and len(targets) == 2:
        tgt_idx = [i for i, e in enumerate(edges) if set(e) == set(targets)]
    else:
        tgt_idx = [int(t) for t in targets]

    out = {"case": case, "level": level, "backend": d["backend"], "shots": d["shots"],
           "qpu_seconds": d["qpu_seconds_charged"], "job_ids": d["job_ids"],
           "budget": d["budget"], "graph": g, "target_indices": tgt_idx,
           "n_items": n_items, "methods": {}}

    for src in ("hw", "sim_shots"):   # tgt_idx computed above
        y_all = p[src]
        y_pert = y_all[1:1 + len(masks)]
        y_occl = y_all[1 + len(masks):]
        # QGLIME: mean over S surrogate blocks; StGraphLIME: the first block only
        blocks = [(masks[i * M:(i + 1) * M], y_pert[i * M:(i + 1) * M]) for i in range(S)]
        per_block = [fit_scores(F, y, groups) for F, y in blocks]
        # label flips under single-element removal (occlusion circuits, no extra QPU time)
        base_label = int(y_all[0] > 0.5)
        occl_flips = [int(int(v > 0.5) != base_label) for v in y_occl]
        for key in ("HSIC-L1", "HSIC-Group", "Logistic"):
            qg = np.mean([b[key] for b in per_block], axis=0)
            m = out["methods"].setdefault(f"QGLIME ({key})", {})
            m[src] = qg.tolist()
            m[f"per_surrogate_{src}"] = [b[key].tolist() for b in per_block]
            m[f"ensemble_{src}"] = ensemble_metrics([b[key] for b in per_block], qg, tgt_idx,
                                                    n_items, occl_flips)
            if key in ("HSIC-L1", "HSIC-Group"):
                st = out["methods"].setdefault(f"StGraphLIME ({key.split('-')[1]})", {})
                st[src] = per_block[0][key].tolist()
                st[f"ensemble_{src}"] = ensemble_metrics([per_block[0][key]], per_block[0][key],
                                                         tgt_idx, n_items, occl_flips)
        occl_scores = np.abs(y_all[0] - y_occl)
        om = out["methods"].setdefault("Occlusion", {})
        om[src] = occl_scores.tolist()
        om[f"ensemble_{src}"] = ensemble_metrics([occl_scores], occl_scores, tgt_idx,
                                                 n_items, occl_flips)
        out[f"predicted_label_{src}"] = base_label
        out[f"occlusion_flips_{src}"] = occl_flips

    for name, sc in out["methods"].items():
        hw, sim = np.array(sc["hw"]), np.array(sc["sim_shots"])
        sc["metrics_hw"] = gt_metrics(hw, tgt_idx, n_items)
        sc["metrics_sim"] = gt_metrics(sim, tgt_idx, n_items)
        if np.std(hw) > 0 and np.std(sim) > 0:
            from scipy.stats import spearmanr
            sc["spearman_hw_vs_sim"] = float(spearmanr(hw, sim).correlation)
        else:
            sc["spearman_hw_vs_sim"] = float("nan")
    return out


def main():
    paths = [Path(p) for a in (sys.argv[1:] or ["results/hw_*_B_*.json"]) for p in sorted(glob.glob(a))]
    allout = {}
    for path in paths:
        r = analyse(path)
        allout[f"{r['case']}"] = r
        print(f"\n=== {r['case']} ({r['level']} level, {r['backend']}, {r['qpu_seconds']}s QPU, "
              f"{r['budget']['surrogates']}x{r['budget']['perturbations']} budget)")
        print(f"    graph: {r['graph']['n_nodes']} nodes, targets {r['target_indices']} of {r['n_items']} {r['level']}s")
        print(f"    {'method':22s} {'One@1':>12s} {'GT-AUC':>14s} {'rank corr':>10s}")
        for name, sc in r["methods"].items():
            mh, ms = sc["metrics_hw"], sc["metrics_sim"]
            print(f"    {name:22s} {mh.get('One@1', float('nan')):5.0f} /{ms.get('One@1', float('nan')):5.0f}"
                  f"   {mh.get('GT-AUC', float('nan')):6.3f} /{ms.get('GT-AUC', float('nan')):6.3f}"
                  f"   {sc['spearman_hw_vs_sim']:9.3f}")
        print("    (hardware / ideal-simulation, same perturbations)")
    out = Path("results/hw_explanations_summary.json")
    out.write_text(json.dumps(allout, indent=2))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
