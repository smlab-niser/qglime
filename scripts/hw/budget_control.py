"""
Control: is the Phase-B explanation failure caused by the DEVICE or by the
reduced perturbation budget the Open plan allows?

Same graphs, same code path, ideal simulator with the same 1024 shots, at:
  * the hardware-affordable budget (3 surrogates x 25 perturbations), and
  * the paper's budget (25 x 200).
If the paper's budget recovers the target and the small one does not, the Phase-B
failures are a budget effect, not a hardware effect.
"""
import json, sys
from pathlib import Path
import numpy as np, torch

SCRIPTS = Path(__file__).resolve().parent.parent
for p in (SCRIPTS / "node", SCRIPTS / "hw", SCRIPTS / "real"):
    sys.path.insert(0, str(p))
from eqgc_qiskit import load_published_model, counts_to_logit                 # noqa: E402
from run_hw_eqgc import (MODELS, LEVEL, test_graphs, undirected_edges,        # noqa: E402
                         independent_node_masks, independent_edge_masks,
                         subgraph_from_mask, simulate_counts)
from analyze_hw_explanations import fit_scores, gt_metrics                     # noqa: E402
from explainers import _create_node_groups                                     # noqa: E402

def run(case, S, M, shots=1024, seed=49):
    level = LEVEL[case]; k = 2 if level == "node" else 3
    model, _ = load_published_model(MODELS[case])
    g0 = test_graphs(case, 8, seed)[0]
    n0 = int(g0.x.size(0)); edges = undirected_edges(g0.edge_index)
    n_items = n0 if level == "node" else len(edges)
    rng = np.random.default_rng(seed)
    masks = (independent_node_masks(n0, k, S * M, rng) if level == "node"
             else independent_edge_masks(n_items, k, S * M, rng))
    ys = []
    for m in masks:
        gp, n = subgraph_from_mask(g0, m, level)
        ys.append(float(torch.sigmoid(torch.tensor(
            counts_to_logit(model, simulate_counts(model, gp, n, shots, seed), n)))))
    ys = np.array(ys)
    ei = torch.tensor([[a for a, b in edges] + [b for a, b in edges],
                       [b for a, b in edges] + [a for a, b in edges]], dtype=torch.long)
    groups = (_create_node_groups(n0, ei) if level == "node"
              else [[j for j, e2 in enumerate(edges) if set(e2) & set(e1)] for e1 in edges])
    tgt = list(getattr(g0, "targets", []))
    if level == "edge" and len(tgt) == 2:
        tgt = [i for i, e in enumerate(edges) if set(e) == set(tgt)]
    out = {}
    blocks = [(masks[i*M:(i+1)*M], ys[i*M:(i+1)*M]) for i in range(S)]
    per = [fit_scores(F, y, groups) for F, y in blocks]
    for key in ("HSIC-L1", "HSIC-Group", "Logistic"):
        out[f"QGLIME ({key})"] = gt_metrics(np.mean([b[key] for b in per], axis=0), tgt, n_items)
        if key != "Logistic":
            out[f"StGraphLIME ({key.split('-')[1]})"] = gt_metrics(per[0][key], tgt, n_items)
    return out, n_items, tgt

if __name__ == "__main__":
    res = {}
    for case in ("case1", "case2", "case3"):
        res[case] = {}
        for tag, (S, M) in {"hw_budget_3x25": (3, 25), "paper_budget_25x200": (25, 200)}.items():
            out, n_items, tgt = res[case][tag] = run(case, S, M)[0], None, None
            res[case][tag] = out
            line = "  ".join(f"{k.split('(')[-1].rstrip(')'):10s} One@1 {v.get('One@1', float('nan')):.0f} AUC {v.get('GT-AUC', float('nan')):.3f}"
                             for k, v in out.items() if k.startswith("QGLIME"))
            print(f"{case} {tag}: {line}")
    Path("results").mkdir(exist_ok=True)
    Path("results/budget_control.json").write_text(json.dumps(res, indent=2))
    print("saved results/budget_control.json")
