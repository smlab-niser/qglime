"""
Diagnostic (VALIDATION molecules only): does fixed-count node removal ("remove
exactly k nodes", the paper's scheme) create spurious dependence between the
presence of irrelevant nodes and the prediction, and does independent
(Bernoulli) removal with the same expected count remove it?

Same model, same surrogates (StGraphLIME-style HSIC-L1, HSIC-Group; logistic),
same number of samples; only the sampling of the presence vectors changes.
"""
import sys, json, random
import numpy as np, torch
from torch_geometric.data import Data
from data_real import load_real_dataset
from explainers import _predict_graphs, _create_node_groups
from expl_node import extract_subgraph
from explain_real import roc_auc
import hsic as H
from sklearn.linear_model import LogisticRegression

md = sys.argv[1]; n_graphs = int(sys.argv[2]) if len(sys.argv) > 2 else 40
torch.manual_seed(0); np.random.seed(0); random.seed(0)
dev = torch.device("cpu")
m = torch.load(f"{md}/mpqgnn_QM9_C3.model", weights_only=False, map_location=dev); m.eval()
sp = torch.load(f"{md}/split.pt", weights_only=False)
G, _ = load_real_dataset("QM9_C3", verbose=False); by = {g.orig_index: g for g in G}

def graphs_from_presence(g, P):
    out = []
    for row in P:
        keep = np.where(row == 1)[0]
        nodes, ei = extract_subgraph(keep, g.edge_index)
        out.append(Data(x=g.x[nodes], edge_index=ei))
    return out

def presence(n, scheme, k=2, S=200):
    rows = [np.ones(n)]
    for _ in range(S):
        if scheme == "fixed":
            r = np.ones(n); r[np.random.choice(n, k, replace=False)] = 0
        else:  # independent Bernoulli, same expected number removed
            r = (np.random.rand(n) >= k / n).astype(float)
            if r.sum() == 0: r[np.random.randint(n)] = 1
        rows.append(r)
    return np.array(rows)

res = {}
done = 0
for i in sp["val_idx"]:
    g = by[i]
    if not g.has_motif: continue
    with torch.no_grad():
        if torch.sigmoid(m(g)).item() <= 0.5: continue
    n = g.num_nodes; gt = list(g.motif_nodes)
    try:
      out_g = {}
      for scheme in ("fixed", "bernoulli"):
        P = presence(n, scheme)
        y = _predict_graphs(m, graphs_from_presence(g, P), dev).flatten()
        Xl = [P[:, v].reshape(-1, 1) for v in range(n)]
        sc = {"HSIC-L1": H.HSICLasso(lam=1e-6).fit(Xl, y, kernel_type="delta"),
              "HSIC-Group": H.HSICGroupLasso(lam=1e-2, groups=_create_node_groups(n, g.edge_index)).fit(Xl, y, kernel_type="delta")}
        yb = (y > 0.5).astype(int)
        sc["Logistic"] = np.abs(LogisticRegression(C=1e5, max_iter=1000).fit(P, yb).coef_[0]) if len(set(yb)) == 2 else np.zeros(n)
        non = [v for v in range(n) if v not in gt]
        out_g[(scheme, "spurious |corr| non-GT")] = np.mean([abs(np.corrcoef(P[:, v], y)[0, 1]) for v in non if P[:, v].std() > 0])
        for k, v in sc.items():
            out_g[(scheme, k)] = roc_auc(np.nan_to_num(np.asarray(v, float)), gt, n)
    except Exception as e:           # rare HSIC solver failure: skip the molecule for BOTH schemes
        res.setdefault("skipped", []).append(f"{i}: {type(e).__name__}"); continue
    for key, v in out_g.items():
        res.setdefault(key, []).append(v)
    done += 1
    if done >= n_graphs: break
print(f"{done} validation molecules ({md})")
print("  skipped (solver failure):", res.get("skipped", []))
for scheme in ("fixed", "bernoulli"):
    print(f"  {scheme:9s}: " + "  ".join(f"{k[1]} {np.mean(v):.3f}" for k, v in res.items() if isinstance(k, tuple) and k[0] == scheme))
