"""
Additional explanation baselines for QGraphLIME.

Only methods that respect the QGNN access model are included: perturbed graph in,
measured output out. Nothing here needs gradients, hidden activations or a
continuous relaxation of the graph.

  KernelSHAP (GraphSVX-style)  Shapley values over node/edge masks, from a
      weighted least-squares fit with the Shapley kernel and the efficiency
      constraint. The canonical model-agnostic competitor; it uses exactly the
      same black-box access, so it can be given an equal query budget.
  Degree / betweenness floors  trivial structural predictors that need NO model
      queries. on wheel/hub tasks the degree baseline is strong, so
      reporting it pre-empts "your method only recovers the obvious node".

Already present elsewhere and not duplicated here: Random (explainers.random_explainer),
Occlusion (utils.compute_occlusion_stats), and the logistic-surrogate ensemble,
which IS the graph-adapted Q-LIME (an ensemble of linear
LIME surrogates on binary masks with IQR); it is reported as "QGLIME (Logistic)".

The perturbation sampling reuses expl_node / expl_edge, so a baseline sees exactly
the same kind of perturbed graphs as the surrogate methods.
"""

from __future__ import annotations

from math import comb
from typing import List, Optional

import numpy as np
import torch
from torch_geometric.data import Data

from expl_node import extract_subgraph
from expl_edge import undirected_edge_pairs
from explainers import _predict_graphs


# --------------------------------------------------------------------------- floors
def degree_explainer(data: Data, target: str = "nodes") -> np.ndarray:
    """Node degree, or for edges the sum of endpoint degrees. No model queries."""
    n = int(data.x.size(0))
    ei = data.edge_index.cpu().numpy()
    deg = np.zeros(n)
    for a, b in zip(ei[0], ei[1]):
        if a != b:
            deg[int(a)] += 1
    deg = deg / 2.0 * 2.0                      # each undirected edge appears twice
    if target == "nodes":
        return deg
    fr, to = undirected_edge_pairs(data.edge_index)
    return np.array([deg[int(u)] + deg[int(v)] for u, v in zip(fr.tolist(), to.tolist())], dtype=float)


def betweenness_explainer(data: Data, target: str = "nodes") -> np.ndarray:
    """Betweenness centrality (node or edge). Structural floor, no model queries."""
    import networkx as nx
    ei = data.edge_index.cpu().numpy()
    g = nx.Graph()
    g.add_nodes_from(range(int(data.x.size(0))))
    g.add_edges_from((int(a), int(b)) for a, b in zip(ei[0], ei[1]) if a != b)
    if target == "nodes":
        bc = nx.betweenness_centrality(g)
        return np.array([bc.get(v, 0.0) for v in range(int(data.x.size(0)))], dtype=float)
    eb = nx.edge_betweenness_centrality(g) if g.number_of_edges() else {}
    fr, to = undirected_edge_pairs(data.edge_index)
    out = []
    for u, v in zip(fr.tolist(), to.tolist()):
        key = (int(u), int(v)) if (int(u), int(v)) in eb else (int(v), int(u))
        out.append(float(eb.get(key, 0.0)))
    return np.array(out, dtype=float)


# ------------------------------------------------------------------------ KernelSHAP
def _shapley_weights(a: int, sizes: np.ndarray) -> np.ndarray:
    """SHAP kernel pi(z) = (a-1) / (C(a,|z|) |z| (a-|z|)); the full/empty coalitions
    are handled by the efficiency constraint, so they get no finite weight here."""
    w = np.zeros(sizes.shape, dtype=float)
    ok = (sizes > 0) & (sizes < a)
    s = sizes[ok].astype(int)
    w[ok] = (a - 1) / (np.array([comb(a, int(k)) for k in s], dtype=float) * s * (a - s))
    return w


def _subgraph_from_mask(data: Data, mask: np.ndarray, target: str) -> Data:
    und = undirected_edge_pairs(data.edge_index)
    if target == "nodes":
        keep = np.where(mask == 1)[0]
        if keep.size == 0:
            keep = np.array([0])
        nodes, ei = extract_subgraph(keep, data.edge_index)
        return Data(x=data.x[nodes], edge_index=ei)
    fr, to = und
    sel = np.where(mask == 1)[0]
    if sel.size == 0:
        ei = torch.zeros((2, 0), dtype=torch.long, device=data.x.device)
    else:
        f, t = fr[sel], to[sel]
        ei = torch.stack([torch.cat([f, t]), torch.cat([t, f])], dim=0)
    return Data(x=data.x, edge_index=ei)


class KernelSHAPExplainer:
    """Shapley values over node (or edge) presence masks, GraphSVX-style.

    Black-box: only f(perturbed graph) is needed. `n_samples` sets the query
    budget, so it can be matched to QGraphLIME's B*m queries for a fair
    comparison at equal cost.
    """

    def __init__(self, model, n_samples: int = 200, seed: Optional[int] = None):
        self.model = model
        self.n_samples = n_samples
        self.rng = np.random.default_rng(seed)

    def _explain(self, data: Data, device, target: str) -> np.ndarray:
        und = undirected_edge_pairs(data.edge_index)
        a = int(data.x.size(0)) if target == "nodes" else int(und[0].numel())
        if a == 0:
            return np.zeros(0)
        # coalition sizes drawn from the Shapley kernel, then a uniform subset of that size
        sizes = np.arange(1, a)
        pk = _shapley_weights(a, sizes)
        pk = pk / pk.sum() if pk.sum() > 0 else np.full(sizes.shape, 1.0 / max(sizes.size, 1))
        masks = np.zeros((self.n_samples, a))
        for i in range(self.n_samples):
            k = self.rng.choice(sizes, p=pk)
            masks[i, self.rng.choice(a, size=int(k), replace=False)] = 1.0
        graphs = [_subgraph_from_mask(data, m, target) for m in masks]
        y = _predict_graphs(self.model, graphs, device).flatten()

        full = _predict_graphs(self.model, [data], device).flatten()[0]
        empty = _predict_graphs(self.model, [_subgraph_from_mask(data, np.zeros(a), target)],
                                device).flatten()[0]

        w = _shapley_weights(a, masks.sum(1))
        w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
        if w.sum() <= 0:
            return np.zeros(a)
        # weighted least squares with the efficiency constraint sum(phi) = full - empty,
        # eliminating the last variable (standard KernelSHAP solution)
        Z, yv = masks, y - empty
        Zr = Z[:, :-1] - Z[:, [-1]]
        yr = yv - Z[:, -1] * (full - empty)
        W = np.diag(w)
        A = Zr.T @ W @ Zr + 1e-8 * np.eye(a - 1)
        phi = np.linalg.solve(A, Zr.T @ W @ yr)
        phi_last = (full - empty) - phi.sum()
        return np.abs(np.append(phi, phi_last))      # magnitude, as for the other methods

    def explain_nodes(self, data: Data, device, num_samples: int = 200, num_remove: int = 2):
        return self._explain(data, device, "nodes")

    def explain_edges(self, data: Data, device, num_samples: int = 200, num_remove: int = 1):
        return self._explain(data, device, "edges")
