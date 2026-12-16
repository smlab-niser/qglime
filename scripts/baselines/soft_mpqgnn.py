"""
A continuous edge relaxation for mp-qgnn (Raj et al., arXiv:2606.26873), for the
gradient-based explainers. Same contract as soft_eqgc.py: exact at binary masks,
verified before use, the upstream code untouched.

How edges enter their model (external/mp-qgnns, data_io/qm9.molecular_features)
-------------------------------------------------------------------------------
At WL level j = 1 every subset is a single node, and its features are

    [ slot0 = full-graph degree = adj.sum(-1),  sorted degrees (= degree),
      atom-type histogram,  bond-type histogram ]

  * degree is computed from the **float** adjacency, so it is differentiable in an
    edge weight;
  * the bond histogram reads bond_types[v, v] -- the diagonal, always 0 -- so at
    j = 1 it carries nothing;
  * the Johnson mixing exp(i alpha A_J) is fixed by (n, j) and does not depend on
    the graph at all.

So setting adj[u,v] = adj[v,u] = m_e changes the model only through a fractional
degree. At m = 1 that is the published input; at m = 0 the degree drops by one,
exactly as deleting the edge does. Unlike EQGC, where the mask multiplies a
*phase*, here it enters **linearly**, through a real-valued degree.

This is exact only at j = 1. At j >= 2 the bond histogram and the internal-edge
validity test read the integer bond tensor, which a real mask cannot reach, so
`SoftMPQGNN` refuses j != 1 rather than silently computing a different model.

Node masking is not provided, for the same reason as in soft_eqgc.py: deleting a
node flips its row of the (boolean) node mask and excludes its subset, while
masking its edges leaves it present with degree 0. Node scores for the node-level
cases are derived from edge attributions.

The network called is their `QM9QGNN`, via our adapter's `.net`; nothing in
external/mp-qgnns is modified.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch
from torch_geometric.data import Data


def undirected_pairs(edge_index: torch.Tensor) -> List[Tuple[int, int]]:
    ei = edge_index.detach().cpu().numpy()
    return sorted({(min(int(a), int(b)), max(int(a), int(b)))
                   for a, b in zip(ei[0], ei[1]) if a != b})


class SoftMPQGNN:
    """Edge-masked mp-qgnn forward for one fixed graph (j = 1 only)."""

    def __init__(self, model, g: Data, level: str = "edge"):
        if level != "edge":
            raise ValueError("only edge masking is faithful (see module docstring)")
        if int(model.j) != 1:
            raise ValueError(f"the relaxation is exact only at j = 1 (model has j = {model.j})")
        self.model, self.g, self.level = model, g, level
        self.n = int(g.x.size(0))
        self.und = undirected_pairs(g.edge_index)
        self.n_masks = len(self.und)
        self.device = model.net.eigvals.device
        # the inputs that do not depend on the mask, built exactly as the adapter does
        _, self.atom, self.bond, self.node_mask = model._dense(g)
        self.u = torch.tensor([a for a, _ in self.und], dtype=torch.long, device=self.device)
        self.v = torch.tensor([b for _, b in self.und], dtype=torch.long, device=self.device)

    def _adj(self, mask: torch.Tensor) -> torch.Tensor:
        m = mask.to(torch.float64).to(self.device)
        adj = torch.zeros(1, self.model.n_max, self.model.n_max,
                          dtype=torch.float64, device=self.device)
        adj = adj.index_put((torch.zeros_like(self.u), self.u, self.v), m)
        adj = adj.index_put((torch.zeros_like(self.u), self.v, self.u), m)
        return adj

    def logit(self, mask: torch.Tensor) -> torch.Tensor:
        return self.model.net(self._adj(mask), self.atom, self.bond, self.node_mask).reshape(())

    def prob_class1(self, mask: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.logit(mask))


def verify_against_discrete(model, g: Data, level: str = "edge", atol: float = 1e-6) -> dict:
    """All-ones must equal model(g); zeroing edge e must equal model(g minus e)."""
    soft = SoftMPQGNN(model, g, "edge")
    out = {"level": "edge", "n_nodes": soft.n, "n_masks": soft.n_masks, "j": int(model.j)}
    with torch.no_grad():
        ref_full = float(model(g).squeeze())
        got_full = float(soft.logit(torch.ones(soft.n_masks)))
    out["all_ones_abs_err"] = abs(ref_full - got_full)
    worst = 0.0
    ei = g.edge_index.detach().cpu().numpy()
    for i, drop in enumerate(soft.und):
        m = torch.ones(soft.n_masks)
        m[i] = 0.0
        cols = [c for c in range(ei.shape[1])
                if (min(int(ei[0, c]), int(ei[1, c])), max(int(ei[0, c]), int(ei[1, c]))) != drop]
        gp = Data(x=g.x.clone(), edge_index=g.edge_index[:, cols])
        with torch.no_grad():
            worst = max(worst, abs(float(model(gp).squeeze()) - float(soft.logit(m))))
    out["single_deletion_max_abs_err"] = worst
    out["passed"] = bool(out["all_ones_abs_err"] < atol and worst < atol)
    return out
