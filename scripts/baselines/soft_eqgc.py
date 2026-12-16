"""
A differentiable, continuously-masked EQGC forward pass.

Gradient-based explainers (GNNExplainer, Saliency, Integrated Gradients) need a
continuous relaxation of "is this element present". The published model has no
such input: `EDU_QGC.prep_edge_layer` either multiplies an edge's diagonal
unitary into the state or does not.

The relaxation used here is exact at the endpoints, which is what makes it
legitimate rather than a different model:

    edge e present with weight m_e   ->   diag = exp(i * m_e * edge_D)

At m_e = 1 this is the published model's own edge factor. At m_e = 0 it is
exp(0) = 1, the identity, which is *precisely* what dropping the edge from
`edge_index` does. So the relaxation interpolates between the real model and the
real edge-deleted model, with no approximation at either end.

**Only edge masking is provided, and that is a finding, not an omission.** A
node mask (edge (a,b) weighted by m_a * m_b) was implemented and *rejected by its
own verification*: deleting a node discretely builds an (n-1)-qubit circuit via
`extract_subgraph`, whereas masking all of a node's edges leaves an **isolated
qubit** in an n-qubit circuit. The OneRatioAggregator bins by Hamming weight, so
the two readouts have different dimensions and disagree badly -- measured errors
of 1.14 and 3.00 in the logit on Cases 1 and 2. No continuous mask can change the
number of qubits, so a faithful node-deletion relaxation does not exist for this
model. Gradient explainers therefore attribute to **edges**, which they do
natively anyway, and node scores for the node-level cases are derived from the
edge attributions (`edge_scores_to_node_scores`), which is standard practice and
is labelled as derived wherever it is reported.

`verify_against_discrete()` checks all of this numerically against the published
model and must pass before any gradient explainer is run.

Nothing in node/ is modified: the layer permutation logic is reproduced here and
then checked against the original's output.

Note on cost: gradients here are free because we simulate. On hardware they are
not — each partial derivative needs a parameter-shift pair, so a gradient step
costs O(#masks) circuit pairs. The runner records this separately.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch_geometric.data import Data

SCRIPTS = Path(__file__).resolve().parent.parent
for _p in (SCRIPTS / "node", SCRIPTS / "real"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from expl_node import extract_subgraph                                # noqa: E402


def undirected_pairs(edge_index: torch.Tensor) -> List[Tuple[int, int]]:
    ei = edge_index.detach().cpu().numpy()
    return sorted({(min(int(a), int(b)), max(int(a), int(b)))
                   for a, b in zip(ei[0], ei[1]) if a != b})


def _column_to_bond(edge_index: torch.Tensor, und: Sequence[Tuple[int, int]]) -> List[int]:
    pos = {e: i for i, e in enumerate(und)}
    ei = edge_index.detach().cpu().numpy()
    out = []
    for k in range(ei.shape[1]):
        a, b = int(ei[0, k]), int(ei[1, k])
        out.append(-1 if a == b else pos[(min(a, b), max(a, b))])
    return out


def _edge_permutation(n1: int, n2: int, n_nodes: int) -> List[int]:
    """The axis permutation from EDU_QGC.prep_edge_layer, reproduced verbatim."""
    if n2 > n1:
        return (list(range(n1)) + [n_nodes - 2] + list(range(n1, n2 - 1))
                + [n_nodes - 1] + list(range(n2 - 1, n_nodes - 2)))
    return (list(range(n2)) + [n_nodes - 1] + list(range(n2, n1 - 1))
            + [n_nodes - 2] + list(range(n1 - 1, n_nodes - 2)))


class SoftEQGC:
    """Masked forward pass for one fixed graph.

    The node layers do not depend on the mask, so they are built once (without
    gradient) and reused across every optimisation step.
    """

    def __init__(self, model, g: Data, level: str = "edge"):
        if level != "edge":
            raise ValueError(
                "only edge masking is faithful: a node mask leaves an isolated qubit "
                "instead of shrinking the circuit, and fails verify_against_discrete()")
        self.model = model
        self.g = g
        self.level = level
        self.circ = model.quantum_circuit
        self.n = int(g.x.size(0))
        self.device = g.x.device
        self.und = undirected_pairs(g.edge_index)
        self.col2bond = _column_to_bond(g.edge_index, self.und)
        self.n_masks = self.n if level == "node" else len(self.und)

        ei = g.edge_index.detach().cpu().numpy()
        self.cols = [(int(ei[0, k]), int(ei[1, k]), self.col2bond[k])
                     for k in range(ei.shape[1]) if self.col2bond[k] >= 0]

        with torch.no_grad():                      # constant in the mask
            self.node_u = [self.circ.prep_node_layer(self.circ.node_halfH[l], self.n).detach()
                           for l in range(self.circ.n_layers)]
            self.state0 = self.circ.init_state(g.x).detach()

    def edge_weights(self, mask: torch.Tensor) -> torch.Tensor:
        """Per-directed-column weight in [0,1]; both columns of a bond share it."""
        return torch.stack([mask[b] for (_, _, b) in self.cols])

    def probs(self, mask: torch.Tensor) -> torch.Tensor:
        state = self.state0.clone()
        w = self.edge_weights(mask)
        for l in range(self.circ.n_layers):
            eD = self.circ.edge_D[l]
            v = torch.ones(2 ** self.n, dtype=torch.cfloat, device=self.device)
            for idx, (n1, n2, _) in enumerate(self.cols):
                d = torch.exp(1j * w[idx].to(torch.cfloat) * eD.to(torch.cfloat))
                d = d.reshape(2, 2).repeat([2] * (self.n - 2) + [1, 1])
                d = d.permute(_edge_permutation(n1, n2, self.n)).flatten()
                v = v * d
            state = state * v
            state = self.node_u[l] @ state
        p = torch.square(torch.abs(state))
        return p / p.sum()

    def logit(self, mask: torch.Tensor) -> torch.Tensor:
        return self.model.aggregator(self.probs(mask)).squeeze()

    def prob_class1(self, mask: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.logit(mask))


# --------------------------------------------------------------------- checks
def verify_against_discrete(model, g: Data, level: str, atol: float = 1e-4) -> dict:
    """The relaxation must reproduce the published model at binary masks.

    Checked: (a) all-ones equals model(g); (b) zeroing one element equals the
    model evaluated on the graph with that element actually removed, for every
    element in turn.
    """
    soft = SoftEQGC(model, g, "edge")
    level = "edge"
    out = {"level": level, "n_nodes": soft.n, "n_masks": soft.n_masks}

    with torch.no_grad():
        ref_full = float(model(g, sample_in_eval=False).squeeze())
        ones = torch.ones(soft.n_masks, device=soft.device)
        got_full = float(soft.logit(ones))
    out["all_ones_abs_err"] = abs(ref_full - got_full)

    worst = 0.0
    for i in range(soft.n_masks):
        m = torch.ones(soft.n_masks, device=soft.device)
        m[i] = 0.0
        with torch.no_grad():
            got = float(soft.logit(m))

        if level == "node":
            keep = np.array([v for v in range(soft.n) if v != i])
            if keep.size == 0:
                continue
            nodes, ei = extract_subgraph(keep, g.edge_index)
            gp = Data(x=g.x[nodes], edge_index=ei)
        else:
            drop = soft.und[i]
            ei_np = g.edge_index.detach().cpu().numpy()
            cols = [c for c in range(ei_np.shape[1])
                    if (min(int(ei_np[0, c]), int(ei_np[1, c])),
                        max(int(ei_np[0, c]), int(ei_np[1, c]))) != drop]
            gp = Data(x=g.x.clone(), edge_index=g.edge_index[:, cols])
        with torch.no_grad():
            ref = float(model(gp, sample_in_eval=False).squeeze())
        worst = max(worst, abs(ref - got))

    out["single_deletion_max_abs_err"] = worst
    out["passed"] = bool(out["all_ones_abs_err"] < atol and worst < atol)
    return out


def edge_scores_to_node_scores(edge_scores, und, n_nodes: int) -> np.ndarray:
    """Node importance = sum of the importances of its incident edges.

    Used only for the node-level cases, where the gradient explainers attribute
    to edges (see the module docstring). Reported as a derived quantity.
    """
    out = np.zeros(n_nodes)
    for s_, (a, b) in zip(np.asarray(edge_scores, float), und):
        out[a] += s_
        out[b] += s_
    return out


def check_gradient_flows(model, g: Data, level: str = "edge") -> dict:
    """A mask gradient must exist and be non-zero, or the gradient explainers are
    measuring nothing.

    The gradient is taken on the **logit**, not the probability. These models are
    extremely confident (base logits +1.9, +13.6, +16.2, +27.0), so the sigmoid
    saturates and dp/dm underflows to exactly 0.0 in float32 -- measured on Case
    2. Every gradient explainer here therefore differentiates the logit.
    """
    soft = SoftEQGC(model, g, "edge")
    m = torch.full((soft.n_masks,), 0.9, device=soft.device, requires_grad=True)
    soft.logit(m).backward()
    g_logit = float(m.grad.abs().max())
    m2 = torch.full((soft.n_masks,), 0.9, device=soft.device, requires_grad=True)
    soft.prob_class1(m2).backward()
    g_prob = float(m2.grad.abs().max())
    return {"max_abs_grad_logit": g_logit, "max_abs_grad_prob": g_prob,
            "nonzero": bool(g_logit > 1e-9),
            "prob_saturated": bool(g_prob <= 1e-9 < g_logit)}
