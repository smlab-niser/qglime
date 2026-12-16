"""
Gradient-based explainers (GNNExplainer, Saliency, Integrated Gradients) applied to
the EQGC through a continuous relaxation of the edge terms.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch_geometric.data import Data

from soft_models import make_soft


def _target_sign(model, g: Data) -> float:
    """+1 if the model predicts class 1 on this graph, -1 otherwise.

    Attribution is always towards the PREDICTED class, so the sign convention
    matches the predicted-class fidelity used everywhere else in this work.
    """
    with torch.no_grad():
        return 1.0 if float(model(g, sample_in_eval=False).squeeze()) > 0 else -1.0


def gnnexplainer(model, g: Data, epochs: int = 100, lr: float = 0.01,
                 coeff_size: float = 0.005, coeff_ent: float = 1.0,
                 seed: Optional[int] = None) -> dict:
    """GNNExplainer (Ying et al. 2019) on the edge mask.

    Objective, with the standard PyTorch-Geometric default coefficients:
        maximise the predicted-class logit  +  size penalty  +  entropy penalty
    The returned score per edge is the learned mask value in [0,1].
    """
    soft = make_soft(model, g, "edge")
    sign = _target_sign(model, g)
    if seed is not None:
        torch.manual_seed(seed)
    # standard GNNExplainer initialisation: small random logits around 0
    w = (torch.randn(soft.n_masks, device=soft.device) * 0.1).requires_grad_(True)
    opt = torch.optim.Adam([w], lr=lr)

    for _ in range(epochs):
        opt.zero_grad()
        m = torch.sigmoid(w)
        pred = sign * soft.logit(m)
        size = coeff_size * m.sum()
        ent = coeff_ent * (-m * torch.log(m + 1e-12)
                           - (1 - m) * torch.log(1 - m + 1e-12)).mean()
        loss = -pred + size + ent
        loss.backward()
        opt.step()

    with torch.no_grad():
        scores = torch.sigmoid(w).detach().cpu().numpy()
    a = soft.n_masks
    return {"scores": scores,
            "queries_simulated": epochs,
            "hw_equivalent_circuits": epochs * (1 + 2 * a),
            "detail": f"{epochs} Adam steps, lr={lr}, size={coeff_size}, ent={coeff_ent}"}


def saliency(model, g: Data) -> dict:
    """|d logit / d m| at the all-present mask (Pope et al. 2019, graph saliency)."""
    soft = make_soft(model, g, "edge")
    sign = _target_sign(model, g)
    m = torch.ones(soft.n_masks, device=soft.device, requires_grad=True)
    (sign * soft.logit(m)).backward()
    a = soft.n_masks
    return {"scores": m.grad.detach().abs().cpu().numpy(),
            "queries_simulated": 1,
            "hw_equivalent_circuits": 1 + 2 * a,
            "detail": "gradient at m=1"}


def integrated_gradients(model, g: Data, steps: int = 50) -> dict:
    """Integrated Gradients from the empty graph (m=0) to the full graph (m=1).

    The baseline is the edge-free graph, which is a genuine input to this model
    rather than an artificial zero vector, and the completeness property means
    the attributions sum to logit(full) - logit(empty).
    """
    soft = make_soft(model, g, "edge")
    sign = _target_sign(model, g)
    total = torch.zeros(soft.n_masks, device=soft.device)
    for s in range(steps):                       # midpoint Riemann sum
        alpha = (s + 0.5) / steps
        m = torch.full((soft.n_masks,), alpha, device=soft.device, requires_grad=True)
        (sign * soft.logit(m)).backward()
        total += m.grad.detach()
    attributions = (total / steps)               # path length is 1 - 0 = 1

    with torch.no_grad():
        full = sign * float(soft.logit(torch.ones(soft.n_masks, device=soft.device)))
        empty = sign * float(soft.logit(torch.zeros(soft.n_masks, device=soft.device)))
    a = soft.n_masks
    return {"scores": attributions.abs().cpu().numpy(),
            "queries_simulated": steps,
            "hw_equivalent_circuits": steps * (1 + 2 * a),
            "completeness_gap": float(abs(float(attributions.sum()) - (full - empty))),
            "detail": f"{steps}-step midpoint IG, baseline = edge-free graph"}
