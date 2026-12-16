"""
Q-LIME: LIME applied to the quantum model's measured output.

`QGLIME (Logistic)` is often described as the graph-adapted Q-LIME, but it is
not quite LIME: it fits an *unweighted* logistic regression on the binarised
label, over an ensemble of surrogates. LIME proper has three ingredients that
this drops, and they are exactly what makes it a distinct baseline:

  1. a **locality kernel** pi(z) = exp(-D(x,z)^2 / sigma^2) that weights
     perturbations by how close they are to the original graph;
  2. **weighted ridge regression on the continuous output**, not a classifier on
     a thresholded label -- so it is unaffected by the saturation that makes the
     logistic variant's target degenerate;
  3. a **single** local surrogate, so it has no ensemble and therefore no
     uncertainty estimate.

Implemented here as the original method prescribes, with the same perturbation
sampler as every other method in this comparison so the query budget is matched
and the comparison is like for like.

The output the surrogate regresses on is the model's predicted-class probability,
which is what a quantum classifier exposes through measurement; no gradients and
no internal state are used, so this is a black-box method in the same sense as
QGraphLIME.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch_geometric.data import Data

SCRIPTS = Path(__file__).resolve().parent.parent
for _p in (SCRIPTS / "node", SCRIPTS / "real"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from explainers import (PerturbationType, create_node_perturbations,     # noqa: E402
                        _predict_graphs)
from expl_edge import create_edge_perturbations                          # noqa: E402


def _lime_weights(masks: np.ndarray, kernel_width: float) -> np.ndarray:
    """pi(z) = exp(-D^2 / width^2) with D the fraction of elements removed.

    This is LIME's exponential kernel with cosine-style distance on the binary
    interpretable representation; a perturbation that keeps everything has D = 0
    and full weight.
    """
    a = masks.shape[1]
    d = 1.0 - masks.sum(axis=1) / float(a)
    return np.exp(-(d ** 2) / (kernel_width ** 2))


def qlime_explain(model, g: Data, device, level: str, num_samples: int = 200,
                  num_remove: int = 2, kernel_width: float = 0.25,
                  alpha: float = 1.0, seed: Optional[int] = None,
                  independent: bool = True) -> dict:
    """One local weighted-ridge surrogate on the model's output probability."""
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)

    if level == "node":
        graphs, masks = create_node_perturbations(
            g, PerturbationType.INDEPENDENT if independent else PerturbationType.RANDOM,
            num_remove=num_remove, num_samples=num_samples)
    else:
        graphs, masks = create_edge_perturbations(
            g, num_remove=num_remove, num_samples=num_samples, independent=independent)
    masks = np.asarray(masks, dtype=float)
    y = np.asarray(_predict_graphs(model, graphs, device), dtype=float).flatten()

    # attribute towards the predicted class, as everywhere else in this work
    with torch.no_grad():
        p_base = float(torch.sigmoid(model(g, sample_in_eval=False).squeeze()))
    if p_base < 0.5:
        y = 1.0 - y

    w = _lime_weights(masks, kernel_width)
    if not np.isfinite(w).all() or w.sum() <= 0:
        w = np.ones_like(w)

    # weighted ridge with intercept: [1, z] beta = y, weights w
    Z = np.hstack([np.ones((masks.shape[0], 1)), masks])
    W = np.diag(w)
    A = Z.T @ W @ Z + alpha * np.eye(Z.shape[1])
    A[0, 0] -= alpha                                   # do not penalise the intercept
    beta = np.linalg.solve(A, Z.T @ W @ y)
    coefs = beta[1:]

    return {"scores": np.abs(coefs), "signed_scores": coefs,
            "queries": int(num_samples),
            "detail": f"weighted ridge, kernel_width={kernel_width}, alpha={alpha}, "
                      f"single surrogate, m={num_samples}"}
