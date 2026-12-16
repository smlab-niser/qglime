"""
Why path-based gradient attribution misbehaves on this model — measured.

The continuous relaxation `exp(i * m_e * edge_D)` is **exact at both endpoints**
(verified in soft_eqgc.py: m=1 reproduces the published model, m=0 reproduces
true edge deletion). That is enough for Saliency, which only ever evaluates the
gradient at m = 1.

It is *not* enough for methods that traverse the interior of the mask cube:

  * Integrated Gradients integrates along a straight path from m=0 to m=1.
  * GNNExplainer optimises a mask that lives in the interior.

The mask multiplies a **phase**. An intermediate m is therefore not a "partially
present" edge — it is a different unitary with different interference. This
script measures the consequence: the logit along the uniform path and the sign of
each element's gradient as a function of the path parameter.

Measured, over a 21-point sweep, on all four cases: **0 of 4 paths are
monotone**, and each element's gradient changes sign 3-4 times along the way. On
Case 3 the logit runs 5.8 -> 15.8 -> 2.2 -> 4.3 and the ground-truth edge's
gradient flips sign 3 times. A path integral of an oscillating integrand cancels,
which is why IG can rank the true bridge *last* while Saliency, which only
evaluates at m = 1, ranks it *first*.

Mask optimisation fails for a related but distinct reason, also measured here:
GNNExplainer maximises the predicted-class score, and that score has an
**interior maximum**. On Cases 3 and 4 the optimiser reaches a logit of 15.5 and
25.5 against 4.3 and 12.1 for the true full graph -- it finds an interference
configuration that scores better than reality. Worse, the converged mask is
nearly flat (range 0.09-0.25, 100% of values strictly interior in all four
cases), so the ranking it induces is close to arbitrary. That is the mechanism
behind GNNExplainer scoring 0.000 on every Case-4 metric.

This is a real limitation of transferring relaxation-based graph explainers to a
quantum model, and it is reported as a result rather than hidden: the endpoints
of a quantum circuit's parameterisation are meaningful, the straight line between
them is not.

A mixture-based relaxation (rho(m) = m*rho_with + (1-m)*rho_without) would be
linear and monotone by construction, but it is a density-matrix interpolation
rather than a mask inside the circuit, so it is not the object GNNExplainer and
IG assume. Noted as future work, not run here.

Usage:
    python diagnose_relaxation_path.py --out results/relaxation_path_diagnostic.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hw"))

from soft_eqgc import SoftEQGC                                   # noqa: E402
from eqgc_qiskit import load_published_model                     # noqa: E402
from run_baselines_cases import MODELS, LEVEL, test_graphs       # noqa: E402


def path_profile(model, g, n_alpha: int = 21) -> dict:
    soft = SoftEQGC(model, g, "edge")
    a = soft.n_masks
    alphas = np.linspace(0.0, 1.0, n_alpha)
    logits, grads = [], []
    for al in alphas:
        m = torch.full((a,), float(al), device=soft.device, requires_grad=True)
        out = soft.logit(m)
        logits.append(float(out.detach()))
        out.backward()
        grads.append(m.grad.detach().cpu().numpy().copy())
    G = np.asarray(grads)                       # [n_alpha, a]
    L = np.asarray(logits)

    # how non-monotone is the logit along the path?
    d = np.diff(L)
    sign_changes_logit = int((np.sign(d[:-1]) * np.sign(d[1:]) < 0).sum())
    # how often does each element's gradient flip sign?
    flips = [(int((np.sign(G[:-1, i]) * np.sign(G[1:, i]) < 0).sum())) for i in range(a)]
    return {"alphas": alphas.tolist(), "logits": L.tolist(),
            "logit_sign_changes": sign_changes_logit,
            "logit_min": float(L.min()), "logit_max": float(L.max()),
            "logit_at_0": float(L[0]), "logit_at_1": float(L[-1]),
            "monotone": bool(sign_changes_logit == 0),
            "grad_sign_flips_per_element": flips,
            "grad_sign_flips_max": int(max(flips)) if flips else 0,
            "n_masks": a}


def gnnexplainer_convergence(model, g) -> dict:
    """Where does mask optimisation actually land?

    GNNExplainer maximises the predicted-class score over the mask. If the score
    has an interior maximum -- which the phase parameterisation gives it -- the
    optimiser goes there, and the mask it returns is a quantum-interference
    configuration rather than a statement about which edges matter.
    """
    from gradient_explainers import gnnexplainer
    soft = SoftEQGC(model, g, "edge")
    a = soft.n_masks
    with torch.no_grad():
        l_full = float(soft.logit(torch.ones(a, device=soft.device)))
        l_empty = float(soft.logit(torch.zeros(a, device=soft.device)))
    r = gnnexplainer(model, g, epochs=100, seed=0)
    m = torch.tensor(r["scores"], dtype=torch.float32, device=soft.device)
    with torch.no_grad():
        l_mask = float(soft.logit(m))
    mn, mx = float(m.min()), float(m.max())
    return {"logit_full": l_full, "logit_empty": l_empty, "logit_at_converged_mask": l_mask,
            "exceeds_full_graph_logit": bool(l_mask > max(l_full, l_empty)),
            "mask_min": mn, "mask_max": mx, "mask_mean": float(m.mean()),
            "mask_range": mx - mn,
            "fraction_strictly_interior": float(((m > 0.05) & (m < 0.95)).float().mean()),
            "note": "a near-flat interior mask induces an essentially arbitrary ranking"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n-alpha", type=int, default=21)
    ap.add_argument("--out", default="results/relaxation_path_diagnostic.json")
    a = ap.parse_args()
    dev = torch.device(a.device)

    out = {}
    for case in MODELS:
        model, _ = load_published_model(MODELS[case], dev)
        model.device = dev; model.quantum_circuit.device = dev
        model.aggregator.device = dev; model.to(dev).eval()
        g = test_graphs(case, 1, dev)[0]
        prof = path_profile(model, g, a.n_alpha)
        tgt = None
        if LEVEL[case] == "edge":
            und = [tuple(e) for e in __import__("soft_eqgc").undirected_pairs(g.edge_index)]
            t = [int(v) for v in getattr(g, "targets", [])]
            if len(t) == 2 and tuple(sorted(t)) in und:
                tgt = und.index(tuple(sorted(t)))
        prof["target_index"] = tgt
        prof["gnnexplainer_convergence"] = gnnexplainer_convergence(model, g)
        if tgt is not None:
            prof["grad_sign_flips_target"] = prof["grad_sign_flips_per_element"][tgt]
        out[case] = prof
        print(f"{case}: logit {prof['logit_at_0']:.2f} -> {prof['logit_at_1']:.2f} "
              f"(min {prof['logit_min']:.2f}, max {prof['logit_max']:.2f}), "
              f"monotone={prof['monotone']}, logit direction changes={prof['logit_sign_changes']}, "
              f"max gradient sign flips over the path={prof['grad_sign_flips_max']}"
              + (f", target flips={prof['grad_sign_flips_target']}" if tgt is not None else ""),
              flush=True)
        gc = prof["gnnexplainer_convergence"]
        print(f"    GNNExplainer lands at logit {gc['logit_at_converged_mask']:.2f} "
              f"(full graph {gc['logit_full']:.2f}); mask range "
              f"[{gc['mask_min']:.3f}, {gc['mask_max']:.3f}], "
              f"{gc['fraction_strictly_interior']*100:.0f}% strictly interior", flush=True)

    Path(a.out).parent.mkdir(exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    n_mono = sum(1 for v in out.values() if v["monotone"])
    print(f"\nmonotone paths: {n_mono}/{len(out)} — a straight line through the mask cube "
          f"is not a meaningful interpolation for this model")
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
