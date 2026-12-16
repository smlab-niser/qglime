"""
The surrogate fit is the dominant non-simulation cost. The rank-1 identity removes it.

Measured in the sweeps, the HSIC fit is a third of the total time (27.99 s of
88.89 s at n = 6). The reason is how the objective is written: `HSICLasso.fit`
builds

    0.5 * || L - sum_i alpha_i K_i ||_F^2 + lam * ||alpha||_1

as a cvxpy expression over m x m matrices, so the solver is handed an
m^2-dimensional problem carrying n matrix terms.

Expanding the Frobenius norm gives an equivalent QP in n variables:

    0.5 * (alpha^T Q alpha - 2 b^T alpha) + lam * 1^T alpha,   alpha >= 0
    Q_ij = tr(K_i K_j),   b_i = tr(L K_i)

and for BINARY masks the centred kernel is rank 1 -- HKH = 2(1-c) u u^T, verified
numerically in verify_rank1_hsic.py -- so

    Q_ij = tr(K_i K_j) = rho_ij^2     (squared correlation of the mask columns)

which costs O(n^2 m) instead of O(n^2 m^2). b still needs the output kernel,
which is not rank 1, so it stays O(n m^2); the saving is in Q and, mostly, in the
size of the problem the solver sees.

This script does NOT change `real/hsic.py`, which produced the published results.
It implements the reduced form beside it and checks that the two give the same
coefficients before reporting any speedup -- a faster fit that changes the answer
would be worthless.

Usage:
    python bench_rank1_speedup.py                 # CPU only
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import cvxpy as cp

SCRIPTS = Path(__file__).resolve().parent.parent
if str(SCRIPTS / "real") not in sys.path:
    sys.path.insert(0, str(SCRIPTS / "real"))

import hsic as H                                                   # noqa: E402


def reduced_fit(masks: np.ndarray, y: np.ndarray, lam: float, groups=None):
    """HSIC-Lasso via the n-variable QP, using rank-1 Q for binary masks.

    masks : (m, n) binary perturbation matrix, one column per graph element
    """
    m, n = masks.shape
    L = H.center_kernel(H.gaussian_kernel(y.reshape(-1, 1), sigma=1.0))

    # Q_ij = tr(K_i K_j). For binary columns the centred delta kernel is rank 1,
    # so this is the squared correlation matrix -- O(n^2 m), no m x m products.
    U = masks - masks.mean(0, keepdims=True)
    sd = np.linalg.norm(U, axis=0)
    keep = sd > 0                       # a constant column has a rank-0 kernel
    R = np.zeros((n, n))
    if keep.any():
        Un = U[:, keep] / sd[keep]
        R[np.ix_(keep, keep)] = (Un.T @ Un) ** 2
    # center_kernel() Frobenius-normalises, so K_i = u_i u_i^T / ||u_i||^2 and
    # tr(K_i K_j) = rho_ij^2 exactly -- no per-feature scale factors survive.
    Q = R

    # b_i = tr(L K_i): the output kernel is not rank 1, so this keeps an m x m
    # product, but only one pass over it per element.
    b = np.zeros(n)
    Lu = L @ U
    for i in range(n):
        b[i] = float(U[:, i] @ Lu[:, i]) / (sd[i] ** 2 if sd[i] > 0 else 1.0)

    alpha = cp.Variable(n, nonneg=True)
    Qp = Q + 1e-10 * np.eye(n)           # numerical PSD guard
    obj = 0.5 * cp.quad_form(alpha, cp.psd_wrap(Qp)) - b @ alpha
    if groups is None:
        obj = obj + lam * cp.norm(alpha, 1)
    else:
        obj = obj + lam * sum(cp.norm(alpha[list(g)], 2) for g in groups if len(g))
    prob = cp.Problem(cp.Minimize(obj))
    try:
        prob.solve(verbose=False)
    except Exception:
        prob.solve(solver=cp.SCS, eps=1e-4, max_iters=5000, verbose=False)
    return np.asarray(alpha.value if alpha.value is not None else np.zeros(n), float)


def frobenius_objective(masks, y, alpha, lam):
    """The ORIGINAL objective, evaluated exactly. Two solutions of the same convex
    problem can differ when it is near-degenerate; what must be checked is that
    the reduced fit does not achieve a WORSE objective than the full one."""
    m, n = masks.shape
    L = H.center_kernel(H.gaussian_kernel(y.reshape(-1, 1), sigma=1.0))
    S = np.zeros_like(L)
    for i in range(n):
        K = H.center_kernel(H.delta_kernel(masks[:, i].reshape(-1, 1)))
        S += alpha[i] * K
    return float(0.5 * np.linalg.norm(L - S, "fro") ** 2 + lam * np.abs(alpha).sum())


def agree(a, b):
    """Scores are used as a RANKING, so compare both the values and the order."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = a / (a.max() + 1e-12), b / (b.max() + 1e-12)
    order = float(np.mean(np.argsort(-a) == np.argsort(-b)))
    top1 = float(int(np.argmax(a)) == int(np.argmax(b)))
    return {"max_abs_diff_normalised": float(np.abs(na - nb).max()),
            "rank_agreement": order, "same_top1": top1,
            "spearman": float(np.corrcoef(np.argsort(np.argsort(a)),
                                          np.argsort(np.argsort(b)))[0, 1])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--lam", type=float, default=1e-6)
    ap.add_argument("--out", default="results/bench_rank1_speedup.json")
    a = ap.parse_args()

    rng = np.random.default_rng(0)
    rows = []
    for n in (6, 9, 12):
        for m in (50, 100, 200, 400):
            t_full, t_red, ag = [], [], []
            for r in range(a.repeats):
                masks = (rng.random((m, n)) > 0.3).astype(float)
                masks[:, rng.integers(n)] = 1.0 if r == 0 else masks[:, 0]   # include a constant column once
                y = masks @ rng.normal(size=n) + 0.05 * rng.normal(size=m)
                Xl = [masks[:, i].reshape(-1, 1) for i in range(n)]

                t0 = time.perf_counter()
                af = H.HSICLasso(lam=a.lam).fit(Xl, y, kernel_type="delta")
                t_full.append(time.perf_counter() - t0)

                t0 = time.perf_counter()
                ar = reduced_fit(masks, y, a.lam)
                t_red.append(time.perf_counter() - t0)
                g = agree(af, ar)
                jf = frobenius_objective(masks, y, af, a.lam)
                jr = frobenius_objective(masks, y, ar, a.lam)
                g["obj_full"], g["obj_reduced"] = jf, jr
                g["obj_gap_rel"] = (jr - jf) / max(abs(jf), 1e-12)
                ag.append(g)

            row = {"n": n, "m": m, "repeats": a.repeats,
                   "t_full_median_s": float(np.median(t_full)),
                   "t_reduced_median_s": float(np.median(t_red)),
                   "speedup": float(np.median(t_full) / max(np.median(t_red), 1e-9)),
                   "rank_agreement_mean": float(np.mean([g["rank_agreement"] for g in ag])),
                   "same_top1_rate": float(np.mean([g["same_top1"] for g in ag])),
                   "spearman_mean": float(np.mean([g["spearman"] for g in ag])),
                   "max_abs_diff_normalised": float(np.max([g["max_abs_diff_normalised"] for g in ag])),
                   "obj_gap_rel_max": float(np.max([g["obj_gap_rel"] for g in ag])),
                   "obj_gap_rel_median": float(np.median([g["obj_gap_rel"] for g in ag]))}
            rows.append(row)
            print(f"n={n:3d} m={m:4d} | full {row['t_full_median_s']*1e3:8.1f} ms | "
                  f"reduced {row['t_reduced_median_s']*1e3:7.1f} ms | "
                  f"speedup {row['speedup']:6.1f}x | top1 agree {row['same_top1_rate']:.2f} | "
                  f"spearman {row['spearman_mean']:.3f} | "
                  f"obj gap {row['obj_gap_rel_max']:+.2e}", flush=True)
            Path(a.out).parent.mkdir(exist_ok=True)
            Path(a.out).write_text(json.dumps(rows, indent=2))
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
