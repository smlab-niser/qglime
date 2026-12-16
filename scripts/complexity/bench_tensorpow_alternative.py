"""
The qubit ceiling is an implementation artifact, and this measures by how much.

The qubit sweep shows peak memory growing by a factor approaching 4 per qubit
(measured x3.9 between n=12 and n=13, R^2=0.998), not the factor 2 a statevector
would give. The cause is in the published model:

    node/models.py :: EDU_QGC.prep_node_layer
        node_U = torch.matrix_exp(1j * hermitian(node_halfH))     # 2 x 2
        return tensorpow_squaremat_parallel(node_U, n_nodes)      # 2^n x 2^n

The same 1-qubit unitary is applied to every qubit, but the layer is materialised
as a DENSE 2^n x 2^n matrix, so memory is Theta(4^n) by construction. At n = 16
that single operator is 34 GiB.

Applying a 1-qubit gate to each qubit in turn by reshaping the state costs
Theta(2^n) and allocates nothing beyond the state -- which is what our own Qiskit
path already does (`hw/eqgc_qiskit.py` appends the 2x2 UnitaryGate per qubit).
This script measures the difference and, before reporting any of it, checks that
the two produce the same state.

Nothing in node/ is modified. This is measured beside the published code, exactly
as bench_rank1_speedup.py is.

Usage:
    python bench_tensorpow_alternative.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

SCRIPTS = Path(__file__).resolve().parent.parent
if str(SCRIPTS / "node") not in sys.path:
    sys.path.insert(0, str(SCRIPTS / "node"))

from models import tensorpow_squaremat_parallel                   # noqa: E402


def apply_1q_everywhere(psi: torch.Tensor, u: torch.Tensor, n: int) -> torch.Tensor:
    """u applied to every qubit, in Theta(2^n), allocating nothing 2^n x 2^n.

    The state is reshaped so the target qubit's axis is isolated, contracted with
    the 2x2 matrix, and the loop moves to the next qubit.
    """
    for q in range(n):
        psi = psi.reshape(2 ** q, 2, 2 ** (n - q - 1))
        psi = torch.einsum("ab,ibj->iaj", u, psi)
    return psi.reshape(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-qubits", type=int, default=14)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="results/bench_tensorpow_alternative.json")
    a = ap.parse_args()
    dev = torch.device(a.device)
    torch.manual_seed(0)

    rows = []
    print(f"{'n':>3} {'dense MiB':>10} {'dense s':>9} {'reshape s':>10} "
          f"{'speedup':>8} {'max|diff|':>11}")
    for n in range(4, a.max_qubits + 1):
        h = torch.randn(2, 2, dtype=torch.complex128, device=dev)
        h = h + h.conj().T
        u = torch.matrix_exp(1j * h)
        psi = torch.randn(2 ** n, dtype=torch.complex128, device=dev)
        psi = psi / psi.norm()

        td, tr, diff = [], [], 0.0
        for _ in range(a.repeats):
            t0 = time.perf_counter()
            U = tensorpow_squaremat_parallel(u, n)
            out_d = U @ psi
            td.append(time.perf_counter() - t0)
            mib = U.numel() * 16 / 2 ** 20            # complex128
            del U

            t0 = time.perf_counter()
            out_r = apply_1q_everywhere(psi.clone(), u, n)
            tr.append(time.perf_counter() - t0)
            diff = max(diff, float((out_d - out_r).abs().max()))

        row = {"n": n, "dense_operator_mib": mib,
               "t_dense_median_s": float(np.median(td)),
               "t_reshape_median_s": float(np.median(tr)),
               "speedup": float(np.median(td) / max(np.median(tr), 1e-12)),
               "max_abs_state_diff": diff, "repeats": a.repeats,
               "device": str(dev)}
        rows.append(row)
        print(f"{n:3d} {mib:10.1f} {row['t_dense_median_s']:9.4f} "
              f"{row['t_reshape_median_s']:10.4f} {row['speedup']:8.1f} {diff:11.2e}",
              flush=True)
        Path(a.out).parent.mkdir(exist_ok=True)
        Path(a.out).write_text(json.dumps(rows, indent=2))

    worst = max(r["max_abs_state_diff"] for r in rows)
    print(f"\nlargest state difference over all n: {worst:.2e} "
          f"({'identical to machine precision' if worst < 1e-12 else 'NOT equivalent'})")
    print("dense-operator memory at larger n, by construction (complex64, one operator):")
    for q in (15, 16, 17, 18):
        print(f"   n={q}: {(2**q)**2 * 8 / 2**30:8.1f} GiB")
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
