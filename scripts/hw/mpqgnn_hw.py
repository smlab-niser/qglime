"""
mp-qgnn on hardware: what is feasible, measured.

The model's quantum operation is the equivariant Johnson mixing
    U = exp(+i*alpha*H),  H = sum_{a<b} (X_a X_b + Y_a Y_b) / 2   (ALL pairs)
on the Hamming-weight-j subspace of n qubits (core/circuits.py; PennyLane's
qml.evolve(H, -alpha) is exp(+i*alpha*H), so Qiskit's PauliEvolutionGate takes
time = -alpha).

End-to-end execution of the model is NOT attempted, and this script does not
pretend otherwise: the model's input is an arbitrary amplitude vector over the
C(n, j) subsets produced by classical encoders, which would need a state-preparation
(data-loader) circuit, and its readout is amplitude-level pooling, not bitstring
sampling. What CAN be run faithfully is the mixing itself with the TRAINED alpha,
applied to a weight-j basis state (prepared with j X gates).

Reported per model:
  * Trotter fidelity vs the exact matrix exponential (simulation, free)
  * transpiled CZ count and depth on the device (feasibility)
  * hardware output distribution vs the exact one (total variation distance)
  * weight-preservation violation rate: the ideal evolution never leaves the
    weight-j subspace, so any shot with a different Hamming weight is device error.
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit.synthesis import LieTrotter
from scipy.linalg import expm

def hamiltonian(n: int) -> SparsePauliOp:
    terms = []
    for a in range(n):
        for b in range(a + 1, n):
            for p in ("X", "Y"):
                lab = ["I"] * n
                lab[a] = lab[b] = p
                terms.append(("".join(reversed(lab)), 0.5))   # Qiskit little-endian
    return SparsePauliOp.from_list(terms)

def mixing_circuit(n: int, alpha: float, reps: int, init_subset) -> QuantumCircuit:
    qc = QuantumCircuit(n, n)
    for q in init_subset:
        qc.x(q)                                   # weight-j basis state
    qc.append(PauliEvolutionGate(hamiltonian(n), time=-alpha,
                                 synthesis=LieTrotter(reps=reps)), range(n))
    qc.measure(range(n), range(n))
    return qc

def exact_probs(n: int, alpha: float, init_subset) -> np.ndarray:
    H = hamiltonian(n).to_matrix()
    psi = np.zeros(2 ** n, dtype=complex)
    psi[sum(1 << q for q in init_subset)] = 1.0
    return np.abs(expm(1j * alpha * H) @ psi) ** 2

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--shots", type=int, default=1024)
    ap.add_argument("--backend", default="ibm_kingston")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    alphas = json.load(open("results/mpqgnn_alphas.json"))
    from qiskit_aer import AerSimulator
    sim = AerSimulator()
    rows, circuits, keys = [], [], []
    for tag, info in alphas.items():
        n, j = info["n_max"], info["j"]
        alpha = info["alphas"][0]                 # first mixing round
        subset = list(range(j))
        ex = exact_probs(n, alpha, subset)
        qc = mixing_circuit(n, alpha, a.reps, subset)
        # IMPORTANT: materialise the Trotter synthesis before simulating. Evaluating
        # the PauliEvolutionGate directly uses its EXACT definition, which would
        # compare exact-with-exact and report zero error (checked: it does).
        dec = transpile(qc.remove_final_measurements(inplace=False),
                        basis_gates=["rz", "sx", "x", "cx"], optimization_level=0)
        sv = Statevector.from_instruction(dec).probabilities()
        tv_trotter = 0.5 * float(np.abs(sv - ex).sum())
        n_2q_logical = int(dec.count_ops().get("cx", 0))
        rows.append({"model": tag, "n": n, "j": j, "alpha": alpha, "reps": a.reps,
                     "tv_trotter_vs_exact": tv_trotter, "two_qubit_gates_logical": n_2q_logical})
        circuits.append(qc); keys.append((tag, n, j, alpha, ex))
    if not a.dry_run:
        from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
        svc = QiskitRuntimeService(channel="ibm_quantum_platform", token=os.environ["IBMQ_TOKEN"])
        bk = svc.backend(a.backend); before = svc.usage()["usage_consumed_seconds"]
        tq = [transpile(c, backend=bk, optimization_level=3, seed_transpiler=49) for c in circuits]
        for row, t in zip(rows, tq):
            row.update({"cz": int(t.count_ops().get("cz", 0)), "depth": int(t.depth())})
        job = SamplerV2(mode=bk).run(tq, shots=a.shots)
        print("job:", job.job_id())
        res = list(job.result())
        after = svc.usage()["usage_consumed_seconds"]
        for row, r, (tag, n, j, alpha, ex) in zip(rows, res, keys):
            counts = r.data.c.get_counts()
            tot = sum(counts.values())
            hw = np.zeros(2 ** n)
            wrong_weight = 0
            for bits, c in counts.items():
                b = bits.replace(" ", "")
                hw[int(b, 2)] += c
                if b.count("1") != j:
                    wrong_weight += c
            hw /= tot
            row.update({
                "tv_hw_vs_exact": 0.5 * float(np.abs(hw - ex).sum()),
                "weight_violation_rate": wrong_weight / tot,
                "counts": counts, "shots": a.shots, "backend": bk.name, "job_id": job.job_id(),
            })
        out = {"rows": rows, "qpu_seconds_charged": after - before, "usage_after": after,
               "note": "mixing primitive only; end-to-end mp-qgnn needs amplitude loading and amplitude-level readout"}
        Path("results/mpqgnn_hw.json").write_text(json.dumps(out, indent=2))
        print(f"QPU seconds charged: {after - before} (total {after}/600) -> results/mpqgnn_hw.json")
    for row in rows:
        print(f"{row['model']:14s} n={row['n']:2d} j={row['j']} alpha={row['alpha']:+.4f} "
              f"reps={row['reps']} | 2q(logical)={row['two_qubit_gates_logical']:4d} "
              f"TV(trotter,exact)={row['tv_trotter_vs_exact']:.4f}"
              + (f" | cz={row['cz']:4d} depth={row['depth']:4d}" if "cz" in row else "")
              + (f" | TV(hw,exact)={row['tv_hw_vs_exact']:.4f} weight-violations={row['weight_violation_rate']:.1%}"
                 if "tv_hw_vs_exact" in row else ""))

if __name__ == "__main__":
    main()
