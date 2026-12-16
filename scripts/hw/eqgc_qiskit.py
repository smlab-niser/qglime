"""
EQGC as a Qiskit circuit, for running the paper's model on real IBM hardware.

The circuit mirrors `node/models.py::EDU_QGC.forward` exactly:

  state = init_state(x)                      # init_u3=False -> uniform superposition
  for each layer l:
      state *= prep_edge_layer(edge_D[l])    # one diagonal 2-qubit unitary per
                                             # DIRECTED edge (the original loops over
                                             # every column of edge_index, so an
                                             # undirected bond is hit twice, once per
                                             # orientation -- reproduced here)
      state  = prep_node_layer(node_halfH[l]) @ state   # the SAME 1-qubit unitary
                                             # exp(i * hermitian(halfH)) on every node
  probs = |state|^2

The readout is unchanged and classical: bitstring samples -> Hamming-weight
histogram -> OneRatioAggregator ratios -> the trained MLP -> logit. Hamming
weight is permutation invariant, so Qiskit's little-endian bit order does not
affect the result; `verify_against_torch` checks the whole pipeline numerically
anyway.

A diagonal 2-qubit gate diag(exp(i d)) is applied with Qiskit's DiagonalGate,
which the transpiler decomposes into rz/cz on the device basis.

Used by run_hw_eqgc.py. Nothing here touches the trained weights.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from qiskit import QuantumCircuit
from qiskit.circuit.library import DiagonalGate, UnitaryGate

_SCRIPTS = Path(__file__).resolve().parent.parent
for _p in (_SCRIPTS / "node", _SCRIPTS / "synthetic_check"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def load_published_model(path: Path, device: torch.device = torch.device("cpu")):
    """Rebuild a published EQGC checkpoint (node/run_eqgc.py convention)."""
    import models as node_models
    payload = torch.load(path, map_location=device, weights_only=False)
    extra = payload.get("extra", {})
    sd = payload["state_dict"]
    # Architecture is READ FROM THE CHECKPOINT, not from `extra`: some published
    # checkpoints (the bridge model) store only {epochs, max_nodes}, so relying on
    # defaults could silently build a different model. load_state_dict(strict=True)
    # below then fails loudly on any mismatch.
    n_layers = sum(1 for k in sd if k.startswith("quantum_circuit.node_halfH."))
    qb_per_node = int(np.log2(sd["quantum_circuit.node_halfH.0"].shape[0]))
    lin = sorted(int(k.split(".")[2]) for k in sd if k.startswith("aggregator.mlp.") and k.endswith(".weight"))
    mlp_hidden_dim = int(sd[f"aggregator.mlp.{lin[0]}.weight"].shape[0])
    mlp_n_outputs = int(sd[f"aggregator.mlp.{lin[-1]}.weight"].shape[0])
    for key, val in (("n_layers", n_layers), ("qb_per_node", qb_per_node),
                     ("mlp_hidden_dim", mlp_hidden_dim), ("mlp_n_outputs", mlp_n_outputs)):
        if key in extra and extra[key] != val:
            raise ValueError(f"{path.name}: checkpoint says {key}={val} but extra says {extra[key]}")
    model = node_models.EQGCModel(
        n_layers=n_layers,
        qb_per_node=qb_per_node,
        init_u3=extra.get("init_u3", False),
        mlp_hidden_dim=mlp_hidden_dim,
        mlp_n_outputs=mlp_n_outputs,
        device=device,
        quantum_shots=extra.get("quantum_shots", 2000),
    ).to(device)
    model.load_state_dict(sd, strict=True)
    extra = {**extra, "n_layers": n_layers, "qb_per_node": qb_per_node,
             "mlp_hidden_dim": mlp_hidden_dim, "mlp_n_outputs": mlp_n_outputs}
    model.eval()
    return model, extra


def _node_unitary(half_h: torch.Tensor) -> np.ndarray:
    """exp(i * hermitian(halfH)) -- the per-node unitary of the layer."""
    # Same parameters, but exponentiated in complex128: the checkpoint stores
    # complex64, and exp(iH) at that precision is unitary only to ~1e-7, which
    # Qiskit's UnitaryGate rejects (complex128: ~1e-15). The model's own forward
    # is unaffected; verify_against_torch confirms the two agree.
    h = half_h.detach().cpu().to(torch.complex128)
    herm = h + h.conj().T                  # models.hermitian: t + t^dagger (no 1/2)
    return torch.matrix_exp(1j * herm).numpy()


def build_circuit(model, edge_index: torch.Tensor, n_nodes: int,
                  measure: bool = True) -> QuantumCircuit:
    """EQGC circuit for one graph (init_u3=False models: features are unused)."""
    if bool(getattr(model, "init_u3", False)):
        raise NotImplementedError(
            "init_u3=True models encode features in the initial state; the published "
            "synthetic models use init_u3=False.")
    qc = QuantumCircuit(n_nodes, n_nodes if measure else 0)
    qc.h(range(n_nodes))                   # uniform superposition = init_state()
    circ = model.quantum_circuit
    ei = edge_index.detach().cpu().numpy()
    for l in range(circ.n_layers):
        d = torch.exp(1j * circ.edge_D[l].detach().cpu().to(torch.complex128)).numpy()  # 4 phases
        for k in range(ei.shape[1]):       # every directed edge, as in the original
            a, b = int(ei[0, k]), int(ei[1, k])
            if a == b:
                continue
            # models.prep_edge_layer builds d.reshape(2, 2) with the FIRST index on
            # node a and the second on node b; DiagonalGate's element order is
            # |q1 q0> with q0 the first listed qubit, so pass (b, a).
            qc.append(DiagonalGate([complex(x) for x in d]), [b, a])
        u = _node_unitary(circ.node_halfH[l]).astype(complex)
        for q in range(n_nodes):
            qc.append(UnitaryGate(u, label=f"U{l}"), [q])
    if measure:
        qc.measure(range(n_nodes), range(n_nodes))
    return qc


def counts_to_logit(model, counts: Dict[str, int], n_nodes: int) -> float:
    """Bitstring counts -> the model's own readout (aggregator + MLP) -> logit."""
    weights = np.zeros(n_nodes + 1)
    total = 0
    for bits, c in counts.items():
        w = bits.replace(" ", "").count("1")     # Hamming weight (order-independent)
        weights[w] += c
        total += c
    probs = torch.tensor(weights / max(total, 1), dtype=torch.float32)
    with torch.no_grad():
        ratios = probs / probs.sum()
        return float(_aggregate_ratios(model, ratios, n_nodes))


def _aggregate_ratios(model, count_probs: torch.Tensor, n_nodes: int) -> torch.Tensor:
    """Replicate OneRatioAggregator's post-binning path on a weight histogram."""
    agg = model.aggregator
    ratios = torch.arange(n_nodes + 1, dtype=torch.float32) / float(n_nodes)
    cond = agg.mlp(ratios.reshape(-1, 1)).squeeze(-1)
    return (count_probs * cond).sum()


def verify_against_torch(model, graphs, atol: float = 1e-5) -> Tuple[float, List[float]]:
    """Exact statevector simulation of the Qiskit circuit vs the torch model.

    Compares the model's own exact forward (sample_in_eval=False) with the logit
    obtained from the simulated circuit's Hamming-weight distribution. Returns
    (max abs difference, per-graph differences).
    """
    from qiskit_aer import AerSimulator
    sim = AerSimulator(method="statevector")
    diffs = []
    for g in graphs:
        n = int(g.x.size(0))
        qc = build_circuit(model, g.edge_index, n, measure=False)
        qc.save_statevector()
        sv = np.asarray(sim.run(qc).result().get_statevector())
        probs = np.abs(sv) ** 2
        weights = np.zeros(n + 1)
        for idx, p in enumerate(probs):
            weights[bin(idx).count("1")] += p
        logit_circ = float(_aggregate_ratios(model, torch.tensor(weights, dtype=torch.float32), n))
        with torch.no_grad():
            logit_torch = float(model(g, sample_in_eval=False).squeeze())
        diffs.append(abs(logit_circ - logit_torch))
    return (max(diffs) if diffs else 0.0), diffs
