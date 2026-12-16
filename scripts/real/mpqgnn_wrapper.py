"""
Second QGNN: the message-passing quantum graph neural network of
Raj, Coyle, Monbroussou, Ferreira-Martins, Farias, Kashefi,
"Scalable Message-Passing Quantum Graph Neural Networks in the
Weisfeiler-Leman Hierarchy", arXiv:2606.26873 (code: github.com/SnehalRaj/mp-qgnns,
commit 8515375, installed unmodified from external/mp-qgnns; its 43 tests pass
in our environment).

This file is only an adapter: it turns our PyG graphs into the dense tensors
their `QM9QGNN` expects and exposes the same call signature as our EQGCModel,
so train_real.py, every explainer, the metrics and the plots run unchanged.

Model (their QM9QGNN, graph-level head):
  * node register = the Hamming-weight-j subspace over the n (padded) atom
    slots, i.e. one amplitude vector per j-subset of atoms;
  * each subset carries the iso-type of its induced subgraph (+ atom/bond type
    histograms); mixing U_r = exp(i alpha_r A_J) with A_J the Johnson adjacency
    (exactly S_N-equivariant); iso-type re-upload + renormalisation between
    rounds; masked sum-pool over valid subsets; MLP head -> one logit.
  * j sets the Weisfeiler-Leman level (their main knob).
  * Simulated exactly in float64 (reduced basis); no shot sampling, so
    `sample_in_eval` is accepted and ignored.

Structure-only use (`structure_only=True`): every atom gets the same type and
every bond the same type, so the atom/bond histograms carry no information
beyond the subset's size and edge count and the model sees the graph alone.

Variable size: graphs are padded to `n_max` slots with a node mask (their
design), so our node-removal perturbation -- which deletes the node and
re-indexes -- is handled natively.
"""

from math import comb

import torch
import torch.nn as nn
from torch_geometric.data import Data

from mp_qgnns.models.qm9 import QM9QGNN


class MPQGNNClassifier(nn.Module):
    def __init__(self, n_max: int, j: int, num_rounds: int = 2, D: int = 6, k: int = 3,
                 structure_only: bool = True, device: torch.device = torch.device("cpu")):
        super().__init__()
        self.n_max, self.j, self.structure_only = n_max, j, structure_only
        # Their code runs in float64 (models/cfi.py docstring; the scripts set the
        # global default dtype). Cast this network only, not the global default.
        self.net = QM9QGNN(n=n_max, j=j, D=D, k=k, num_rounds=num_rounds).double()
        self.device = device
        self.n_subsets = comb(n_max, j)

    def _dense(self, g: Data):
        n = int(g.x.size(0))
        if n > self.n_max:
            raise ValueError(f"graph has {n} nodes > n_max {self.n_max}")
        dev = self.net.eigvals.device
        adj = torch.zeros(1, self.n_max, self.n_max, dtype=torch.float64, device=dev)
        ei = g.edge_index.to(dev)
        if ei.numel():
            adj[0, ei[0], ei[1]] = 1.0
        # Their conventions (data_io/qm9.load_qm9): bond type 0 = no bond, real
        # bonds 1..4; padded atom slots type 0 (excluded by the node mask).
        bond = torch.zeros(1, self.n_max, self.n_max, dtype=torch.long, device=dev)
        if ei.numel():
            bond[0, ei[0], ei[1]] = 1                    # one bond type (structure only)
        atom = torch.zeros(1, self.n_max, dtype=torch.long, device=dev)
        atom[0, :n] = 1                                  # one atom type (structure only)
        mask = torch.zeros(1, self.n_max, dtype=torch.bool, device=dev)
        mask[0, :n] = True
        return adj, atom, bond, mask

    def forward(self, g: Data, sample_in_eval: bool = False) -> torch.Tensor:
        adj, atom, bond, mask = self._dense(g)
        return self.net(adj, atom, bond, mask).to(torch.float32).reshape(1)
