"""
Original implementation of EDUQGC

# NOTE:
- n_qubits <= 14 (with ~60 GB RAM) for training
- With `cycles_dataset([14])` (from OG .ipynb): ~30 seconds per epoch for n_qubits=14, n_layers=14, qb_per_node=1, on EPYC 7413

"""

import numpy as np
from typing import List

import torch
import torch.nn as nn
from torch_geometric.data import Data


def tensorpow_squaremat_parallel(t, n):
    res = t
    start_dim = t.shape[0]
    dim = start_dim
    # print("tensorpow_squaremat start")
    # Create a list of n copies of t
    tensors = [t] * n
    # Use einsum to compute the Kronecker product n times
    res = tensors[0]
    for tensor in tensors[1:]:
        res = torch.einsum("ab,cd->acbd", res, tensor).reshape(
            dim * start_dim, dim * start_dim
        )
        dim *= start_dim
    # print("tensorpow_squaremat done")
    return res


def tensormul_vecs_parallel(terms):
    # Use torch.stack and prod to compute the outer product in parallel
    res = terms[0]
    start_dim = res.shape[0]
    dim = start_dim
    for t in terms[1:]:
        res = torch.einsum("a,b->ab", res, t).reshape(dim * start_dim)
        dim *= start_dim
    # print("tensormul_vecs done")
    return res


def tensorpow_squaremat_orig(t: torch.Tensor, n: int) -> torch.Tensor:
    """
    Compute tensor power of square matrix.

    Args:
        t: Input square tensor
        n: Power to raise to

    Returns:
        Tensor power result
    """
    res = t
    start_dim = t.shape[0]
    dim = start_dim
    for i in range(n - 1):
        res = torch.tensordot(res, t, dims=0)
        res = res.permute((0, 2, 1, 3))
        dim *= start_dim
        res = res.reshape((dim, dim))
    return res


def tensormul_vecs_orig(terms: List[torch.Tensor]) -> torch.Tensor:
    """
    Multiply tensor vectors.

    Args:
        terms: List of tensors to multiply

    Returns:
        Result of tensor multiplication
    """
    res = terms[0]
    start_dim = res.shape[0]
    dim = start_dim
    for t in terms[1:]:
        res = torch.tensordot(res, t, dims=0)
        dim *= start_dim
        res = res.reshape(dim)
    return res


def hermitian(t: torch.Tensor) -> torch.Tensor:
    """
    Make tensor Hermitian.

    Args:
        t: Input tensor

    Returns:
        Hermitian tensor
    """
    return t + t.conj().T


class EDU_QGC(nn.Module):
    """
    Equivariant Quantum Graph Circuit (EDU-QGC) implementation.
    Exact implementation from synthetic_dataset_training.ipynb
    """

    def __init__(self, qb_per_node: int = 1, n_layers: int = 3, init_u3: bool = False):
        """
        Initialize EDU-QGC model.

        Args:
            qb_per_node: Number of qubits per node
            n_layers: Number of quantum layers
            init_u3: Whether to use U3 initialization

        """
        super(EDU_QGC, self).__init__()
        self.qb_per_node = qb_per_node
        self.node_state_dim = 2**qb_per_node
        self.n_layers = n_layers
        self.init_u3 = init_u3

        # Node parameterized unitaries
        self.node_halfH = nn.ParameterList(
            [
                nn.Parameter(
                    torch.randn(
                        (self.node_state_dim, self.node_state_dim), dtype=torch.cfloat
                    )
                )
                for i in range(n_layers)
            ]
        )

        # Edge parameterized unitaries
        self.edge_D = nn.ParameterList(
            [nn.Parameter(torch.randn(self.node_state_dim**2)) for i in range(n_layers)]
        )

    def init_state(self, xs: torch.Tensor) -> torch.Tensor:
        """
        Initialize quantum state.

        Args:
            xs: Node features

        Returns:
            Initialized quantum state
        """
        if self.init_u3:
            node_states = [
                torch.tensor(
                    [torch.cos(feat[0]), torch.exp(1j * feat[1]) * torch.sin(feat[0])]
                )
                for feat in xs
            ]
            return tensormul_vecs_parallel(node_states)
        else:
            n_nodes = len(xs)
            full_dim = self.node_state_dim**n_nodes
            return torch.ones(full_dim, dtype=torch.cfloat) / np.sqrt(full_dim)

    def prep_node_layer(self, node_halfH: torch.Tensor, n_nodes: int) -> torch.Tensor:
        """
        Prepare node layer unitary.

        Args:
            node_halfH: Node half-Hamiltonian parameters
            n_nodes: Number of nodes

        Returns:
            Node layer unitary
        """
        node_H = hermitian(node_halfH)
        node_U = torch.matrix_exp(1j * node_H)
        return tensorpow_squaremat_parallel(node_U, n_nodes)

    def prep_edge_layer(
        self, edge_D: torch.Tensor, n_nodes: int, edge_index: torch.Tensor
    ) -> torch.Tensor:
        """
        Prepare edge layer unitary.

        Args:
            edge_D: Edge diagonal parameters
            n_nodes: Number of nodes
            edge_index: Edge connectivity

        Returns:
            Edge layer diagonal unitary
        """
        full_dim = self.node_state_dim**n_nodes
        v = torch.ones(full_dim, dtype=torch.cfloat)

        for n1, n2 in edge_index.T:
            d = torch.exp(1j * edge_D)
            d = d.reshape(self.node_state_dim, self.node_state_dim)
            d = d.repeat([self.node_state_dim] * (n_nodes - 2) + [1, 1])

            if n2 > n1:
                perm = (
                    list(range(n1))
                    + [n_nodes - 2]
                    + list(range(n1, n2 - 1))
                    + [n_nodes - 1]
                    + list(range(n2 - 1, n_nodes - 2))
                )
            else:
                perm = (
                    list(range(n2))
                    + [n_nodes - 1]
                    + list(range(n2, n1 - 1))
                    + [n_nodes - 2]
                    + list(range(n1 - 1, n_nodes - 2))
                )

            d = d.permute(perm).flatten()
            v *= d

        return v

    def forward(self, g: Data) -> torch.Tensor:
        """
        Forward pass of EDU-QGC.

        Args:
            g: Graph data

        Returns:
            Quantum state probabilities
        """
        state = self.init_state(g.x)
        n = len(g.x)

        for i in range(self.n_layers):
            edge_d = self.prep_edge_layer(self.edge_D[i], n, g.edge_index)
            state *= edge_d
            node_u = self.prep_node_layer(self.node_halfH[i], n)
            state = node_u @ state

        probs = torch.square(torch.abs(state))
        probs = probs / probs.sum()  # (Re-)Normalize for floating point inaccuracies
        return probs


class OneRatioAggregator(nn.Module):
    """
    One-ratio aggregator for quantum probabilities.
    Exact implementation from synthetic_dataset_training.ipynb
    """

    def __init__(
        self, mlp_hidden_dim: int = 15, mlp_n_outputs: int = 2, verbose: bool = False
    ):
        """
        Initialize aggregator.

        Args:
            mlp_hidden_dim: Hidden dimension of MLP
            verbose: Whether to print debug info
        """
        super(OneRatioAggregator, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(1, mlp_hidden_dim),
            nn.ReLU(),
            nn.Linear(mlp_hidden_dim, mlp_n_outputs),
            nn.Sigmoid(),
        )
        self.verbose = verbose

    def forward(self, probs: torch.Tensor) -> torch.Tensor:
        """
        Aggregate quantum probabilities.

        Args:
            probs: Quantum state probabilities

        Returns:
            Aggregated output

        """
        max_ones = int(np.ceil(np.log2(len(probs))))
        count_probs = torch.zeros(max_ones + 1)

        for s in range(len(probs)):
            ones = 0
            for i in range(max_ones):
                if s & (1 << i):
                    ones += 1
            count_probs[ones] += probs[s]

        if self.verbose:
            print("count probs", count_probs)

        ratios = torch.linspace(0.0, 1.0, max_ones + 1)
        # Keep 2D shape: [num_ratios, mlp_n_outputs]
        cond_probs = self.mlp(ratios.reshape(-1, 1))

        # Compute weighted average: [mlp_n_outputs] = [mlp_n_outputs, num_ratios] @ [num_ratios]
        total_prob = cond_probs.T @ count_probs

        return total_prob
