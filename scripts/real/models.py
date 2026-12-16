"""
Original implementation of EDUQGC

# NOTE:
- n_qubits <= 14 (with ~60 GB RAM) for training

Source for EQGC model and utils: https://github.com/pmernyei/eqgc-experiments/blob/main/synthetic_dataset_training.ipynb

"""

import numpy as np
from typing import List, Dict, Tuple, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import (
    GINConv,
    global_max_pool,
    # global_mean_pool,
    # global_add_pool,
)


def tensorpow_squaremat_parallel(t, n):
    res = t
    start_dim = t.shape[0]
    dim = start_dim
    # Create a list of n copies of t
    tensors = [t] * n
    # Use einsum to compute the Kronecker product n times
    res = tensors[0]
    for tensor in tensors[1:]:
        res = torch.einsum("ab,cd->acbd", res, tensor).reshape(
            dim * start_dim, dim * start_dim
        )
        dim *= start_dim
    return res


def tensormul_vecs_parallel(terms: List) -> torch.Tensor:
    """
    Multiply tensor vectors in parallel.

    Args:
        terms (List): List of tensors to multiply

    Returns:
        torch.Tensor: Result of tensor multiplication

    """
    # Use torch.stack and prod to compute the outer product in parallel
    res = terms[0]
    start_dim = res.shape[0]
    dim = start_dim
    for t in terms[1:]:
        res = torch.einsum("a,b->ab", res, t).reshape(dim * start_dim)
        dim *= start_dim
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
    Source: https://github.com/pmernyei/eqgc-experiments/blob/main/synthetic_dataset_training.ipynb

    """

    def __init__(
        self,
        qb_per_node: int = 1,
        n_layers: int = 2,
        init_u3: bool = False,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        """
        Initialize EDU-QGC model.

        Args:
            qb_per_node (int): Number of qubits per node
            n_layers (int): Number of quantum layers
            init_u3 (bool): Whether to use U3 initialization
            device (torch.device): Device to place tensors on

        """
        super(EDU_QGC, self).__init__()
        self.qb_per_node = qb_per_node
        self.node_state_dim = 2**qb_per_node
        self.n_layers = n_layers
        self.init_u3 = init_u3
        self.device = device

        # Node parameterized unitaries
        self.node_halfH = nn.ParameterList(
            [
                nn.Parameter(
                    torch.randn(
                        (self.node_state_dim, self.node_state_dim),
                        dtype=torch.cfloat,
                        device=self.device,
                    )
                )
                for i in range(n_layers)
            ]
        )

        # Edge parameterized unitaries
        self.edge_D = nn.ParameterList(
            [
                nn.Parameter(torch.randn(self.node_state_dim**2, device=self.device))
                for i in range(n_layers)
            ]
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
                    [torch.cos(feat[0]), torch.exp(1j * feat[1]) * torch.sin(feat[0])],
                    device=self.device,
                )
                for feat in xs
            ]
            return tensormul_vecs_parallel(node_states)
        else:
            n_nodes = len(xs)
            full_dim = self.node_state_dim**n_nodes
            return torch.ones(
                full_dim, dtype=torch.cfloat, device=self.device
            ) / np.sqrt(full_dim)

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
        v = torch.ones(full_dim, dtype=torch.cfloat, device=self.device)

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
            g (Data): Graph data

        Returns:
            Quantum state probabilities

        """
        state = self.init_state(g.x)
        num_nodes = len(g.x)  # NOTE: Number of nodes

        for i in range(self.n_layers):
            edge_d = self.prep_edge_layer(self.edge_D[i], num_nodes, g.edge_index)
            state *= edge_d
            node_u = self.prep_node_layer(self.node_halfH[i], num_nodes)
            state = node_u @ state

        probs = torch.square(torch.abs(state))
        probs = probs / probs.sum()  # (Re-)Normalize for floating point inaccuracies
        return probs


class OneRatioAggregator(nn.Module):
    """
    One-ratio aggregator for quantum probabilities.

    """

    # Popcount tables, keyed by (n_states, device string).
    _POPCOUNT_CACHE: dict = {}

    def __init__(
        self,
        mlp_hidden_dim: int = 16,
        mlp_n_outputs: int = 2,
        device: torch.device = torch.device("cpu"),
        verbose: bool = False,
    ):
        """
        Initialize aggregator.

        Args:
            mlp_hidden_dim (int): Hidden dimension of MLP.
            mlp_n_outputs (int): Number of outputs from MLP.
            device (torch.device): Device to place tensors on.rom MLP
            verbose (bool): Whether to print debug info.
            verbose: Whether to print debug info

        """
        super(OneRatioAggregator, self).__init__()
        self.device = device
        self.mlp = nn.Sequential(
            nn.Linear(1, mlp_hidden_dim),
            nn.ReLU(),
            nn.Linear(mlp_hidden_dim, mlp_n_outputs),
            # NOTE: Removing Sigmoid for BCEWithLogitsLoss, but this implies `*_probs` in `forward()` are no longer probabilities.
            # nn.Sigmoid(),
        )
        self.verbose = verbose

    @staticmethod
    def _popcount_table(n_states: int, device: torch.device) -> torch.Tensor:
        """Hamming weight of every index in [0, n_states), cached per (size, device)."""
        key = (n_states, str(device))
        cached = OneRatioAggregator._POPCOUNT_CACHE.get(key)
        if cached is None:
            idx = torch.arange(n_states, device=device, dtype=torch.int64)
            counts = torch.zeros(n_states, device=device, dtype=torch.int64)
            n_bits = int(np.ceil(np.log2(n_states))) if n_states > 1 else 1
            for b in range(n_bits):
                counts += (idx >> b) & 1
            cached = counts
            OneRatioAggregator._POPCOUNT_CACHE[key] = cached
        return cached

    def forward(self, probs: torch.Tensor) -> torch.Tensor:
        """
        Aggregate quantum probabilities.

        Args:
            probs: Quantum state probabilities

        Returns:
            Aggregated output

        """
        max_ones = int(np.ceil(np.log2(len(probs))))

        if self.verbose:
            print(f"{probs=}")

        # Bin basis-state probabilities by Hamming weight.
        #
        # The original ran `for s in range(len(probs))` -- 2^n Python iterations
        # each issuing a tiny GPU op (65,536 of them at n=16). Profiling showed
        # this was 94% of the forward pass (186/198 ms at n=14, 743/813 ms at
        # n=16) and left the GPU ~0% utilised while Python spun. It is exactly a
        # scatter-add keyed by popcount(s), so index_add_ does it in one op.
        #
        # This does NOT touch prep_node_layer, which still builds the full
        # 2^n x 2^n operator at once as in the original (and costs only 3-8 ms).
        # Verified numerically identical: max difference exactly 0.0, see
        # tests/test_aggregator_equivalence.py
        popcount = self._popcount_table(len(probs), probs.device)
        count_probs = torch.zeros(
            max_ones + 1, device=self.device, dtype=probs.dtype
        ).index_add_(0, popcount, probs)

        if self.verbose:
            print(f"1. {count_probs=}")

        if self.verbose:
            print("count probs", count_probs)

        # Ratios - normalized Hamming weight over circuit width (num_qubits)
        # (0 -> all zeros, 1 -> all ones).
        ratios = torch.linspace(0.0, 1.0, max_ones + 1, device=self.device)

        if self.verbose:
            print(f"{ratios=}")

        # NOTE: These are no longer probs, but logits, if Sigmoid is removed (e.g., for BCEWithLogitsLoss)
        # Keep 2D shape: [num_ratios, mlp_n_outputs]
        cond_probs = self.mlp(ratios.reshape(-1, 1))

        # Compute weighted average: [mlp_n_outputs] = [mlp_n_outputs, num_ratios] @ [num_ratios]
        total_prob = cond_probs.T @ count_probs

        if self.verbose:
            print(f"{cond_probs=}")
            print(f"{total_prob=}")

        return total_prob


def samp_meas(
    amplitudes_or_probs: torch.Tensor,
    shots: int = 1000,
    seed: Optional[int] = None,
    bit_endianness: str = "big",
    generator: Optional[torch.Generator] = None,
    return_per_shot: bool = False,
) -> Union[
    Tuple[List[int], Dict[str, int]],
    Tuple[List[int], Dict[str, int], List[str]],
]:
    """
    Sample end-of-circuit computational-basis measurements as ideal i.i.d. shots.

    Accepts either a complex statevector (amplitudes) or a real probability vector.
    If complex, uses Born rule |ψ|^2; if real/float, treats input as probabilities.

    Behavior matches ideal (noise-free) sampling in Qiskit Aer and PennyLane's
    default.qubit for end-of-circuit measurements. Bitstring order can be controlled
    via `bit_endianness` (default 'big'; use 'little' to mimic Qiskit's typical LSB-first
    semantics when printing without register reordering).

    Args:
        amplitudes_or_probs: 1D tensor of length 2**n. Complex amplitudes or real probs.
        shots: Number of measurement samples to take.
        seed: Optional seed used to initialize a local RNG (does not affect global RNG).
        bit_endianness: 'big' for MSB-left strings (default), 'little' to reverse bits.
                generator: Optional pre-created torch.Generator; if provided, `seed` is ignored.
                return_per_shot: If True, include bitstring-form outcomes for each individual shot.

    Returns:
                Tuple: (samples, counts) or (samples, counts, per_shot_bitstrings)
                    - samples: list of integer outcomes in [0, 2**n - 1]
                    - counts: dict mapping bitstring -> count
                    - per_shot_bitstrings (optional): list of bitstrings corresponding to each shot

    """
    if amplitudes_or_probs.dim() != 1:
        raise ValueError("Input must be a 1D tensor")

    n_states = amplitudes_or_probs.shape[0]
    if not (n_states > 0 and (n_states & (n_states - 1)) == 0):
        raise ValueError("Length of input must be a power of 2")

    device = amplitudes_or_probs.device

    # Determine probabilities
    if torch.is_complex(amplitudes_or_probs):
        probabilities = torch.abs(amplitudes_or_probs) ** 2
    else:
        probabilities = amplitudes_or_probs.to(torch.float32)

    # Normalize to sum to 1 (handles float drift or unnormalized input)
    total = probabilities.sum()
    if not torch.isfinite(total) or total <= 0:
        raise ValueError("Probabilities must sum to a positive finite value")
    probabilities = probabilities / total

    # Build CDF
    cumulative_probs = torch.cumsum(probabilities, dim=0)

    # Local RNG
    if generator is None:
        # Use global torch.rand state if no seed provided
        if seed is not None:
            g = torch.Generator(device=device)
            g.manual_seed(seed)
            generator = g
        else:
            generator = None  # torch.rand will then use global RNG

    # Vectorized uniform draws
    u = torch.rand(shots, device=device, generator=generator)
    # Map to outcomes via inverse CDF
    indices = torch.searchsorted(cumulative_probs, u, right=False)
    # Clamp any edge cases (e.g., u == 1)
    indices = torch.clamp(indices, max=n_states - 1)

    samples = indices.tolist()

    # Build counts dict with desired bitstring order
    n_qubits = int(torch.log2(torch.tensor(n_states, dtype=torch.float32)).item())
    binc = torch.bincount(indices, minlength=n_states)
    counts: Dict[str, int] = {}
    nonzero = torch.nonzero(binc, as_tuple=False).flatten()
    for idx in nonzero.tolist():
        bitstring = format(idx, f"0{n_qubits}b")
        if bit_endianness.lower() in ("little", "lsb", "qiskit"):
            bitstring = bitstring[::-1]
        counts[bitstring] = int(binc[idx].item())

    if return_per_shot:
        per_shot_bitstrings = []
        for idx in samples:
            bitstring = format(idx, f"0{n_qubits}b")
            if bit_endianness.lower() in ("little", "lsb", "qiskit"):
                bitstring = bitstring[::-1]
            per_shot_bitstrings.append(bitstring)
        return samples, counts, per_shot_bitstrings

    return samples, counts


class EQGCModel(nn.Module):
    """
    Complete EDU-QGC model with quantum circuit and aggregator.

    """

    def __init__(
        self,
        n_layers: int,
        qb_per_node: int = 1,
        init_u3: bool = False,
        mlp_hidden_dim: int = 16,
        mlp_n_outputs: int = 2,
        device: torch.device = torch.device("cuda:0"),
        verbose: bool = False,
        quantum_shots: int = 1000,
    ):
        """
        Initialize complete EDU-QGC model.

        Args:
            n_layers: Number of quantum layers
            qb_per_node: Number of qubits per node
            init_u3: Whether to use U3 initialization
            mlp_hidden_dim: Hidden dimension of MLP in aggregator
            mlp_n_outputs: Number of outputs from aggregator
            device: Device to run the model on
            verbose: Whether to print debug info
            quantum_shots: Number of measurement shots for quantum sampling

        """
        self.device = device
        self.quantum_shots = quantum_shots
        self.verbose = verbose

        # For saving/loading model config
        self.n_layers = n_layers
        self.qb_per_node = qb_per_node
        self.init_u3 = init_u3
        self.mlp_hidden_dim = mlp_hidden_dim
        self.mlp_n_outputs = mlp_n_outputs

        super(EQGCModel, self).__init__()
        self.quantum_circuit = EDU_QGC(
            qb_per_node=qb_per_node, n_layers=n_layers, init_u3=init_u3, device=device
        )
        self.aggregator = OneRatioAggregator(
            mlp_hidden_dim=mlp_hidden_dim,
            mlp_n_outputs=mlp_n_outputs,
            device=device,
            verbose=verbose,
        )
        self.to(device)

    def forward(
        self,
        g: Data,
        seed: int = None,
        return_per_shot: bool = False,
        sample_in_eval: bool = False,
    ) -> torch.Tensor:
        """
        Forward pass through quantum circuit and aggregator.

        Args:
            g (Data) : Graph data
            seed (int) : Optional seed for quantum measurement randomness
            return_per_shot (bool) : Whether to return per-shot bitstrings (default False)
            sample_in_eval (bool) : Whether to sample in eval mode (default False)

        Returns:
            (torch.Tensor) : Log probabilities for classification [batch_size, num_classes]

        """
        # Get quantum probabilities (deterministic Born rule)
        probs = self.quantum_circuit(g)

        if self.verbose:
            print(f"forward | 0. {probs=}")

        per_shot_bitstrings: Optional[List[str]] = None

        if self.training or sample_in_eval:
            # Simulate actual quantum measurement
            try:
                # Sample quantum measurements (stochastic) directly from probabilities
                measurement = samp_meas(
                    probs,
                    shots=self.quantum_shots,
                    seed=seed,
                    return_per_shot=return_per_shot,
                )

                if return_per_shot:
                    samples, counts, per_shot_bitstrings = measurement
                else:
                    samples, counts = measurement

                # Convert measurement samples back to probabilities (vectorized)
                n_states = probs.numel()
                idx_tensor = torch.as_tensor(samples, device=self.device)
                measured_counts = torch.bincount(idx_tensor, minlength=n_states).to(
                    torch.float32
                )
                probs = measured_counts / float(self.quantum_shots)

                if self.verbose:
                    print(f"forward | 1. {probs=}")

            except Exception as e:
                # Fallback to deterministic single-shot, if measurement fails
                if self.verbose:
                    print(f"Quantum measurement failed, using deterministic: {e}")

        logits = self.aggregator(probs)  # [mlp_n_outputs]

        if return_per_shot:
            return logits, (per_shot_bitstrings or [])  # log_probs, per-shot bitstrings

        # Convert to log probabilities for NLLLoss
        # Apply softmax to get probabilities, then log
        # NOTE: Removed softmax for BCEWithLogitsLoss
        # log_probs = torch.log_softmax(logits, dim=-1)

        return logits  # log_probs


class GINModel(nn.Module):
    """
    This matches ExampleGIN in STGLIME.

    """

    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim,
        device,
        num_layers=3,
        pooling="max",  # NOTE: we default to max, as STGLIME said it was best
    ):
        super().__init__()
        self.num_layers = num_layers
        self.pooling = pooling
        self.device = device

        # Encoder
        self.encoder = nn.Linear(input_dim, hidden_dim)

        # GIN layers
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            if i == 0:
                mlp = nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
            else:
                mlp = nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )

            self.convs.append(
                GINConv(mlp, train_eps=True)
            )  # NOTE: STGLIME doesn't set train_eps=True

        # Final classifier
        self.classifier = nn.Linear(hidden_dim, output_dim)

        # Move to device
        self.to(device)

    def forward(self, g: Data, batch=None):
        # Ensure inputs are on the correct device
        x, edge_index = g.x, g.edge_index

        # print(
        #     f"GINModel forward | {x.shape=}, {edge_index.shape=}, {batch.batch if hasattr(batch, 'batch') else 'None'}"
        # )
        num_nodes = x.size(0)
        if edge_index.numel() > 0:
            max_idx = edge_index.max().item()
            min_idx = edge_index.min().item()
            if max_idx >= num_nodes or min_idx < 0:
                print("ERROR: Invalid edge_index detected!")
                print(f"  num_nodes: {num_nodes}")
                print(f"  edge_index range: [{min_idx}, {max_idx}]")
                print(f"  edge_index shape: {edge_index.shape}")
                print(
                    f"  batch.batch: {batch.batch if hasattr(batch, 'batch') else 'None'}"
                )
                raise ValueError("Edge indices out of bounds")

        x = x.to(self.device)
        edge_index = edge_index.to(self.device)

        # Encoder
        x = self.encoder(x)

        # GIN layers
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))

        # Global pooling
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=self.device)
        else:
            batch = batch.to(self.device)

        # if self.pooling == "max":
        x = global_max_pool(x, batch)
        # elif self.pooling == "mean":
        # x = global_mean_pool(x, batch)
        # elif self.pooling == "add":
        # x = global_add_pool(x, batch)

        # Classification
        x = self.classifier(x)

        # NOTE: For BCEWithLogitsLoss/CrossEntropyLoss, we return raw logits
        return x
        # NOTE: For NLLLoss, we return log probabilities
        # return F.log_softmax(x, dim=1)
