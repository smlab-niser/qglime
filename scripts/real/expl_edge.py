from typing import List, Tuple

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected


def undirected_edge_pairs(
    edge_index: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return undirected unique edge pairs (u < v) as two 1D tensors fr, to."""
    if edge_index.numel() == 0:
        return (
            torch.tensor([], dtype=torch.long, device=edge_index.device),
            torch.tensor([], dtype=torch.long, device=edge_index.device),
        )
    fr_all, to_all = edge_index[0], edge_index[1]
    mask = fr_all < to_all
    fr = fr_all[mask]
    to = to_all[mask]
    return fr, to


def edge_groups_from_pairs(
    num_nodes: int, fr: torch.Tensor, to: torch.Tensor
) -> List[List[int]]:
    """Create disjoint groups of edges based on incident nodes for group lasso."""
    n_edges = fr.numel()
    if n_edges == 0:
        return []
    incident: List[List[int]] = [[] for _ in range(num_nodes)]
    for ei in range(n_edges):
        u = int(fr[ei])
        v = int(to[ei])
        incident[min(u, v)].append(ei)

    assigned = [False] * n_edges
    groups: List[List[int]] = []
    for node in range(num_nodes):
        group = []
        for ei in incident[node]:
            if not assigned[ei]:
                assigned[ei] = True
                group.append(ei)
        if group:
            groups.append(group)
    for ei in range(n_edges):
        if not assigned[ei]:
            groups.append([ei])
            assigned[ei] = True
    return groups


def edge_fused_pairs_from_pairs(
    num_nodes: int, fr: torch.Tensor, to: torch.Tensor
) -> List[Tuple[int, int]]:
    """Create adjacency between edges (line graph) for fused lasso."""
    n_edges = fr.numel()
    if n_edges == 0:
        return []
    incident: List[List[int]] = [[] for _ in range(num_nodes)]
    for ei in range(n_edges):
        u = int(fr[ei])
        v = int(to[ei])
        incident[u].append(ei)
        incident[v].append(ei)

    fused_edges: List[Tuple[int, int]] = []
    for node in range(num_nodes):
        idxs = incident[node]
        if len(idxs) <= 1:
            continue
        for i in range(len(idxs)):
            for j in range(i + 1, len(idxs)):
                fused_edges.append((idxs[i], idxs[j]))
    return fused_edges


def create_edge_perturbations(
    data: Data, num_remove: int = 3, num_samples: int = 200, independent: bool = False
) -> Tuple[List[Data], np.ndarray]:
    """Create perturbed graphs by randomly removing undirected edges.

    Independent sampling (independent=True): each element is removed
    independently with probability q = k / n (k = num_remove, the SAME expected
    number removed as the fixed-count scheme). Removing exactly k makes the
    presence indicators sum to a constant, i.e. negatively correlated, so an
    irrelevant element's presence becomes statistically dependent on the
    prediction purely through the sampling design; HSIC (a dependence measure)
    then credits it. Measured on validation molecules: spurious |corr| 0.22-0.23
    -> 0.08-0.12 and HSIC GT-AUC 0.70-0.80 -> 0.93-0.97. Standard LIME-style designs keep
    the per-element indicators independent for this reason.

    Returns a list of perturbed Data objects (including original first) and
    a binary matrix of shape (num_samples+1, n_undirected_edges) indicating
    which edges are present (1) in each perturbation.
    """
    device = (
        data.x.device
        if hasattr(data, "x") and isinstance(data.x, torch.Tensor)
        else torch.device("cpu")
    )
    fr_u, to_u = undirected_edge_pairs(data.edge_index)
    n_edges = int(fr_u.numel())

    perturbed_graphs: List[Data] = []
    edge_presence_features: List[np.ndarray] = []

    perturbed_graphs.append(data)
    edge_presence_features.append(np.ones(n_edges, dtype=float))

    if n_edges == 0:
        return perturbed_graphs, np.array(edge_presence_features)

    num_nodes = int(data.x.size(0)) if hasattr(data, "x") else int(data.num_nodes)

    keep_count = max(1, n_edges - min(num_remove, max(0, n_edges - 1)))
    q = min(num_remove, max(0, n_edges - 1)) / float(n_edges)
    for _ in range(num_samples):
        if independent:
            keep = np.where(np.random.rand(n_edges) >= q)[0]
            if keep.size == 0:                      # always keep at least one edge
                keep = np.array([np.random.randint(n_edges)])
        else:
            keep = np.random.choice(np.arange(n_edges), size=keep_count, replace=False)
        sub_edges = torch.tensor(keep, dtype=torch.long, device=device)
        fr_k = fr_u[sub_edges]
        to_k = to_u[sub_edges]
        sub_edge_index = to_undirected(
            torch.stack([fr_k, to_k], dim=0), num_nodes=num_nodes
        )

        perturbed_data = Data(x=data.x, edge_index=sub_edge_index)
        perturbed_graphs.append(perturbed_data)

        f = np.zeros(n_edges, dtype=float)
        f[sub_edges.cpu().numpy()] = 1.0
        edge_presence_features.append(f)

    return perturbed_graphs, np.array(edge_presence_features)
