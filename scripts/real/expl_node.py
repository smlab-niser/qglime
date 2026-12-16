import random
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch_geometric.data import Data


def subset_rw(
    edge_index: torch.Tensor, walk_size: int, start_node: Optional[int] = None
) -> np.ndarray:
    """Get a subset of nodes using random walk starting from a random or specified node.

    Args:
        edge_index: Graph edge indices of shape (2, num_edges)
        walk_size: Number of nodes to select via random walk
        start_node: Starting node for the walk. If None, randomly selected

    Returns:
        Array of node indices selected by random walk

    Raises:
        ValueError: If walk_size is invalid or graph has no edges
    """
    if edge_index.size(1) == 0:
        raise ValueError("Cannot perform random walk on graph with no edges")

    all_nodes = torch.unique(edge_index.flatten()).cpu().numpy()
    num_nodes = len(all_nodes)
    if walk_size >= num_nodes:
        return all_nodes

    # Adjacency list
    adj_list = {}
    for i in range(edge_index.size(1)):
        src, dst = edge_index[0, i].item(), edge_index[1, i].item()
        if src not in adj_list:
            adj_list[src] = []
        if dst not in adj_list:
            adj_list[dst] = []
        adj_list[src].append(dst)
        adj_list[dst].append(src)

    current_node = np.random.choice(all_nodes) if start_node is None else start_node
    visited = {current_node}
    walk_nodes = [current_node]

    for _ in range(walk_size - 1):
        if current_node in adj_list and len(adj_list[current_node]) > 0:
            neighbors = adj_list[current_node]
            current_node = np.random.choice(neighbors)
            if current_node not in visited:
                visited.add(current_node)
                walk_nodes.append(current_node)
            if len(walk_nodes) >= walk_size:
                break
        else:
            unvisited = [n for n in all_nodes if n not in visited]
            if unvisited:
                current_node = np.random.choice(unvisited)
                visited.add(current_node)
                walk_nodes.append(current_node)
            else:
                break

    return np.array(walk_nodes[:walk_size])


def extract_subgraph(
    sub_nodes: np.ndarray, edge_index: torch.Tensor
) -> Tuple[np.ndarray, torch.Tensor]:
    """Extract subgraph containing only the specified nodes and update edge indices."""
    sub_nodes_set = set(sub_nodes)

    edge_mask = torch.tensor(
        [
            edge_index[0, i].item() in sub_nodes_set
            and edge_index[1, i].item() in sub_nodes_set
            for i in range(edge_index.size(1))
        ],
        dtype=torch.bool,
        device=edge_index.device,
    )

    if edge_mask.sum() == 0:
        return np.sort(sub_nodes), torch.empty(
            (2, 0), dtype=torch.long, device=edge_index.device
        )

    sub_edge_index = edge_index[:, edge_mask]

    sorted_sub_nodes = np.sort(sub_nodes)
    node_mapping = {
        old_idx: new_idx for new_idx, old_idx in enumerate(sorted_sub_nodes)
    }

    remapped_edges = torch.zeros_like(sub_edge_index)
    for i in range(sub_edge_index.size(1)):
        src = sub_edge_index[0, i].item()
        dst = sub_edge_index[1, i].item()
        remapped_edges[0, i] = node_mapping[src]
        remapped_edges[1, i] = node_mapping[dst]

    return sorted_sub_nodes, remapped_edges


def random_node_perturbation(
    data: Data, num_remove: int = 2, num_samples: int = 200
) -> Tuple[List[Data], np.ndarray]:
    """Create perturbed graphs by randomly removing nodes."""
    perturbed_graphs: List[Data] = []
    node_presence_features: List[np.ndarray] = []
    num_nodes = data.x.size(0)

    perturbed_graphs.append(data)
    node_presence_features.append(np.ones(num_nodes))

    for _ in range(num_samples):
        nodes_to_remove = random.sample(
            range(num_nodes), min(num_remove, num_nodes - 1)
        )
        remaining_nodes = np.setdiff1d(np.arange(num_nodes), np.array(nodes_to_remove))
        remaining_nodes = np.sort(remaining_nodes)

        if len(remaining_nodes) > 0:
            sub_nodes, sub_edge_index = extract_subgraph(
                remaining_nodes, data.edge_index
            )
            new_x = data.x[sub_nodes]
            perturbed_data = Data(x=new_x, edge_index=sub_edge_index)
        else:
            remaining_nodes = np.array([0])
            new_x = data.x[remaining_nodes]
            perturbed_data = Data(
                x=new_x,
                edge_index=torch.empty((2, 0), dtype=torch.long, device=data.x.device),
            )

        perturbed_graphs.append(perturbed_data)

        presence = np.zeros(num_nodes)
        presence[remaining_nodes] = 1
        node_presence_features.append(presence)

    return perturbed_graphs, np.array(node_presence_features)


def rw_node_perturbation(
    data: Data,
    num_remove: int = 2,
    num_samples: int = 200,
    start_node: Optional[int] = None,
) -> Tuple[List[Data], np.ndarray]:
    """Create perturbed graphs by removing nodes selected via random walk."""
    perturbed_graphs: List[Data] = []
    node_presence_features: List[np.ndarray] = []
    num_nodes = data.x.size(0)

    perturbed_graphs.append(data)
    node_presence_features.append(np.ones(num_nodes))

    has_edges = data.edge_index.size(1) > 0
    for _ in range(num_samples):
        if has_edges:
            try:
                nodes_to_remove = subset_rw(
                    edge_index=data.edge_index,
                    walk_size=min(num_remove, num_nodes - 1),
                    start_node=start_node,
                )
            except ValueError:
                nodes_to_remove = np.array(
                    random.sample(range(num_nodes), min(num_remove, num_nodes - 1))
                )
        else:
            nodes_to_remove = np.array(
                random.sample(range(num_nodes), min(num_remove, num_nodes - 1))
            )

        remaining_nodes = np.setdiff1d(np.arange(num_nodes), nodes_to_remove)
        remaining_nodes = np.sort(remaining_nodes)

        if len(remaining_nodes) > 0:
            sub_nodes, sub_edge_index = extract_subgraph(
                remaining_nodes, data.edge_index
            )
            new_x = data.x[sub_nodes]
            perturbed_data = Data(x=new_x, edge_index=sub_edge_index)
        else:
            remaining_nodes = np.array([0])
            new_x = data.x[remaining_nodes]
            perturbed_data = Data(
                x=new_x,
                edge_index=torch.empty((2, 0), dtype=torch.long, device=data.x.device),
            )

        perturbed_graphs.append(perturbed_data)

        presence = np.zeros(num_nodes)
        presence[remaining_nodes] = 1
        node_presence_features.append(presence)

    return perturbed_graphs, np.array(node_presence_features)


def feature_mask_perturbation(
    data: Data,
    num_mask: int = 2,
    num_samples: int = 200,
    random_walk: bool = False,
    start_node: Optional[int] = None,
    independent: bool = False,
) -> Tuple[List[Data], np.ndarray]:
    """
    Feature-level perturbation: MASK the features of selected nodes, keep the
    graph (every node and every edge) intact.

    This is the feature-explanation perturbation of the original StGraphLIME
    (hsic_explainer/perturbators/node.py, RandomWalkNodeFeatureZeroPerturbator,
    used for its MUTAG experiment): the chosen nodes' features are set to zero
    and the surrogate sees, per node, "original" vs "masked". With the Delta
    kernel that per-node variable is binary, so the presence matrix returned
    here (1 = feature kept, 0 = masked) is exactly what the original HSIC
    surrogate sees -- the downstream surrogates are shared with node removal.

    Node selection is identical to random_node_perturbation /
    rw_node_perturbation (uniform, or a random walk as in the original), so the
    only difference from node removal is the operation: removal deletes the
    node (for EQGC: its qubit) and all its bonds; masking keeps the node and its
    bonds and removes only its feature information.

    Masked value = 0. Under the EQGC angle encoding x = (0, 0) prepares |0>,
    which no real feature maps to (encode_atom_angles keeps theta strictly in
    (0, pi)), i.e. "no feature information"; under one-hot it is the all-zero
    vector, as in the original.
    """
    perturbed_graphs: List[Data] = [data]
    presence_rows: List[np.ndarray] = []
    num_nodes = data.x.size(0)
    presence_rows.append(np.ones(num_nodes))
    k = min(num_mask, num_nodes)

    has_edges = data.edge_index.size(1) > 0
    for _ in range(num_samples):
        if independent:                            # each node masked w.p. k / n
            masked = np.where(np.random.rand(num_nodes) < k / float(num_nodes))[0]
        elif random_walk and has_edges:
            try:
                masked = subset_rw(edge_index=data.edge_index, walk_size=k, start_node=start_node)
            except ValueError:
                masked = np.array(random.sample(range(num_nodes), k))
        else:
            masked = np.array(random.sample(range(num_nodes), k))
        masked = np.unique(np.asarray(masked, dtype=int))

        new_x = data.x.clone()
        new_x[torch.as_tensor(masked, device=data.x.device)] = 0.0
        perturbed_graphs.append(Data(x=new_x, edge_index=data.edge_index))

        presence = np.ones(num_nodes)
        presence[masked] = 0
        presence_rows.append(presence)

    return perturbed_graphs, np.array(presence_rows)


def independent_node_perturbation(
    data: Data, num_remove: int = 2, num_samples: int = 200
) -> Tuple[List[Data], np.ndarray]:
    """Remove each node independently with probability q = num_remove / n.

    Independent sampling (independent=True): each element is removed
    independently with probability q = k / n (k = num_remove, the SAME expected
    number removed as the fixed-count scheme). Removing exactly k makes the
    presence indicators sum to a constant, i.e. negatively correlated, so an
    irrelevant element's presence becomes statistically dependent on the
    prediction purely through the sampling design; HSIC (a dependence measure)
    then credits it. Measured on validation molecules: spurious |corr| 0.22-0.23
    -> 0.08-0.12 and HSIC GT-AUC 0.70-0.80 -> 0.93-0.97. Standard LIME-style designs keep
    the per-element indicators independent for this reason.
    """
    perturbed_graphs: List[Data] = [data]
    node_presence_features: List[np.ndarray] = [np.ones(data.x.size(0))]
    num_nodes = data.x.size(0)
    q = min(num_remove, num_nodes - 1) / float(num_nodes)
    for _ in range(num_samples):
        remaining_nodes = np.where(np.random.rand(num_nodes) >= q)[0]
        if remaining_nodes.size == 0:              # always keep at least one node
            remaining_nodes = np.array([random.randrange(num_nodes)])
        remaining_nodes = np.sort(remaining_nodes)
        sub_nodes, sub_edge_index = extract_subgraph(remaining_nodes, data.edge_index)
        perturbed_graphs.append(Data(x=data.x[sub_nodes], edge_index=sub_edge_index))
        presence = np.zeros(num_nodes)
        presence[remaining_nodes] = 1
        node_presence_features.append(presence)
    return perturbed_graphs, np.array(node_presence_features)
