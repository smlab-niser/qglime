import random
from typing import List, Tuple, Optional
from pathlib import Path

import networkx as nx
import torch
from torch_geometric.data import Data
from torch_geometric.utils import from_networkx, sort_edge_index

# Training: ≤16 nodes, Test: ≤16 nodes
MAX_TRAIN_NODES = 16
MAX_TEST_NODES = 16
NUM_FEATURES = 1
NUM_CLASSES = 2


def _get_two_cycles_graph(n_total: int) -> Tuple[Data, List[int]]:
    """Create two disconnected cycles - no bridge nodes
    
    Args:
        n_total: Total number of nodes (split evenly between two cycles)
    
    Returns:
        Tuple of (Data, empty list) since no bridge nodes exist
    """
    # Split nodes evenly between two cycles
    n1 = n_total // 2
    n2 = n_total - n1
    
    g_1 = nx.cycle_graph(n1)
    g_2 = nx.cycle_graph(n2)
    g = nx.disjoint_union(g_1, g_2)
    g = from_networkx(g)
    return g, []  # No bridge nodes for two cycles


def _get_bridge_graph(n_total: int, verbose: bool = False) -> Tuple[Data, List[int]]:
    """Create two cycles connected by a bridge - returns bridge nodes
    
    BIAS-FREE VERSION: Randomly selects two nodes from all nodes,
    ensuring they come from different cycles.
    
    Args:
        n_total: Total number of nodes (split evenly between two cycles)
        verbose: Whether to print bridge node information
    
    Returns:
        Tuple of (Data, [node1, node2]) where node1, node2 are bridge endpoints
    """
    # Split nodes evenly between two cycles
    n1 = n_total // 2
    n2 = n_total - n1
    
    g_1 = nx.cycle_graph(n1)
    g_2 = nx.cycle_graph(n2)
    g = nx.disjoint_union(g_1, g_2)
    
    # BIAS-FREE: Randomly select two nodes from different cycles
    # Instead of selecting one from each cycle (which creates position bias),
    # randomly shuffle all nodes and pick first valid pair
    all_nodes = list(range(n_total))
    random.shuffle(all_nodes)
    
    # Find first pair where nodes are from different cycles
    node1, node2 = None, None
    for i in range(len(all_nodes)):
        for j in range(i + 1, len(all_nodes)):
            candidate1, candidate2 = all_nodes[i], all_nodes[j]
            # Check if they're from different cycles
            in_cycle1_a = candidate1 < n1
            in_cycle1_b = candidate2 < n1
            if in_cycle1_a != in_cycle1_b:  # XOR: one in each cycle
                node1, node2 = candidate1, candidate2
                break
        if node1 is not None:
            break
    
    # Add bridge edge
    g.add_edge(node1, node2)
    bridge_nodes = sorted([node1, node2])
    
    if verbose:
        print(f"Bridge nodes: {bridge_nodes[0]}, {bridge_nodes[1]} (n={n_total})")
    
    g = from_networkx(g)
    return g, bridge_nodes


def gen_stratified_data(
    train_node_counts: List[int] = [6, 7, 8, 10, 14, 15],
    test_node_counts: List[int] = [9, 11, 12, 16],
    samples_per_config: int = 5,
    seed: int = 49,
    cache_path: Optional[str] = None,
    verbose: bool = True
) -> Tuple[List[Data], List[Data], List[List[int]], List[List[int]]]:
    """Generate stratified training and test data with configurable node counts
    
    Args:
        train_node_counts: List of total node counts for training graphs
        test_node_counts: List of total node counts for test graphs
        samples_per_config: Number of graphs per node count (default 5)
        seed: Random seed for reproducibility (default 49)
        cache_path: Optional path to save/load cached dataset
        verbose: Whether to print generation info
    
    Returns:
        Tuple of (train_data, test_data, train_targets, test_targets)
        - train_data: List of training graphs (balanced bridge + two-cycle)
        - test_data: List of test graphs (balanced bridge + two-cycle)
        - train_targets: List of bridge node pairs (empty list for two-cycle)
        - test_targets: List of bridge node pairs (empty list for two-cycle)
    """
    # Set random seed for reproducibility
    random.seed(seed)
    torch.manual_seed(seed)
    
    # Try to load cached data
    if cache_path is not None:
        cache_file = Path(cache_path)
        if cache_file.exists():
            if verbose:
                print(f"Loading cached dataset from: {cache_file}")
            cached = torch.load(cache_file)
            return (
                cached["train_data"],
                cached["test_data"],
                cached["train_targets"],
                cached["test_targets"]
            )
    
    train_data = []
    test_data = []
    train_targets = []
    test_targets = []
    
    # Generate training data
    if verbose:
        print(f"Generating training data (seed={seed})...")
        print(f"  Node counts: {train_node_counts}")
        print(f"  Samples per count: {samples_per_config}")
    
    for n_total in train_node_counts:
        if n_total > MAX_TRAIN_NODES:
            if verbose:
                print(f"  Skipping n={n_total} (exceeds MAX_TRAIN_NODES={MAX_TRAIN_NODES})")
            continue
        
        for sample_idx in range(samples_per_config):
            # Bridge graph (positive class)
            bridge_data, bridge_nodes = _get_bridge_graph(n_total, verbose=False)
            bridge_data.x = torch.ones((bridge_data.num_nodes, 1), dtype=torch.float)
            bridge_data.y = torch.LongTensor([1])  # Bridge = 1
            train_data.append(bridge_data)
            train_targets.append(bridge_nodes)
            
            # Two cycles graph (negative class)
            cycles_data, cycles_nodes = _get_two_cycles_graph(n_total)
            cycles_data.x = torch.ones((cycles_data.num_nodes, 1), dtype=torch.float)
            cycles_data.y = torch.LongTensor([0])  # Two cycles = 0
            train_data.append(cycles_data)
            train_targets.append(cycles_nodes)  # Empty list
    
    if verbose:
        train_bridge = sum(1 for d in train_data if d.y.item() == 1)
        train_cycles = sum(1 for d in train_data if d.y.item() == 0)
        print(f"Generated {len(train_data)} training graphs:")
        print(f"  - {train_bridge} bridge graphs")
        print(f"  - {train_cycles} two-cycle graphs")
        print(f"  - Balance: {train_bridge / len(train_data):.1%} positive")
    
    # Generate test data (BRIDGE GRAPHS ONLY for explanation)
    if verbose:
        print(f"Generating test data (seed={seed})...")
        print(f"  Node counts: {test_node_counts}")
        print(f"  Samples per count: {samples_per_config}")
        print(f"  Note: Test set contains ONLY bridge graphs (for explanation)")
    
    for n_total in test_node_counts:
        if n_total > MAX_TEST_NODES:
            if verbose:
                print(f"  Skipping n={n_total} (exceeds MAX_TEST_NODES={MAX_TEST_NODES})")
            continue
        
        for sample_idx in range(samples_per_config):
            # Bridge graph (positive class) - ONLY bridge graphs in test
            bridge_data, bridge_nodes = _get_bridge_graph(n_total, verbose=False)
            bridge_data.x = torch.ones((bridge_data.num_nodes, 1), dtype=torch.float)
            bridge_data.y = torch.LongTensor([1])  # Bridge = 1
            test_data.append(bridge_data)
            test_targets.append(bridge_nodes)
    
    if verbose:
        test_bridge = sum(1 for d in test_data if d.y.item() == 1)
        print(f"Generated {len(test_data)} test graphs:")
        print(f"  - {test_bridge} bridge graphs (100% positive)")
        print(f"  - Purpose: Explanation evaluation (identify bridge nodes)")
    
    # Shuffle training data to mix positive and negative samples
    # Test data is already all positive (bridge graphs only)
    combined_train = list(zip(train_data, train_targets))
    random.shuffle(combined_train)
    
    train_data, train_targets = zip(*combined_train) if combined_train else ([], [])
    train_data, train_targets = list(train_data), list(train_targets)
    
    # Test data doesn't need shuffling (all bridge graphs)
    test_data, test_targets = list(test_data), list(test_targets)
    
    # Save to cache if path provided
    if cache_path is not None:
        cache_file = Path(cache_path)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "train_data": train_data,
            "test_data": test_data,
            "train_targets": train_targets,
            "test_targets": test_targets,
            "config": {
                "train_node_counts": train_node_counts,
                "test_node_counts": test_node_counts,
                "samples_per_config": samples_per_config,
                "seed": seed
            }
        }, cache_file)
        if verbose:
            print(f"Saved dataset cache to: {cache_file}")
    
    return train_data, test_data, train_targets, test_targets


def gen_data() -> List[Data]:
    """Legacy function for backward compatibility"""
    train_data, test_data, _, _ = gen_stratified_data()
    return train_data + test_data
