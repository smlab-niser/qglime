import random
import networkx as nx
from typing import Tuple, Optional, List

import torch
from torch_geometric.data import Data


def randomize_hub_node(G: nx.Graph, n: int) -> Tuple[nx.Graph, int]:
    """
    Randomize the hub node position in a wheel graph.

    Args:
        G (nx.Graph): NetworkX wheel graph with hub at node 0 (num_nodes = n)
        n (int): number of total nodes in wheel graph (so valid indices are 0 to n-1)

    Returns:
        Tuple[nx.Graph, int]: (relabeled_graph, hub_node_index)

    """
    # Pick any node among [0 .. n-1] to be the hub (since wheel_graph(n) has n nodes: 0 to n-1)
    hub_node = random.randint(0, n - 1)

    if hub_node != 0:
        # Swap node 0 with the randomly chosen hub node
        mapping = {0: hub_node, hub_node: 0}
        G = nx.relabel_nodes(G, mapping, copy=True)

    return G, hub_node
    # return G, 0  # Keep hub at node 0 for deterministic behavior


def create_wheel_graph(n: int, device: torch.device) -> Tuple[Data, int]:
    """Create a wheel graph with n nodes (n-1 rim nodes + 1 hub).

    Hub node position is randomized using node relabeling.

    Args:
        n (int): number of nodes for nx.wheel_graph
        device (torch.device): device to place tensors on

    Returns:
        Tuple[Data, int]: torch_geometric Data object and the actual hub node index

    """
    G = nx.wheel_graph(n)

    # Randomize hub node position
    G, hub_node = randomize_hub_node(G, n)

    # Convert to torch_geometric format
    edge_index = torch.tensor(list(G.edges()), device=device).t().contiguous()
    edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)  # Make undirected
    x = torch.ones(G.number_of_nodes(), 1, device=device)  # Simple node features
    return Data(x=x, edge_index=edge_index), hub_node  # Return actual hub node


def create_cycle_graph(n: int, device: torch.device) -> Tuple[Data, Optional[int]]:
    """Create a cycle graph with n nodes.

    Args:
        n (int): number of nodes for nx.cycle_graph
        device (torch.device): device to place tensors on

    Returns:
        Tuple[Data, Optional[int]]: torch_geometric Data object and None (no hub node)

    """
    G = nx.cycle_graph(n)
    edge_index = torch.tensor(list(G.edges()), device=device).t().contiguous()
    edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
    x = torch.ones(G.number_of_nodes(), 1, device=device)
    return Data(x=x, edge_index=edge_index), None  # No hub node


def create_two_connected_wheel_graph(
    n1: int, n2: int = None, device: torch.device = None, randomize_hubs: bool = True
) -> Tuple[Data, List[int]]:
    """
    Create two connected wheel graphs with optionally randomized hub positions.

    Args:
        n1 (int): number of nodes for first wheel (nx.wheel_graph)
        n2 (int, optional): number of nodes for second wheel. If None, uses n1
        device (torch.device): device to place tensors on
        randomize_hubs (bool): whether to randomize hub positions (default True)

    Returns:
        Tuple[Data, List[int]]: torch_geometric Data object and list of actual hub node indices [hub1, hub2]

    """
    if n2 is None:
        n2 = n1  # Backward compatibility
    G1 = nx.wheel_graph(n1)
    G2 = nx.wheel_graph(n2)

    # Optionally randomize hub positions in both wheels
    if randomize_hubs:
        G1, hub1 = randomize_hub_node(G1, n1)
        G2, hub2 = randomize_hub_node(G2, n2)
    else:
        hub1, hub2 = 0, 0  # Default hub positions for wheel graphs

    # Use disjoint_union to avoid node collisions
    G = nx.disjoint_union(G1, G2)

    # Connect the two graphs (using rim nodes, not hubs)
    rim1 = 1 if hub1 != 1 else 2  # Choose a rim node from first wheel
    rim2 = len(G1) + (1 if hub2 != 1 else 2)  # Choose a rim node from second wheel
    G.add_edge(rim1, rim2)

    edge_index = torch.tensor(list(G.edges()), device=device).t().contiguous()
    edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
    x = torch.ones(G.number_of_nodes(), 1, device=device)

    # Calculate actual hub node indices after disjoint_union
    # The hubs are determined before adding the inter-component connection
    # hub1 stays the same, hub2 gets offset by len(G1)
    actual_hub_nodes = [hub1, len(G1) + hub2]

    return Data(x=x, edge_index=edge_index), actual_hub_nodes


def create_two_connected_cycle_graph(
    n1: int, n2: int = None, device: torch.device = None
) -> Tuple[Data, Optional[List[int]]]:
    """
    Create two connected cycle graphs.

    Args:
        n1 (int): number of nodes for first cycle (nx.cycle_graph)
        n2 (int, optional): number of nodes for second cycle. If None, uses n1
        device (torch.device): device to place tensors on

    Returns:
        Tuple[Data, Optional[List[int]]]: torch_geometric Data object and None (no hub nodes)

    """
    if n2 is None:
        n2 = n1  # Backward compatibility
    G1 = nx.cycle_graph(n1)
    G2 = nx.cycle_graph(n2)

    # Use disjoint_union to avoid node collisions
    G = nx.disjoint_union(G1, G2)
    G.add_edge(0, len(G1))  # Connect the cycles

    edge_index = torch.tensor(list(G.edges()), device=device).t().contiguous()
    edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
    x = torch.ones(G.number_of_nodes(), 1, device=device)

    return Data(x=x, edge_index=edge_index), None


def create_mixed_graph(
    n1: int, n2: int = None, device: torch.device = None, randomize_hubs: bool = True
) -> Tuple[Data, List[int]]:
    """
    Create one wheel and one cycle connected with optionally randomized wheel hub.

    Args:
        n1 (int): number of nodes for wheel component
        n2 (int, optional): number of nodes for cycle component. If None, uses n1
        device (torch.device): device to place tensors on
        randomize_hubs (bool): whether to randomize hub position (default True)

    Returns:
        Tuple[Data, List[int]]: torch_geometric Data object and list of hub node indices (only wheel has hub)

    """
    if n2 is None:
        n2 = n1  # Backward compatibility
    G1 = nx.wheel_graph(n1)
    G2 = nx.cycle_graph(n2)

    # Optionally randomize hub position in wheel
    if randomize_hubs:
        G1, hub1 = randomize_hub_node(G1, n1)
    else:
        hub1 = 0  # Default hub position for wheel graph

    # Use disjoint_union to avoid node collisions
    G = nx.disjoint_union(G1, G2)

    # Connect wheel rim to cycle (avoid connecting hub)
    rim1 = 1 if hub1 != 1 else 2  # Choose a rim node from wheel
    G.add_edge(rim1, len(G1))  # Connect to first node of cycle

    edge_index = torch.tensor(list(G.edges()), device=device).t().contiguous()
    edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
    x = torch.ones(G.number_of_nodes(), 1, device=device)

    # Calculate actual hub node index after disjoint_union
    # hub1 stays the same since G1 comes first in disjoint_union
    hub_nodes = [hub1]  # Only wheel has hub

    return Data(x=x, edge_index=edge_index), hub_nodes
