"""Generate a stratified chord-vs-cycle dataset across multiple node counts,
mirroring the bridge dataset's gen_stratified_data design (src/scripts/edge/data.py).

Chord graph (label 1) = N-cycle + exactly one random chord (non-adjacent pair).
Cycle graph (label 0) = plain N-cycle.
node features = ones((N,1)); chord_edge stored as a [u,v] LongTensor on each chord graph.

Caps (per user request): training node counts <= 14, test node counts <= 16.
Test set is ONLY chord graphs (for edge-explanation eval) and is ordered ROUND-ROBIN
by size so the first `max_explanation_samples` explained graphs span every test size.

Logic for create_cycle_graph / nx_to_pyg_data copied from generate_chord_dataset.ipynb
so the on-disk format is identical to the original chord_data/.
"""
import json
import random
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import networkx as nx
from torch_geometric.data import Data
from torch_geometric.utils import from_networkx

# ----- configuration (mirror bridge, mixed parity; caps train<=14, test<=16) -----
TRAIN_ORDERS = [6, 7, 8, 10, 12, 14]   # node counts <= 14
TEST_ORDERS = [9, 11, 13, 16]          # node counts <= 16 (unseen in train)
TRAIN_COPIES = 14                      # 6 sizes x 14 x 2 classes = 168 train graphs
TEST_COPIES = 5                        # 4 sizes x 5 = 20 test graphs (chord only)
SEED = 49
MAX_TRAIN_NODES = 14
MAX_TEST_NODES = 16
OUT_DIR = Path(__file__).resolve().parent / "chord_data_n14_16"


def create_cycle_graph(n_nodes: int, add_chord: bool = False,
                       seed: Optional[int] = None) -> Tuple[nx.Graph, Optional[Tuple[int, int]]]:
    """Pure N-cycle (labels 0..N-1), optionally with one random chord (non-adjacent pair)."""
    G = nx.cycle_graph(n_nodes)
    chord_edge = None
    if add_chord:
        possible_chords = []
        for i in range(n_nodes):
            for j in range(i + 2, n_nodes):
                if (j - i == 1) or (i == 0 and j == n_nodes - 1):
                    continue
                possible_chords.append((i, j))
        if not possible_chords:
            raise ValueError(f"Cannot add chord to cycle with {n_nodes} nodes")
        if seed is not None:
            chord_idx = np.random.RandomState(seed).randint(0, len(possible_chords))
        else:
            chord_idx = random.randint(0, len(possible_chords) - 1)
        chord_edge = possible_chords[chord_idx]
        G.add_edge(*chord_edge)
    return G, chord_edge


def nx_to_pyg_data(G: nx.Graph, label: int,
                   chord_edge: Optional[Tuple[int, int]] = None) -> Data:
    nodes = sorted(G.nodes())
    n_nodes = len(nodes)
    assert nodes == list(range(n_nodes)), f"Nodes must be 0..n-1, got {nodes}"
    data = from_networkx(G)
    data.x = torch.ones((n_nodes, 1), dtype=torch.float32)
    data.y = torch.tensor([label], dtype=torch.long)
    if chord_edge is not None:
        data.chord_edge = torch.tensor([chord_edge[0], chord_edge[1]], dtype=torch.long)
    else:
        data.chord_edge = torch.tensor([], dtype=torch.long)
    return data


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)

    # ---- training data: order-major, then shuffle (mix sizes + classes) ----
    train_cycle, train_chord = [], []
    gid = 0
    for n in TRAIN_ORDERS:
        assert n <= MAX_TRAIN_NODES, f"{n} exceeds MAX_TRAIN_NODES={MAX_TRAIN_NODES}"
        for _ in range(TRAIN_COPIES):
            gc, _ = create_cycle_graph(n, add_chord=False, seed=1000 + gid * 2)
            train_cycle.append(nx_to_pyg_data(gc, 0, None))
            gh, ce = create_cycle_graph(n, add_chord=True, seed=1000 + gid * 2 + 1)
            train_chord.append(nx_to_pyg_data(gh, 1, ce))
            gid += 1
    train_data = train_cycle + train_chord
    random.shuffle(train_data)

    # ---- test data: chord-only, COPY-MAJOR so it's round-robin by size ----
    test_data = []
    gid = 0
    for copy in range(TEST_COPIES):
        for n in TEST_ORDERS:
            assert n <= MAX_TEST_NODES, f"{n} exceeds MAX_TEST_NODES={MAX_TEST_NODES}"
            gh, ce = create_cycle_graph(n, add_chord=True, seed=5000 + gid)
            test_data.append(nx_to_pyg_data(gh, 1, ce))
            gid += 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(train_data, OUT_DIR / "chord_train_dataset.pt")
    torch.save(test_data, OUT_DIR / "chord_test_dataset.pt")

    metadata = {
        "train_orders": TRAIN_ORDERS,
        "test_orders": TEST_ORDERS,
        "train_copies": TRAIN_COPIES,
        "test_copies": TEST_COPIES,
        "train_size": len(train_data),
        "test_size": len(test_data),
        "train_label_distribution": {"cycle": len(train_cycle), "chord": len(train_chord)},
        "test_label_distribution": {"cycle": 0, "chord": len(test_data)},
        "test_ordering": "round-robin by size (copy-major) so first-N explained graphs span all test sizes",
        "max_train_nodes": MAX_TRAIN_NODES,
        "max_test_nodes": MAX_TEST_NODES,
        "seed": SEED,
        "description": "Stratified chord vs cycle dataset (mirrors bridge gen_stratified_data), caps train<=14/test<=16",
        "label_0": "Cycle graph (no chord)",
        "label_1": "Chord graph (cycle + 1 chord edge)",
    }
    with open(OUT_DIR / "dataset_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved to {OUT_DIR}")
    print(f"  train: {len(train_data)} ({len(train_cycle)} cycle / {len(train_chord)} chord)")
    print(f"  test:  {len(test_data)} chord-only")
    print("  train size dist:", {n: sum(1 for d in train_data if d.x.size(0) == n) for n in TRAIN_ORDERS})
    print("  test  size dist:", {n: sum(1 for d in test_data if d.x.size(0) == n) for n in TEST_ORDERS})
    print("  first 10 test sizes (explained):", [int(test_data[i].x.size(0)) for i in range(min(10, len(test_data)))])
    print("  first 10 test chords:", [tuple(int(x) for x in test_data[i].chord_edge) for i in range(min(10, len(test_data)))])


if __name__ == "__main__":
    main()
