"""
Real-world molecular graph data for QGraphLIME experiments.

Loads a TUDataset molecular benchmark, filters it to graphs that fit the EQGC
statevector simulator, encodes atom types as two rotation angles (the EQGC
`init_u3` encoder reads exactly x[:, 0] and x[:, 1]), and extracts chemical
ground-truth motifs (nitro NO2 / amino NH2) for node- and edge-level evaluation.

See the experimental protocol for why each choice was made.
"""
from pathlib import Path

from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.datasets import TUDataset

# Default location of the already-downloaded TUDatasets in this repo.
DEFAULT_ROOT = str(Path(__file__).resolve().parents[1] / "scripts/graph/data")

# Atom symbol order of the one-hot node labels, per the TUDataset README.
ATOM_SYMBOLS: Dict[str, List[str]] = {
    "Mutagenicity": ["C", "O", "Cl", "H", "N", "F", "Br", "S", "P", "I", "Na", "K", "Li", "Ca"],
    "MUTAG": ["C", "N", "O", "F", "I", "Cl", "Br"],
}

# Molecular benchmarks with EXACT, label-defining ground truth
# (Sanchez-Lengeling et al., NeurIPS 2020, "Evaluating Attribution for Graph
# Neural Networks"; packaged by GraphXAI, Agarwal et al., Sci. Data 2023).
# Files: data/gxai/<name>.npz, downloaded unmodified from
# github.com/mims-harvard/GraphXAI/graphxai/datasets/real_world/.
# The label is a deterministic function of a substructure (e.g. Benzene: y = 1
# iff the molecule contains a benzene ring) and the ground truth is exactly that
# substructure's atoms. Unlike NO2/NH2 on Mutagenicity, the ground truth is therefore causal for the label by
# construction. See the experimental protocol.
GXAI_DATASETS = {"Benzene": "benzene", "FluorideCarbonyl": "fluoride_carbonyl",
                 "AlkaneCarbonyl": "alkane_carbonyl"}
GXAI_ROOT = str(__import__("pathlib").Path(__file__).resolve().parent / "data" / "gxai")
ATOM_SYMBOLS.update({k: ["C", "N", "O", "S", "F", "P", "Cl", "Br", "Na", "Ca", "I", "B", "H", "*"]
                     for k in GXAI_DATASETS})


# ---------------------------------------------------------------------------
# Ground-truth motifs
# ---------------------------------------------------------------------------
def _adjacency(data: Data) -> Dict[int, set]:
    """Undirected adjacency list from edge_index."""
    adj: Dict[int, set] = {i: set() for i in range(data.num_nodes)}
    ei = data.edge_index.cpu().numpy()
    for u, v in zip(ei[0], ei[1]):
        adj[int(u)].add(int(v))
        adj[int(v)].add(int(u))
    return adj


def extract_motifs(data: Data, symbols: List[str]) -> Dict[str, object]:
    """
    Find nitro (NO2) and amino (NH2) groups.

    These are the ground-truth explanations used for Mutagenicity throughout the
    GNN-explainability literature (GNNExplainer, PGExplainer, SubgraphX). A
    nitro group is an N atom bonded to at least two O atoms; an amino group is
    an N atom bonded to at least two H atoms.

    Returns:
        dict with
          - motif_nodes: sorted list of node indices in any NO2/NH2 group
          - motif_edges: list of (u, v) undirected bonds inside those groups
          - n_no2 / n_nh2: group counts
          - has_motif: whether any motif is present
    """
    types = data.x.argmax(1).cpu().tolist()
    adj = _adjacency(data)

    nodes: set = set()
    edges: set = set()
    n_no2 = 0
    n_nh2 = 0

    for i in range(data.num_nodes):
        if symbols[types[i]] != "N":
            continue
        oxygens = [j for j in adj[i] if symbols[types[j]] == "O"]
        hydrogens = [j for j in adj[i] if symbols[types[j]] == "H"]

        if len(oxygens) >= 2:
            n_no2 += 1
            nodes.add(i)
            nodes.update(oxygens)
            for j in oxygens:
                edges.add((min(i, j), max(i, j)))

        if len(hydrogens) >= 2:
            n_nh2 += 1
            nodes.add(i)
            nodes.update(hydrogens)
            for j in hydrogens:
                edges.add((min(i, j), max(i, j)))

    return {
        "motif_nodes": sorted(nodes),
        "motif_edges": sorted(edges),
        "n_no2": n_no2,
        "n_nh2": n_nh2,
        "has_motif": len(nodes) > 0,
    }


# ---------------------------------------------------------------------------
# Feature encoding
# ---------------------------------------------------------------------------
def encode_atom_angles(data: Data, n_types: int, bloch_injective: bool = False) -> torch.Tensor:
    """
    Map the one-hot atom type to the two angles the EQGC encoder consumes.

    EQGC's `init_u3` builds the single-qubit state
        |psi> = cos(x0) |0> + e^{i x1} sin(x0) |1>
    and therefore reads only x[:, 0] and x[:, 1]. Feeding raw one-hot vectors
    would collapse all 14 atom types onto at most 4 distinct states (see
    plateau analysis). Instead we place atom type k on a distinct point
    of the Bloch sphere:

        theta_k = pi * (k + 1) / (n_types + 1)   in (0, pi)
        phi_k   = 2 * pi * k / n_types           in [0, 2pi)

    theta avoids the poles (0 and pi) so every type yields a genuine
    superposition, and phi separates the types in relative phase. The map is
    fixed (not learned), so no label information leaks.

    CAVEAT (found 2026-09-22): the map is injective on the ANGLES but not always
    on the quantum STATES. theta ranges over (0, pi), so the Bloch polar angle
    2*theta wraps past the south pole, and theta_a = pi - theta_b with
    phi_a = phi_b + pi prepare the same state up to a global phase. That
    happens for n_types = 2 (off == on: fatal, the circuit cannot see the
    feature), 14 (Mutagenicity H == Na; GraphXAI S == I). Checked on the data:
    Na is 9 of 5389 atoms in Mutagenicity <= 14 atoms; I does not occur in
    Benzene <= 14; the aromatic encoding (28 types) has no collision. The
    default is kept so that already-trained models see their training inputs.

    bloch_injective=True uses theta in (0, pi/2) (polar angle in (0, pi)), for
    which distinct (theta, phi) pairs are distinct states, and the masked value
    (0, 0) = |0> is the pole, which no real feature reaches. Used by every
    dataset introduced after the finding (GridSquare).
    """
    k = data.x.argmax(1).to(torch.float32)
    if bloch_injective:
        theta = (torch.pi / 2.0) * (k + 1.0) / (n_types + 1.0)
        phi = 2.0 * torch.pi * k / float(n_types)
        return torch.stack([theta, phi], dim=1)
    theta = torch.pi * (k + 1.0) / (n_types + 1.0)
    phi = 2.0 * torch.pi * k / float(n_types)
    return torch.stack([theta, phi], dim=1)


# ---------------------------------------------------------------------------
# Dataset construction
# ---------------------------------------------------------------------------
def load_real_dataset(
    name: str = "Mutagenicity",
    root: str = DEFAULT_ROOT,
    max_nodes: int = 14,
    min_nodes: int = 4,
    encode_angles: bool = True,
    verbose: bool = True,
    aromatic: bool = False,
) -> Tuple[List[Data], Dict[str, object]]:
    """
    Load and filter a molecular TUDataset for EQGC.

    Every returned graph carries:
      - x: (n, 2) angle features (or the original one-hot if encode_angles=False)
      - y: float32 scalar label (BCEWithLogitsLoss convention, matching the
           synthetic QGraphLIME experiments)
      - motif_nodes / motif_edges / has_motif: chemical ground truth
      - orig_atom_types, orig_index: provenance for plotting and auditing

    Args:
        name: TUDataset name ("Mutagenicity" or "MUTAG")
        root: dataset root directory
        max_nodes: node-count cap set by the statevector simulator
        min_nodes: drop degenerate tiny graphs
        encode_angles: apply the two-angle atom encoding
        verbose: print a summary

    Returns:
        (graphs, info)
    """
    if name in SYNTHETIC_CASES:
        return load_synthetic_case(name, verbose=verbose)
    if name in QM9_CYCLES:
        return load_qm9_cycle(name, max_nodes=max_nodes, min_nodes=min_nodes, verbose=verbose)
    if name in QM9_RULES:
        return load_qm9_rule(name, max_nodes=max_nodes, min_nodes=min_nodes,
                             encode_angles=encode_angles, verbose=verbose)
    if name == "GridSquare":
        return load_grid_square(max_nodes=max_nodes, encode_angles=encode_angles,
                                verbose=verbose)
    if name in GXAI_DATASETS:
        return load_gxai_dataset(name, max_nodes=max_nodes, min_nodes=min_nodes,
                                 encode_angles=encode_angles, verbose=verbose,
                                 aromatic=aromatic)
    if aromatic:
        raise ValueError("aromatic flag needs bond types; only the GraphXAI datasets carry them")
    if name not in ATOM_SYMBOLS:
        raise ValueError(f"Unknown dataset {name!r}; expected one of {list(ATOM_SYMBOLS)}")

    symbols = ATOM_SYMBOLS[name]
    dataset = TUDataset(root=root, name=name)
    n_types = dataset.num_node_features

    graphs: List[Data] = []
    for idx, d in enumerate(dataset):
        if not (min_nodes <= d.num_nodes <= max_nodes):
            continue
        if d.edge_index.numel() == 0:
            continue

        motifs = extract_motifs(d, symbols)
        x = encode_atom_angles(d, n_types) if encode_angles else d.x.clone().float()

        g = Data(x=x, edge_index=d.edge_index.clone())
        g.y = torch.tensor([float(int(d.y))], dtype=torch.float32)
        g.motif_nodes = motifs["motif_nodes"]
        g.motif_edges = motifs["motif_edges"]
        g.has_motif = motifs["has_motif"]
        g.n_no2 = motifs["n_no2"]
        g.n_nh2 = motifs["n_nh2"]
        g.orig_atom_types = [symbols[t] for t in d.x.argmax(1).cpu().tolist()]
        g.orig_index = idx
        graphs.append(g)

    labels = [int(g.y.item()) for g in graphs]
    counts = Counter(labels)
    majority = max(counts.values()) / len(graphs) if graphs else 0.0

    info = {
        "dataset": name,
        "max_nodes": max_nodes,
        "min_nodes": min_nodes,
        "n_graphs": len(graphs),
        "class_counts": dict(sorted(counts.items())),
        "majority_baseline": majority,
        "n_with_motif": sum(1 for g in graphs if g.has_motif),
        "atom_symbols": symbols,
        "n_atom_types": n_types,
        "encode_angles": encode_angles,
        "nodes_min": int(min(g.num_nodes for g in graphs)) if graphs else 0,
        "nodes_max": int(max(g.num_nodes for g in graphs)) if graphs else 0,
        "nodes_mean": float(np.mean([g.num_nodes for g in graphs])) if graphs else 0.0,
    }

    if verbose:
        print(f"[data] {name}: {info['n_graphs']} graphs with {min_nodes}-{max_nodes} nodes")
        print(f"[data]   class counts   : {info['class_counts']}  (majority {majority:.1%})")
        print(f"[data]   with NO2/NH2   : {info['n_with_motif']}")
        print(f"[data]   nodes          : min {info['nodes_min']}, mean {info['nodes_mean']:.1f}, max {info['nodes_max']}")
        print(f"[data]   node features  : {x.shape[1]} ({'angles' if encode_angles else 'one-hot'})")

    return graphs, info


def load_gxai_dataset(
    name: str,
    max_nodes: int = 14,
    min_nodes: int = 4,
    encode_angles: bool = True,
    balance_seed: int = 0,
    verbose: bool = True,
    aromatic: bool = False,
) -> Tuple[List[Data], Dict[str, object]]:
    """
    Load a GraphXAI / Sanchez-Lengeling ground-truth molecular benchmark.

    Returns the same fields as the TUDataset path, so training, explanation
    and plotting code are unchanged:
      - motif_nodes: union of all ground-truth substructures (every benzene
        ring in the molecule; a molecule with two rings has two equally valid
        explanations, and either one alone is sufficient for y = 1)
      - motif_edges: bonds with both ends inside the SAME ground-truth
        substructure (GraphXAI's edge_mask_from_node_mask, applied per
        substructure so a bond joining two rings is not counted)
      - has_motif: == (y == 1) by construction

    Class balance: after the size filter these sets are heavily imbalanced
    (Benzene <= 14 atoms: 13% positive), because small molecules rarely carry
    the motif. We keep every positive and draw an equal number of negatives with
    a FIXED seed (balance_seed, independent of the training seed, so all seeds
    train on the same molecules). GraphXAI downsamples its AlkaneCarbonyl
    loader for the same reason. A balanced set makes accuracy meaningful
    (majority = 50%) instead of rewarding the all-negative predictor.

    aromatic=True adds the per-atom aromaticity flag (an atom is aromatic iff
    it has an aromatic bond in the dataset's own bond features; column 3 of the
    one-hot edge features, verified against RDKit on 13,002 bonds). This is the
    standard `is_aromatic` atom feature (one of OGB's 9 atom features, RDKit).
    It is derived from the input graph only, never from the label. With angles
    the (atom type, aromatic) pair is one of 2K categories in the same
    injective angle map; with one-hot it is one extra column. Why it is needed
    and what it makes learnable: the experimental protocol.
    """
    d = np.load(f"{GXAI_ROOT}/{GXAI_DATASETS[name]}.npz", allow_pickle=True)
    att, X, Y = d["attr"], d["X"][0], d["y"]
    symbols = ATOM_SYMBOLS[name]
    n_types = len(symbols)

    pos, neg = [], []
    for idx in range(len(X)):
        n = X[idx]["nodes"].shape[0]
        if not (min_nodes <= n <= max_nodes) or X[idx]["senders"].size == 0:
            continue
        (pos if int(Y[idx][0]) == 1 else neg).append(idx)
    n_pos_all, n_neg_all = len(pos), len(neg)
    rng = np.random.RandomState(balance_seed)
    neg = sorted(rng.choice(neg, size=min(len(pos), len(neg)), replace=False).tolist())
    keep = sorted(pos + neg)

    graphs: List[Data] = []
    for idx in keep:
        xi = X[idx]
        onehot = torch.from_numpy(np.asarray(xi["nodes"], dtype=np.float32))
        ei = torch.stack([torch.from_numpy(xi["senders"]).long(),
                          torch.from_numpy(xi["receivers"]).long()])
        arom = torch.zeros(onehot.size(0), dtype=torch.bool)
        abond = np.asarray(xi["edges"]).argmax(1) == 3
        arom[torch.from_numpy(xi["senders"][abond]).long()] = True
        arom[torch.from_numpy(xi["receivers"][abond]).long()] = True
        if aromatic:
            cat = onehot.argmax(1) + n_types * arom.long()      # 2K categories
            raw = Data(x=torch.nn.functional.one_hot(cat, 2 * n_types).float(), edge_index=ei)
            feat_onehot = torch.cat([onehot, arom.float().unsqueeze(1)], dim=1)
            enc_types = 2 * n_types
        else:
            raw, feat_onehot, enc_types = Data(x=onehot, edge_index=ei), onehot, n_types
        gt = np.asarray(att[idx][0]["nodes"]) > 0            # (n, n_explanations)
        und = {(min(u, v), max(u, v)) for u, v in ei.t().tolist() if u != v}
        m_nodes, m_edges = set(), set()
        for j in range(gt.shape[1]):
            s_j = set(np.where(gt[:, j])[0].tolist())
            m_nodes |= s_j
            m_edges |= {e for e in und if e[0] in s_j and e[1] in s_j}

        g = Data(x=encode_atom_angles(raw, enc_types) if encode_angles else feat_onehot.clone(),
                 edge_index=ei)
        g.aromatic = arom.tolist()
        y = int(Y[idx][0])
        g.y = torch.tensor([float(y)], dtype=torch.float32)
        g.motif_nodes = sorted(m_nodes)
        g.motif_edges = sorted(m_edges)
        g.has_motif = len(m_nodes) > 0
        g.n_gt_substructures = int(gt[:, gt.any(0)].shape[1]) if gt.size else 0
        g.orig_atom_types = [symbols[t] for t in onehot.argmax(1).tolist()]
        g.orig_index = idx
        graphs.append(g)
        assert g.has_motif == (y == 1), f"{name} #{idx}: ground truth does not match label"

    counts = Counter(int(g.y.item()) for g in graphs)
    info = {
        "dataset": name, "max_nodes": max_nodes, "min_nodes": min_nodes,
        "n_graphs": len(graphs), "class_counts": dict(sorted(counts.items())),
        "majority_baseline": max(counts.values()) / len(graphs),
        "before_balancing": {"pos": n_pos_all, "neg": n_neg_all},
        "balance_seed": balance_seed, "aromatic_flag": aromatic,
        "n_with_motif": sum(1 for g in graphs if g.has_motif),
        "atom_symbols": symbols, "n_atom_types": n_types, "encode_angles": encode_angles,
        "nodes_min": int(min(g.num_nodes for g in graphs)),
        "nodes_max": int(max(g.num_nodes for g in graphs)),
        "nodes_mean": float(np.mean([g.num_nodes for g in graphs])),
    }
    if verbose:
        print(f"[data] {name}: {len(graphs)} graphs ({min_nodes}-{max_nodes} atoms), "
              f"balanced from {n_pos_all} pos / {n_neg_all} neg; classes {info['class_counts']}")
    return graphs, info


# Rule-labelled tasks on real QM9 molecules.
# Label = presence of a chemical substructure (Sanchez-Lengeling et al. 2020
# methodology, as for Benzene); ground truth = that substructure's atoms/bonds.
QM9_RULES = {"QM9_NO": "[#7]~[#8]", "QM9_NN": "[#7]~[#7]"}
QM9_SMILES = str(Path(__file__).resolve().parents[1] / "data/QM9_gt/label.npy")


# Structure-only rule tasks on real QM9 molecular graphs (section 14): the label
# is a property of the graph alone, so node features are constant, as in the
# paper's synthetic experiments (EQGC with init_u3=False never reads them).
QM9_CYCLES = {"QM9_C3": 3, "QM9_C4": 4}


# The paper's synthetic cases, loaded through this pipeline so a SECOND model
# (mp-qgnn) can be trained and explained on exactly the datasets EQGC used.
# Generators and node counts are taken from node/run_eqgc.py run_case_1_1 /
# run_case_1_2 (section 17).
SYNTHETIC_CASES = {"Syn_Case1": "hub", "Syn_Case2": "twohub",
                   "Syn_Case3": "bridge", "Syn_Case4": "chord"}


def load_synthetic_case(name: str = "Syn_Case1", verbose: bool = True):
    """
    Case 1: cycles (y=0, n in 6,7,8,10,11) vs wheels (y=1, n+1); test = 40 wheels
    (n in 5,9,12,13), ground truth = the hub node.
    Case 2: two-connected cycles (y=0) vs two-connected wheels and mixed graphs
    (y=1), train n1,n2 in 4,6,7 with n1+n2<=12; test = two-connected wheels
    (n1,n2 in 5,8, n1+n2<=16), ground truth = the two hub nodes.
    10 samples per configuration, exactly as in run_eqgc.py.

    Node features are constant (the paper's synthetic setting), so the label
    depends on structure alone. Train and test graphs are returned together with
    a fixed `split_idx` so stratified_split is bypassed: the paper's test set is
    a separate generator call (wheels only), not a random split.
    """
    import sys, pathlib
    node_dir = str(pathlib.Path(__file__).resolve().parent.parent / "node")
    if node_dir not in sys.path:
        sys.path.insert(0, node_dir)
    from data import (create_wheel_graph, create_cycle_graph, create_mixed_graph,
                      create_two_connected_wheel_graph, create_two_connected_cycle_graph)
    dev = torch.device("cpu")
    graphs: List[Data] = []
    train_idx: List[int] = []
    test_idx: List[int] = []

    def add(d, y, targets, is_test):
        g = Data(x=torch.ones(d.x.size(0), 1), edge_index=d.edge_index.cpu().clone())
        g.y = torch.tensor([float(y)], dtype=torch.float32)
        g.motif_nodes = sorted(int(t) for t in targets)
        und = {(min(int(u), int(v)), max(int(u), int(v)))
               for u, v in g.edge_index.t().tolist() if u != v}
        tset = set(g.motif_nodes)
        if SYNTHETIC_CASES[name] in ("bridge", "chord") and len(tset) == 2:
            # edge-level cases: the ground truth is exactly the bridge/chord edge
            g.motif_edges = [tuple(sorted(tset))]
        else:
            g.motif_edges = sorted(e for e in und if e[0] in tset or e[1] in tset)
        g.has_motif = bool(g.motif_nodes)
        g.orig_atom_types = ["v"] * g.x.size(0)
        g.orig_index = len(graphs)
        (test_idx if is_test else train_idx).append(g.orig_index)
        graphs.append(g)

    if SYNTHETIC_CASES[name] == "bridge":
        # Case 3: two cycles joined by a bridge edge (y=1) vs two disjoint cycles
        # (y=0). Generator, node counts and copies from edge/run_eqgc_edge.py
        # (train 6,7,8,10,11,12; test 9,11,12; 5 samples per configuration,
        # seed 49). Ground truth = the bridge edge and its two endpoints.
        # Load edge/data.py by path: the name "data" already resolves to
        # node/data.py in this process.
        import importlib.util
        _f = pathlib.Path(__file__).resolve().parent.parent / "edge" / "data.py"
        _spec = importlib.util.spec_from_file_location("edge_data", _f)
        edata = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(edata)
        tr, te, tr_t, te_t = edata.gen_stratified_data(
            train_node_counts=[6, 7, 8, 10, 11, 12], test_node_counts=[9, 11, 12],
            samples_per_config=5, seed=49, verbose=False)
        for split, (ds, ts) in (("train", (tr, tr_t)), ("test", (te, te_t))):
            for d, t in zip(ds, ts):
                add(d, int(d.y.item()), t or [], split == "test")
    elif SYNTHETIC_CASES[name] == "chord":
        # Case 4: cycle with a chord (y=1) vs plain cycle (y=0); the paper's saved
        # datasets (edge/chord/chord_data/*.pt). Ground truth = the chord edge and
        # its endpoints (stored per graph as `chord_edge`).
        cdir = pathlib.Path(__file__).resolve().parent.parent / "edge" / "chord" / "chord_data"
        for split, f in (("train", "chord_train_dataset.pt"), ("test", "chord_test_dataset.pt")):
            for d in torch.load(cdir / f, weights_only=False):
                ce = getattr(d, "chord_edge", None)
                t = [int(v) for v in ce.tolist()] if ce is not None and int(d.y.item()) == 1 else []
                add(d, int(d.y.item()), t, split == "test")
    elif SYNTHETIC_CASES[name] == "hub":
        for n in [6, 7, 8, 10, 11]:
            for _ in range(10):
                add(create_cycle_graph(n, device=dev)[0], 0, [], False)
        for n in [i + 1 for i in [6, 7, 8, 10, 11]]:
            for _ in range(10):
                d, hub = create_wheel_graph(n, device=dev)
                add(d, 1, [hub] if hub is not None else [], False)
        for n in [5, 9, 12, 13]:
            for _ in range(10):
                d, hub = create_wheel_graph(n, device=dev)
                add(d, 1, [hub] if hub is not None else [], True)
    else:
        for n1 in [4, 6, 7]:
            for n2 in [4, 6, 7]:
                if n1 + n2 > 12:
                    continue
                for _ in range(10):
                    add(create_two_connected_wheel_graph(n1, n2, device=dev, randomize_hubs=False)[0], 1, [], False)
                    add(create_two_connected_cycle_graph(n1, n2, device=dev)[0], 0, [], False)
                    add(create_mixed_graph(n1, n2, device=dev, randomize_hubs=False)[0], 1, [], False)
        for n1 in [5, 8]:
            for n2 in [5, 8]:
                if n1 + n2 > 16:
                    continue
                for _ in range(10):
                    d, hubs = create_two_connected_wheel_graph(n1, n2, device=dev, randomize_hubs=False)
                    add(d, 1, hubs or [], True)

    counts = Counter(int(g.y.item()) for g in graphs)
    info = {
        "dataset": name, "case": SYNTHETIC_CASES[name],
        "n_graphs": len(graphs), "class_counts": dict(sorted(counts.items())),
        "majority_baseline": max(counts.values()) / len(graphs),
        "n_train": len(train_idx), "n_test": len(test_idx),
        "fixed_split": {"train": train_idx, "test": test_idx},
        "n_with_motif": sum(1 for g in graphs if g.has_motif),
        "node_features": "constant 1", "max_nodes": max(g.num_nodes for g in graphs),
        "min_nodes": min(g.num_nodes for g in graphs),
        "nodes_min": min(g.num_nodes for g in graphs), "nodes_max": max(g.num_nodes for g in graphs),
        "nodes_mean": float(np.mean([g.num_nodes for g in graphs])),
    }
    if verbose:
        print(f"[data] {name}: {len(graphs)} graphs ({len(train_idx)} train / {len(test_idx)} test), "
              f"classes {info['class_counts']}, nodes {info['nodes_min']}-{info['nodes_max']}")
    return graphs, info


def load_qm9_cycle(
    name: str = "QM9_C3",
    max_nodes: int = 9,
    min_nodes: int = 4,
    per_class: int = 500,
    balance_seed: int = 0,
    verbose: bool = True,
) -> Tuple[List[Data], Dict[str, object]]:
    """
    y = 1 iff the heavy-atom graph contains a chordless cycle of length L
    (QM9_C3: triangle / 3-membered ring; QM9_C4: 4-membered ring). Purely
    graph-theoretic (networkx.chordless_cycles); atom and bond types unused.

    Ground truth: nodes and edges of every chordless L-cycle.

    Matching: positives and negatives are paired within each (n_atoms,
    n_bonds) group, so both classes have the same size and the same number of
    independent cycles (m - n + 1); counting nodes/edges is at chance. The
    model has to tell cycle LENGTH apart.

    Node features: constant 1 (the paper's synthetic setup). With
    encode_angles the (1-type) angle map would be meaningless, so x is the
    same constant either way.
    """
    import networkx as nx
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    L = QM9_CYCLES[name]
    smiles = np.load(QM9_SMILES, allow_pickle=True).ravel()

    groups: Dict[Tuple[int, int], Dict[int, List[int]]] = {}
    for idx, smi in enumerate(smiles):
        m = Chem.MolFromSmiles(str(smi))
        if m is None or not (min_nodes <= m.GetNumAtoms() <= max_nodes) or m.GetNumBonds() == 0:
            continue
        H = nx.Graph(); H.add_nodes_from(range(m.GetNumAtoms()))
        H.add_edges_from((b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in m.GetBonds())
        y = int(any(len(c) == L for c in nx.chordless_cycles(H, length_bound=L)))
        groups.setdefault((H.number_of_nodes(), H.number_of_edges()), {0: [], 1: []})[y].append(idx)

    rng = np.random.RandomState(balance_seed)
    pairs: List[Tuple[int, int]] = []
    for key in sorted(groups):
        g = groups[key]; m_ = min(len(g[0]), len(g[1]))
        if m_:
            pairs += list(zip(rng.choice(g[1], m_, replace=False).tolist(),
                              rng.choice(g[0], m_, replace=False).tolist()))
    n_pairs_available = len(pairs)
    sel = rng.choice(len(pairs), size=min(per_class, len(pairs)), replace=False)
    keep = sorted([i for k in sel for i in pairs[k]])

    graphs: List[Data] = []
    for idx in keep:
        m = Chem.MolFromSmiles(str(smiles[idx]))
        und = sorted((min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()), max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
                     for b in m.GetBonds())
        H = nx.Graph(); H.add_nodes_from(range(m.GetNumAtoms())); H.add_edges_from(und)
        cyc = [c for c in nx.chordless_cycles(H, length_bound=L) if len(c) == L]
        gt_nodes = sorted({v for c in cyc for v in c})
        gt_edges = sorted({e for c in cyc for e in und if e[0] in c and e[1] in c})
        ei = torch.tensor([[u for u, v in und] + [v for u, v in und],
                           [v for u, v in und] + [u for u, v in und]], dtype=torch.long)
        g = Data(x=torch.ones(m.GetNumAtoms(), 1), edge_index=ei)
        y = int(bool(cyc))
        g.y = torch.tensor([float(y)], dtype=torch.float32)
        g.motif_nodes = gt_nodes
        g.motif_edges = gt_edges
        g.has_motif = bool(gt_nodes)
        g.orig_atom_types = [a.GetSymbol() for a in m.GetAtoms()]   # plotting labels only
        g.orig_index = int(idx)
        g.smiles = str(smiles[idx])
        assert g.has_motif == (y == 1)
        graphs.append(g)

    counts = Counter(int(g.y.item()) for g in graphs)
    info = {
        "dataset": name, "rule": f"chordless {L}-cycle", "max_nodes": max_nodes, "min_nodes": min_nodes,
        "n_graphs": len(graphs), "class_counts": dict(sorted(counts.items())),
        "majority_baseline": max(counts.values()) / len(graphs),
        "size_matched_pairs_available": n_pairs_available, "balance_seed": balance_seed,
        "n_with_motif": sum(1 for g in graphs if g.has_motif), "node_features": "constant 1",
        "nodes_min": int(min(g.num_nodes for g in graphs)), "nodes_max": int(max(g.num_nodes for g in graphs)),
        "nodes_mean": float(np.mean([g.num_nodes for g in graphs])),
    }
    if verbose:
        print(f"[data] {name}: {len(graphs)} molecular graphs {info['class_counts']} "
              f"((n,m)-matched, from {n_pairs_available} pairs)")
    return graphs, info


def load_qm9_rule(
    name: str = "QM9_NO",
    max_nodes: int = 9,
    min_nodes: int = 4,
    per_class: int = 500,
    balance_seed: int = 0,
    encode_angles: bool = True,
    verbose: bool = True,
) -> Tuple[List[Data], Dict[str, object]]:
    """
    Real molecules (QM9: <= 9 heavy atoms, so <= 9 qubits) with a label defined
    by a substructure rule and node/edge ground truth = the matched atoms/bonds.

    QM9_NO: y = 1 iff the molecule has a nitrogen-oxygen bond (any order: N-O,
    N=O, aromatic; nitro groups, oximes, isoxazoles, N-oxides). QM9_NN likewise
    for N-N. Both rules depend only on atom types and which atoms are bonded,
    i.e. on exactly what the EQGC circuit receives (atom-type angles and one
    untyped edge gate per bond); no bond-order feature is needed.

    Composition matching: molecules are grouped by heavy-atom composition (e.g.
    C4 N1 O2) and every group contributes equally many positives and negatives
    (fixed seed). Negatives therefore contain N and O too -- just not bonded --
    so atom-type counting is at chance by construction and the model must use
    adjacency. per_class positives and negatives are drawn in total.

    Heavy atoms only (hydrogens implicit, as in QM9's SMILES).
    """
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    symbols = ["C", "N", "O", "F"]
    patt = Chem.MolFromSmarts(QM9_RULES[name])
    smiles = np.load(QM9_SMILES, allow_pickle=True).ravel()

    groups: Dict[Tuple, Dict[int, List[int]]] = {}
    for idx, smi in enumerate(smiles):
        m = Chem.MolFromSmiles(str(smi))
        if m is None or not (min_nodes <= m.GetNumAtoms() <= max_nodes):
            continue
        if any(a.GetSymbol() not in symbols for a in m.GetAtoms()) or m.GetNumBonds() == 0:
            continue
        comp = tuple(sorted(Counter(a.GetSymbol() for a in m.GetAtoms()).items()))
        y = int(m.HasSubstructMatch(patt))
        groups.setdefault(comp, {0: [], 1: []})[y].append(idx)

    # Equal positives/negatives per composition, then a fixed-seed subsample.
    rng = np.random.RandomState(balance_seed)
    pairs: List[Tuple[int, int]] = []
    for comp in sorted(groups):
        g = groups[comp]
        m_ = min(len(g[0]), len(g[1]))
        if m_ == 0:
            continue
        pos = rng.choice(g[1], m_, replace=False); neg = rng.choice(g[0], m_, replace=False)
        pairs += list(zip(pos.tolist(), neg.tolist()))
    n_pairs_available = len(pairs)
    sel = rng.choice(len(pairs), size=min(per_class, len(pairs)), replace=False)
    keep = sorted([i for k in sel for i in pairs[k]])

    graphs: List[Data] = []
    for idx in keep:
        m = Chem.MolFromSmiles(str(smiles[idx]))
        types = [symbols.index(a.GetSymbol()) for a in m.GetAtoms()]
        onehot = torch.nn.functional.one_hot(torch.tensor(types), len(symbols)).float()
        und = sorted((min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()), max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
                     for b in m.GetBonds())
        ei = torch.tensor([[u for u, v in und] + [v for u, v in und],
                           [v for u, v in und] + [u for u, v in und]], dtype=torch.long)
        matches = m.GetSubstructMatches(patt)
        gt_nodes = sorted({a for mt in matches for a in mt})
        gt_edges = sorted({(min(mt), max(mt)) for mt in matches})
        g = Data(x=encode_atom_angles(Data(x=onehot), len(symbols), bloch_injective=True)
                 if encode_angles else onehot.clone(), edge_index=ei)
        y = int(bool(matches))
        g.y = torch.tensor([float(y)], dtype=torch.float32)
        g.motif_nodes = gt_nodes
        g.motif_edges = gt_edges
        g.has_motif = bool(gt_nodes)
        g.orig_atom_types = [symbols[t] for t in types]
        g.orig_index = int(idx)
        g.smiles = str(smiles[idx])
        assert g.has_motif == (y == 1)
        graphs.append(g)

    counts = Counter(int(g.y.item()) for g in graphs)
    info = {
        "dataset": name, "rule_smarts": QM9_RULES[name], "max_nodes": max_nodes,
        "min_nodes": min_nodes, "n_graphs": len(graphs), "class_counts": dict(sorted(counts.items())),
        "majority_baseline": max(counts.values()) / len(graphs),
        "composition_matched_pairs_available": n_pairs_available, "balance_seed": balance_seed,
        "n_with_motif": sum(1 for g in graphs if g.has_motif),
        "atom_symbols": symbols, "n_atom_types": len(symbols), "encode_angles": encode_angles,
        "nodes_min": int(min(g.num_nodes for g in graphs)), "nodes_max": int(max(g.num_nodes for g in graphs)),
        "nodes_mean": float(np.mean([g.num_nodes for g in graphs])),
    }
    if verbose:
        print(f"[data] {name}: {len(graphs)} molecules {info['class_counts']} "
              f"(composition-matched, from {n_pairs_available} pairs)")
    return graphs, info


def load_grid_square(
    rows: int = 3,
    cols: int = 4,
    per_class_per_count: int = 25,
    balance_seed: int = 0,
    max_nodes: int = 14,
    encode_angles: bool = True,
    verbose: bool = True,
) -> Tuple[List[Data], Dict[str, object]]:
    """
    Synthetic FEATURE-explanation benchmark adapted from StGraphLIME's grid
    example (StGraphLIME/examples/grid/data.py).

    Original: a fixed 4x4 grid graph, one binary feature per node ("on"/"off");
    the class depends on whether the on-nodes form a 2x2 square, a line, both or
    nothing. Structure never varies, so what must be explained is which nodes'
    FEATURES drive the prediction.

    Adaptation:
      * 3x4 grid (12 qubits); 4x4 = 16 qubits runs out of memory in training.
      * Binary label y = 1 iff some 2x2 block is all "on" (original classes
        square and line+square vs line and empty); ground truth = the nodes of
        every all-on 2x2 block, computed from the rule, so it is causal.
      * All 2^(rows*cols) patterns are enumerated and labelled by the rule. For
        every number of on-nodes, equally many positives and negatives are drawn
        (fixed seed), so the on-count carries no class information and a
        counting shortcut scores exactly chance. Positives therefore contain
        irrelevant "distractor" on-nodes -- the generalisation of the original
        line+square class. Every graph is unique (the original repeated the
        empty grid 10 times, which leaks across a train/test split).
      * Features: type 0 = off, 1 = on, through the angle map with
        bloch_injective=True (the default map sends off and on to the SAME
        quantum state; see encode_atom_angles); masked (feature level) =
        (0, 0) = |0>, distinct from both.
    """
    n = rows * cols
    if n > max_nodes:
        raise ValueError(f"{rows}x{cols} grid needs {n} qubits > max_nodes {max_nodes}")
    idx = lambda r, c: r * cols + c
    blocks = [(idx(r, c), idx(r, c + 1), idx(r + 1, c), idx(r + 1, c + 1))
              for r in range(rows - 1) for c in range(cols - 1)]
    und = sorted({(idx(r, c), idx(r, c + 1)) for r in range(rows) for c in range(cols - 1)}
                 | {(idx(r, c), idx(r + 1, c)) for r in range(rows - 1) for c in range(cols)})
    ei = torch.tensor([[u for u, v in und] + [v for u, v in und],
                       [v for u, v in und] + [u for u, v in und]], dtype=torch.long)

    by_count: Dict[Tuple[int, int], List[int]] = {}
    for code in range(1 << n):
        on = [(code >> b) & 1 for b in range(n)]
        y = int(any(all(on[v] for v in blk) for blk in blocks))
        by_count.setdefault((sum(on), y), []).append(code)

    rng = np.random.RandomState(balance_seed)
    chosen: List[Tuple[int, int]] = []
    for c in range(n + 1):
        pos, neg = by_count.get((c, 1), []), by_count.get((c, 0), [])
        m = min(len(pos), len(neg), per_class_per_count)
        for lab, pool in ((1, pos), (0, neg)):
            chosen += [(int(code), lab) for code in rng.choice(pool, size=m, replace=False)]
    chosen.sort()

    graphs: List[Data] = []
    for code, y in chosen:
        on = np.array([(code >> b) & 1 for b in range(n)])
        onehot = torch.nn.functional.one_hot(torch.as_tensor(on), 2).float()
        raw = Data(x=onehot, edge_index=ei)
        gt_nodes = sorted({v for blk in blocks if on[list(blk)].all() for v in blk})
        gt_blocks = [set(blk) for blk in blocks if on[list(blk)].all()]
        g = Data(x=encode_atom_angles(raw, 2, bloch_injective=True) if encode_angles else onehot.clone(),
                 edge_index=ei.clone())
        g.y = torch.tensor([float(y)], dtype=torch.float32)
        g.motif_nodes = gt_nodes
        g.motif_edges = sorted({e for e in und for b in gt_blocks if e[0] in b and e[1] in b})
        g.has_motif = bool(gt_nodes)
        g.orig_atom_types = ["on" if o else "off" for o in on]
        g.orig_index = int(code)
        g.grid_shape = (rows, cols)
        assert g.has_motif == (y == 1)
        graphs.append(g)

    counts = Counter(int(g.y.item()) for g in graphs)
    info = {
        "dataset": "GridSquare", "grid": [rows, cols], "max_nodes": n, "min_nodes": n,
        "n_graphs": len(graphs), "class_counts": dict(sorted(counts.items())),
        "majority_baseline": max(counts.values()) / len(graphs),
        "per_class_per_count": per_class_per_count, "balance_seed": balance_seed,
        "n_with_motif": sum(1 for g in graphs if g.has_motif),
        "atom_symbols": ["off", "on"], "n_atom_types": 2, "encode_angles": encode_angles,
        "nodes_min": n, "nodes_max": n, "nodes_mean": float(n),
    }
    if verbose:
        print(f"[data] GridSquare {rows}x{cols}: {len(graphs)} graphs {info['class_counts']} "
              f"(count-matched)")
    return graphs, info


def stratified_split(
    graphs: List[Data],
    train_frac: float = 0.8,
    seed: int = 49,
) -> Tuple[List[Data], List[Data]]:
    """
    Class-stratified train/test split with a fixed seed.

    Stratification matters here because the filtered subsets are moderately
    imbalanced; an unstratified split can produce a test set whose majority rate
    differs sharply from the training set and makes accuracy unreadable.
    """
    rng = np.random.RandomState(seed)
    by_class: Dict[int, List[int]] = {}
    for i, g in enumerate(graphs):
        by_class.setdefault(int(g.y.item()), []).append(i)

    train_idx: List[int] = []
    test_idx: List[int] = []
    for label in sorted(by_class):
        idx = np.array(by_class[label])
        rng.shuffle(idx)
        cut = int(round(train_frac * len(idx)))
        train_idx.extend(idx[:cut].tolist())
        test_idx.extend(idx[cut:].tolist())

    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return [graphs[i] for i in train_idx], [graphs[i] for i in test_idx]


def describe_split(train: List[Data], test: List[Data]) -> Dict[str, object]:
    """Summary statistics of a split, including the majority baseline to beat."""
    def _stats(split: List[Data]) -> Dict[str, object]:
        labels = [int(g.y.item()) for g in split]
        counts = Counter(labels)
        return {
            "n": len(split),
            "class_counts": dict(sorted(counts.items())),
            "majority_baseline": max(counts.values()) / len(split) if split else 0.0,
            "n_with_motif": sum(1 for g in split if g.has_motif),
        }

    return {"train": _stats(train), "test": _stats(test)}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Inspect the filtered real-world dataset")
    ap.add_argument("--dataset", default="Mutagenicity")
    ap.add_argument("--max_nodes", type=int, default=14)
    ap.add_argument("--seed", type=int, default=49)
    args = ap.parse_args()

    graphs, info = load_real_dataset(args.dataset, max_nodes=args.max_nodes)
    train, test = stratified_split(graphs, seed=args.seed)
    import json

    print(json.dumps(describe_split(train, test), indent=2))
