"""
Prove that real/models.py computes the same function as the paper's node/models.py.

real/models.py contains two performance changes that must not alter results:

  1. OneRatioAggregator bins basis-state probabilities by Hamming weight with a
     single index_add_ instead of a 2^n-iteration Python loop.
  2. EDU_QGC applies the node layer site-by-site (O(n 2^n)) instead of building
     the dense 2^n x 2^n tensor-power operator (O(4^n)).

Both are needed because, once gradients actually reach the quantum circuit
(--train_sampling exact), the Python loop and the Kronecker chain dominate the
backward pass. Neither may change the numbers, which is what this file checks --
against the unmodified paper implementation imported from ../node/.

Run:  python tests/test_model_equivalence.py
"""

import importlib.util
import pathlib
import sys

import torch

HERE = pathlib.Path(__file__).resolve().parent
REAL = HERE.parent
PAPER = REAL.parent / "node"

sys.path.insert(0, str(REAL))
import models as real_models  # noqa: E402


def _load_paper_models():
    """Import ../node/models.py under its own name, without shadowing real/models.py."""
    spec = importlib.util.spec_from_file_location("paper_models", PAPER / "models.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_aggregator_matches_paper() -> None:
    """Vectorized Hamming-weight binning == the paper's Python loop."""
    paper = _load_paper_models()
    dev = torch.device("cpu")
    torch.manual_seed(0)

    worst = 0.0
    for n in [2, 4, 8, 10, 12, 14]:
        r_agg = real_models.OneRatioAggregator(mlp_hidden_dim=32, mlp_n_outputs=1, device=dev)
        p_agg = paper.OneRatioAggregator(mlp_hidden_dim=32, mlp_n_outputs=1, device=dev)
        p_agg.load_state_dict(r_agg.state_dict())  # identical weights

        probs = torch.rand(2 ** n)
        probs = probs / probs.sum()

        diff = (r_agg(probs) - p_agg(probs)).abs().max().item()
        worst = max(worst, diff)
        print(f"  aggregator n={n:2d} states={2**n:6d} max_abs_diff={diff:.3e}")
        assert diff < 1e-6, f"aggregator differs at n={n}: {diff}"
    print(f"  -> worst aggregator diff {worst:.3e}")


def test_node_layer_matches_dense() -> None:
    """Site-by-site node layer == dense tensor-power operator."""
    dev = torch.device("cpu")
    torch.manual_seed(0)

    worst = 0.0
    for n_nodes in [2, 3, 5, 8, 10, 12]:
        circ = real_models.EDU_QGC(qb_per_node=1, n_layers=1, device=dev)
        state = torch.randn(2 ** n_nodes, dtype=torch.cfloat)
        state = state / torch.linalg.norm(state)

        dense = real_models.tensorpow_squaremat_parallel(
            circ.node_unitary(circ.node_halfH[0]), n_nodes
        ) @ state
        fast = circ.apply_node_layer(circ.node_halfH[0], state, n_nodes)

        diff = (dense - fast).abs().max().item()
        worst = max(worst, diff)
        print(f"  node layer n={n_nodes:2d} dim={2**n_nodes:6d} max_abs_diff={diff:.3e}")
        assert diff < 1e-5, f"node layer differs at n={n_nodes}: {diff}"
    print(f"  -> worst node-layer diff {worst:.3e}")


def test_full_model_matches_paper() -> None:
    """End to end: identical weights and input give identical logits."""
    paper = _load_paper_models()
    dev = torch.device("cpu")
    torch.manual_seed(0)

    from torch_geometric.data import Data

    worst = 0.0
    for n_nodes in [4, 6, 9, 11]:
        # A ring plus a chord, so the edge layer sees a non-trivial topology.
        ring = [(i, (i + 1) % n_nodes) for i in range(n_nodes)]
        ring.append((0, n_nodes // 2))
        ei = torch.tensor(ring, dtype=torch.long).t()
        ei = torch.cat([ei, ei.flip(0)], dim=1)
        x = torch.rand(n_nodes, 2) * torch.pi
        g = Data(x=x, edge_index=ei)

        r = real_models.EQGCModel(
            n_layers=2, qb_per_node=1, init_u3=True, mlp_hidden_dim=32,
            mlp_n_outputs=1, device=dev, quantum_shots=2000,
        )
        p = paper.EQGCModel(
            n_layers=2, qb_per_node=1, init_u3=True, mlp_hidden_dim=32,
            mlp_n_outputs=1, device=dev, quantum_shots=2000,
        )
        p.load_state_dict(r.state_dict())
        r.eval()
        p.eval()

        with torch.no_grad():
            diff = (r(g, sample_in_eval=False) - p(g, sample_in_eval=False)).abs().max().item()
        worst = max(worst, diff)
        print(f"  full model n_nodes={n_nodes:2d} max_abs_diff={diff:.3e}")
        assert diff < 1e-5, f"full model differs at n_nodes={n_nodes}: {diff}"
    print(f"  -> worst full-model diff {worst:.3e}")


def test_gradients_match_paper() -> None:
    """Gradients w.r.t. the quantum parameters agree (the path that matters for training)."""
    paper = _load_paper_models()
    dev = torch.device("cpu")
    torch.manual_seed(0)

    from torch_geometric.data import Data

    n_nodes = 8
    ring = [(i, (i + 1) % n_nodes) for i in range(n_nodes)]
    ei = torch.tensor(ring, dtype=torch.long).t()
    ei = torch.cat([ei, ei.flip(0)], dim=1)
    g = Data(x=torch.rand(n_nodes, 2) * torch.pi, edge_index=ei)
    y = torch.tensor([1.0])

    crit = torch.nn.BCEWithLogitsLoss()
    grads = {}
    for tag, mod in [("real", real_models), ("paper", paper)]:
        torch.manual_seed(123)
        m = mod.EQGCModel(
            n_layers=2, qb_per_node=1, init_u3=True, mlp_hidden_dim=32,
            mlp_n_outputs=1, device=dev, quantum_shots=2000,
        )
        if tag == "paper":
            m.load_state_dict(ref_state)
        else:
            ref_state = {k: v.clone() for k, v in m.state_dict().items()}
        m.eval()
        m.zero_grad()
        crit(m(g, sample_in_eval=False).squeeze().reshape(1), y).backward()
        grads[tag] = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}

    worst = 0.0
    for name in sorted(grads["real"]):
        diff = (grads["real"][name] - grads["paper"][name]).abs().max().item()
        worst = max(worst, diff)
        print(f"  grad {name:38s} max_abs_diff={diff:.3e}")
        assert diff < 1e-5, f"gradient differs for {name}: {diff}"
    print(f"  -> worst gradient diff {worst:.3e}")


if __name__ == "__main__":
    print("aggregator:")
    test_aggregator_matches_paper()
    print("node layer:")
    test_node_layer_matches_dense()
    print("full model:")
    test_full_model_matches_paper()
    print("gradients:")
    test_gradients_match_paper()
    print("\nPASS: real/models.py is numerically equivalent to the paper's node/models.py")
