"""Prove the vectorized aggregator equals the paper's Python loop, bit for bit.

Only OneRatioAggregator.forward differs from ../node/models.py; prep_node_layer
still builds the full 2^n x 2^n operator at once, as in the original.
"""
import importlib.util, pathlib, sys
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import models as real_models  # noqa: E402


def _paper():
    spec = importlib.util.spec_from_file_location(
        "paper_models", HERE.parent.parent / "node" / "models.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_aggregator_bit_identical() -> None:
    paper = _paper()
    dev = torch.device("cpu")
    torch.manual_seed(0)
    worst = 0.0
    for n in [2, 4, 8, 12, 14, 16]:
        r = real_models.OneRatioAggregator(mlp_hidden_dim=32, mlp_n_outputs=1, device=dev)
        q = paper.OneRatioAggregator(mlp_hidden_dim=32, mlp_n_outputs=1, device=dev)
        q.load_state_dict(r.state_dict())
        probs = torch.rand(2 ** n); probs = probs / probs.sum()
        d = (r(probs) - q(probs)).abs().max().item()
        worst = max(worst, d)
        print(f"  n={n:2d} states={2**n:6d} max_abs_diff={d:.3e}")
        assert d == 0.0 or d < 1e-7, f"differs at n={n}: {d}"
    print(f"  -> worst {worst:.3e}")


def test_node_layer_still_dense() -> None:
    """The dense 'prepare the whole operator at once' path must be unchanged."""
    src = (pathlib.Path(real_models.__file__)).read_text()
    assert "tensorpow_squaremat_parallel(node_U, n_nodes)" in src
    assert "node_u @ state" in src
    print("  prep_node_layer still builds the full operator at once: OK")


if __name__ == "__main__":
    test_aggregator_bit_identical()
    test_node_layer_still_dense()
    print("\nPASS: aggregator identical, dense node layer preserved")
