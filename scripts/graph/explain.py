import argparse
import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.nn.functional import softmax
from torch_geometric.data import Data, DataLoader
from torch_geometric.datasets import TUDataset
from tqdm import tqdm

"""Generate explanations for a trained GNN on filtered TUDataset graphs.

This script loads a saved model and runs explainers (StGraphLIME by default)
on train and test splits of the chosen TUDataset filtered to graphs with
<= `--max-nodes` nodes (default 15). For each explainer and for each split
we select exactly 5 graphs to save explanations for (preference: correct
predictions with highest confidence; if fewer than 5 correct, fill with top
confidence mistakes).

Outputs (per split):
- a pickle with full explanations (all graphs in the split)
- a smaller pickle and PNG visualizations containing exactly 5 explanations
    per explainer.
"""

from explainers import StGraphLIME, PerturbationType
from utils import tonumpy_copy, fix_seed


def explain(
    model: torch.nn.Module,
    dataloader: DataLoader,
    explainers: List[StGraphLIME],
    device: torch.device,
) -> Dict[str, List[Tuple[Data, np.ndarray, np.ndarray, int, bool]]]:
    """Run explainers on all graphs in `dataloader`.

    The provided `model` must already be placed on `device`.
    Returns a dict mapping explainer-name to list of tuples
    (G, score, ori_p, y, correct).
    """
    results: Dict[str, List[Tuple[Data, np.ndarray, np.ndarray, int, bool]]] = {
        e.__class__.__name__: [] for e in explainers
    }
    model.eval()
    for G in tqdm(dataloader, desc="explain steps", leave=False):
        # move graph to device
        G = G.to(device)
        for e in explainers:
            # Explainers expect the model to be accessible (some store it in constructor)
            score = e.explain_nodes(data=G, device=device)
            ori_p = tonumpy_copy(softmax(model(G), dim=-1).squeeze())
            results[e.__class__.__name__].append(
                (G.cpu(), score, ori_p, int(G.y.cpu().item()), int(np.argmax(ori_p) == G.y.cpu().item()))
            )
    return results


def main() -> None:
    """Generate explanations for a saved GNN model on filtered BZR graphs.

    --model: path to saved model file
    --max-size: fraction (0-1) of nodes to mark as important in visualizations
                (controls sparsity; default 0.4)
    --seed: random seed for perturbations and reproducibility (default: 49)
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="BZR", help="TUDataset name (default: BZR)")
    parser.add_argument("--max-nodes", type=int, default=15, help="Maximum number of nodes to filter graphs (default: 15)")
    parser.add_argument("--batch-size", type=int, default=1, help="DataLoader batch size (default: 1)")
    parser.add_argument("--seed", type=int, default=49, required=False, help="Random seed (default: 49)")
    parser.add_argument(
        "--device",
        type=str,
        default=("cuda" if torch.cuda.is_available() else "cpu"),
        help="Device to run model on (default: auto)",
    )
    args = parser.parse_args()
    fix_seed(args.seed)
    device = torch.device(args.device)

    path = (Path(__file__).parent / "data").resolve()
    dataset_name = args.dataset.strip().strip('"')
    dataset = TUDataset(path, name=dataset_name)

    dataset = [data for data in dataset if data.num_nodes <= args.max_nodes]

    # deterministic split into train/test (80/20)
    rng = np.random.RandomState(args.seed)
    indices = np.arange(len(dataset))
    rng.shuffle(indices)
    split = int(0.8 * len(indices))
    train_idx, test_idx = indices[:split], indices[split:]
    train_set = [dataset[i] for i in train_idx]
    test_set = [dataset[i] for i in test_idx]

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)

    n_pb_data, n_pb = 200, 5

    # Load model once and move to device
    model_path = Path(args.model).resolve()
    # Try to load full model object; allowlist GINModel if needed for unpickling
    try:
        import models as models_module

        try:
            torch.serialization.add_safe_globals([models_module.GINModel])
        except Exception:
            pass
    except Exception:
        models_module = None

    try:
        model = torch.load(model_path, map_location=device, weights_only=False)
    except TypeError:
        # Older torch versions may not have weights_only kwarg
        model = torch.load(model_path, map_location=device)
    except Exception as e:
        # As a fallback, try loading as state_dict and warn
        print(f"Warning: full-model load failed ({e}), attempting state_dict load")
        state = torch.load(model_path, map_location=device)
        model = state

    # Try moving model to device if it's a module
    try:
        model.to(device)
    except Exception:
        pass

    # Instantiate explainers with the model
    explainers = [
        StGraphLIME(
            model=model,
            regularization="l1",
            lam=1e-3,
            perturbation_type=PerturbationType.RANDOM_WALK,
        ),
    ]

    model_base = model_path.stem

    # Explain and save for both splits
    for split_name, loader in [("train", train_loader), ("test", test_loader)]:
        print(f"Running explainers on {split_name} (n={len(loader.dataset)})")
        results = explain(model=model, dataloader=loader, explainers=explainers, device=device)

        out_name = Path(__file__).parent / f"results_{dataset_name}_{split_name}_{model_base}_{n_pb}_{n_pb_data}_{args.seed}.pkl"
        with open(out_name.resolve(), "wb") as f:
            pickle.dump(results, f)
        print(f"Saved full explanations to {out_name}")

        # select exactly 5 graphs per explainer: prefer correct predictions by confidence
        selected = {}
        for method, items in results.items():
            if not items:
                selected[method] = []
                continue
            # items: list of (G, score, ori_p, y, correct)
            correct_items = [it for it in items if it[4]]
            correct_sorted = sorted(correct_items, key=lambda it: - (it[2][it[3]] if len(it[2])>it[3] else float(it[2])))
            take = correct_sorted[:5]
            if len(take) < 5:
                # fill with highest-confidence mistakes
                wrong_items = [it for it in items if not it[4]]
                wrong_sorted = sorted(wrong_items, key=lambda it: - (it[2][it[3]] if len(it[2])>it[3] else float(it[2])))
                need = 5 - len(take)
                take += wrong_sorted[:need]
            selected[method] = take

        # save small pickle with only selected examples
        small_out = Path(__file__).parent / f"selected_{dataset_name}_{split_name}_{model_base}_{args.seed}.pkl"
        with open(small_out.resolve(), "wb") as f:
            pickle.dump(selected, f)
        print(f"Saved selected {len(selected)} methods to {small_out}")

        # Save PNGs using utils helper (create a temp pickle with same format as expected)
        try:
            from utils import save_graph_explanations_from_pickle

            viz_dir = Path(__file__).parent / "explanations" / f"{dataset_name}_{split_name}_{model_base}_{args.seed}"
            viz_dir.mkdir(parents=True, exist_ok=True)

            # save_graph_explanations_from_pickle expects mapping method->list same format
            save_graph_explanations_from_pickle([small_out.resolve()], viz_dir)
            print(f"Saved visualizations to {viz_dir}")
        except Exception as e:
            print(f"Could not save visualizations automatically: {e}")


if __name__ == "__main__":
    main()