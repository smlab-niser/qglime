import argparse
import pickle
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from matplotlib import pyplot as plt
from torch.nn import Module
from torch.nn.functional import softmax
from torch_geometric.data import Data

"""Evaluate explanation fidelity and sparsity for saved explanation pickles.

This script loads a saved model and one or more result pickles produced by
`explain.py` and computes fidelity (drop in predicted confidence when removing
important nodes) vs sparsity curves. The `--max-size` parameter controls the
fraction of nodes removed when computing fidelity (same meaning as in
`explain.py`).
"""

from utils import fix_seed


@torch.no_grad()
def eval(model: Module, results: dict, max_size: float) -> dict:
    model.eval()
    scores: dict = {k: [] for k in results}
    for k, res in results.items():
        for i, (G, score, p, y, correct) in enumerate(res):
            if not correct:
                continue
            ori_p = (
                softmax(model(G), dim=-1)
                .squeeze()[y]
                .item()
            )
            assert p[y] == ori_p, f"{p[y]}, {ori_p}"
            assert (np.argmax(p) == y) == correct, f"{np.argmax(p)}, {y}, {correct}"

            nnz = len(score[score > 0.0])
            rm_nodes = np.argsort(score)[::-1].copy()[
                : max(1, min(nnz, int(G.num_nodes * max_size)))
            ]

            pb_vec = torch.ones(G.x.shape)
            pb_vec[rm_nodes] = 0.0
            pb_p = (
                softmax(
                    model(Data(x=G.x * pb_vec, edge_index=G.edge_index, y=G.y)),
                    dim=-1,
                )
                .squeeze()[y]
                .item()
            )
            scores[k].append(
                (
                    ori_p - pb_p,
                    1 - (len(rm_nodes) / G.num_nodes),
                )
            )
    return scores


def main() -> None:
    """Evaluate explanation fidelity/sparsity for saved explanations.

    --model: path to saved model file
    --results: one or more pickle files produced by `explain.py`
    --max-size: fraction (0-1) of nodes to remove when measuring fidelity (default: 0.4)
    --seed: random seed for reproducibility (default: 49)
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", dest="model", type=Path, required=True)
    parser.add_argument("--results", dest="results", type=Path, required=True, nargs="+")
    parser.add_argument("--max-size", dest="max_size", type=float, default=0.4, required=False, help="Fraction of nodes used when computing fidelity (default: 0.4)")
    parser.add_argument("--seed", dest="seed", type=int, default=49, required=False, help="Random seed (default: 49)")
    parser.add_argument(
        "--device",
        dest="device",
        type=str,
        default=("cuda" if torch.cuda.is_available() else "cpu"),
        help="Device to run model on (default: auto)",
    )
    args = parser.parse_args()
    fix_seed(args.seed)

    device = torch.device(args.device)
    model = torch.load(args.model, map_location=device)
    try:
        model.to(device)
    except Exception:
        pass
    results = {}
    for res in args.results:
        with open(res, "rb") as f:
            data = pickle.load(f)
            results.update(data)

    scores = eval(model=model, results=results, max_size=args.max_size)

    fidelity: dict = {k: [] for k in scores}
    sparsity: dict = {k: [] for k in scores}

    for k, v in scores.items():
        for f, s in v:
            fidelity[k].append(f)
            sparsity[k].append(s)

    for k in scores:
        idx = np.argsort(sparsity[k])
        fidelity[k] = np.array(fidelity[k])[idx]
        sparsity[k] = np.array(sparsity[k])[idx]

    num = 10
    b = np.ones(num) / num
    trunc = int(num / 2)
    params = {
        "StGraphLIME": ("blue", "solid"),
    }

    for k in scores:
        plt.plot(
            sparsity[k][trunc:-trunc],
            np.convolve(fidelity[k], b, mode="same")[trunc:-trunc],
            c=params.get(k, ("blue", "solid"))[0],
            ls=params.get(k, ("blue", "solid"))[1],
            label=k,
        )
    plt.hlines(0, 0, 1, alpha=0.5, colors="black")
    plt.ylim(-0.1, 1)
    plt.xlim(0.7, 0.85)
    plt.xlabel("Sparsity")
    plt.ylabel("Fidelity")
    plt.title("Fidelity GIN + max pooling")
    plt.legend()
    plt.savefig(Path(__file__).parent / "fidelity.png")
    plt.clf()

    for k in scores:
        print(k, np.mean(fidelity[k]), np.mean(sparsity[k]))


if __name__ == "__main__":
    main()