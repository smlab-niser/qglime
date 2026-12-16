"""Train GIN on a filtered TUDataset (BZR) for graph explanation experiments.

This script trains a `GINModel` on the BZR dataset after filtering graphs to
those with <= 14 nodes (compatibility with EQGC qubit constraints in the
project). The model is saved as `GIN_<pool>_bzr_filtered.model`.

See `explain.py` and `eval.py` for downstream explanation and evaluation steps.
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss, Module
from torch.optim import Adam, Optimizer
from torch_geometric.data import DataLoader
from torch_geometric.datasets import TUDataset
from tqdm import tqdm

from models import GINModel
from utils import fix_seed


def train(
    model: Module,
    dataloader: DataLoader,
    optimizer: Optimizer,
) -> float:
    model.train()

    ce_loss = CrossEntropyLoss()
    total_loss = 0.0
    # determine model device
    try:
        model_device = next(model.parameters()).device
    except Exception:
        model_device = torch.device("cpu")

    for G in tqdm(dataloader, desc="train steps", leave=False):
        optimizer.zero_grad()
        # Move batch to model device
        try:
            G = G.to(model_device)
        except Exception:
            # fallback: attempt moving to model.device attribute
            if hasattr(model, "device"):
                try:
                    G = G.to(model.device)
                except Exception:
                    pass

        # Run model and capture diagnostics on failure
        try:
            output = model(G)
        except Exception:
            try:
                print("--- Diagnostic: model(G) failed during train() ---")
                gx = getattr(G, 'x', None)
                if gx is not None:
                    print(f"G.x: shape={gx.shape}, device={gx.device}, dtype={gx.dtype}")
                ei = getattr(G, 'edge_index', None)
                if ei is not None:
                    try:
                        # move to CPU and print a small sample safely
                        ei_cpu = ei.detach().cpu()
                        ei_list = ei_cpu.numpy().tolist()
                        print(f"G.edge_index: shape={ei.shape}, device={ei.device}, dtype={ei.dtype}")
                        print(f"  sample edge_index (cpu, flattened first 20 ints): {ei_list[:20]}")
                        try:
                            print(f"  min={ei_cpu.min().item()}, max={ei_cpu.max().item()}")
                        except Exception:
                            print("  could not compute min/max on ei_cpu")
                    except Exception:
                        print("G.edge_index: could not move/copy to cpu")
                print(f"model device: {model_device}")
                print(f"has batch attr: {hasattr(G, 'batch')}")
                if hasattr(G, 'batch'):
                    try:
                        b = G.batch.detach().cpu()
                        print(f"G.batch: device={getattr(G.batch, 'device', 'unknown')}, shape={G.batch.shape}, unique={b.unique().tolist() if hasattr(b, 'unique') else 'N/A'}")
                        print(f"num_nodes (G.x.shape[0]): {getattr(G.x, 'shape', None)[0] if getattr(G, 'x', None) is not None else 'N/A'}")
                    except Exception:
                        print("G.batch: could not print device/shape")
            except Exception:
                print("Failed to print diagnostics")
            raise

        loss = ce_loss(output, G.y)
        loss.backward()
        optimizer.step()
        total_loss += float(loss)

    # average over number of graphs (dataset length)
    try:
        denom = len(dataloader.dataset)
    except Exception:
        denom = len(dataloader)
    return total_loss / max(1, denom)


@torch.no_grad()
def test(model: Module, dataloader: DataLoader) -> float:
    model.eval()
    total_acc = 0

    # determine model device
    try:
        model_device = next(model.parameters()).device
    except Exception:
        model_device = torch.device("cpu")

    for G in tqdm(dataloader, desc="test steps", leave=False):
        # Move batch to model device
        try:
            G = G.to(model_device)
        except Exception:
            if hasattr(model, "device"):
                try:
                    G = G.to(model.device)
                except Exception:
                    pass

        try:
            out = model(G)
        except Exception:
            try:
                print("--- Diagnostic: model(G) failed during test() ---")
                gx = getattr(G, 'x', None)
                if gx is not None:
                    print(f"G.x: shape={gx.shape}, device={gx.device}, dtype={gx.dtype}")
                ei = getattr(G, 'edge_index', None)
                if ei is not None:
                    try:
                        print(f"G.edge_index: shape={ei.shape}, device={ei.device}, min={ei.min().item()}, max={ei.max().item()}")
                    except Exception:
                        try:
                            ei_cpu = ei.cpu()
                            print(f"G.edge_index (moved to cpu): min={ei_cpu.min().item()}, max={ei_cpu.max().item()}")
                        except Exception:
                            print("G.edge_index: could not compute min/max")
                print(f"model device: {model_device}")
            except Exception:
                print("Failed to print diagnostics")
            raise

        total_acc += int((out.argmax(-1) == G.y).sum())

    try:
        denom = len(dataloader.dataset)
    except Exception:
        denom = len(dataloader)
    return total_acc / max(1, denom)


def main() -> None:
    """Train a GIN model on the BZR dataset filtered to graphs with <=14 nodes.

    Usage:
        python train.py --pool max [--seed 49]

    --seed: random seed for reproducibility (default: 49)
    --pool: global pooling method to use (max/add/mean)
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", type=str, required=True, choices=["max", "add", "mean"])
    parser.add_argument("--dataset", type=str, default="BZR", help="Name of TUDataset to load (default: BZR)")
    parser.add_argument("--max-nodes", type=int, default=14, help="Maximum number of nodes to keep per graph (default: 14)")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size for training (default: 1)")
    parser.add_argument("--epochs", type=int, default=1000, help="Number of training epochs (default: 1000)")
    parser.add_argument("--early-stop", type=int, default=0, help="Early stopping patience (0 disables)" )
    parser.add_argument("--seed", type=int, default=49, required=False, help="Random seed (default: 49)")
    parser.add_argument(
        "--device",
        type=str,
        default=("cuda" if torch.cuda.is_available() else "cpu"),
        help="Device to use, e.g. 'cpu' or 'cuda' (default: auto)",
    )
    args = parser.parse_args()
    fix_seed(args.seed)
    device = torch.device(args.device)

    # sanitize dataset name (strip accidental surrounding quotes/spaces)
    args.dataset = args.dataset.strip().strip('"').strip("'")

    path = (Path(__file__).parent / "data").resolve()
    print(f"Loading TUDataset '{args.dataset}' from: {path}")
    dataset_full = TUDataset(path, name=args.dataset)

    # Filter to graphs with <= max_nodes
    dataset = [data for data in dataset_full if data.num_nodes <= args.max_nodes]
    print(f"Filtered dataset size: {len(dataset)} (<= {args.max_nodes} nodes)")

    # Dataset summary
    node_counts = [d.num_nodes for d in dataset]
    if len(node_counts) > 0:
        import numpy as _np

        print("Dataset node count summary:")
        print(f"  min: {_np.min(node_counts)}, max: {_np.max(node_counts)}, mean: {_np.mean(node_counts):.2f}")
        print(f"  counts (sorted, sample up to 20): {sorted(node_counts)[:20]}")
    else:
        print("Warning: filtered dataset is empty")


    trn_rate = 0.9
    n_trn = int(len(dataset) * trn_rate)
    train_dataset = dataset[:n_trn]
    test_dataset = dataset[n_trn:]

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size)

    print(f"Train/Test split: {len(train_dataset)}/{len(test_dataset)} (train/test)")
    print(f"Feature dim: {dataset[0].num_features if len(dataset)>0 else 'N/A'}; Num classes: {dataset[0].y.max().item()+1 if len(dataset)>0 else 'N/A'}")

    # Preprocess: ensure node features exist. If missing, try node labels -> one-hot, else use degree.
    from torch_geometric.utils import degree

    for i, d in enumerate(dataset):
        if (not hasattr(d, 'x')) or getattr(d, 'num_features', 0) == 0 or d.x is None:
            # prefer node label fields if present
            nl = None
            if hasattr(d, 'node_label') and d.node_label is not None:
                nl = d.node_label
            elif hasattr(d, 'node_labels') and d.node_labels is not None:
                nl = d.node_labels
            if nl is not None:
                try:
                    nl_t = torch.as_tensor(nl, dtype=torch.long)
                    d.x = F.one_hot(nl_t, num_classes=int(nl_t.max().item()) + 1).to(torch.float32)
                except Exception:
                    # fallback to degree
                    deg = degree(d.edge_index[0], d.num_nodes).unsqueeze(1)
                    d.x = deg
            else:
                deg = degree(d.edge_index[0], d.num_nodes).unsqueeze(1)
                d.x = deg

    model = GINModel(
        input_dim=dataset[0].num_features,
        hidden_dim=128,
        output_dim=dataset[0].y.max().item() + 1,
        device=device,
        pooling=args.pool,
    )
    # ensure model is on requested device
    try:
        model.to(device)
    except Exception:
        pass
    optimizer = Adam(model.parameters(), lr=0.001)

    best_val = -1.0
    epochs_no_improve = 0
    with tqdm(range(1, args.epochs + 1), desc="Epoch") as t:
        for epoch in t:
            loss = train(model=model, dataloader=train_loader, optimizer=optimizer)
            train_acc = test(model=model, dataloader=train_loader)
            val_acc = test(model=model, dataloader=test_loader)
            trn_result = {
                "Loss": f"{loss:.4f}",
                "Train Acc": f"{train_acc:.4f}",
                "Val Acc": f"{val_acc:.4f}",
            }
            t.set_postfix(trn_result)
            t.update()

            # early stopping
            if val_acc > best_val:
                best_val = val_acc
                epochs_no_improve = 0
                # save best model
                torch.save(model, (Path(__file__).parent / f"best_{args.dataset}_{args.pool}.model").resolve())
            else:
                epochs_no_improve += 1
                if args.early_stop > 0 and epochs_no_improve >= args.early_stop:
                    print(f"Early stopping at epoch {epoch} (no improvement for {epochs_no_improve} epochs)")
                    break
    model_name = f"GIN_{args.pool}_bzr_filtered"
    torch.save(
        model,
        (Path(__file__).parent / f"{model_name}.model").resolve(),
    )
    print("Train results")
    print("-" * 100)
    print(trn_result)
    print("-" * 100)


if __name__ == "__main__":
    main()