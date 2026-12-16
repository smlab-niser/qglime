"""
Controlled re-run of the synthetic Cases 1.1 / 1.2.

Reproduces node/run_eqgc.py's training EXACTLY -- same graph generators, sizes,
labels, EQGC configuration, Adam(lr=0.01), ExponentialLR(0.99) stepped once per
epoch, BCEWithLogitsLoss, batch size 1, epochs (50 for Case 1.1, 40 for 1.2) --
and changes exactly one thing, selected by --train_sampling:

  shots : the original. model.train() makes forward() sample measurements via
          torch.bincount, which is non-differentiable, so the circuit
          parameters get ZERO gradient and only the readout MLP is fitted.
  exact : the fix. The training forward uses exact Born probabilities, so
          gradients reach node_halfH / edge_D and the circuit is trained.

Running both from the same seed isolates the effect of the gradient bug. The
'shots' run should reproduce the published DONOTDELETE models; if it does not,
the replication is wrong and nothing downstream should be trusted.

Each trained model is scored on:
  original : the paper's single-class test set (positive class only)
  mixed    : the same node counts with the negative class added

Imports the ORIGINAL node/ modules by path; nothing in node/ is modified.

Usage:
    python train_synthetic.py --case 1_1 --train_sampling exact --device cuda:0
"""

import argparse
import importlib.util
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
NODE = HERE.parent / "node"
sys.path.insert(0, str(NODE))


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


node_models = _load("node_models", NODE / "models.py")
node_data = _load("node_data", NODE / "data.py")

# Reuse the scoring helpers from the mixed-test checker.
from eval_mixed_test import score, case_1_1_sets, case_1_2_sets  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Training data, exactly as node/run_eqgc.py builds it
# ---------------------------------------------------------------------------
def train_set_1_1(device, orders=(6, 7, 8, 10, 11)) -> List:
    """run_case_1_1: cycles at `orders`, wheels at order+1, 10 of each."""
    data = []
    for n in orders:
        for _ in range(10):
            g, _ = node_data.create_cycle_graph(n, device=device)
            g.y = torch.tensor(0, device=device, dtype=torch.long)
            data.append(g)
    for n in [i + 1 for i in orders]:
        for _ in range(10):
            g, _ = node_data.create_wheel_graph(n, device=device)
            g.y = torch.tensor(1, device=device, dtype=torch.long)
            data.append(g)
    return data


def train_set_1_2(device, orders=(4, 6, 7), max_total=12) -> List:
    """run_case_1_2: two-wheel (1), two-cycle (0), mixed (1); n1+n2 <= 12."""
    data = []
    for n1 in orders:
        for n2 in orders:
            for _ in range(10):
                if n1 + n2 > max_total:
                    continue
                g, _ = node_data.create_two_connected_wheel_graph(
                    n1, n2, device=device, randomize_hubs=False
                )
                g.y = torch.tensor(1, device=device, dtype=torch.long)
                data.append(g)
                g, _ = node_data.create_two_connected_cycle_graph(n1, n2, device=device)
                g.y = torch.tensor(0, device=device, dtype=torch.long)
                data.append(g)
                g, _ = node_data.create_mixed_graph(n1, n2, device=device, randomize_hubs=False)
                g.y = torch.tensor(1, device=device, dtype=torch.long)
                data.append(g)
    return data


# ---------------------------------------------------------------------------
# Training, mirroring node/run_eqgc.py:train_model line for line
# ---------------------------------------------------------------------------
def train(model, loader, epochs: int, exact: bool, log) -> Dict[str, list]:
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, 0.99)
    criterion = nn.BCEWithLogitsLoss()
    hist = {"loss": [], "train_acc": [], "circuit_grad_norm": []}

    for epoch in range(epochs):
        # --- THE ONE DIFFERENCE -------------------------------------------
        # original: model.train() -> forward() samples measurements, which
        # severs autograd. exact: eval() only switches that sampling branch
        # off (EQGC has no dropout/batch-norm), so gradients reach the circuit.
        model.eval() if exact else model.train()
        # ------------------------------------------------------------------
        total, gnorm = 0.0, 0.0
        for batch in tqdm(loader, desc=f"epoch {epoch + 1}/{epochs}", leave=False,
                          dynamic_ncols=True):
            batch = batch.to(model.device)
            optimizer.zero_grad()
            logits = model(batch, sample_in_eval=False) if exact else model(batch)
            out = logits.unsqueeze(0)
            target = batch.y
            if target.dim() == 0:
                target = target.unsqueeze(0)
            target = target.to(dtype=torch.float32).view_as(out)
            loss = criterion(out, target)
            loss.backward()
            # Record whether the circuit actually receives gradient.
            gnorm += sum(
                float(p.grad.abs().sum()) for n, p in model.named_parameters()
                if "quantum_circuit" in n and p.grad is not None
            )
            optimizer.step()
            total += loss.item()
        scheduler.step()  # once per epoch, as in the original

        avg = total / max(1, len(loader))
        model.eval()
        correct = 0
        with torch.no_grad():
            for b in loader:
                b = b.to(model.device)
                p = torch.sigmoid(model(b)).item()
                correct += int((p > 0.5) == int(b.y.item()))
        acc = correct / max(1, len(loader))
        hist["loss"].append(avg)
        hist["train_acc"].append(acc)
        hist["circuit_grad_norm"].append(gnorm / max(1, len(loader)))
        log(f"epoch {epoch + 1:3d}/{epochs} | loss {avg:.6f} | train acc {acc:.4f} | "
            f"circuit grad {gnorm / max(1, len(loader)):.3e}")
    return hist


@torch.no_grad()
def predict(model, graphs) -> np.ndarray:
    model.eval()
    ps = []
    for g in graphs:
        out = model(g, sample_in_eval=False)
        ps.append(float(torch.sigmoid(out.squeeze()).item()))
        del out
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return np.array(ps)


def main() -> None:
    ap = argparse.ArgumentParser(description="Controlled synthetic re-run (A0)")
    ap.add_argument("--case", choices=["1_1", "1_2"], required=True)
    ap.add_argument("--train_sampling", choices=["shots", "exact"], required=True)
    ap.add_argument("--seed", type=int, default=49, help="DONOTDELETE runs use 49")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out_root", default=str(HERE / "results" / "retrain"))
    args = ap.parse_args()

    device = torch.device(args.device)
    epochs = 50 if args.case == "1_1" else 40
    out = Path(args.out_root) / f"case{args.case}_{args.train_sampling}_seed{args.seed}"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    logf = open(out / "train.log", "a")

    def log(msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} | {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    log("=" * 70)
    log(f"Case {args.case} | train_sampling={args.train_sampling} | seed {args.seed} | "
        f"{epochs} epochs | {device}")
    log("=" * 70)

    set_seed(args.seed)
    tr = train_set_1_1(device) if args.case == "1_1" else train_set_1_2(device)
    loader = DataLoader(tr, batch_size=1, shuffle=True)
    log(f"train graphs: {len(tr)} | class counts: "
        f"{dict(zip(*np.unique([int(g.y) for g in tr], return_counts=True)))}")

    model = node_models.EQGCModel(
        n_layers=2, qb_per_node=1, init_u3=False, mlp_hidden_dim=32,
        mlp_n_outputs=1, device=device, quantum_shots=2000,
    ).to(device)

    t0 = time.time()
    hist = train(model, loader, epochs, exact=(args.train_sampling == "exact"), log=log)
    hist["train_time_s"] = time.time() - t0

    # Same checkpoint format as node/run_eqgc.py:save_model_checkpoint
    torch.save(
        {"state_dict": model.state_dict(), "model_class": "EQGCModel", "device": str(device),
         "extra": {"epochs": epochs, "n_layers": 2, "mlp_hidden_dim": 32, "mlp_n_outputs": 1,
                   "init_u3": False, "qb_per_node": 1, "quantum_shots": 2000,
                   "train_sampling": args.train_sampling, "seed": args.seed}},
        out / f"eqgc_model_case_{args.case}.pt",
    )

    set_seed(args.seed + 1000)  # fresh test graphs, independent of training draws
    original, mixed = case_1_1_sets(device) if args.case == "1_1" else case_1_2_sets(device)
    y_o = np.array([int(g.y.item()) for g in original])
    y_m = np.array([int(g.y.item()) for g in mixed])
    res = {
        "case": args.case, "train_sampling": args.train_sampling, "seed": args.seed,
        "epochs": epochs, "final_train_acc": hist["train_acc"][-1],
        "final_loss": hist["loss"][-1],
        "mean_circuit_grad": float(np.mean(hist["circuit_grad_norm"])),
        "original": score(y_o, predict(model, original)),
        "mixed": score(y_m, predict(model, mixed)),
        "train_time_s": hist["train_time_s"],
    }
    (out / "history.json").write_text(json.dumps(hist, indent=2))
    (out / "metrics.json").write_text(json.dumps(res, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
    ax[0].plot(hist["loss"]); ax[0].set_title("training loss"); ax[0].set_xlabel("epoch")
    ax[1].plot(hist["train_acc"]); ax[1].set_title("train accuracy"); ax[1].set_xlabel("epoch")
    ax[2].plot(hist["circuit_grad_norm"]); ax[2].set_title("circuit gradient (|grad| sum)")
    ax[2].set_xlabel("epoch")
    fig.suptitle(f"Case {args.case}, train_sampling={args.train_sampling}, seed {args.seed}")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / "figures" / f"training_curves.{ext}", dpi=150)
    plt.close(fig)

    o, m = res["original"], res["mixed"]
    log("-" * 70)
    log(f"mean circuit gradient     : {res['mean_circuit_grad']:.3e} "
        f"({'ZERO - circuit frozen' if res['mean_circuit_grad'] == 0 else 'circuit trained'})")
    log(f"original single-class acc : {o['accuracy']:.4f}")
    log(f"mixed acc / balanced acc  : {m['accuracy']:.4f} / {m['balanced_accuracy']:.4f}  "
        f"AUC {m['auc']:.4f}  class0 {m['acc_class0']:.3f}  class1 {m['acc_class1']:.3f}")
    log(f"train time                : {hist['train_time_s'] / 60:.1f} min")
    log(f"saved -> {out}")
    logf.close()


if __name__ == "__main__":
    main()
