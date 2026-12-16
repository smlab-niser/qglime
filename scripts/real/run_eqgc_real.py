"""
Real-world dataset experiment driver, in the same style as run_eqgc_edge_chord.py.

One command trains the EQGC model and explains its predictions, writing the same
directory layout and the same figure set as the synthetic experiments:

    results/<exp_name>/
        metrics/    training + explanation JSON/CSV, model checkpoints
        graphs/     per-method figures (scores, bars, uncertainty, confidence,
                    probability clouds, histograms, method comparison)
        train.log, explain.log

Usage (mirrors the synthetic runners):

    python run_eqgc_real.py --seed 46 --max_explanation_samples 10 \
        --device cuda:3 --l1_lam 1e-5 --group_lam 1e-3

    # reuse an already-trained model
    python run_eqgc_real.py --model_path results/<exp>/metrics/eqgc_Mutagenicity.model ...

See the experimental protocol for why each choice was made.
"""

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Train + explain EQGC on a real molecular dataset (old-style driver)"
    )
    # --- dataset / model (same names as the synthetic runners where they exist)
    ap.add_argument("--dataset", type=str, default="Mutagenicity")
    ap.add_argument("--max_nodes", type=int, default=14,
                    help="Qubit budget: 14 is safe, 15 works, 16 OOMs with the dense node layer")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=46)
    ap.add_argument("--device", type=str, default="cuda:3")
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--batch_accum", type=int, default=1)
    ap.add_argument("--quantum_shots", type=int, default=2000)

    # --- explanation (same flag names as run_eqgc_edge_chord.py)
    ap.add_argument("--max_explanation_samples", type=int, default=10,
                    help="Number of test graphs to explain")
    ap.add_argument("--n_surrogates", type=int, default=25)
    ap.add_argument("--num_samples", type=int, default=200)
    ap.add_argument("--l1_lam", type=float, default=1e-6, help="Lambda for HSIC L1")
    ap.add_argument("--group_lam", type=float, default=1e-2, help="Lambda for HSIC Group")
    ap.add_argument("--level", type=str, default="both", choices=["node", "edge", "both"])
    ap.add_argument("--rescale_scores", action="store_true")
    ap.add_argument("--motif_only", action="store_true",
                    help="Explain only graphs carrying an NO2/NH2 group")
    ap.add_argument("--flip_trials", type=int, default=20)

    # --- flow control
    ap.add_argument("--model_path", type=str, default=None,
                    help="Skip training and explain this already-trained run directory")
    ap.add_argument("--train_only", action="store_true")
    ap.add_argument("--explain_only", action="store_true")
    ap.add_argument("--exp_name", type=str, default=None)
    args = ap.parse_args()

    here = Path(__file__).parent
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = args.exp_name or (
        f"xeqgc_{stamp}_seed{args.seed}_{args.dataset}_n{args.max_nodes}_L{args.n_layers}"
    )
    run_dir = Path(args.model_path) if args.model_path else here / "results" / exp_name
    run_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print(f"QGraphLIME real-data experiment: {exp_name}")
    print(f"  dataset   : {args.dataset} (<= {args.max_nodes} nodes)")
    print(f"  model     : EQGC, {args.n_layers} layers, {args.quantum_shots} shots, seed {args.seed}")
    print(f"  explain   : {args.max_explanation_samples} graphs, {args.n_surrogates} surrogates "
          f"x {args.num_samples} perturbations, level={args.level}")
    print(f"  lambdas   : l1={args.l1_lam:g}  group={args.group_lam:g}")
    print(f"  device    : {args.device}")
    print(f"  output    : {run_dir}")
    print("=" * 78)

    t_start = time.time()

    # ---------------------------------------------------------------- train --
    if not args.explain_only:
        cmd = [
            sys.executable, str(here / "train_real.py"),
            "--dataset", args.dataset,
            "--max_nodes", str(args.max_nodes),
            "--epochs", str(args.epochs),
            "--model", "eqgc",
            "--n_layers", str(args.n_layers),
            "--lr", str(args.lr),
            "--batch_accum", str(args.batch_accum),
            "--quantum_shots", str(args.quantum_shots),
            "--train_sampling", "exact",
            "--seed", str(args.seed),
            "--device", args.device,
            "--out_dir", str(run_dir),
        ]
        print("\n>>> TRAINING\n" + " ".join(cmd) + "\n")
        rc = subprocess.call(cmd)
        if rc != 0:
            sys.exit(f"training failed with exit code {rc}")

    if args.train_only:
        print(f"\nTraining done in {(time.time() - t_start) / 60:.1f} min -> {run_dir}")
        return

    # -------------------------------------------------------------- explain --
    cmd = [
        sys.executable, str(here / "explain_real.py"),
        "--model_dir", str(run_dir),
        "--level", args.level,
        "--n_graphs", str(args.max_explanation_samples),
        "--n_surrogates", str(args.n_surrogates),
        "--num_samples", str(args.num_samples),
        "--l1_lam", str(args.l1_lam),
        "--group_lam", str(args.group_lam),
        "--flip_trials", str(args.flip_trials),
        "--seed", str(args.seed),
        "--device", args.device,
        "--out_dir", str(run_dir / "explanations"),
    ]
    if args.rescale_scores:
        cmd.append("--rescale_scores")
    if args.motif_only:
        cmd.append("--motif_only")
    print("\n>>> EXPLAINING\n" + " ".join(cmd) + "\n")
    rc = subprocess.call(cmd)
    if rc != 0:
        sys.exit(f"explanation failed with exit code {rc}")

    # ------------------------------------------------------------- analysis --
    expl_dir = run_dir / "explanations"
    if (expl_dir / "records.json").exists():
        cmd = [sys.executable, str(here / "analyze_motif_relevance.py"), str(expl_dir)]
        print("\n>>> MOTIF RELEVANCE ANALYSIS\n" + " ".join(cmd) + "\n")
        subprocess.call(cmd)

    total = (time.time() - t_start) / 60
    print("\n" + "=" * 78)
    print(f"DONE in {total:.1f} min -> {run_dir}")
    for name, path in [
        ("training log", run_dir / "train.log"),
        ("final metrics", run_dir / "final_metrics.json"),
        ("explanation log", expl_dir / "explain.log"),
        ("explanation summary", expl_dir / "summary.csv"),
        ("figures", expl_dir / "graphs"),
    ]:
        mark = "ok " if Path(path).exists() else "-- "
        print(f"  {mark}{name}: {path}")
    print("=" * 78)


if __name__ == "__main__":
    main()
