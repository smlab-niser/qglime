"""
Run QGraphLIME and baseline explainers on a trained real-world EQGC model.

Produces, for node-level and/or edge-level explanations:
  - ground-truth-free quality metrics (Fidelity+, Fidelity-, Sparsity) -- the
    standard metrics reported throughout the GNN-explainability literature;
  - ensemble uncertainty metrics (TIP@k, IQR, flip probability) -- the
    QGraphLIME-specific summaries;
  - chemical ground-truth metrics on the NO2/NH2 subset (top-k accuracy,
    precision@k, ROC-AUC over nodes/edges).

Explainers compared (same family as the paper's synthetic Cases 1-4, plus an
occlusion baseline):
    Random, Occlusion (flip probability), StGraphLIME (L1), StGraphLIME (Group),
    QGraphLIME (Logistic), QGraphLIME (HSIC-L1), QGraphLIME (HSIC-Group)

Usage:
    python explain_real.py --model_dir results/eqgc_Mutagenicity_... --level both \
        --n_graphs 20 --n_surrogates 25 --device cuda:0
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch_geometric.data import Data

from data_real import load_real_dataset, stratified_split
from explainers import PerturbationType, QLIMEExplainer, StGraphLIME, random_explainer
from train_real import NumpyEncoder, set_seed, setup_logging
from old_layout import OldLayout, predicted_class_fidelity
from tqdm import tqdm

from utils import (
    compute_feature_fidelity_sparsity,
    compute_fidelity_sparsity_edge,
    compute_occlusion_stats,
    compute_iqr,
    compute_node_fidelity_sparsity,
    compute_tip,
    edge_score2node_score,
    # Visualisation helpers, reused exactly as run_eqgc.py / run_eqgc_edge.py use
    # them so the real-data figures match the existing experiments' style.
    save_graph_with_scores,
    plot_edge_scores_bar,
    plot_probability_clouds,
    plot_uncertainty_metrics_per_graph,
    plot_confidence_metrics_per_graph,
    plot_uncertainty_summary_across_graphs,
    plot_edge_histograms,
    create_method_comparison_plot,
)


def forward_model(model: torch.nn.Module, graph: Data, sampled: bool = False) -> torch.Tensor:
    """
    Forward pass that works for both quantum and classical models.

    EQGCModel takes a `sample_in_eval` flag controlling whether the readout is
    shot-sampled; classical models (GIN) do not accept it. Keeping this in one
    place means the explanation pipeline is genuinely model-agnostic, which is
    the property the framework claims.
    """
    try:
        return model(graph, sample_in_eval=sampled)
    except TypeError:
        return model(graph)


# ---------------------------------------------------------------------------
# Ground-truth scoring
# ---------------------------------------------------------------------------
def roc_auc(scores: np.ndarray, positives: List[int], n_items: int) -> Optional[float]:
    """
    ROC-AUC of `scores` against a binary ground-truth mask, via rank statistics.

    Returns None when the mask is degenerate (all or no positives), where AUC
    is undefined.
    """
    if not positives or len(positives) >= n_items:
        return None
    y = np.zeros(n_items, dtype=int)
    y[np.array(positives, dtype=int)] = 1
    s = np.asarray(scores, dtype=float)[:n_items]

    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(n_items, dtype=float)
    ranks[order] = np.arange(1, n_items + 1, dtype=float)
    # Average ranks within ties so constant scores give AUC 0.5, not 0 or 1.
    uniq, inv = np.unique(s, return_inverse=True)
    for u in range(len(uniq)):
        m = inv == u
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()

    n_pos = int(y.sum())
    n_neg = n_items - n_pos
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def gt_metrics(scores: np.ndarray, positives: List[int], n_items: int) -> Dict[str, Optional[float]]:
    """Top-k hit rate, precision@k and AUC against a ground-truth index set."""
    if not positives:
        return {}
    k = len(positives)
    order = np.argsort(np.asarray(scores, dtype=float))[::-1]
    topk = set(order[:k].tolist())
    pos = set(int(p) for p in positives)

    return {
        "gt_size": k,
        "hit@k": float(len(topk & pos) > 0),
        "precision@k": float(len(topk & pos) / k),
        "recall@k": float(len(topk & pos) / len(pos)),
        "top1_in_gt": float(int(order[0]) in pos),
        "auc": roc_auc(scores, positives, n_items),
    }


# ---------------------------------------------------------------------------
# Explainer construction
# ---------------------------------------------------------------------------
def build_explainers(
    model: torch.nn.Module,
    n_surrogates: int,
    l1_lam: float,
    group_lam: float,
    perturbation_type: PerturbationType,
) -> Dict[str, object]:
    """
    The comparison set.

    Lambda values follow the paper's synthetic configuration (HSIC-L1 1e-6,
    HSIC-Group 1e-2 for nodes) unless overridden; see the experimental protocol for
    how they were checked on training graphs.
    """
    return {
        "Random": "random",
        "Occlusion (flip)": "occlusion",
        "StGraphLIME (L1)": StGraphLIME(
            model, "l1", lam=l1_lam, perturbation_type=perturbation_type
        ),
        "StGraphLIME (Group)": StGraphLIME(
            model, "group", lam=group_lam, perturbation_type=perturbation_type
        ),
        "QGLIME (Logistic)": QLIMEExplainer(
            model=model,
            surrogate_type="logistic",
            perturbation_type=perturbation_type,
            n_surrogates=n_surrogates,
            confidence_level=0.9,
        ),
        "QGLIME (HSIC-L1)": QLIMEExplainer(
            model=model,
            surrogate_type="hsic_l1",
            lam=l1_lam,
            perturbation_type=perturbation_type,
            n_surrogates=n_surrogates,
            confidence_level=0.9,
        ),
        "QGLIME (HSIC-Group)": QLIMEExplainer(
            model=model,
            surrogate_type="hsic_group",
            lam=group_lam,
            perturbation_type=perturbation_type,
            n_surrogates=n_surrogates,
            confidence_level=0.9,
        ),
    }


def run_one(
    name: str,
    explainer: object,
    graph: Data,
    device: torch.device,
    level: str,
    num_samples: int,
    num_remove: int,
    flip_cache: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[dict]]:
    """
    Produce scores for one (explainer, graph, level).

    Returns (mean_scores, individual_scores_or_None). `individual_scores` is the
    per-surrogate matrix, available only for the ensemble (QGraphLIME) methods,
    and is what TIP/IQR are computed from.
    """
    target = "edges" if level == "edge" else "nodes"   # node and feature: one score per node

    if explainer == "random":
        return random_explainer(graph, target=target), None, None

    if explainer == "occlusion":
        # Single-element occlusion, ranked by the magnitude of the probability
        # shift under removal. Ranking by label flips instead would collapse to
        # all-zeros whenever the model never crosses its decision threshold.
        return flip_cache[level], None, None

    if isinstance(explainer, StGraphLIME):
        fn = explainer.explain_edges if level == "edge" else explainer.explain_nodes
        return np.asarray(fn(graph, device, num_samples=num_samples, num_remove=num_remove)), None, None

    # QLIMEExplainer -> dict of ensemble statistics
    fn = explainer.explain_edges if level == "edge" else explainer.explain_nodes
    res = fn(graph, device, num_samples=num_samples, num_remove=num_remove)
    return np.asarray(res["mean_scores"]), np.asarray(res["individual_scores"]), res



def save_old_style_plots(
    graph: Data,
    level: str,
    method_name: str,
    scores: np.ndarray,
    individual: Optional[np.ndarray],
    graph_idx: int,
    graphs_dir: Path,
    target_nodes: List[int],
    target_elem_idx: List[int],
    tip: Optional[np.ndarray],
    iqr: Optional[np.ndarray],
    flip: Optional[np.ndarray],
    confidence: Optional[Dict[str, float]],
    rescale_scores: bool = False,
) -> None:
    """
    Write the same figure set the synthetic experiments produce, per method/graph.

    Mirrors the call sequence in run_eqgc_edge.py so the real-data figures are
    directly comparable with the existing ones: graph views with scores overlaid
    (edge- and node-coloured), descending score bar plots, uncertainty and
    confidence panels, and probability clouds / score histograms for the
    ensemble methods. Each call is guarded so one failing plot cannot abort a
    long explanation run.
    """
    import matplotlib.pyplot as plt

    method_clean = (
        method_name.replace("(", "").replace(")", "").replace(" ", "_").replace("-", "")
    )
    method_dir = Path(graphs_dir) / method_clean
    method_dir.mkdir(parents=True, exist_ok=True)

    # Node-space view of the scores (edge scores are mapped onto nodes, as the
    # synthetic edge experiments do).
    if level == "edge":
        try:
            scores_node = edge_score2node_score(graph, scores)
        except Exception:
            scores_node = None
    else:
        scores_node = scores

    # 1/2. Graph visualisations with scores overlaid.
    try:
        save_graph_with_scores(
            graph, scores, "", f"graph_{graph_idx}_{level}_scores", method_dir,
            target_elem_idx, rescale_scores,
        )
    except Exception as e:
        print(f"Warning: graph view failed (graph {graph_idx}, {method_name}): {e}")

    if scores_node is not None:
        try:
            save_graph_with_scores(
                graph, scores_node, "", f"graph_{graph_idx}_node_scores", method_dir,
                target_nodes, rescale_scores, visualize_as_nodes=True,
            )
        except Exception as e:
            print(f"Warning: node view failed (graph {graph_idx}, {method_name}): {e}")

    # 3/4. Descending score bar plots.
    try:
        plot_edge_scores_bar(
            scores, graph, f"graph_{graph_idx}_{level}_scores_bar", method_dir,
            target_elem_idx, rescale_scores, score_type=level,
        )
    except Exception as e:
        print(f"Warning: {level} bar plot failed (graph {graph_idx}): {e}")

    if scores_node is not None:
        try:
            plot_edge_scores_bar(
                scores_node, graph, f"graph_{graph_idx}_node_scores_bar", method_dir,
                target_nodes, rescale_scores, score_type="node",
            )
        except Exception as e:
            print(f"Warning: node bar plot failed (graph {graph_idx}): {e}")

    # 5. Uncertainty panel (TIP / IQR / flip probability).
    if tip is not None and iqr is not None and flip is not None:
        try:
            plot_uncertainty_metrics_per_graph(
                np.asarray(tip), np.asarray(iqr), np.asarray(flip),
                graph_idx, method_name, method_dir / "uncertainty", target_nodes,
            )
        except Exception as e:
            print(f"Warning: uncertainty panel failed (graph {graph_idx}): {e}")

    # 6. Confidence panel.
    if confidence:
        try:
            plot_confidence_metrics_per_graph(
                confidence, graph_idx, method_name, method_dir / "confidence"
            )
        except Exception as e:
            print(f"Warning: confidence panel failed (graph {graph_idx}): {e}")

    # 7/8. Ensemble-only: probability clouds and per-element score histograms.
    if individual is not None and getattr(individual, "ndim", 0) == 2 and individual.shape[0] > 1:
        try:
            indiv_node = (
                np.stack([edge_score2node_score(graph, row) for row in individual])
                if level == "edge" else individual
            )
            results_node = {
                "individual_scores": indiv_node,
                "mean_scores": np.mean(indiv_node, axis=0),
                "variance": np.var(indiv_node, axis=0),
                "std_scores": np.std(indiv_node, axis=0),
                "confidence_bounds": (
                    np.percentile(indiv_node, 5, axis=0),
                    np.percentile(indiv_node, 95, axis=0),
                ),
            }
            plot_probability_clouds(
                graph, results_node, f"{method_name} - Graph {graph_idx}",
                f"{method_clean}_uncertainty_analysis_graph_{graph_idx}",
                method_dir, target_nodes, confidence_level=0.9,
                rescale_scores=rescale_scores,
            )
        except Exception as e:
            print(f"Warning: probability clouds failed (graph {graph_idx}): {e}")

        try:
            plot_edge_histograms(
                individual, method_dir / "histograms", f"graph_{graph_idx}_{level}"
            )
        except Exception as e:
            print(f"Warning: score histograms failed (graph {graph_idx}): {e}")

    plt.close("all")


def main() -> None:
    ap = argparse.ArgumentParser(description="Explain a trained real-data EQGC model")
    ap.add_argument("--model_dir", required=True, help="Directory produced by train_real.py")
    ap.add_argument("--level", default="both", choices=["node", "edge", "feature", "both", "all"],
                    help="both = node+edge (structure); feature = node-feature masking "
                         "(original StGraphLIME MUTAG/grid setting); all = node+edge+feature")
    ap.add_argument("--n_graphs", type=int, default=20, help="Test graphs to explain")
    ap.add_argument("--graph_offset", type=int, default=0,
                    help="Skip this many selected graphs first, so several GPUs can "
                         "each take a disjoint slice of the same ordered selection")
    ap.add_argument("--n_surrogates", type=int, default=25, help="Paper default")
    ap.add_argument("--num_samples", type=int, default=200, help="Perturbations per surrogate")
    ap.add_argument("--num_remove_node", type=int, default=2, help="Nodes dropped per perturbation")
    ap.add_argument(
        "--num_remove_edge",
        type=int,
        default=1,
        help="Edges dropped per perturbation. 1 avoids the higher-order "
        "attribution confound diagnosed in the chord experiment.",
    )
    ap.add_argument("--num_mask_feature", type=int, default=2,
                    help="Node features masked per perturbation (feature level); 2 = same "
                         "budget as node removal")
    ap.add_argument("--feature_walk", action="store_true",
                    help="choose masked nodes by random walk (original MUTAG setup) "
                         "instead of uniformly")
    ap.add_argument("--l1_lam", type=float, default=1e-6)
    ap.add_argument("--group_lam", type=float, default=1e-2)
    ap.add_argument("--perturbation", default="random", choices=["random", "random_walk", "independent"],
                    help="random = remove exactly k (paper); independent = each element w.p. k/n "
                         "(same expected count; the experimental protocol); applies to node, "
                         "edge and feature levels")
    ap.add_argument("--flip_trials", type=int, default=20,
                    help="Occlusion trials per element (flip rate and probability shift)")
    ap.add_argument("--max_k", type=int, default=6,
                    help="Largest explanation budget k in the fidelity-vs-sparsity curve")
    ap.add_argument("--only_correct", action="store_true", default=True,
                    help="Explain only correctly classified graphs")
    ap.add_argument("--all_predictions", dest="only_correct", action="store_false")
    ap.add_argument("--motif_only", action="store_true",
                    help="Restrict to graphs containing an NO2/NH2 motif")
    ap.add_argument("--methods", default=None,
                    help="comma-separated subset of explainer names (default: all 7)")
    ap.add_argument("--split", default="test", choices=["test", "val"],
                    help="graphs to explain; 'val' only for tuning explainer hyperparameters")
    ap.add_argument("--seed", type=int, default=49)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--no_plots", action="store_true",
                    help="Skip figure generation (metrics only)")
    ap.add_argument("--rescale_scores", action="store_true",
                    help="Rescale scores to [0,1] in figures, as in the synthetic runs")
    ap.add_argument("--out_dir", default=None,
                    help="Layout root, shared by parallel slices of the same run")
    ap.add_argument("--tag", default="main", help="slice name; per-slice logs go to <out_dir>/slices/<tag>")
    ap.add_argument("--run_ts", default=None,
                    help="Timestamp used in file names. Pass the SAME value to every "
                         "parallel slice so their figures share one graph_imgs/<Method>_<ts>_seed<N>/ "
                         "folder and their aggregates line up.")
    ap.add_argument("--case", default="real", help="case id in file names (case_<case>_...)")
    ap.add_argument("--no_finalize", action="store_true",
                    help="skip writing aggregates (use when a merge step will finalize)")
    args = ap.parse_args()

    model_dir = Path(args.model_dir)
    stamp = args.run_ts or datetime.now().strftime("%Y%m%d_%H%M%S")
    # Layout root holds the original-style <level>/{graph_imgs,metrics,summary_plots}.
    # Each slice keeps its own log and flat records under slices/<tag>/.
    root = Path(args.out_dir or model_dir / "explanations")
    out_dir = root / "slices" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(out_dir, "explain")

    logger.info("=" * 78)
    logger.info(f"QGraphLIME explanations on real data | level={args.level}")
    logger.info(f"args: {vars(args)}")
    logger.info("=" * 78)

    set_seed(args.seed)
    device = torch.device(args.device)

    # --- model and data -----------------------------------------------------
    cfg = json.loads((model_dir / "config.json").read_text())
    split = torch.load(model_dir / "split.pt", weights_only=False)
    # Model file is named after the architecture that produced it.
    model_kind = cfg.get("args", {}).get("model", "eqgc")
    model_path = model_dir / f"{model_kind}_{split['dataset']}.model"
    if not model_path.exists():  # fall back to whatever single .model is present
        candidates = sorted(model_dir.glob("*.model"))
        if not candidates:
            raise SystemExit(f"no .model file in {model_dir}")
        model_path = candidates[0]
    model = torch.load(model_path, weights_only=False, map_location=device)
    model.device = device
    if hasattr(model, "quantum_circuit"):
        model.quantum_circuit.device = device
    if hasattr(model, "aggregator"):
        model.aggregator.device = device
    model.to(device)
    model.eval()
    logger.info(f"loaded {model_kind} from {model_path.name}")

    # The feature encoding MUST match what the model was trained with, or every
    # explanation would be computed on inputs the model never saw (EQGC uses the
    # 2-angle atom encoding, GIN the raw one-hot).
    features = cfg.get("args", {}).get("features", "angles")
    graphs, info = load_real_dataset(
        split["dataset"],
        max_nodes=split["max_nodes"],
        min_nodes=split["min_nodes"],
        encode_angles=features.startswith("angles"),
        aromatic=features.endswith("_arom"),
        verbose=False,
    )
    logger.info(f"node features: {features} (dim {graphs[0].x.size(1)}), matching training")
    by_orig = {int(g.orig_index): g for g in graphs}
    # --split val is for tuning explainer hyperparameters without touching the
    # test graphs; reported numbers always come from --split test.
    test_graphs = [by_orig[i] for i in split[f"{args.split}_idx"] if i in by_orig]
    logger.info(f"{args.split} split: {len(test_graphs)} graphs")

    # --- graph selection ----------------------------------------------------
    selected: List[Data] = []
    for g in test_graphs:
        if args.motif_only and not g.has_motif:
            continue
        with torch.no_grad():
            out = forward_model(model, g.to(device), sampled=False)
            p = float(torch.sigmoid(out.squeeze()).item())
        correct = (1 if p > 0.5 else 0) == int(g.y.item())
        if args.only_correct and not correct:
            continue
        g.pred_prob = p
        g.correct = correct
        selected.append(g)

    selected = selected[args.graph_offset : args.graph_offset + args.n_graphs]
    n_motif = sum(1 for g in selected if g.has_motif)
    logger.info(
        f"explaining {len(selected)} graphs "
        f"(only_correct={args.only_correct}, motif_only={args.motif_only}); "
        f"{n_motif} carry an NO2/NH2 motif"
    )
    if not selected:
        logger.error("no graphs selected; aborting")
        return

    perturbation_type = (
        {"random": PerturbationType.RANDOM, "random_walk": PerturbationType.RANDOM_WALK,
         "independent": PerturbationType.INDEPENDENT}[args.perturbation]
    )
    explainers = build_explainers(
        model, args.n_surrogates, args.l1_lam, args.group_lam, perturbation_type
    )
    if args.methods:
        wanted = [m.strip() for m in args.methods.split(",")]
        unknown = [m for m in wanted if m not in explainers]
        if unknown:
            raise SystemExit(f"unknown --methods {unknown}; choose from {list(explainers)}")
        explainers = {k: v for k, v in explainers.items() if k in wanted}
    logger.info(f"explainers: {list(explainers)}")
    levels = {"both": ["node", "edge"], "all": ["node", "edge", "feature"]}.get(args.level, [args.level])
    # Feature level: the same explainers, driven by feature masking instead of
    # node removal (explainers.PerturbationType.FEATURE_MASK[_RW]).
    feat_explainers = None
    if "feature" in levels:
        feat_explainers = build_explainers(
            model, args.n_surrogates, args.l1_lam, args.group_lam,
            PerturbationType.FEATURE_MASK_INDEPENDENT if args.perturbation == "independent"
            else PerturbationType.FEATURE_MASK_RW if args.feature_walk else PerturbationType.FEATURE_MASK,
        )
        feat_explainers = {k: v for k, v in feat_explainers.items() if k in explainers}

    records: List[Dict[str, object]] = []
    seed_val = int(cfg.get("args", {}).get("seed", args.seed))
    layouts = {lv: OldLayout(root, lv, args.case, stamp, seed_val) for lv in levels}
    logger.info(f"original-style layout -> {root}/<level>/ (ts {stamp}, seed {seed_val})")
    t_start = time.time()

    graph_bar = tqdm(list(enumerate(selected)), desc="graphs", unit="graph", dynamic_ncols=True)
    for gi, graph in graph_bar:
        n_nodes = int(graph.x.size(0))
        graph_bar.set_postfix_str(f"orig#{int(graph.orig_index)} n={n_nodes}")
        n_edges_und = int(graph.edge_index.size(1) // 2)
        logger.info(
            f"--- graph {gi + 1}/{len(selected)} (orig #{graph.orig_index}) | "
            f"{n_nodes} nodes, {n_edges_und} edges | y={int(graph.y.item())} "
            f"p={graph.pred_prob:.3f} | motif nodes={len(graph.motif_nodes)} edges={len(graph.motif_edges)}"
        )

        # Undirected bond list, in the canonical order used for edge scores.
        # Stored on every record so the qualitative molecule figures can draw
        # the actual molecule rather than a set of isolated atoms.
        # Same order the edge explainer uses (expl_edge.undirected_edge_pairs:
        # directed edges with u < v, in edge_index order). Taking a sorted copy
        # happens to agree on every Mutagenicity graph (PyG stores edge_index
        # sorted) but would silently misalign scores and ground truth otherwise.
        _ei = graph.edge_index.cpu().numpy()
        bond_list = [(int(u), int(v)) for u, v in zip(_ei[0], _ei[1]) if u < v]

        # Occlusion statistics are explainer-independent: computed once per
        # graph and reused as the uncertainty metric (flip probability), the
        # Occlusion baseline's scores (probability shift), or both.
        flip_cache: Dict[str, np.ndarray] = {}
        delta_cache: Dict[str, np.ndarray] = {}
        for lv in levels:
            t0 = time.time()
            stats = compute_occlusion_stats(
                model, graph.to(device), trials=args.flip_trials, mode=lv
            )

            def _to_undirected(arr: np.ndarray) -> np.ndarray:
                """Directed -> undirected: a bond's score is the max of its two arcs."""
                arr = np.asarray(arr, dtype=float)
                if lv != "edge" or arr.shape[0] != 2 * n_edges_und:
                    return arr
                ei = graph.edge_index.cpu().numpy()
                und: Dict[Tuple[int, int], float] = {}
                for e in range(ei.shape[1]):
                    key = (min(int(ei[0, e]), int(ei[1, e])), max(int(ei[0, e]), int(ei[1, e])))
                    und[key] = max(und.get(key, 0.0), float(arr[e]))
                # Same order as the explainer and bond_list (u < v, edge_index
                # order), so these values line up with the edge scores and the
                # ground-truth indices.
                return np.array([und[k] for k in bond_list], dtype=float)

            flip_cache[lv] = _to_undirected(stats["flip_prob"])
            delta_cache[lv] = _to_undirected(stats["delta_p"])
            logger.info(
                f"    occlusion ({lv}): {time.time() - t0:.1f}s | "
                f"p_base {stats['p_base']:.3f} | "
                f"flip max {flip_cache[lv].max():.3f} | dp max {delta_cache[lv].max():.4f}"
            )

        for lv in levels:
            # Ground truth for this level.
            if lv != "edge":   # node and feature levels share the node ground truth
                positives = list(graph.motif_nodes)
                n_items = n_nodes
            else:
                und_pairs = bond_list
                pair_to_idx = {p: i for i, p in enumerate(und_pairs)}
                # PyG can turn the stored tuples into lists when the graph is
                # moved between devices, so normalise before hashing.
                motif_pairs = [tuple(int(v) for v in e) for e in graph.motif_edges]
                positives = [pair_to_idx[p] for p in motif_pairs if p in pair_to_idx]
                n_items = len(und_pairs)

            lv_explainers = feat_explainers if lv == "feature" else explainers
            method_bar = tqdm(
                lv_explainers.items(), desc=f"  {lv} explainers", unit="method",
                leave=False, dynamic_ncols=True, total=len(lv_explainers),
            )
            for name, explainer in method_bar:
                method_bar.set_postfix_str(name)
                t0 = time.time()
                try:
                    scores, individual, full_res = run_one(
                        name, explainer, graph, device, lv,
                        args.num_samples,
                        {"node": args.num_remove_node, "edge": args.num_remove_edge,
                         "feature": args.num_mask_feature}[lv],
                        delta_cache,  # occlusion ranks by |delta p|
                    )
                except Exception as exc:  # keep going; record the failure
                    logger.exception(f"    [{lv}] {name}: FAILED ({type(exc).__name__}: {exc})")
                    records.append({
                        "graph": int(graph.orig_index), "level": lv, "method": name,
                        "error": f"{type(exc).__name__}: {exc}",
                    })
                    continue
                elapsed = time.time() - t0

                scores = np.nan_to_num(np.asarray(scores, dtype=float), nan=0.0)
                if scores.size != n_items:  # defensive: align lengths
                    fixed = np.zeros(n_items, dtype=float)
                    fixed[: min(n_items, scores.size)] = scores[: min(n_items, scores.size)]
                    scores = fixed

                # k for fidelity: the ground-truth motif size where known,
                # otherwise 3 (a fixed small budget).
                k = len(positives) if positives else 3
                k = max(1, min(k, n_items))

                fid_fn = {"node": compute_node_fidelity_sparsity,
                          "edge": compute_fidelity_sparsity_edge,
                          "feature": compute_feature_fidelity_sparsity}[lv]
                fid = predicted_class_fidelity(fid_fn(model, graph, scores, k=k))

                # Fidelity/sparsity across a range of explanation budgets. This
                # is the fidelity-vs-sparsity curve reported throughout the GNN
                # explainability literature; each extra k costs only two model
                # forwards, so the whole sweep is cheap next to surrogate fitting.
                curve = []
                for kk in range(1, min(n_items, args.max_k) + 1):
                    try:
                        f = predicted_class_fidelity(fid_fn(model, graph, scores, k=kk))
                        curve.append({
                            "k": kk,
                            "fidelity_plus": float(f.get("fidelity_plus", float("nan"))),
                            "fidelity_minus": float(f.get("fidelity_minus", float("nan"))),
                            "sparsity": float(f.get("sparsity", float("nan"))),
                        })
                    except Exception:
                        break

                rec: Dict[str, object] = {
                    "graph": int(graph.orig_index),
                    "level": lv,
                    "method": name,
                    "n_nodes": n_nodes,
                    "n_edges": n_edges_und,
                    "y": int(graph.y.item()),
                    "pred_prob": float(graph.pred_prob),
                    "correct": bool(graph.correct),
                    "has_motif": bool(graph.has_motif),
                    "k": k,
                    "fidelity_plus": float(fid.get("fidelity_plus", float("nan"))),
                    "fidelity_minus": float(fid.get("fidelity_minus", float("nan"))),
                    "sparsity": float(fid.get("sparsity", float("nan"))),
                    "fidelity_wrt_class": int(fid["fidelity_wrt_class"]),
                    "elapsed_s": elapsed,
                    "curve": curve,
                    "scores": scores.tolist(),
                    "motif_nodes": list(graph.motif_nodes),
                    "motif_edges": [[int(v) for v in e] for e in graph.motif_edges],
                    "atom_types": list(graph.orig_atom_types),
                    "bond_list": [list(b) for b in bond_list],
                }
                rec.update(gt_metrics(scores, positives, n_items))

                # Ensemble-only uncertainty summaries.
                if individual is not None and individual.ndim == 2 and individual.shape[0] > 1:
                    iqr = compute_iqr(individual)
                    tip1 = compute_tip(individual, k=1)
                    tipk = compute_tip(individual, k=k)
                    rec["iqr_mean"] = float(np.mean(iqr))
                    rec["tip1_max"] = float(np.max(tip1))
                    if positives:
                        idx = np.array(positives, dtype=int)
                        idx = idx[idx < len(tipk)]
                        if idx.size:
                            rec["tip_k_gt_mean"] = float(np.mean(tipk[idx]))
                            rec["iqr_gt_mean"] = float(np.mean(iqr[idx]))
                    rec["n_surrogates"] = int(individual.shape[0])

                # Flip probability restricted to ground-truth elements.
                fp, dp = flip_cache[lv], delta_cache[lv]
                if fp.size >= n_items:
                    rec["flip_all_mean"] = float(np.mean(fp[:n_items]))
                    rec["flip_all_max"] = float(np.max(fp[:n_items]))
                    rec["delta_p_all_mean"] = float(np.mean(dp[:n_items]))
                    if positives:
                        idx = np.array(positives, dtype=int)
                        rec["flip_gt_mean"] = float(np.mean(fp[idx]))
                        rec["delta_p_gt_mean"] = float(np.mean(dp[idx]))

                # Original-style outputs: figures + per-graph JSONs, same names
                # and contents as edge/run_eqgc_edge.py. Confidence metrics use
                # the explainer's own compute_confidence_metrics, as the original
                # does, and exist only for the ensemble (QGLIME) methods.
                confidence = None
                if full_res is not None and hasattr(explainer, "compute_confidence_metrics"):
                    try:
                        full_res.setdefault("surrogate_accuracies", np.array([]))
                        confidence = explainer.compute_confidence_metrics(full_res, list(positives))
                    except Exception as e:
                        logger.warning(f"    confidence metrics failed ({name}): {e}")
                layouts[lv].add_graph(
                    graph=graph, gid=int(graph.orig_index), method=name,
                    scores=scores, individual=individual, flip=flip_cache[lv],
                    fidelity=fid, targets_nodes=list(graph.motif_nodes),
                    targets_elems=list(positives), confidence=confidence,
                    rescale_scores=args.rescale_scores,
                ) if not args.no_plots else None

                records.append(rec)
                logger.info(
                    f"    [{lv}] {name:26s} fid+ {rec['fidelity_plus']:+.3f} "
                    f"fid- {rec['fidelity_minus']:+.3f} sp {rec['sparsity']:.3f} "
                    f"auc {rec.get('auc') if rec.get('auc') is None else round(rec['auc'], 3)} "
                    f"prec@k {rec.get('precision@k')} | {elapsed:.1f}s"
                )

        for lv in levels:
            layouts[lv].add_graph_summary(graph, int(graph.orig_index), list(graph.motif_nodes), {
                "y": int(graph.y.item()), "pred_prob": float(graph.pred_prob),
                "has_motif": bool(graph.has_motif), "atom_types": list(graph.orig_atom_types),
            })
        # Persist after every graph so a long run is never lost.
        (out_dir / "records.json").write_text(json.dumps(records, indent=2, cls=NumpyEncoder))

    total = time.time() - t_start
    logger.info("=" * 78)
    logger.info(f"done in {total / 60:.1f} min ({total / max(1, len(selected)):.1f}s per graph)")

    # --- aggregate ----------------------------------------------------------
    summary = aggregate(records)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, cls=NumpyEncoder))

    # Aggregates in the original layout. Safe to run from every slice: it reads
    # all per-graph files present, so the final call (after the last slice)
    # yields the complete aggregates.
    if not args.no_plots and not args.no_finalize:
        for lv in levels:
            try:
                layouts[lv].finalize(dataset_stats={"dataset": split["dataset"],
                                                    "max_nodes": split["max_nodes"],
                                                    "test_size": len(test_graphs),
                                                    "explained": len(selected)})
                logger.info(f"finalized original-style aggregates for level '{lv}'")
            except Exception as e:
                logger.warning(f"finalize failed for {lv}: {e}")
    write_csv(records, out_dir / "records.csv")
    write_summary_csv(summary, out_dir / "summary.csv")

    logger.info("-" * 78)
    for lv in sorted({r["level"] for r in records if "level" in r}):
        logger.info(f"LEVEL: {lv}")
        for method, m in summary.get(lv, {}).items():
            logger.info(
                f"  {method:26s} n={m['n']:3d} fid+ {m['fidelity_plus_mean']:+.3f}+/-{m['fidelity_plus_std']:.3f} "
                f"fid- {m['fidelity_minus_mean']:+.3f} sp {m['sparsity_mean']:.3f} "
                f"auc {m.get('auc_mean')} prec@k {m.get('precision@k_mean')}"
            )
    logger.info(f"saved to {out_dir}")


def aggregate(records: List[Dict[str, object]]) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Mean/std per (level, method), skipping failed records."""
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    numeric = [
        "fidelity_plus", "fidelity_minus", "sparsity", "auc", "precision@k", "recall@k",
        "hit@k", "top1_in_gt", "iqr_mean", "tip1_max", "tip_k_gt_mean", "iqr_gt_mean",
        "flip_gt_mean", "flip_all_mean", "elapsed_s",
    ]
    ok = [r for r in records if "error" not in r]
    for lv in sorted({str(r["level"]) for r in ok}):
        out[lv] = {}
        for method in sorted({str(r["method"]) for r in ok if r["level"] == lv}):
            rs = [r for r in ok if r["level"] == lv and r["method"] == method]
            m: Dict[str, float] = {"n": len(rs)}
            for key in numeric:
                vals = [
                    float(r[key]) for r in rs
                    if key in r and r[key] is not None and not (isinstance(r[key], float) and np.isnan(r[key]))
                ]
                if vals:
                    m[f"{key}_mean"] = float(np.mean(vals))
                    m[f"{key}_std"] = float(np.std(vals))
                    m[f"{key}_n"] = len(vals)
            out[lv][method] = m
    return out


def write_csv(records: List[Dict[str, object]], path: Path) -> None:
    """Flat per-(graph, level, method) CSV."""
    import csv

    if not records:
        return
    drop = {"curve", "scores", "motif_nodes", "motif_edges", "atom_types", "bond_list"}
    flat = [{k: v for k, v in r.items() if k not in drop} for r in records]
    keys: List[str] = []
    for r in flat:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(flat)


def write_summary_csv(summary: Dict[str, Dict[str, Dict[str, float]]], path: Path) -> None:
    """One row per (level, method) with the aggregate columns."""
    import csv

    rows = []
    for lv, methods in summary.items():
        for method, m in methods.items():
            row = {"level": lv, "method": method}
            row.update(m)
            rows.append(row)
    if not rows:
        return
    keys: List[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
