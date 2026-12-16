"""
Write explanation results in exactly the layout the original experiments use.

Mirrors edge/run_eqgc_edge.py, file for file, so a real-data run can be read with
the same tooling and compared directly against the synthetic results:

    <root>/<level>/
        graph_imgs/<Method>_<ts>_seed<N>/
            graph_<i>_<level>_scores.png          graph_<i>_<level>_scores_bar.png
            graph_<i>_node_scores.png              graph_<i>_node_scores_bar.png   (edge level)
            uncertainty/        graph_<i>_{tip,iqr,flip_prob,uncertainty_heatmap}.png
            probability_clouds/ <Method>_uncertainty_analysis_graph_<i>_*.png
            histograms/         <Method>_graph<i>_*_hist.png
            summary/            summary_{tip,iqr,flip_prob}_distribution.png, summary_uncertainty_boxplots.png
        metrics/
            case_<C>_graph_<i>_<Method>_sii.json               (ensemble methods)
            case_<C>_graph_<i>_<Method>_confidence_seed<N>.json (ensemble methods)
            explanation_data_<method>_graph_<i>.json
            <Method>_graph_<i>_<level>_fidelity_seed<N>.json
            <Method>_<level>_fidelity_detailed_<ts>_seed<N>.json
            <Method>_confidence_summary_<ts>_seed<N>.json
            <Method>_tip_iqr_<ts>_seed<N>.json
            case_<C>_eqgc_<level>_accuracy_results_<ts>_seed<N>.json
            case_<C>_eqgc_<level>_fidelity_summary.json
            case_<C>_eqgc_flip_probabilities.json
            case_<C>_combined_experimental_results_<ts>_seed<N>.json
            case_<C>_<level>_graph_<i>_data_summary.json
        summary_plots/
            case_<C>_<level>_top{1,2,3,5}_<ts>_seed<N>.png, case_<C>_<level>_accuracy_<ts>_seed<N>.png
        case_<C>_<level>_method_comparison_<ts>_seed<N>_{combined,top2,top5}.png

Two phases, because several GPUs write explanation slices concurrently:

  * add_graph()  per (graph, method): figures + per-graph JSONs. Graph files are
                 keyed by the dataset index, so parallel slices never collide.
  * finalize()   once, after every slice: reads the per-graph JSONs back and
                 writes all aggregates. Running it per slice would let whichever
                 slice finished last overwrite the others' aggregates.

Everything is computed with the same helpers the original experiments call
(compute_tip_iqr, compute_confidence_metrics, save_graph_with_scores, ...).
"""

import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from utils import (
    NumpyEncoder,
    compute_tip_iqr,
    create_method_comparison_plot,
    edge_score2node_score,
    plot_edge_histograms,
    plot_edge_scores_bar,
    plot_probability_clouds,
    plot_uncertainty_metrics_per_graph,
    plot_uncertainty_summary_across_graphs,
    save_graph_with_scores,
    setup_plotting_style,
)

TOPK = (1, 2, 3, 5, 10)


def method_clean(name: str) -> str:
    """Same transform the original code applies: 'QGLIME (HSIC-Group)' -> 'QGLIME_HSICGroup'."""
    return name.replace("(", "").replace(")", "").replace(" ", "_").replace("-", "")


def method_lower(name: str) -> str:
    """explanation_data_<method> style: 'QGLIME (HSIC-Group)' -> 'qglime_hsic-group'."""
    return name.lower().replace(" (", "_").replace("(", "").replace(")", "").replace(" ", "_")


def _dump(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, cls=NumpyEncoder))


def predicted_class_fidelity(f: Dict) -> Dict:
    """
    Express fidelity relative to the model's PREDICTED class.

    compute_node_fidelity_sparsity / compute_fidelity_sparsity_edge return
    Fid+ = p_base - p_remove and Fid- = p_base - p_keep with p = P(class 1).
    The standard definition (GraphFramEx; Pope et al.) uses the probability of
    the predicted class. The two coincide when the prediction is class 1 --
    true of every graph in the original synthetic experiments, which explained
    positive-class graphs only -- but for a graph predicted as class 0 the
    P(class 1) version has the opposite sign: a good explanation (removing it
    lowers confidence in class 0, i.e. RAISES P(class 1)) scores negative.
    Measured on the GIN reference: mean Fid+ +0.086 on predicted-class-1 rows
    vs -0.377 (86% negative) on predicted-class-0 rows. Averaging those mixes
    signs and is meaningless.

    For predicted class 0: P_0 = 1 - p, so
        Fid+ = P_0(G) - P_0(G minus S) = p_remove - p_base = -(p_base - p_remove)
    i.e. both fidelities flip sign. For predicted class 1 nothing changes.
    The raw P(class 1) values stay in the dict for transparency.
    """
    if "fidelity_wrt_class" in f:          # already converted -- idempotent
        return f
    pb = f.get("p_base")
    f["fidelity_wrt_class"] = 1 if (pb is None or pb >= 0.5) else 0
    if f["fidelity_wrt_class"] == 0:
        for key in ("fidelity_plus", "fidelity_minus"):
            if f.get(key) is not None:
                f[f"{key}_p_class1"] = f[key]
                f[key] = -f[key]
    return f


class OldLayout:
    """Paths and naming for one (run, level)."""

    def __init__(self, root: Path, level: str, case: str, ts: str, seed: int):
        self.root = Path(root)
        self.level = level
        self.case = case
        self.ts = ts
        self.seed = seed
        self.level_dir = self.root / level
        self.metrics = self.level_dir / "metrics"
        self.imgs = self.level_dir / "graph_imgs"
        self.summary_plots = self.level_dir / "summary_plots"
        for d in (self.metrics, self.imgs, self.summary_plots):
            d.mkdir(parents=True, exist_ok=True)

    def method_dir(self, method: str) -> Path:
        d = self.imgs / f"{method_clean(method)}_{self.ts}_seed{self.seed}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    # ------------------------------------------------------------ phase 1 --
    def add_graph(
        self,
        graph,
        gid: int,
        method: str,
        scores: np.ndarray,
        individual: Optional[np.ndarray],
        flip: np.ndarray,
        fidelity: Dict,
        targets_nodes: Sequence[int],
        targets_elems: Sequence[int],
        confidence: Optional[Dict],
        rescale_scores: bool = False,
    ) -> None:
        """Figures and per-graph JSONs for one (graph, method), original naming."""
        import matplotlib.pyplot as plt

        mc = method_clean(method)
        mdir = self.method_dir(method)
        lvl = self.level
        scores = np.asarray(scores, dtype=float)
        ensemble = individual is not None and getattr(individual, "ndim", 0) == 2 and individual.shape[0] > 1

        # Node-space scores (edge scores are mapped onto nodes, as run_eqgc_edge.py does).
        try:
            scores_node = edge_score2node_score(graph, scores) if lvl == "edge" else scores
        except Exception:
            scores_node = None
        node_indiv = None
        if ensemble:
            try:
                node_indiv = (
                    np.stack([edge_score2node_score(graph, row) for row in individual])
                    if lvl == "edge" else np.asarray(individual)
                )
            except Exception:
                node_indiv = None

        # The plotting helpers (save_graph_with_scores, plot_edge_scores_bar) take
        # target EDGES as indices into the DIRECTED edge_index and map them to
        # undirected edges themselves; target NODES as node indices. Our ground
        # truth arrives as undirected-edge positions (the explainer's order), so
        # convert, otherwise the green highlight lands on the wrong bonds.
        plot_targets = list(targets_elems)
        if lvl == "edge":
            ei = graph.edge_index.cpu().numpy()
            und = [(int(u), int(v)) for u, v in zip(ei[0], ei[1]) if u < v]  # explainer order
            tgt = {und[i] for i in targets_elems if i < len(und)}
            plot_targets = [
                e for e in range(ei.shape[1])
                if (min(int(ei[0, e]), int(ei[1, e])), max(int(ei[0, e]), int(ei[1, e]))) in tgt
            ]
        plot_nodes = [int(n) for n in targets_nodes]

        # ---- figures --------------------------------------------------
        def _try(fn, *a, **k):
            try:
                fn(*a, **k)
            except Exception as e:  # never let a plot abort a long run
                print(f"Warning: {fn.__name__} failed (graph {gid}, {method}): {e}")

        _try(save_graph_with_scores, graph, scores, "", f"graph_{gid}_{lvl}_scores",
             mdir, plot_targets, rescale_scores, score_type=("edge" if lvl == "edge" else "node"))
        _try(plot_edge_scores_bar, scores, graph, f"graph_{gid}_{lvl}_scores_bar",
             mdir, plot_targets, rescale_scores, score_type=("edge" if lvl == "edge" else "node"))
        if lvl == "edge" and scores_node is not None:
            # scores_node are already node scores: say so, rather than letting the
            # helper guess and (on one-ring molecules) re-convert them.
            _try(save_graph_with_scores, graph, scores_node, "", f"graph_{gid}_node_scores",
                 mdir, plot_nodes, rescale_scores, score_type="node")
            _try(plot_edge_scores_bar, scores_node, graph, f"graph_{gid}_node_scores_bar",
                 mdir, plot_nodes, rescale_scores, score_type="node")

        sii_payload = None
        if node_indiv is not None and node_indiv.size > 0:
            tip1, iqr = compute_tip_iqr(node_indiv, 1)
            tip3, _ = compute_tip_iqr(node_indiv, 3)
            fp_node = np.asarray(flip if lvl != "edge" else _node_flip(graph, flip), dtype=float)
            if len(fp_node) != node_indiv.shape[1]:
                fp_node = np.resize(fp_node, node_indiv.shape[1])
            _try(plot_uncertainty_metrics_per_graph, tip1, iqr, fp_node, gid, method,
                 mdir / "uncertainty", list(targets_nodes))
            results_node = {
                "individual_scores": node_indiv,
                "mean_scores": np.mean(node_indiv, axis=0),
                "variance": np.var(node_indiv, axis=0),
                "std_scores": np.std(node_indiv, axis=0),
                "confidence_bounds": (np.percentile(node_indiv, 5, axis=0),
                                      np.percentile(node_indiv, 95, axis=0)),
            }
            _try(plot_probability_clouds, graph, results_node, f"{method} - Graph {gid}",
                 f"{mc}_uncertainty_analysis_graph_{gid}", mdir, list(targets_nodes),
                 confidence_level=0.9, rescale_scores=rescale_scores)
            _try(plot_edge_histograms, np.asarray(individual), mdir / "histograms", f"{mc}_graph{gid}")
            # ---- per-graph SII, exactly as run_eqgc_edge.py builds it
            sii_payload = {
                "graph_index": gid,
                "method": method,
                "TIP_1_node": tip1.tolist(),
                "TIP_3_node": tip3.tolist(),
                "IQR_node": iqr.tolist(),
                "FP_node": fp_node.tolist(),
                "SII_node": [
                    (float(tip1[v]), float(tip3[v]), float(iqr[v]), float(fp_node[v]))
                    for v in range(node_indiv.shape[1])
                ],
            }
            _dump(sii_payload, self.metrics / f"case_{self.case}_graph_{gid}_{mc}_sii.json")
        plt.close("all")

        # ---- per-graph confidence (ensemble methods, as in the original)
        if confidence is not None:
            _dump({"graph_index": gid, "method": method, **confidence},
                  self.metrics / f"case_{self.case}_graph_{gid}_{mc}_confidence_seed{self.seed}.json")

        # ---- explanation_data_<method>_graph_<i>.json
        ind = np.asarray(individual) if ensemble else None
        _dump({
            "graph_idx": gid,
            "method_name": method,
            "target_nodes": list(targets_nodes),
            "target_elements": list(targets_elems),
            "num_nodes": int(graph.x.size(0)),
            "num_edges": int(graph.edge_index.size(1)),
            "node_features": graph.x.cpu().tolist(),
            "edge_index": graph.edge_index.cpu().tolist(),
            "explanation_scores": {
                f"{lvl}_scores": scores.tolist(),
                "node_scores": (np.asarray(scores_node).tolist() if scores_node is not None else None),
            },
            "mean_scores": (ind.mean(axis=0).tolist() if ind is not None else scores.tolist()),
            "variance": (ind.var(axis=0).tolist() if ind is not None else None),
            "std_scores": (ind.std(axis=0).tolist() if ind is not None else None),
            "confidence_bounds": ([np.percentile(ind, 5, axis=0).tolist(),
                                   np.percentile(ind, 95, axis=0).tolist()] if ind is not None else None),
            "individual_scores": (ind.tolist() if ind is not None else None),
            "flip_probabilities": np.asarray(flip).tolist(),
        }, self.metrics / f"explanation_data_{method_lower(method)}_graph_{gid}.json")

        # ---- <Method>_graph_<i>_<level>_fidelity_seed<N>.json
        _dump({
            "graph_idx": gid,
            "method": method,
            f"{lvl}_scores": scores.tolist(),
            "fidelity": fidelity,
            "fidelity_type": f"{lvl}_based",
            "k": fidelity.get("k"),
        }, self.metrics / f"{mc}_graph_{gid}_{lvl}_fidelity_seed{self.seed}.json")

    def add_graph_summary(self, graph, gid: int, targets_nodes, extra: Dict) -> None:
        """case_<C>_<level>_graph_<i>_data_summary.json (once per graph)."""
        _dump({
            "graph_idx": gid,
            "num_nodes": int(graph.x.size(0)),
            "num_edges_directed": int(graph.edge_index.size(1)),
            "num_edges_undirected": int(graph.edge_index.size(1) // 2),
            "target_nodes": list(targets_nodes),
            **extra,
        }, self.metrics / f"case_{self.case}_{self.level}_graph_{gid}_data_summary.json")

    # ------------------------------------------------------------ phase 2 --
    def finalize(self, dataset_stats: Optional[Dict] = None) -> Dict:
        """Aggregate every per-graph file in metrics/ into the original summary files."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        lvl = self.level
        fid_re = re.compile(rf"^(?P<mc>.+)_graph_(?P<gid>\d+)_{lvl}_fidelity_seed{self.seed}\.json$")
        per_method_fid: Dict[str, List[dict]] = {}
        method_name: Dict[str, str] = {}
        for f in sorted(self.metrics.glob(f"*_graph_*_{lvl}_fidelity_seed{self.seed}.json")):
            m = fid_re.match(f.name)
            if not m:
                continue
            d = json.loads(f.read_text())
            per_method_fid.setdefault(m["mc"], []).append(d)
            method_name[m["mc"]] = d["method"]

        accuracy: Dict[str, dict] = {}
        fidelity_summary: Dict[str, dict] = {}
        flip_all: Dict[str, dict] = {}

        for mc, rows in per_method_fid.items():
            name = method_name[mc]
            # idempotent; also corrects per-graph files written before the fix
            fids = [predicted_class_fidelity(r["fidelity"]) for r in rows]

            def _ms(key):
                v = [float(x[key]) for x in fids if x.get(key) is not None
                     and not (isinstance(x[key], float) and math.isnan(x[key]))]
                return (float(np.mean(v)), float(np.std(v))) if v else (float("nan"), float("nan"))

            fp_m, fp_s = _ms("fidelity_plus")
            fm_m, fm_s = _ms("fidelity_minus")
            sp_m, sp_s = _ms("sparsity")
            fidelity_summary[name] = {
                "fidelity_plus_mean": fp_m, "fidelity_plus_std": fp_s,
                "fidelity_minus_mean": fm_m, "fidelity_minus_std": fm_s,
                "sparsity_mean": sp_m, "sparsity_std": sp_s,
                "n_graphs": len(fids), "fidelity_type": f"{lvl}_based",
                "k": fids[0].get("k") if fids else None,
            }
            _dump({"per_graph_results": fids, "summary": fidelity_summary[name],
                   "note": f"{lvl.capitalize()}-based fidelity on real molecular graphs (Mutagenicity)"},
                  self.metrics / f"{mc}_{lvl}_fidelity_detailed_{self.ts}_seed{self.seed}.json")

            # ---- ground-truth top-k accuracy over motif-bearing graphs
            acc: Dict[str, float] = {}
            ed = [json.loads(p.read_text()) for p in
                  sorted(self.metrics.glob(f"explanation_data_{method_lower(name)}_graph_*.json"))]
            gt = [e for e in ed if e.get("target_elements")]
            for k in TOPK:
                hits_all, hits_any, recall = [], [], []
                for e in gt:
                    sc = np.asarray(e["explanation_scores"][f"{lvl}_scores"], dtype=float)
                    tgt = set(int(t) for t in e["target_elements"])
                    top = set(np.argsort(sc)[::-1][:k].tolist())
                    hits_all.append(float(tgt.issubset(top)))
                    hits_any.append(float(len(tgt & top) > 0))
                    recall.append(len(tgt & top) / len(tgt))
                n = len(gt)
                acc[f"top{k}"] = float(np.mean(hits_all)) if n else float("nan")
                acc[f"top{k}_std"] = float(np.std(hits_all)) if n else float("nan")
                acc[f"top{k}_count"] = int(sum(hits_all))
                acc[f"top{k}_total"] = n
                acc[f"hit{k}"] = float(np.mean(hits_any)) if n else float("nan")
                acc[f"recall{k}"] = float(np.mean(recall)) if n else float("nan")
            acc["note"] = ("top-k = ALL ground-truth motif elements within the top-k, the original "
                           "definition; hit-k = ANY within top-k; recall-k = fraction within top-k. "
                           "Computed over motif-bearing graphs only.")
            accuracy[name] = acc

            # ---- flip probabilities per graph
            flip_all[name] = {str(e["graph_idx"]): e.get("flip_probabilities") for e in ed}

        # ---- confidence summaries and TIP/IQR summaries (ensemble methods)
        for mc in per_method_fid:
            name = method_name[mc]
            conf_files = sorted(self.metrics.glob(f"case_{self.case}_graph_*_{mc}_confidence_seed{self.seed}.json"))
            confs = [json.loads(p.read_text()) for p in conf_files]
            if confs:
                agg = {}
                for k in confs[0]:
                    if k in ("graph_index", "method"):
                        continue
                    vals = [c.get(k) for c in confs if c.get(k) is not None]
                    num = [v for v in vals if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v))]
                    if num:
                        agg[f"{k}_mean"] = float(np.mean(num))
                        agg[f"{k}_std"] = float(np.std(num))
                    else:
                        agg[k] = vals[0] if vals else None
                _dump(agg, self.metrics / f"{mc}_confidence_summary_{self.ts}_seed{self.seed}.json")

            sii_files = sorted(self.metrics.glob(f"case_{self.case}_graph_*_{mc}_sii.json"))
            siis = [json.loads(p.read_text()) for p in sii_files]
            if siis:
                tips = np.concatenate([np.asarray(s["TIP_1_node"]) for s in siis])
                iqrs = np.concatenate([np.asarray(s["IQR_node"]) for s in siis])
                _dump({
                    "tip_mean": float(tips.mean()), "tip_std": float(tips.std()),
                    "tip_median": float(np.median(tips)), "tip_min": float(tips.min()),
                    "tip_max": float(tips.max()),
                    "iqr_mean": float(iqrs.mean()), "iqr_std": float(iqrs.std()),
                    "iqr_median": float(np.median(iqrs)), "iqr_min": float(iqrs.min()),
                    "iqr_max": float(iqrs.max()),
                    "n_graphs": len(siis), "n_nodes_total": int(len(tips)),
                }, self.metrics / f"{mc}_tip_iqr_{self.ts}_seed{self.seed}.json")
                try:
                    plot_uncertainty_summary_across_graphs(
                        [np.asarray(s["TIP_1_node"]) for s in siis],
                        [np.asarray(s["IQR_node"]) for s in siis],
                        [np.asarray(s["FP_node"]) for s in siis],
                        name, self.method_dir(name) / "summary",
                    )
                except Exception as e:
                    print(f"Warning: uncertainty summary failed for {name}: {e}")

        # ---- run-level files
        _dump(accuracy, self.metrics / f"case_{self.case}_eqgc_{lvl}_accuracy_results_{self.ts}_seed{self.seed}.json")
        _dump(fidelity_summary, self.metrics / f"case_{self.case}_eqgc_{lvl}_fidelity_summary.json")
        _dump(flip_all, self.metrics / f"case_{self.case}_eqgc_flip_probabilities.json")
        _dump({"results": accuracy, "fidelity": fidelity_summary, "dataset_stats": dataset_stats or {}},
              self.metrics / f"case_{self.case}_combined_experimental_results_{self.ts}_seed{self.seed}.json")

        # ---- method comparison at level root (original helper + naming)
        try:
            comp = {n: {"top2": a.get("hit2", 0.0) or 0.0, "top2_std": 0.0,
                        "top5": a.get("hit5", 0.0) or 0.0, "top5_std": 0.0}
                    for n, a in accuracy.items()}
            create_method_comparison_plot(
                comp, self.level_dir, f"case_{self.case}_{lvl}_method_comparison_{self.ts}_seed{self.seed}")
        except Exception as e:
            print(f"Warning: method comparison failed: {e}")

        # ---- summary_plots/ : top-1/2/3/5 and accuracy, original style
        try:
            setup_plotting_style()
            methods = list(accuracy)
            colors = [
                "steelblue" if "StGraphLIME" in m else
                "orange" if "Logistic" in m else
                "darkorange" if "HSIC-L1" in m else
                "orangered" if "HSIC-Group" in m else
                "saddlebrown" if "Occlusion" in m else "gray"
                for m in methods
            ]
            x = np.arange(len(methods))
            for k in (1, 2, 3, 5):
                vals = [accuracy[m].get(f"hit{k}", 0.0) or 0.0 for m in methods]
                fig, ax = plt.subplots(figsize=(max(10, len(methods) * 0.8), 6))
                bars = ax.bar(x, vals, color=colors, alpha=0.8, edgecolor="black", linewidth=1.5)
                ax.set_ylabel(f"Top-{k} hit rate (NO2/NH2 motif)", fontsize=14, fontweight="bold")
                ax.set_xlabel("Method", fontsize=14, fontweight="bold")
                ax.set_title(f"Real data ({lvl}): Top-{k} ground-truth recovery", fontsize=16, fontweight="bold")
                ax.set_xticks(x); ax.set_xticklabels(methods, rotation=45, ha="right", fontsize=11)
                ax.set_ylim(0, 1.0); ax.grid(axis="y", alpha=0.3)
                for b, v in zip(bars, vals):
                    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{v:.2f}",
                            ha="center", va="bottom", fontsize=10, fontweight="bold")
                plt.tight_layout()
                plt.savefig(self.summary_plots / f"case_{self.case}_{lvl}_top{k}_{self.ts}_seed{self.seed}.png",
                            dpi=300, bbox_inches="tight")
                plt.close()
            # accuracy: all four k side by side
            fig, ax = plt.subplots(figsize=(max(10, len(methods) * 1.2), 6))
            w = 0.2
            for j, k in enumerate((1, 2, 3, 5)):
                ax.bar(x + (j - 1.5) * w, [accuracy[m].get(f"hit{k}", 0.0) or 0.0 for m in methods],
                       w, label=f"top-{k}", edgecolor="black")
            ax.set_xticks(x); ax.set_xticklabels(methods, rotation=45, ha="right", fontsize=11)
            ax.set_ylim(0, 1.0); ax.set_ylabel("hit rate", fontsize=14, fontweight="bold")
            ax.set_title(f"Real data ({lvl}): ground-truth recovery", fontsize=16, fontweight="bold")
            ax.legend(); ax.grid(axis="y", alpha=0.3)
            plt.tight_layout()
            plt.savefig(self.summary_plots / f"case_{self.case}_{lvl}_accuracy_{self.ts}_seed{self.seed}.png",
                        dpi=300, bbox_inches="tight")
            plt.close()
            # fidelity/sparsity panel (ground-truth-free, the primary metrics here)
            fig, axes = plt.subplots(1, 3, figsize=(16, 5))
            for ax, key, t in zip(axes, ["fidelity_plus", "fidelity_minus", "sparsity"],
                                  ["Fidelity+ (higher better)", "Fidelity- (lower better)", "Sparsity"]):
                ms = [fidelity_summary[m][f"{key}_mean"] for m in methods]
                ss = [fidelity_summary[m][f"{key}_std"] for m in methods]
                ax.bar(x, ms, yerr=ss, color=colors, alpha=0.8, edgecolor="black", capsize=3)
                ax.set_xticks(x); ax.set_xticklabels(methods, rotation=45, ha="right", fontsize=9)
                ax.set_title(t, fontweight="bold"); ax.axhline(0, c="k", lw=0.8); ax.grid(axis="y", alpha=0.3)
            plt.tight_layout()
            plt.savefig(self.summary_plots / f"case_{self.case}_{lvl}_fidelity_{self.ts}_seed{self.seed}.png",
                        dpi=300, bbox_inches="tight")
            plt.close()
        except Exception as e:
            print(f"Warning: summary plots failed: {e}")

        return {"accuracy": accuracy, "fidelity": fidelity_summary,
                "n_methods": len(per_method_fid)}


def _node_flip(graph, edge_flip) -> np.ndarray:
    """Map per-edge flip probabilities onto nodes (max over incident edges)."""
    try:
        return np.asarray(edge_score2node_score(graph, np.asarray(edge_flip, dtype=float)))
    except Exception:
        return np.zeros(int(graph.x.size(0)))
