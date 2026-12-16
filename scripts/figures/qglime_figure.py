"""
Explanation figures in the style of the paper's Figures 2-3 and 7-10, using the same
recipe as the original plotting notebook (edge/replot_bridge_chord_confidence_bounds.ipynb):

  line  QGraphLIME: mean node score (blue line) with a 90% band
        mean +/- z_{0.95} * std across surrogates, clipped at 0 ("b-", fill "blue" alpha 0.3);
        targets: dark-green dashed line, dot and "T<i>" label on a light-green box
  bar   StGraphLIME: node scores sorted in decreasing order, targets in dark green

Node data for edge-level explanations follows the notebook: mean = the saved node score
(edge_score2node_score, max over incident edges); std = std across surrogates of each
surrogate's node score, where a node takes the mean of its incident edges.
Nothing here computes explanations.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerBase
import networkx as nx
import numpy as np
from pathlib import Path
from scipy import stats

Z90 = stats.norm.ppf(0.95)
NODE_YELLOW, NODE_YELLOW_EDGE = "#fbe6a2", "#e0b84a"
NODE_GREEN, NODE_GREEN_EDGE = "#cfe6c8", "#7fb77e"
plt.rcParams["font.family"] = "serif"
plt.rcParams["mathtext.fontset"] = "dejavuserif"
SANS = "DejaVu Sans"


def band_from_edges(edge_index, per_surrogate_edge, mean_node):
    """std across surrogates of the incident-edge MEAN per node (the notebook's recipe)."""
    ei = np.asarray(edge_index); A = np.atleast_2d(np.asarray(per_surrogate_edge, float))
    n = len(mean_node); rows = []
    for s in A:
        v = np.zeros(n)
        for node in range(n):
            inc = [s[k // 2] for k in range(ei.shape[1]) if (ei[0, k] == node or ei[1, k] == node) and k // 2 < len(s)]
            if inc:
                v[node] = np.mean(inc)
        rows.append(v)
    return np.std(np.array(rows), axis=0)


def atom_label(labels, v):
    """Node label: the node index, or for molecules the element with its index as a
    subscript (e.g. C$_2$), so the graph and the score panels can be matched."""
    return str(v) if labels is None else f"{labels[v]}$_{{{v}}}$"


def draw_graph(ax, edges, n, targets, pos=None, labels=None):
    G = nx.Graph(); G.add_nodes_from(range(n)); G.add_edges_from(edges)
    pos = pos or nx.kamada_kawai_layout(G)
    # turn the layout so that its long axis is horizontal: the graph cell is wider than tall,
    # so elongated graphs (e.g. two wheels joined by a path) are drawn larger
    P = np.array([pos[v] for v in range(n)]); P = P - P.mean(0)
    if n > 2:
        _, vecs = np.linalg.eigh(np.cov(P.T))
        P = P @ vecs[:, ::-1]
        span = P.max(0) - P.min(0)
        P = P / max(span.max() / 2.0, 1e-9)
    pos = {v: P[v] for v in range(n)}
    nx.draw_networkx_edges(G, pos, ax=ax, width=2.0, edge_color="black")
    for v in range(n):
        tgt = v in targets
        rad = 0.13 * min(1.0, (9.0 / n) ** 0.35)
        ax.add_patch(mpatches.Circle(pos[v], rad, facecolor=NODE_GREEN if tgt else NODE_YELLOW,
                                     edgecolor=NODE_GREEN_EDGE if tgt else NODE_YELLOW_EDGE, lw=1.2, zorder=3))
        ax.text(pos[v][0], pos[v][1], atom_label(labels, v), ha="center", va="center", fontsize=20 if n <= 10 else 16,
                zorder=4, family=SANS)
    ax.set_aspect("equal"); ax.axis("off")
    xs = np.array(list(pos.values()))
    ax.set_xlim(xs[:, 0].min() - .16, xs[:, 0].max() + .16); ax.set_ylim(xs[:, 1].min() - .16, xs[:, 1].max() + .16)


def line_panel(ax, mean, std, targets, labels=None, hi_cap=None):
    mean = np.asarray(mean, float); std = np.asarray(std, float)
    lo, hi = np.clip(mean - Z90 * std, 0, None), mean + Z90 * std
    if hi_cap is not None:
        hi = np.minimum(hi, hi_cap)
    x = np.arange(len(mean))
    ax.plot(x, mean, "b-", lw=2.2)
    ax.fill_between(x, lo, hi, alpha=0.3, color="blue", lw=0)
    for t in targets:
        ax.axvline(x=t, color="darkgreen", ls="--", alpha=0.8, lw=1.2)
        ax.scatter([t], [mean[t]], color="darkgreen", s=22, zorder=5, edgecolors="white", linewidths=0.8)
        ax.annotate(f"T{t}" if labels is None else atom_label(labels, t), (t, mean[t]), xytext=(2, 4),
                    textcoords="offset points", fontsize=10,
                    color="darkgreen", bbox=dict(boxstyle="round,pad=0.25", facecolor="lightgreen", alpha=0.9))
    ax.set_xticks(x)
    if labels is not None:
        ax.set_xticklabels([atom_label(labels, v) for v in x])
    ax.set_xlabel("Node Index" if labels is None else "Atom", fontsize=13); ax.set_ylabel("Explanation Score", fontsize=13)
    ax.tick_params(labelsize=11)
    top = max(hi.max(), mean.max()) or 1.0
    ax.set_ylim(min(0.0, lo.min()) - 0.02 * top, top * 1.08)


def bar_panel(ax, scores, targets, labels=None):
    s = np.asarray(scores, float); order = np.argsort(-s, kind="stable")
    ax.bar(range(len(s)), s[order], color=["darkgreen" if v in targets else "blue" for v in order], width=0.8)
    for i, v in enumerate(order):
        if v in targets:
            ax.annotate(f"T{v}" if labels is None else atom_label(labels, v), (i, s[v]), ha="center", va="bottom",
                        fontsize=10, color="darkgreen",
                        bbox=dict(boxstyle="round,pad=0.15", facecolor="lightgreen", alpha=0.9))
    ax.set_xticks(range(len(s))); ax.set_xticklabels([atom_label(labels, v) for v in order])
    ax.set_xlabel("Node Index" if labels is None else "Atom", fontsize=13, family=SANS)
    ax.set_ylabel("Explanation Score", fontsize=13, family=SANS)
    ax.tick_params(labelsize=11); ax.set_ylim(0, s.max() * 1.12 if s.max() > 0 else 1)


class _TN(HandlerBase):
    def create_artists(self, legend, orig, xd, yd, w, h, fs, trans):
        t = matplotlib.text.Text(xd, yd + h / 2, "TN", fontsize=fs * 0.9, va="center", color="darkgreen",
                                 bbox=dict(boxstyle="round,pad=0.2", facecolor="lightgreen", alpha=0.9), transform=trans)
        d = Line2D([xd + w * 1.1], [yd + h / 2], marker="o", color="darkgreen", ms=fs * 0.7, ls="", transform=trans)
        return [t, d]


LEGEND_PNG = Path(__file__).resolve().parent / "legend_with_TN.png"   # the legend of the paper's figures
_LEG = None


def _legend_image():
    global _LEG
    if _LEG is None:
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        im = Image.open(LEGEND_PNG).convert("RGB")
        im.thumbnail((2600, 2600))
        _LEG = np.asarray(im)
    return _LEG


def make_figure(sections, col_titles, out_path, legend=True, header=True):
    """sections: [(case_label, [row, ...])]; row = dict(edges, n, targets, panels=[(kind, payload), ...])
    kind 'line' -> payload (mean, std); kind 'bar' -> payload scores."""
    nrows = sum(len(r) for _, r in sections)
    H = 3.6 * nrows + 1.3 + (0.35 * (len(sections) - 1))
    fig = plt.figure(figsize=(13.0, H))
    gs = fig.add_gridspec(nrows, 3, width_ratios=[1.25, 1.1, 1.1], left=0.01, right=0.985,
                          top=1 - 0.95 / H, bottom=(1.45 if legend else 0.35) / H, hspace=0.5, wspace=0.3)
    for j, t in enumerate(col_titles if header else []):
        fig.text([0.19, 0.53, 0.84][j], 1 - 0.5 / H, t, ha="center", va="center", fontsize=19, family=SANS)
    r = 0
    for si, (label, rows) in enumerate(sections):
        top = gs[r, 0].get_position(fig).y1
        y_line = ((1 - 0.8 / H) if header else (1 - 0.04 / H)) if si == 0 else top + 0.32 / H
        fig.add_artist(Line2D([0.0, 1.0], [y_line, y_line], color="black", ls="--", lw=1.6))
        if label:
            fig.text(0.005, ((1 - 0.17 / H) if header else y_line - 0.2 / H) if si == 0 else y_line - 0.17 / H,
                     label, fontsize=19, family=SANS, va="center")
        for row in rows:
            lab = row.get("labels")
            draw_graph(fig.add_subplot(gs[r, 0]), row["edges"], row["n"], row["targets"], labels=lab)
            for c, (kind, payload) in enumerate(row["panels"]):
                ax = fig.add_subplot(gs[r, c + 1])
                if kind == "line":
                    line_panel(ax, payload[0], payload[1], row["targets"], labels=lab,
                               hi_cap=payload[2] if len(payload) > 2 else None)
                else:
                    bar_panel(ax, payload, row["targets"], labels=lab)
            r += 1
    if legend:
        # the legend of the paper's figures (legend_with_TN.png), placed under
        # the two plot columns
        img = _legend_image()
        w = 0.60; h = w * 13.0 / H * img.shape[0] / img.shape[1]
        lax = fig.add_axes([0.985 - w, 0.1 / H, w, h]); lax.imshow(img); lax.axis("off")
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
