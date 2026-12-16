"""
Re-draw the real-dataset explanation figures with CHEMICAL node labels.

The original figures label nodes by index (0, 1, 2, ...), which is fine for the
synthetic cases but unreadable for molecules. Everything needed is already in
the saved records (atom symbols, bonds, scores, ground truth), so this is a
pure replot: no model call, no re-explanation, and the original figures are
left untouched.

Labels are "<symbol><index>" (C0, N7, O11, ...), so the figure shows both the
chemistry and the index used by every metric and JSON file. Ground-truth atoms
keep the green outline. Datasets whose nodes carry no chemistry (the synthetic
cases, and the structure-only QM9 ring tasks where every atom is one type) are
skipped with a message: there is nothing to add there.

Output: <explanations>/<level>/graph_imgs_labeled/<Method>/graph_<id>_<level>_scores.png
(the same layout as graph_imgs/, so the two can be compared side by side).

Usage:
    python replot_labeled.py results/bz14arom_eqgc_s46/explanations_indep [more ...]
    python replot_labeled.py --all          # every real-dataset explanation dir
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

from old_layout import method_clean
from utils import save_graph_with_scores

# Real-dataset explanation directories, in reporting order.
DEFAULT_ROOTS = [
    # Benzene, EQGC (reported: independent removal)
    *(f"results/bz14arom_eqgc_s{s}/explanations_indep" for s in (46, 49, 50)),
    # QM9 triangle task, mp-qgnn (reported: independent removal). The model is
    # structure-only, but the atom symbols still make the molecule readable.
    *(f"results/qm9_c3_mpqgnn_j3_s{s}/explanations_indep" for s in (46, 49, 50)),
    # QM9 N-O, EQGC validation check
    "results/qm9_no_eqgc_s46/valcheck",
    # Mutagenicity (first real dataset)
    *(f"results/diag_u3on_exact{t}/explanations" for t in ("", "_s49", "_s50")),
]


def replot_root(root: Path) -> None:
    if not root.is_dir():
        return
    print(f"== {root}")
    for level_dir in sorted(p for p in root.iterdir() if p.is_dir() and p.name in
                            ("node", "edge", "feature")):
        level = level_dir.name
        recs = []
        for rf in sorted(root.glob("slices/*/records.json")):
            recs += [r for r in json.loads(rf.read_text())
                     if "error" not in r and r.get("level") == level]
        if not recs:
            continue
        n_done, skipped = 0, 0
        for r in recs:
            syms = r.get("atom_types") or []
            if not syms or len(set(syms)) <= 1:
                skipped += 1
                continue                      # no chemistry to show
            und = [tuple(b) for b in r["bond_list"]]
            ei = torch.tensor([[u for u, v in und] + [v for u, v in und],
                               [v for u, v in und] + [u for u, v in und]], dtype=torch.long)
            g = Data(x=torch.zeros(r["n_nodes"], 1), edge_index=ei)
            labels = {i: f"{s}{i}" for i, s in enumerate(syms)}
            scores = np.asarray(r["scores"], dtype=float)

            # Same target convention as old_layout: node/feature levels take node
            # indices; the edge level takes indices into the DIRECTED edge list.
            if level == "edge":
                tset = {tuple(e) for e in map(tuple, r["motif_edges"])}
                targets = [k for k, (u, v) in enumerate(zip(ei[0].tolist(), ei[1].tolist()))
                           if (min(u, v), max(u, v)) in tset]
            else:
                targets = [int(v) for v in r["motif_nodes"]]

            out_dir = level_dir / "graph_imgs_labeled" / method_clean(r["method"])
            out_dir.mkdir(parents=True, exist_ok=True)
            try:
                save_graph_with_scores(
                    g, scores, "", f"graph_{r['graph']}_{level}_scores", out_dir,
                    targets, False, score_type=("edge" if level == "edge" else "node"),
                    node_labels=labels,
                )
                n_done += 1
            except Exception as e:
                print(f"   {level} graph {r['graph']} {r['method']}: {type(e).__name__}: {e}")
        print(f"   {level}: {n_done} figures written"
              + (f", {skipped} skipped (no per-atom chemistry)" if skipped else ""))


if __name__ == "__main__":
    args = sys.argv[1:]
    roots = DEFAULT_ROOTS if (not args or args[0] == "--all") else args
    for rt in roots:
        replot_root(Path(rt))
