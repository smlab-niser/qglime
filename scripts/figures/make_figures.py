"""
Explanation figures from SAVED explanation data (nothing is recomputed), in the paper's style.

  recreate_case4  Case-4 rows of the paper's edge figure from the original run (style check)
  mpqgnn_case2    MP-QGNN, Case 2: StGraphLIME (L1) vs QGraphLIME (HSIC-L1); exact-protocol
                  run, seed 49; row = graph 9 (see note in mpqgnn_case2)
  qm9             MP-QGNN on QM9 ring detection, edge-level explanations shown on nodes (as the
                  paper's Case 3/4 figures): StGraphLIME (L1) vs QGraphLIME (HSIC-L1); seed-49
                  run; rows = the two lowest molecule ids
  hardware        EQGC on ibm_kingston vs the ideal simulator with the same shots,
                  QGraphLIME (HSIC-Group): Case 3 (10 x 50), the graph explained on the device

The choice of example graphs is stated above for each figure.
Output: figures/out/*.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
sys.path.insert(0, str(SCRIPTS / "values")); sys.path.insert(0, str(HERE))
import paper_exact_metrics as PE                                               # noqa: E402
from qglime_figure import make_figure, band_from_edges, Z90                         # noqa: E402

OUT = HERE / "out"
ORIG4 = SCRIPTS.parent / "final_results/chord_l1_1e-6_group_1e-3_20260217_214847/edge/chord/metrics"
BL = SCRIPTS / "baselines/results"
QM9 = SCRIPTS / "real/results/qm9_c3_mpqgnn_j3_s49/explanations_indep/edge/metrics"
HW = SCRIPTS / "hw/results"


def interleaved(edges):
    return np.array([[x for a, b in edges for x in (a, b)], [x for a, b in edges for x in (b, a)]])


def edge_line(edges, per_surrogate_edge):
    """node mean via the paper's edge_score2node_score; band via the notebook recipe."""
    ei = interleaved(edges); n = int(ei.max()) + 1
    G = Data(edge_index=torch.tensor(ei, dtype=torch.long)); G.num_nodes = n
    A = np.atleast_2d(np.asarray(per_surrogate_edge, float))
    mean = np.asarray(PE.P_EDGE.edge_score2node_score(G, A.mean(0)), float)
    return mean, band_from_edges(ei, A, mean)


def node_line(per_surrogate_node):
    A = np.atleast_2d(np.asarray(per_surrogate_node, float))
    return A.mean(0), A.std(0)


def recreate_case4():
    rows = []
    for gi in (7, 4):
        panels = []
        for m in ("hsic-l1", "hsic-group"):
            d = json.loads((ORIG4 / f"explanation_data_qglime_{m}_graph_{gi}.json").read_text())
            ei = np.asarray(d["edge_index"]); mean = np.asarray(d["explanation_scores"]["node_scores"], float)
            panels.append(("line", (mean, band_from_edges(ei, d["individual_scores"], mean))))
        edges = sorted({tuple(sorted((int(a), int(b)))) for a, b in ei.T})
        rows.append(dict(edges=edges, n=d["num_nodes"], targets=[int(t) for t in d["target_nodes"]], panels=panels))
    make_figure([("Case 4", rows)], ["Sample Graph", "QGraphLIME - HSIC L1", "QGraphLIME - HSIC Group"],
                OUT / "recreated_case4_original.png")


def mpqgnn_case2():
    d = json.loads((BL / "baselines_case2_exact_mpqgnn_s49.json").read_text())
    # examples of the difference reported in Table 18 (ensemble recovers both hubs, the single
    # surrogate misses one): graphs 7 (13 nodes) and 9 (16 nodes); per-graph outcomes, seed 49:
    # both succeed 4, 8; only QGraphLIME 1, 5, 7, 9; only StGraphLIME 6; neither 0, 2, 3
    # graph 9 only: on the 13-node graphs the second hub's ensemble score is at the level of the
    # non-targets (ratio ~1.0), so Both@2 there is decided by near-ties; the 16-node graphs separate
    # both hubs clearly (ratio 16-19) -- graph 9 is the one where the single surrogate misses a hub
    pick = [g for g in d["graphs"] if g["graph_index"] == 9]
    rows = []
    for g in pick:
        rows.append(dict(edges=[tuple(e) for e in g["edges"]], n=g["n_nodes"], targets=g["target_indices"],
                         panels=[("bar", g["scores"]["StGraphLIME (L1)"]),
                                 ("line", node_line(g["individual_scores"]["QGLIME (HSIC-L1)"]))]))
    make_figure([("Case 2", rows)], ["Sample Graph", "StGraphLIME - HSIC L1", "QGraphLIME - HSIC L1"],
                OUT / "mpqgnn_case2.png")
    return [g["graph_index"] for g in pick]


def mpqgnn_merged():
    """MP-QGNN, one picture: node level (Case 2, graph 9, as mpqgnn_case2) above edge level
    (Case 3). Case 3: exact-protocol run, seed 49; the example is graph 0, the only graph of that
    run whose top-ranked QGraphLIME edge is the bridge (Table: Both@2 0.20 over five seeds)."""
    d2 = json.loads((BL / "baselines_case2_exact_mpqgnn_s49.json").read_text())
    g = next(x for x in d2["graphs"] if x["graph_index"] == 9)
    node_rows = [dict(edges=[tuple(e) for e in g["edges"]], n=g["n_nodes"], targets=g["target_indices"],
                      panels=[("bar", g["scores"]["StGraphLIME (L1)"]),
                              ("line", node_line(g["individual_scores"]["QGLIME (HSIC-L1)"]))])]
    d3 = json.loads((BL / "baselines_case3_exact_mpqgnn_s49.json").read_text())
    g = next(x for x in d3["graphs"] if x["graph_index"] == 0)
    edges = [tuple(e) for e in g["edges"]]
    edge_rows = [dict(edges=edges, n=g["n_nodes"], targets=[int(t) for t in g["targets"]],
                      panels=[("bar", edge_bar(edges, g["scores"]["StGraphLIME (L1)"])),
                              ("line", edge_line(edges, g["individual_scores"]["QGLIME (HSIC-L1)"]))])]
    make_figure([("Node (Case 2)", node_rows), ("Edge (Case 3)", edge_rows)],
                ["Sample Graph", "StGraphLIME - HSIC L1", "QGraphLIME - HSIC L1"], OUT / "mpqgnn_merged.png")


QM9_SMILES = SCRIPTS.parent.parent / "data/QM9_gt/label.npy"


def qm9_atoms(mol_id, edges):
    """Element symbols of a QM9 molecule, in node order. The explained graph was built from
    the same SMILES with RDKit (real/data_real.load_qm9_cycle), so node i is atom i; the bond
    list is checked against the saved graph before any label is used."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    smi = str(np.load(QM9_SMILES, allow_pickle=True).ravel()[mol_id])
    m = Chem.MolFromSmiles(smi)
    bonds = sorted((min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()), max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
                   for b in m.GetBonds())
    if bonds != sorted(tuple(sorted(e)) for e in edges):
        raise SystemExit(f"QM9 molecule {mol_id}: bonds of {smi} do not match the explained graph")
    return [a.GetSymbol() for a in m.GetAtoms()]


def mpqgnn_node_edge():
    """MP-QGNN, one picture with two examples per level, as the other figures:
    node level = Case 2 (exact protocol, seed 49): graph 9 (the ensemble recovers both hubs,
    the single surrogate misses one) and graph 8 (the other 16-node graph; both succeed);
    edge level = QM9 three-membered rings (seed-49 run): the two molecules of the qm9 figure."""
    d2 = json.loads((BL / "baselines_case2_exact_mpqgnn_s49.json").read_text())
    node_rows = []
    for gi in (9, 8):
        g = next(x for x in d2["graphs"] if x["graph_index"] == gi)
        node_rows.append(dict(edges=[tuple(e) for e in g["edges"]], n=g["n_nodes"], targets=g["target_indices"],
                              panels=[("bar", g["scores"]["StGraphLIME (L1)"]),
                                      ("line", node_line(g["individual_scores"]["QGLIME (HSIC-L1)"]))]))
    ids = sorted(int(p.stem.split("_")[-1]) for p in QM9.glob("explanation_data_qglime_hsic-l1_graph_*.json"))[:2]
    edge_rows = []
    for i in ids:
        q = json.loads((QM9 / f"explanation_data_qglime_hsic-l1_graph_{i}.json").read_text())
        st = json.loads((QM9 / f"explanation_data_stgraphlime_l1_graph_{i}.json").read_text())
        ei = np.asarray(q["edge_index"])
        edges = sorted({tuple(sorted((int(a), int(b)))) for a, b in ei.T})
        edge_rows.append(dict(edges=edges, n=q["num_nodes"], targets=[int(t) for t in q["target_nodes"]],
                              labels=qm9_atoms(i, edges),
                              panels=[("bar", st["explanation_scores"]["node_scores"]),
                                      ("line", (np.asarray(q["explanation_scores"]["node_scores"], float),
                                                band_from_edges(ei, q["individual_scores"], q["explanation_scores"]["node_scores"])))]))
    make_figure([("Node (Case 2)", node_rows), ("Edge (QM9 rings)", edge_rows)],
                ["Sample Graph", "StGraphLIME - HSIC L1", "QGraphLIME - HSIC L1"], OUT / "mpqgnn_node_edge.png")
    return ids


MPQ_RUN = BL / "baselines_{case}_mpqT10_mpqgnn_s49.json"


def _hit(g, level, scores):
    """Paper criterion on one graph: One@1 (one target) / Both@2 at node level, Both@2 at edge level."""
    T = [int(t) for t in g["targets"]]
    if level == "edge":
        return _both2([tuple(e) for e in g["edges"]], scores, T)
    top = np.argsort(-np.asarray(scores, float), kind="stable")[:len(T)].tolist()
    return set(top) == set(T)


def mpqgnn_cases():
    """MP-QGNN on the four synthetic cases (temperature-scaled runs, seed 49): StGraphLIME (L1) vs
    QGraphLIME (HSIC-L1). Example per case: the first graph that QGraphLIME explains correctly and
    StGraphLIME does not; if there is none, the first graph that QGraphLIME explains correctly."""
    sections, picked = [], []
    for case, label, level in (("case1", "Node (Case 1)", "node"), ("case2", "Node (Case 2)", "node"),
                               ("case3", "Edge (Case 3)", "edge"), ("case4", "Edge (Case 4)", "edge")):
        d = json.loads(Path(str(MPQ_RUN).format(case=case)).read_text())
        ok = [g for g in d["graphs"] if _hit(g, level, g["scores"]["QGLIME (HSIC-L1)"])]
        both = [g for g in ok if not _hit(g, level, g["scores"]["StGraphLIME (L1)"])]
        g = (both or ok)[0]; picked.append((case, g["graph_index"]))
        edges = [tuple(e) for e in g["edges"]]
        if level == "node":
            panels = [("bar", g["scores"]["StGraphLIME (L1)"]), ("line", node_line(g["individual_scores"]["QGLIME (HSIC-L1)"]))]
            tg = g["target_indices"]
        else:
            panels = [("bar", edge_bar(edges, g["scores"]["StGraphLIME (L1)"])),
                      ("line", edge_line(edges, g["individual_scores"]["QGLIME (HSIC-L1)"]))]
            tg = [int(t) for t in g["targets"]]
        sections.append((label, [dict(edges=edges, n=g["n_nodes"], targets=tg, panels=panels)]))
    make_figure(sections, ["Sample Graph", "StGraphLIME - HSIC L1", "QGraphLIME - HSIC L1"], OUT / "mpqgnn_cases.png")
    return picked


# the graphs of the paper's EQGC figures, as positions in the explained sets: node figure
# (original node-driver graphs 13 and 20 for Case 1, 10 and 9 for Case 2, identified by their
# saved scores and edges) and edge figure (Case 3 graphs 0 and 1, Case 4 graphs 7 and 4)
MPQ_FIGURE_GRAPHS = {"case1": (2, 5), "case2": (1, 0), "case3": (0, 1), "case4": (7, 4)}


def mpqgnn_figures():
    """MP-QGNN counterparts of the paper's EQGC node and edge figures (temperature-scaled runs,
    seed 49): QGraphLIME HSIC-L1 and HSIC-Group on the same graphs as the EQGC figures."""
    picked = {}
    for out, cases in (("mpqgnn_node.png", (("case1", "Case 1", "node"), ("case2", "Case 2", "node"))),
                       ("mpqgnn_edge.png", (("case3", "Case 3", "edge"), ("case4", "Case 4", "edge")))):
        sections = []
        for case, label, level in cases:
            d = json.loads(Path(str(MPQ_RUN).format(case=case)).read_text())
            ok = [next(g for g in d["graphs"] if g["graph_index"] == gi) for gi in MPQ_FIGURE_GRAPHS[case]]
            picked[case] = [g["graph_index"] for g in ok]
            rows = []
            for g in ok:
                edges = [tuple(e) for e in g["edges"]]
                if level == "node":
                    panels = [("line", node_line(g["individual_scores"][m])) for m in ("QGLIME (HSIC-L1)", "QGLIME (HSIC-Group)")]
                    tg = g["target_indices"]
                else:
                    panels = [("line", edge_line(edges, g["individual_scores"][m])) for m in ("QGLIME (HSIC-L1)", "QGLIME (HSIC-Group)")]
                    tg = [int(t) for t in g["targets"]]
                rows.append(dict(edges=edges, n=g["n_nodes"], targets=tg, panels=panels))
            sections.append((label, rows))
        make_figure(sections, ["Sample Graph", "QGraphLIME - HSIC L1", "QGraphLIME - HSIC Group"], OUT / out)
    return picked


def qm9():
    ids = sorted(int(p.stem.split("_")[-1]) for p in QM9.glob("explanation_data_qglime_hsic-l1_graph_*.json"))[:2]
    rows = []
    for i in ids:
        q = json.loads((QM9 / f"explanation_data_qglime_hsic-l1_graph_{i}.json").read_text())
        st = json.loads((QM9 / f"explanation_data_stgraphlime_l1_graph_{i}.json").read_text())
        ei = np.asarray(q["edge_index"])
        edges = sorted({tuple(sorted((int(a), int(b)))) for a, b in ei.T})
        rows.append(dict(edges=edges, n=q["num_nodes"], targets=[int(t) for t in q["target_nodes"]],
                         labels=qm9_atoms(i, edges),
                         panels=[("bar", st["explanation_scores"]["node_scores"]),
                                 ("line", (np.asarray(q["explanation_scores"]["node_scores"], float),
                                           band_from_edges(ei, q["individual_scores"], q["explanation_scores"]["node_scores"])))]))
    make_figure([("QM9 rings", rows)], ["Molecule", "StGraphLIME - HSIC L1", "QGraphLIME - HSIC L1"], OUT / "qm9.png")
    return ids


def hardware():
    """EQGC on ibm_kingston vs the ideal simulator with the same shots, QGraphLIME (HSIC-Group):
    Case 3 (edge level, 10 x 50) and Case 2 (node level, 10 x 75), the graph explained on the device."""
    sections = []
    for label, f, level in (("Node (Case 2)", "hw_scores_case2_10x75.json", "node"), ("Edge (Case 3)", "hw_scores_case3_10x50.json", "edge")):
        recs = {r["source"]: r for r in json.loads((HW / f).read_text())}
        r0 = recs["ibm_kingston"]; edges = [tuple(e) for e in r0["edges"]]
        panels = []
        for src in ("aer_same_shots", "ibm_kingston"):
            A = recs[src]["methods"]["QGLIME (HSIC-Group)"]["per_surrogate"]
            panels.append(("line", edge_line(edges, A) if level == "edge" else node_line(A)))
        sections.append((label, [dict(edges=edges, n=r0["n_nodes"], targets=r0["target_nodes"], panels=panels)]))
    make_figure(sections, ["Sample Graph", "Ideal simulation (1024 shots)", "IBM ibm_kingston"], OUT / "hardware.png")


def edge_bar(edges, edge_scores):
    ei = interleaved(edges); G = Data(edge_index=torch.tensor(ei, dtype=torch.long)); G.num_nodes = int(ei.max()) + 1
    return np.asarray(PE.P_EDGE.edge_score2node_score(G, np.asarray(edge_scores, float)), float)


# Case 4 (independent edge removal, seed 49) -- the lower half of the paper's edge figures,
# for the same two graphs the published figures show (graphs 7 and 4)
CASE4_RUN = BL / "baselines_case4_exactind_eqgc_s49.json"
CASE4_PANELS = {
    "edges_hori_new":            [("line", "QGLIME (HSIC-L1)"), ("line", "QGLIME (HSIC-Group)")],
    "edgeStgraphlimel1.new":     [("bar", "StGraphLIME (L1)"), ("line", "QGLIME (HSIC-L1)")],
    "edge_stglimegroup.new":     [("bar", "StGraphLIME (Group)"), ("line", "QGLIME (HSIC-Group)")],
    "edgelogistic.new":          [("line", "QGLIME (Logistic)"), ("line", "QGLIME (HSIC-Group)")],
}


def case4_halves():
    d = json.loads(CASE4_RUN.read_text())
    for name, spec in CASE4_PANELS.items():
        rows = []
        for gi in (7, 4):
            g = next(x for x in d["graphs"] if x["graph_index"] == gi)
            edges = [tuple(e) for e in g["edges"]]
            panels = [("line", edge_line(edges, g["individual_scores"][m])) if k == "line"
                      else ("bar", edge_bar(edges, g["scores"][m])) for k, m in spec]
            rows.append(dict(edges=edges, n=g["n_nodes"], targets=[int(t) for t in g["targets"]], panels=panels))
        make_figure([("Case 4", rows)], [], OUT / f"case4_half_{name}.png", header=False)
    return list(CASE4_PANELS)


CASE3_RUN = BL / "baselines_case3_exact2k_eqgc_s49.json"
EDGE_HEADERS = {
    "edges_hori_new":            ["Sample Graph", "QGraphLIME - HSIC L1", "QGraphLIME - HSIC Group"],
    "edgeStgraphlimel1.new":     ["Sample Graph", "StGraphLIME - HSIC L1", "QGraphLIME - HSIC L1"],
    "edge_stglimegroup.new":     ["Sample Graph", "StGraphLIME - HSIC Group", "QGraphLIME - HSIC Group"],
    "edgelogistic.new":          ["Sample Graph", "QGraphLIME - Logistic", "QGraphLIME - HSIC Group"],
}


def _both2(edges, edge_scores, targets):
    node = edge_bar(edges, edge_scores)
    return set(np.argsort(-node, kind="stable")[:2].tolist()) == set(int(t) for t in targets)


def edge_figures():
    """The paper's four edge figures, Case 3 above Case 4, each as one picture.
    Case 3: exact-protocol run at 2000 shots, seed 49; the first two graphs in which both
    QGraphLIME surrogates recover the bridge (Both@2). Case 4: independent removal, seed 49,
    graphs 7 and 4 (the graphs of the published figures)."""
    d3 = json.loads(CASE3_RUN.read_text()); d4 = json.loads(CASE4_RUN.read_text())
    ok3 = [g for g in d3["graphs"] if all(_both2([tuple(e) for e in g["edges"]], g["scores"][m], g["targets"])
                                          for m in ("QGLIME (HSIC-L1)", "QGLIME (HSIC-Group)"))][:2]
    pick4 = [next(x for x in d4["graphs"] if x["graph_index"] == gi) for gi in (7, 4)]

    def rows(graphs, spec):
        out = []
        for g in graphs:
            edges = [tuple(e) for e in g["edges"]]
            panels = [("line", edge_line(edges, g["individual_scores"][m])) if k == "line"
                      else ("bar", edge_bar(edges, g["scores"][m])) for k, m in spec]
            out.append(dict(edges=edges, n=g["n_nodes"], targets=[int(t) for t in g["targets"]], panels=panels))
        return out
    for name, spec in CASE4_PANELS.items():
        make_figure([("Case 3", rows(ok3, spec)), ("Case 4", rows(pick4, spec))], EDGE_HEADERS[name],
                    OUT / f"{name}.png")
    return [g["graph_index"] for g in ok3]


NODE_ORIG = {
    "case1": SCRIPTS / "node/final_results/node/xeqgc_20260104_232922_seed49_case1_1_random/20260104_232922/case_1_1",
    "case2": SCRIPTS / "node/final_results/node/xeqgc_20260105_004735_seed49_case1_2_random/20260105_004735/case_1_2",
}
# the published node figures, as (StGraphLIME graph, QGraphLIME graph) per row: graphs 10 and 12
# of the Case 2 run are the same graph, and the published StGraphLIME figures draw the bars of
# copy 12 next to the QGraphLIME curve of copy 10
NODE_FIGS = {
    "nodes_diagram_new": (["Sample Graph", "QGraphLIME - HSIC L1", "QGraphLIME - HSIC Group"],
                          [("line", "qglime_hsic-l1"), ("line", "qglime_hsic-group")],
                          {"case1": [(13, 13), (20, 20)], "case2": [(10, 10), (9, 9)]}),
    "log_node-new":      (["Sample Graph", "QGraphLIME - Logistic", "QGraphLIME - HSIC Group"],
                          [("line", "qglime_logistic"), ("line", "qglime_hsic-group")],
                          {"case1": [(13, 13), (20, 20)], "case2": [(10, 10), (9, 9)]}),
    "nodestglimel1.new": (["Sample Graph", "StGraphLIME - HSIC L1", "QGraphLIME - HSIC L1"],
                          [("bar", "stgraphlime_l1"), ("line", "qglime_hsic-l1")],
                          {"case1": [(13, 13), (20, 20)], "case2": [(12, 10), (9, 9)]}),
    "stglimegroup.node": (["Sample Graph", "StGraphLIME - HSIC Group", "QGraphLIME - HSIC Group"],
                          [("bar", "stgraphlime_group"), ("line", "qglime_hsic-group")],
                          {"case1": [(13, 13), (20, 20)], "case2": [(12, 10), (9, 9)]}),
}


def _orig_line(Q):
    """mean and std as stored by the run; values above 1.5 (the logistic surrogate) are rescaled
    to [0, 1] over the band and clipped, as in the notebook that drew the published figures."""
    mean = np.asarray(Q["mean_scores"], float); std = np.asarray(Q["std_scores"], float)
    lo, hi = mean - Z90 * std, mean + Z90 * std
    if max(mean.max(), hi.max()) > 1.5:
        a, b = lo.min(), hi.max()
        return (np.clip((mean - a) / (b - a), 0, 1), std / (b - a), 1.0)
    return (mean, std)


def node_figures():
    """The paper's four node-level explanation figures (Figures 2, 5, 7, 8), redrawn from the
    original node-driver runs behind the published figures, with the same graphs and data:
    Case 1 graphs 13 and 20, Case 2 graphs 10 (12) and 9. Only the drawing style is new."""
    load = lambda case, m, gi: json.loads((NODE_ORIG[case] / f"explanation_data_{m}_graph_{gi}.json").read_text())
    for name, (headers, spec, graphs) in NODE_FIGS.items():
        sections = []
        for case, label in (("case1", "Case 1"), ("case2", "Case 2")):
            rows = []
            for g_bar, g_line in graphs[case]:
                panels = []
                for kind, m in spec:
                    D = load(case, m, g_bar if kind == "bar" else g_line)
                    panels.append(("bar", D["explanation_scores"]) if kind == "bar" else ("line", _orig_line(D)))
                Q = load(case, spec[-1][1], g_line)
                ei = np.asarray(Q["edge_index"])
                edges = sorted({tuple(sorted((int(u), int(v)))) for u, v in ei.T if u != v})
                rows.append(dict(edges=edges, n=Q["num_nodes"], targets=[int(t) for t in Q["target_nodes"]], panels=panels))
            sections.append((label, rows))
        make_figure(sections, headers, OUT / f"{name}.png")
    return {k: v[2] for k, v in NODE_FIGS.items()}


FIGURES = ["recreate_case4", "mpqgnn_case2", "mpqgnn_merged", "mpqgnn_node_edge", "mpqgnn_cases", "mpqgnn_figures", "qm9", "hardware", "case4_halves", "edge_figures", "node_figures"]

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Explanation figures from saved results.")
    ap.add_argument("figures", nargs="*", choices=FIGURES, help="figures to build (default: all)")
    OUT.mkdir(exist_ok=True)
    for name in (ap.parse_args().figures or FIGURES):
        res = globals()[name]()
        print(f"{name}: done", f"(examples {res})" if res else "")
