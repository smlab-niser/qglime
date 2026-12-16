"""Diagnostic: is the chord 50% a hyperparameter issue or a logic/dataset (triangle) issue?

For each of the first 10 chord test graphs:
  - compute cyclic distance between chord endpoints (distance 2 => triangle chord)
  - model P(chord) on the intact graph
  - model P(chord) with the chord edge removed  -> does prediction flip to 'cycle'?
  - model P(chord) with a random non-chord cycle edge removed (control)

If triangle chords do NOT flip when the chord is removed, the chord edge is not
causally used by the model => perturbation explainers correctly score it low =>
this is a dataset/logic property, not a hyperparameter problem.
"""
import sys
from pathlib import Path
import numpy as np
import torch
import networkx as nx
from torch_geometric.data import Data

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from models import EQGCModel  # noqa: E402

DEVICE = "cuda:0"
MODEL_PATH = HERE / "chord_results_20260103_202718_seed49/chord_model_20260103_202718_seed49.pt"
TEST_PATH = HERE / "chord_data/chord_test_dataset.pt"


def load_model(device):
    payload = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    if "model_state_dict" in payload:
        sd = payload["model_state_dict"]; cfg = payload.get("model_config", {})
    else:
        sd = payload["state_dict"]; cfg = payload.get("extra", {})
    w0 = sd.get("aggregator.mlp.0.weight"); w2 = sd.get("aggregator.mlp.2.weight")
    hidden = int(w0.shape[0]) if w0 is not None else 16
    nout = int(w2.shape[0]) if w2 is not None else 1
    m = EQGCModel(n_layers=cfg.get("n_layers", 2), qb_per_node=cfg.get("qb_per_node", 1),
                  init_u3=cfg.get("init_u3", False), mlp_hidden_dim=hidden,
                  mlp_n_outputs=nout, device=device,
                  quantum_shots=cfg.get("quantum_shots", 2000)).to(device)
    m.load_state_dict(sd); m.eval()
    return m


@torch.no_grad()
def p_chord(model, g):
    logits = model(g.to(model.device))
    if logits.numel() == 1:
        return float(torch.sigmoid(logits).item())
    return float(torch.softmax(logits, dim=-1).flatten()[1].item())


def remove_undirected_edge(g, u, v):
    ei = g.edge_index
    keep = ~(((ei[0] == u) & (ei[1] == v)) | ((ei[0] == v) & (ei[1] == u)))
    g2 = Data(x=g.x.clone(), edge_index=ei[:, keep].clone(), y=g.y)
    g2.num_nodes = g.num_nodes
    return g2


def cyclic_distance(g, u, v, chord):
    """Distance between u,v along the cycle (i.e., ignoring the chord edge)."""
    G = nx.Graph()
    G.add_nodes_from(range(g.num_nodes))
    ei = g.edge_index.cpu().numpy()
    for a, b in zip(ei[0], ei[1]):
        if {int(a), int(b)} != set(chord):
            G.add_edge(int(a), int(b))
    try:
        return nx.shortest_path_length(G, u, v)
    except nx.NetworkXNoPath:
        return -1


def main():
    model = load_model(DEVICE)
    test = torch.load(TEST_PATH, weights_only=False)
    rng = np.random.default_rng(49)
    print(f"{'g':>2} {'chord':>8} {'cyc_dist':>8} {'triangle':>8} {'P_full':>7} "
          f"{'P_noChord':>9} {'flip?':>6} {'P_noCtrl':>9}")
    n_tri = n_tri_flip = n_long = n_long_flip = 0
    for i, g in enumerate(test[:10]):
        ce = g.chord_edge.tolist() if torch.is_tensor(g.chord_edge) else list(g.chord_edge)
        u, v = int(ce[0]), int(ce[1])
        d = cyclic_distance(g, u, v, (u, v))
        tri = (d == 2)
        pf = p_chord(model, g)
        pnc = p_chord(model, remove_undirected_edge(g, u, v))
        flip = (pf > 0.5) and (pnc <= 0.5)
        # control: remove a random cycle (non-chord) edge
        ei = g.edge_index.cpu().numpy()
        cyc_edges = list({tuple(sorted((int(a), int(b)))) for a, b in zip(ei[0], ei[1])
                          if {int(a), int(b)} != {u, v}})
        ce_pick = cyc_edges[rng.integers(len(cyc_edges))]
        pctrl = p_chord(model, remove_undirected_edge(g, *ce_pick))
        if tri:
            n_tri += 1; n_tri_flip += int(flip)
        else:
            n_long += 1; n_long_flip += int(flip)
        print(f"{i:>2} {str((u,v)):>8} {d:>8} {str(tri):>8} {pf:>7.3f} "
              f"{pnc:>9.3f} {str(flip):>6} {pctrl:>9.3f}")
    print(f"\nTriangle chords: {n_tri}, of which removing chord flips prediction: {n_tri_flip}")
    print(f"Long chords:     {n_long}, of which removing chord flips prediction: {n_long_flip}")


if __name__ == "__main__":
    main()
