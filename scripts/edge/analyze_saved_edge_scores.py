import json
import glob
from pathlib import Path
import numpy as np
import sys

# Ensure local scripts on path
THIS = Path(__file__).resolve().parent
if str(THIS) not in sys.path:
    sys.path.insert(0, str(THIS))

import data

# Reconstruct test dataset with same params used in experiments
train_node_counts=[6,7,8,11,12,14]
test_node_counts=[9,10,12,13,15]
samples_per_config=5
seed=49

_, test_data, _, test_targets = data.gen_stratified_data(train_node_counts=train_node_counts, test_node_counts=test_node_counts, samples_per_config=samples_per_config, seed=seed)

metrics_dir = THIS / "results_case_2_edge" / "xeqgc_20251224_231137_seed49_case2_edge" / "metrics"
files = sorted(glob.glob(str(metrics_dir / "*_graph_*_edge_fidelity_seed49.json")))

print(f"Found {len(files)} per-graph metric files in {metrics_dir}")

for f in files:
    with open(f, 'r') as fh:
        j = json.load(fh)
    graph_idx = int(j.get('graph_idx', -1))
    method = j.get('method')
    edge_scores = j.get('edge_scores')
    if edge_scores is None:
        continue
    edge_scores = np.array(edge_scores)
    # get graph
    if graph_idx < 0 or graph_idx >= len(test_data):
        print(f"{f}: invalid graph_idx {graph_idx}")
        continue
    g = test_data[graph_idx]
    # compute bridge nodes same way run_eqgc_edge.py did
    degrees = np.zeros(g.x.size(0), dtype=int)
    for edge_idx in range(g.edge_index.size(1)):
        src = int(g.edge_index[0, edge_idx].item())
        degrees[src] += 1
    bridge_nodes = degrees.argsort()[::-1][:2]

    # build undirected edge list (u<v)
    edge_index_np = g.edge_index.cpu().numpy()
    fr_all, to_all = edge_index_np[0], edge_index_np[1]
    undirected = []
    undirected_idx_map = []
    for i in range(edge_index_np.shape[1]):
        u, v = fr_all[i], to_all[i]
        if u < v:
            undirected.append((u,v))
            undirected_idx_map.append(i)  # first directed index corresponding
    n_undir = len(undirected)
    # handle case where edge_scores length matches either undirected or directed
    if edge_scores.size == n_undir:
        top_idx = int(np.argmax(edge_scores))
        top_edge = undirected[top_idx]
    elif edge_scores.size == edge_index_np.shape[1]:
        # collapse directed to undirected by taking max across pair
        # create undirected_scores
        und_scores = []
        for (u,v) in undirected:
            # find both directed indices
            mask = ((fr_all==u)&(to_all==v)) | ((fr_all==v)&(to_all==u))
            und_scores.append(edge_scores[mask].max())
        und_scores = np.array(und_scores)
        top_idx = int(np.argmax(und_scores))
        top_edge = undirected[top_idx]
    else:
        # fallback: take argmax over whatever length and try map to undirected
        top = int(np.argmax(edge_scores))
        # try interpret as undirected if fits
        if top < n_undir:
            top_edge = undirected[top]
        else:
            top_edge = ('?', '?')

    connects_bridge = set(top_edge) == set(bridge_nodes)
    print(f"{Path(f).name}: method={method}, graph_idx={graph_idx}, bridge_nodes={list(bridge_nodes)}, top_edge={top_edge}, matches_bridge={connects_bridge}")

print('Done')
