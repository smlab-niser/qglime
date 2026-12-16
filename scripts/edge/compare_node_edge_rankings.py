import glob, json, numpy as np
from pathlib import Path

metrics_dir = Path(__file__).resolve().parent / "results_case_2_edge" / "xeqgc_20251224_231137_seed49_case2_edge" / "metrics"
files = sorted(glob.glob(str(metrics_dir / "explanation_data_*_graph_*.json")))

summary = {}
for f in files:
    j = json.load(open(f))
    method = j.get('method_name')
    idx = j.get('graph_idx')
    bridge_nodes = j.get('target_nodes')
    node_scores = np.array(j['explanation_scores']['node_scores'])
    edge_scores = np.array(j['explanation_scores']['edge_scores'])
    # top-2 nodes
    top2 = node_scores.argsort()[-2:][::-1]
    nodes_match = set(map(int, bridge_nodes)) <= set(map(int, top2))
    # map undirected edges
    edge_index = np.array(j['edge_index'])
    fr, to = edge_index[0], edge_index[1]
    undirected = []
    seen=set()
    for i in range(fr.shape[0]):
        u,v=int(fr[i]),int(to[i])
        key=(u,v) if u<v else (v,u)
        if key not in seen:
            seen.add(key)
            undirected.append(key)
    # choose top undirected by collapsing directed if needed
    if edge_scores.size==len(undirected):
        top_undir = undirected[int(np.argmax(edge_scores))]
    elif edge_scores.size==len(fr):
        # collapse
        und_scores=[]
        for (u,v) in undirected:
            mask = ((fr==u)&(to==v)) | ((fr==v)&(to==u))
            und_scores.append(edge_scores[mask].max())
        und_scores=np.array(und_scores)
        top_undir = undirected[int(np.argmax(und_scores))]
    else:
        top_undir = None
    edge_match = top_undir is not None and set(top_undir)==set(map(int,bridge_nodes))
    if method not in summary:
        summary[method]={'graphs':0,'nodes_hits':0,'edge_hits':0}
    summary[method]['graphs']+=1
    summary[method]['nodes_hits']+=int(nodes_match)
    summary[method]['edge_hits']+=int(edge_match)

for m,s in summary.items():
    print(f"{m}: graphs={s['graphs']}, both_nodes_in_top2={s['nodes_hits']}, top_edge_matches={s['edge_hits']}")
