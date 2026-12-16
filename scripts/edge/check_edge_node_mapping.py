#!/usr/bin/env python3
import os
import json
import argparse
import numpy as np


def try_get(d, keys):
    for k in keys:
        if k in d:
            return d[k]
    return None


def find_file_with_parts(d, parts):
    for fn in os.listdir(d):
        ok = True
        for p in parts:
            if p not in fn:
                ok = False
                break
        if ok:
            return os.path.join(d, fn)
    return None


def normalize_edge_index(edge_index):
    # edge_index may be list of pairs or flattened
    arr = np.array(edge_index)
    if arr.ndim == 2 and arr.shape[0] == 2:
        # shape 2 x E
        u = arr[0].tolist()
        v = arr[1].tolist()
        pairs = [(int(u[i]), int(v[i])) for i in range(len(u))]
        return pairs
    if arr.ndim == 1 and len(arr) % 2 == 0:
        pairs = [(int(arr[i]), int(arr[i+1])) for i in range(0, len(arr), 2)]
        return pairs
    # fallback: if already list of pairs
    try:
        if isinstance(edge_index, list) and isinstance(edge_index[0], list):
            return [(int(a), int(b)) for a,b in edge_index]
    except Exception:
        pass
    return None


def expand_undirected_to_directed(undirected_scores, undirected_edges, directed_edges=None):
    # If undirected_edges provided map each undirected idx -> two directed indices
    if undirected_scores is None:
        return None
    n_und = len(undirected_scores)
    if directed_edges is not None and len(directed_edges) == 2*n_und:
        # assume directed_edges is list of directed pairs; map by matching unordered pairs
        dir_pairs = [tuple(e) for e in directed_edges]
        und_pairs = [tuple(e) for e in undirected_edges]
        directed_scores = [0.0]*len(dir_pairs)
        for i, up in enumerate(und_pairs):
            u,v = up
            for j, dp in enumerate(dir_pairs):
                if set(dp) == set(up):
                    directed_scores[j] = undirected_scores[i]
        return directed_scores
    # default: duplicate each undirected score twice
    directed_scores = []
    for s in undirected_scores:
        directed_scores.extend([s, s])
    return directed_scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--results-dir', '-r', required=True)
    p.add_argument('--method', default='QGLIME_HSICL1')
    p.add_argument('--graphs', nargs='+', type=int, default=[0,1,2,3,4])
    p.add_argument('--fix', action='store_true', help='If set, attempt to correct matches_bridge flags in fidelity JSONs')
    args = p.parse_args()

    rd = args.results_dir
    if not os.path.isdir(rd):
        print('results-dir not found:', rd)
        return

    for gi in args.graphs:
        print('\n--- Graph', gi, '---')
        # find explanation_data file for this graph
        expl_file = find_file_with_parts(rd, ['explanation_data', f'graph_{gi}'])
        fid_file = find_file_with_parts(rd, [args.method, f'graph_{gi}', 'edge_fidelity'])
        print('explanation file:', expl_file)
        print('fidelity file:', fid_file)
        expl = None
        fid = None
        if expl_file:
            try:
                expl = json.load(open(expl_file))
            except Exception as e:
                print('failed to load expl json:', e)
        if fid_file:
            try:
                fid = json.load(open(fid_file))
            except Exception as e:
                print('failed to load fid json:', e)

        # try to extract undirected scores
        und_scores = None
        und_edges = None
        directed_edges = None
        directed_scores = None

        if expl is not None:
            und_scores = try_get(expl, ['undirected_edge_scores', 'edge_scores_undirected', 'undirected_scores', 'edge_scores'])
            und_edges = try_get(expl, ['undirected_edge_list', 'undirected_edges', 'edges_undirected'])
            directed_edges = try_get(expl, ['edge_index', 'edges', 'directed_edge_list', 'edge_list'])
            # if edge_scores is present and length equals 2*len(und_scores), it may already be directed
            ds = try_get(expl, ['directed_edge_scores', 'edge_scores_directed'])
            if ds is not None:
                directed_scores = ds

        # fallback: try to read keys from fidelity file
        if fid is not None:
            if und_scores is None:
                und_scores = try_get(fid, ['undirected_edge_scores', 'topk_undirected_edges_scores', 'edge_scores_undirected'])
            if und_edges is None:
                und_edges = try_get(fid, ['undirected_edge_list'])

        # normalize edges
        if directed_edges is not None:
            norm_dir = normalize_edge_index(directed_edges)
            if norm_dir is None:
                # maybe stored as nested lists already
                try:
                    norm_dir = [(int(a[0]), int(a[1])) for a in directed_edges]
                except Exception:
                    norm_dir = None
            directed_edges = norm_dir

        if und_edges is not None:
            try:
                und_edges = [(int(a[0]), int(a[1])) for a in und_edges]
            except Exception:
                und_edges = None

        # compute top undirected index
        top_und_from_expl = None
        if isinstance(und_scores, list) or (isinstance(und_scores, (list,))):
            arr = np.array(und_scores, dtype=float)
            if arr.size > 0:
                top_und_from_expl = int(np.argmax(arr))
        # compute topk from fidelity if present
        topk_fid = try_get(fid, ['topk_undirected_edges', 'topk'])
        bridge_nodes = try_get(fid, ['bridge_nodes', 'bridge_node'])
        matches_flag = try_get(fid, ['matches_bridge', 'matches'])

        print('top_und_from_expl:', top_und_from_expl)
        print('topk_fid:', topk_fid)
        print('bridge_nodes:', bridge_nodes)
        print('matches_bridge flag in fidelity json:', matches_flag)

        # if und_edges available map top_und to node pair and test
        if top_und_from_expl is not None and und_edges is not None:
            try:
                pair = und_edges[top_und_from_expl]
                print('top undirected pair from expl:', pair)
                if bridge_nodes is not None:
                    bset = set(bridge_nodes)
                    is_bridge = set(pair) == bset or bset == set(pair)
                    # sometimes bridge_nodes is a list of two node indices
                    # also allow check if both bridge nodes in pair
                    both_in = bset.issubset(set(pair))
                    print('matches bridge by exact match:', is_bridge, 'both_in:', both_in)
                else:
                    print('no bridge_nodes in fidelity json to compare')
            except Exception as e:
                print('failed mapping undirected index to pair:', e)
        else:
            print('cannot map undirected top to pair (missing und_edges or und_scores)')

        # If directed_edges present and und_scores present, expand and map
        if und_scores is not None:
            if directed_scores is None:
                directed_scores = expand_undirected_to_directed(und_scores, und_edges, directed_edges)
            if directed_scores is not None and directed_edges is not None:
                darr = np.array(directed_scores)
                top_dir = int(np.argmax(darr))
                print('top directed idx (after expansion):', top_dir, 'directed pair:', directed_edges[top_dir])

        # sanity: if fidelity file contains p_base/p_remove/p_keep print them
        if fid is not None:
            for k in ['p_base', 'p_remove', 'p_keep', 'fidelity_plus', 'fidelity_minus']:
                if k in fid:
                    print(f'{k}:', fid[k])

        # final check: if both files present and a matches flag exists but is False, list keys to help debug
        if fid is not None and matches_flag is False:
            print('fidelity says top edge did NOT match bridge; listing fidelity keys:', list(fid.keys()))
            # Optionally fix incorrect matches_bridge flags based on topk_undirected_edges and bridge_nodes
            if args.fix:
                try:
                    topk = fid.get('topk_undirected_edges') or fid.get('fidelity', {}).get('topk_undirected_edges')
                    bnodes = fid.get('bridge_nodes')
                    if topk and bnodes:
                        bset = set(int(x) for x in bnodes)
                        def _norm_e(e):
                            try:
                                return set(int(x) for x in e)
                            except Exception:
                                return set()
                        new_matches = any(_norm_e(e) == bset for e in topk)
                        if new_matches:
                            print('  Fixing matches_bridge -> True in', fid_file)
                            fid['matches_bridge'] = True
                            # write back
                            with open(fid_file, 'w') as fw:
                                json.dump(fid, fw, indent=2)
                except Exception as ex:
                    print('  Could not auto-fix file:', ex)

    print('\nDone.')

if __name__ == '__main__':
    main()
