#!/usr/bin/env python3
"""Check existing datasets in data folder for EQGC suitability."""

import os
import numpy as np
from pathlib import Path

def load_dataset_info(dataset_path):
    """Load dataset info from raw files."""
    raw_path = dataset_path / 'raw'
    if not raw_path.exists():
        return None
    
    dataset_name = dataset_path.name.strip('"')
    
    # Find the indicator file
    indicator_files = list(raw_path.glob('*graph_indicator.txt'))
    if not indicator_files:
        return None
    
    base_name = indicator_files[0].name.replace('_graph_indicator.txt', '')
    
    # Load graph indicator
    graph_indicator = np.loadtxt(raw_path / f'{base_name}_graph_indicator.txt', dtype=int)
    num_graphs = graph_indicator.max()
    
    # Load edges
    edges_file = raw_path / f'{base_name}_A.txt'
    if edges_file.exists():
        edges = np.loadtxt(edges_file, delimiter=',', dtype=int)
    else:
        return None
    
    # Load labels
    labels_file = raw_path / f'{base_name}_graph_labels.txt'
    if labels_file.exists():
        labels = np.loadtxt(labels_file, dtype=int)
    else:
        return None
    
    # Check for node features
    node_attr_file = raw_path / f'{base_name}_node_attributes.txt'
    node_label_file = raw_path / f'{base_name}_node_labels.txt'
    
    num_features = 0
    if node_attr_file.exists():
        # Load first line to get feature count
        with open(node_attr_file, 'r') as f:
            first_line = f.readline().strip().split(',')
            num_features = len(first_line)
    elif node_label_file.exists():
        num_features = 1
    
    # Calculate nodes per graph
    nodes_per_graph = []
    for i in range(1, num_graphs + 1):
        node_count = np.sum(graph_indicator == i)
        nodes_per_graph.append(node_count)
    
    return {
        'name': dataset_name,
        'num_graphs': num_graphs,
        'num_features': num_features,
        'nodes_per_graph': nodes_per_graph,
        'labels': labels
    }


data_path = Path('data')
datasets = sorted([d for d in data_path.iterdir() if d.is_dir() and not d.name.startswith('.')])

print('Analyzing EXISTING datasets for: node_features 1-2, max_nodes ≤15, ≥30 samples per class...\n')
print('=' * 100)

results = []

for dataset_dir in datasets:
    try:
        info = load_dataset_info(dataset_dir)
        if info is None:
            continue
        
        # Filter: only 1-2 features
        if info['num_features'] < 1 or info['num_features'] > 2:
            continue
        
        # Filter by max nodes
        nodes_arr = np.array(info['nodes_per_graph'])
        filtered_indices = np.where(nodes_arr <= 15)[0]
        
        if len(filtered_indices) < 100:
            continue
        
        # Get labels for filtered graphs
        filtered_labels = info['labels'][filtered_indices]
        unique_labels, counts = np.unique(filtered_labels, return_counts=True)
        
        num_classes = len(unique_labels)
        min_class_size = int(counts.min())
        max_class_size = int(counts.max())
        
        # Need at least 30 samples per class
        if min_class_size < 30:
            continue
        
        # Stats
        filtered_nodes = nodes_arr[filtered_indices]
        avg_nodes = filtered_nodes.mean()
        max_nodes = filtered_nodes.max()
        
        results.append({
            'name': info['name'],
            'total': len(filtered_indices),
            'features': info['num_features'],
            'classes': num_classes,
            'min_class': min_class_size,
            'max_class': max_class_size,
            'avg_nodes': avg_nodes,
            'max_nodes': int(max_nodes)
        })
        
    except Exception as e:
        print(f"Error with {dataset_dir.name}: {e}")
        continue

# Sort by min_class_size descending
results.sort(key=lambda x: x['min_class'], reverse=True)

print(f"{'Dataset':<20} {'Total':<8} {'Feat':<6} {'Classes':<8} {'Min/Max per class':<20} {'Avg/Max nodes':<15}")
print('-' * 100)

for r in results:
    print(f"{r['name']:<20} {r['total']:<8} {r['features']:<6} {r['classes']:<8} {r['min_class']}/{r['max_class']:<15} {r['avg_nodes']:.1f}/{r['max_nodes']:<10}")

print('=' * 100)
print(f'\nFound {len(results)} suitable datasets!')

if results:
    print('\nBEST OPTIONS FOR EQGC:')
    for i, r in enumerate(results[:5], 1):
        print(f"\n{i}. {r['name']}")
        print(f"   - {r['total']} graphs (≤15 nodes)")
        print(f"   - {r['features']} node feature(s) {'✓ PERFECT for init_u3=True' if r['features'] == 2 else '(use degree as 2nd feature)'}")
        print(f"   - {r['classes']} classes: min {r['min_class']}, max {r['max_class']} per class")
        print(f"   - Avg/Max nodes: {r['avg_nodes']:.1f}/{r['max_nodes']}")
        
        # Calculate max qubits needed
        max_qubits = r['max_nodes']
        if max_qubits <= 14:
            print(f"   - Max qubits: {max_qubits} ✓ (within 14-qubit limit)")
        else:
            print(f"   - Max qubits: {max_qubits} (exceeds 14, use --max_nodes 14)")
else:
    print('\nNo datasets found with 1-2 features, ≥30 per class, ≤15 nodes')
    print('Trying with relaxed criteria (≥20 per class)...\n')
