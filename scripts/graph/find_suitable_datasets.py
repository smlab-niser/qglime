#!/usr/bin/env python3
"""Find datasets suitable for EQGC with 1-2 node features."""

import os
from pathlib import Path
from torch_geometric.datasets import TUDataset
import torch
import numpy as np

data_path = Path('data')
datasets = [d for d in os.listdir(data_path) if (data_path / d).is_dir() and d not in ['raw', 'processed']]

print('Analyzing datasets for: node_features 1-2, max_nodes ≤15, good samples per class...\n')
print('=' * 100)

results = []

for dataset_name in sorted(datasets):
    try:
        # Try loading with node_attr first
        try:
            dataset = TUDataset(root='data', name=dataset_name, use_node_attr=True)
        except:
            dataset = TUDataset(root='data', name=dataset_name)
        
        if len(dataset) == 0:
            continue
            
        # Check node features
        num_features = dataset[0].num_features if hasattr(dataset[0], 'x') and dataset[0].x is not None else 0
        
        # Only consider datasets with 1-2 features
        if num_features < 1 or num_features > 2:
            continue
        
        # Filter by max nodes
        filtered = [d for d in dataset if d.num_nodes <= 15]
        if len(filtered) < 100:  # Need at least 100 graphs
            continue
        
        # Check class distribution
        labels = [int(d.y.item()) for d in filtered]
        unique_labels, counts = np.unique(labels, return_counts=True)
        
        num_classes = len(unique_labels)
        min_class_size = int(counts.min())
        max_class_size = int(counts.max())
        
        # Need at least 30 samples per class
        if min_class_size < 30:
            continue
        
        # Calculate stats
        node_counts = [d.num_nodes for d in filtered]
        avg_nodes = np.mean(node_counts)
        max_nodes = np.max(node_counts)
        
        results.append({
            'name': dataset_name,
            'total': len(filtered),
            'features': num_features,
            'classes': num_classes,
            'min_class': min_class_size,
            'max_class': max_class_size,
            'avg_nodes': avg_nodes,
            'max_nodes': max_nodes
        })
        
    except Exception as e:
        print(f"Skipping {dataset_name}: {e}")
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
        print(f"   - {r['features']} node feature(s) ✓ (perfect for init_u3={r['features']==2})")
        print(f"   - {r['classes']} classes: min {r['min_class']}, max {r['max_class']} per class")
        print(f"   - Avg/Max nodes: {r['avg_nodes']:.1f}/{r['max_nodes']}")
        
        # Calculate max qubits needed
        max_qubits = r['max_nodes']
        if max_qubits <= 14:
            print(f"   - Max qubits: {max_qubits} ✓ (within limit)")
        else:
            print(f"   - Max qubits: {max_qubits} (exceeds 14)")
