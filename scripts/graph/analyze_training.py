#!/usr/bin/env python3
"""
Analyze EQGC training results on FRANKENSTEIN dataset.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def analyze_results(result_dir):
    """Analyze training results from a result directory."""
    result_dir = Path(result_dir)
    
    # Load config and history
    with open(result_dir / 'config.json', 'r') as f:
        config = json.load(f)
    
    with open(result_dir / 'training_history.json', 'r') as f:
        history = json.load(f)
    
    print("=" * 80)
    print(f"Analysis: {result_dir.name}")
    print("=" * 80)
    
    # Config summary
    print(f"\nConfiguration:")
    print(f"  Dataset: {config['dataset']}")
    print(f"  Max nodes: {config['max_nodes']}")
    print(f"  Total qubits: {config['total_qubits']}")
    print(f"  Quantum layers: {config['n_layers']}")
    print(f"  Qubits per node: {config['qb_per_node']}")
    print(f"  Init U3: {config['init_u3']}")
    print(f"  Feature dim: {config['num_features']}")
    print(f"  Quantum shots: {config['quantum_shots']}")
    print(f"  Learning rate: {config['learning_rate']}")
    print(f"  Batch size: {config['batch_size']}")
    print(f"  Epochs: {config['epochs']}")
    print(f"  Train/Test: {config['train_size']}/{config['test_size']}")
    
    # Results
    print(f"\nFinal Results:")
    print(f"  Best test acc: {config['best_test_acc']:.4f} (epoch {config['best_epoch']})")
    print(f"  Final train acc: {config['final_train_acc']:.4f}")
    print(f"  Final test acc: {config['final_test_acc']:.4f}")
    
    # Training dynamics analysis
    train_loss = np.array(history['train_loss'])
    train_acc = np.array(history['train_acc'])
    test_acc = np.array(history['test_acc'])
    
    print(f"\nTraining Dynamics:")
    print(f"  Loss reduction: {train_loss[0]:.4f} → {train_loss[-1]:.4f} (Δ={train_loss[0]-train_loss[-1]:.4f})")
    print(f"  Train acc range: {train_acc.min():.4f} - {train_acc.max():.4f}")
    print(f"  Test acc range: {test_acc.min():.4f} - {test_acc.max():.4f}")
    print(f"  Train acc std: {train_acc.std():.4f}")
    print(f"  Test acc std: {test_acc.std():.4f}")
    
    # Plateau detection
    if len(train_loss) >= 5:
        # Check if loss plateaus (std of last 5 epochs)
        recent_loss_std = train_loss[-5:].std()
        recent_acc_std = test_acc[-5:].std()
        print(f"\nPlateau indicators (last 5 epochs):")
        print(f"  Loss std: {recent_loss_std:.6f}")
        print(f"  Test acc std: {recent_acc_std:.4f}")
        if recent_loss_std < 0.01:
            print(f"  LOSS PLATEAU detected!")
        if recent_acc_std < 0.05:
            print(f"  ACCURACY PLATEAU detected!")
    
    # Overfitting check
    train_test_gap = train_acc[-1] - test_acc[-1]
    print(f"\nOverfitting check:")
    print(f"  Train-Test gap: {train_test_gap:.4f}")
    if abs(train_test_gap) < 0.1:
        print(f"  ✓ No significant overfitting")
    elif train_test_gap > 0.1:
        print(f"  Possible overfitting (train > test)")
    else:
        print(f"  Underfitting (test > train)")
    
    # Feature utilization
    if config['init_u3'] and config['num_features'] < 2:
        print(f"\nWARNING: init_u3=True but num_features={config['num_features']}")
        print(f"  Init U3 requires 2+ features for encoding!")
    
    return config, history


def plot_comparison(result_dirs):
    """Plot comparison of multiple training runs."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    configs = []
    histories = []
    
    for result_dir in result_dirs:
        result_dir = Path(result_dir)
        if not result_dir.exists():
            print(f"Skipping {result_dir} - not found")
            continue
            
        with open(result_dir / 'config.json', 'r') as f:
            config = json.load(f)
        with open(result_dir / 'training_history.json', 'r') as f:
            history = json.load(f)
        
        configs.append(config)
        histories.append(history)
    
    # Plot loss
    ax = axes[0, 0]
    for config, history in zip(configs, histories):
        label = f"{config['max_nodes']} nodes ({config['total_qubits']}q)"
        ax.plot(history['train_loss'], label=label, marker='o', markersize=4)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Training Loss')
    ax.set_title('Training Loss Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot train accuracy
    ax = axes[0, 1]
    for config, history in zip(configs, histories):
        label = f"{config['max_nodes']} nodes ({config['total_qubits']}q)"
        ax.plot(history['train_acc'], label=label, marker='o', markersize=4)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Train Accuracy')
    ax.set_title('Train Accuracy Comparison')
    ax.axhline(y=0.5, color='red', linestyle='--', alpha=0.5, label='Random (50%)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot test accuracy
    ax = axes[1, 0]
    for config, history in zip(configs, histories):
        label = f"{config['max_nodes']} nodes ({config['total_qubits']}q)"
        ax.plot(history['test_acc'], label=label, marker='o', markersize=4)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Test Accuracy')
    ax.set_title('Test Accuracy Comparison')
    ax.axhline(y=0.5, color='red', linestyle='--', alpha=0.5, label='Random (50%)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot train vs test
    ax = axes[1, 1]
    for config, history in zip(configs, histories):
        label = f"{config['max_nodes']} nodes"
        train_acc = np.array(history['train_acc'])
        test_acc = np.array(history['test_acc'])
        gap = train_acc - test_acc
        ax.plot(gap, label=label, marker='o', markersize=4)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Train - Test Accuracy')
    ax.set_title('Generalization Gap')
    ax.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('frankenstein_comparison.png', dpi=150, bbox_inches='tight')
    print(f"\n✓ Saved comparison plot: frankenstein_comparison.png")
    plt.close()


def diagnose_plateau(config, history):
    """Diagnose why model plateaus."""
    print("\n" + "=" * 80)
    print("PLATEAU DIAGNOSIS")
    print("=" * 80)
    
    issues = []
    
    # 1. Feature quality
    if config['num_features'] == 1:
        issues.append("VERY LOW feature dimensionality (1D)")
        print("\n1. Feature Quality: POOR")
        print(f"   - Only {config['num_features']} feature per node")
        print(f"   - init_u3={config['init_u3']} (requires 2+ features to work properly)")
        print(f"   - Likely using degree features only")
        print(f"   → RECOMMENDATION: Use original 780-dim node_attributes features")
    else:
        print(f"\n1. Feature Quality: OK ({config['num_features']} dims)")
    
    # 2. Model capacity
    total_params = 82  # From earlier output
    print(f"\n2. Model Capacity:")
    print(f"   - Total parameters: {total_params}")
    print(f"   - Qubits: {config['total_qubits']}")
    print(f"   - Quantum layers: {config['n_layers']}")
    if config['n_layers'] < 3:
        issues.append("Low quantum depth (n_layers < 3)")
        print(f"   → May need more layers for complex patterns")
    
    # 3. Learning rate
    train_loss = np.array(history['train_loss'])
    loss_improvement = train_loss[0] - train_loss[-1]
    print(f"\n3. Learning Dynamics:")
    print(f"   - Loss improvement: {loss_improvement:.6f}")
    print(f"   - Initial LR: {config['learning_rate']}")
    if loss_improvement < 0.01:
        issues.append("Minimal loss improvement (< 0.01)")
        print(f"   → Learning rate may be too low OR model stuck in local minimum")
    
    # 4. Quantum sampling
    print(f"\n4. Quantum Sampling:")
    print(f"   - Shots: {config['quantum_shots']}")
    if config['quantum_shots'] < 2000:
        issues.append("Low quantum shots (< 2000)")
        print(f"   → May introduce high variance in gradient estimates")
    
    # 5. Batch size
    print(f"\n5. Batch Size:")
    print(f"   - Current: {config['batch_size']}")
    if config['batch_size'] == 1:
        print(f"   → SGD with batch_size=1 can be noisy")
    
    # 6. Dataset balance
    print(f"\n6. Dataset:")
    print(f"   - Train: {config['train_size']}, Test: {config['test_size']}")
    print(f"   - Best test acc: {config['best_test_acc']:.4f}")
    if config['best_test_acc'] < 0.6:
        issues.append("Barely above random (< 60%)")
        print(f"   → Model not learning meaningful patterns")
    
    # Summary
    print("\n" + "=" * 80)
    print("DIAGNOSIS SUMMARY")
    print("=" * 80)
    for issue in issues:
        print(f"  {issue}")
    
    print("\nRECOMMENDED FIXES (in order of priority):")
    print("\n  1. FIX NODE FEATURES (CRITICAL):")
    print("     - Current: 1D features (likely degree only)")
    print("     - FRANKENSTEIN has 780-dim node_attributes")
    print("     - Script is incorrectly reducing features to 1D")
    print("     → Check preprocessing logic in train_eqgc.py")
    
    print("\n  2. INCREASE QUANTUM DEPTH:")
    print("     --n_layers 3 or --n_layers 4")
    
    print("\n  3. INCREASE QUANTUM SHOTS:")
    print("     --quantum_shots 2000 or --quantum_shots 5000")
    
    print("\n  4. TRY DIFFERENT LEARNING RATES:")
    print("     --lr 0.001 (lower) or --lr 0.05 (higher)")
    
    print("\n  5. COMPARE WITH CLASSICAL BASELINE:")
    print("     python train.py --dataset FRANKENSTEIN --max_nodes 15")
    
    return issues


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python analyze_training.py <result_dir1> [result_dir2] ...")
        print("\nExample:")
        print("  python analyze_training.py results/eqgc_FRANKENSTEIN_20251220_225916")
        print("\nOr for comparison:")
        print("  python analyze_training.py results/eqgc_FRANKENSTEIN_*")
        sys.exit(1)
    
    result_dirs = sys.argv[1:]
    
    # Expand wildcards
    from glob import glob
    expanded_dirs = []
    for pattern in result_dirs:
        matched = glob(pattern)
        if matched:
            expanded_dirs.extend(matched)
        else:
            expanded_dirs.append(pattern)
    
    # Analyze each
    print(f"\nFound {len(expanded_dirs)} result directories\n")
    
    all_configs = []
    all_histories = []
    
    for result_dir in expanded_dirs:
        config, history = analyze_results(result_dir)
        all_configs.append(config)
        all_histories.append(history)
        print()
    
    # Detailed diagnosis for first result
    if all_configs:
        diagnose_plateau(all_configs[0], all_histories[0])
    
    # Plot comparison if multiple results
    if len(expanded_dirs) > 1:
        print(f"\n{'='*80}")
        print("CREATING COMPARISON PLOT")
        print("="*80)
        plot_comparison(expanded_dirs)
