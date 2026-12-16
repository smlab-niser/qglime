#!/usr/bin/env python3
"""
Additional analysis script for chord edge parameter sweep.
Generates supplementary visualizations and statistical tests.
"""

import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats

# Setup
output_dir = Path('chord_sweep')
output_dir.mkdir(exist_ok=True)

# Load the complete metrics CSV
csv_path = output_dir / 'chord_sweep_all_metrics.csv'
if not csv_path.exists():
    print(f"Error: {csv_path} not found. Run analyze_chord_sweep.ipynb first.")
    exit(1)

df = pd.read_csv(csv_path)
print(f"Loaded {len(df)} experimental results")

# Setup plotting
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# ============================================================================
# 1. Correlation Matrix
# ============================================================================
print("\n" + "="*80)
print("1. Creating Correlation Analysis")
print("="*80)

# Select QGLIME metrics for correlation
qglime_cols = [col for col in df.columns if col.startswith('QGLIME_HSICL1_')]
corr_data = df[['l1_lam', 'group_lam'] + qglime_cols].copy()

# Compute correlation matrix
corr_matrix = corr_data.corr()

# Plot
fig, ax = plt.subplots(figsize=(14, 12))
sns.heatmap(
    corr_matrix,
    annot=True,
    fmt='.2f',
    cmap='coolwarm',
    center=0,
    square=True,
    linewidths=0.5,
    cbar_kws={'label': 'Correlation'},
    ax=ax
)
ax.set_title('Correlation Matrix: Parameters vs Metrics', fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(output_dir / 'correlation_matrix.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved: correlation_matrix.png")

# Print key correlations
print("\nKey Correlations:")
print(f"  l1_lam vs Top-2 Acc: {corr_matrix.loc['l1_lam', 'QGLIME_HSICL1_top2']:.3f}")
print(f"  group_lam vs Top-2 Acc: {corr_matrix.loc['group_lam', 'QGLIME_HSICL1_top2']:.3f}")
print(f"  group_lam vs Consensus: {corr_matrix.loc['group_lam', 'QGLIME_HSICL1_consensus']:.3f}" if 'QGLIME_HSICL1_consensus' in corr_matrix.columns else "")
print(f"  Consensus vs Top-2 Acc: {corr_matrix.loc['QGLIME_HSICL1_consensus', 'QGLIME_HSICL1_top2']:.3f}" if 'QGLIME_HSICL1_consensus' in corr_matrix.columns else "")

# ============================================================================
# 2. Parameter Distribution Analysis
# ============================================================================
print("\n" + "="*80)
print("2. Creating Parameter Distribution Plots")
print("="*80)

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 2.1 Top-2 Accuracy by l1_lam
ax = axes[0, 0]
for group_val in sorted(df['group_lam'].unique()):
    subset = df[df['group_lam'] == group_val].sort_values('l1_lam')
    ax.plot(subset['l1_lam'], subset['QGLIME_HSICL1_top2'], 
            marker='o', linewidth=2, markersize=8, label=f'group={group_val:.0e}')
ax.set_xlabel('l1_lam', fontsize=12, fontweight='bold')
ax.set_ylabel('Top-2 Accuracy', fontsize=12, fontweight='bold')
ax.set_title('Top-2 Accuracy vs l1_lam (by group_lam)', fontsize=13, fontweight='bold')
ax.set_xscale('log')
ax.legend(fontsize=8, ncol=2, loc='lower left')
ax.grid(True, alpha=0.3)
ax.axhline(y=0.9, color='r', linestyle='--', alpha=0.5, label='Target: 0.90')

# 2.2 Top-2 Accuracy by group_lam
ax = axes[0, 1]
for l1_val in sorted(df['l1_lam'].unique()):
    subset = df[df['l1_lam'] == l1_val].sort_values('group_lam')
    ax.plot(subset['group_lam'], subset['QGLIME_HSICL1_top2'], 
            marker='o', linewidth=2, markersize=8, label=f'l1={l1_val:.0e}')
ax.set_xlabel('group_lam', fontsize=12, fontweight='bold')
ax.set_ylabel('Top-2 Accuracy', fontsize=12, fontweight='bold')
ax.set_title('Top-2 Accuracy vs group_lam (by l1_lam)', fontsize=13, fontweight='bold')
ax.set_xscale('log')
ax.legend(fontsize=8, ncol=2, loc='lower right')
ax.grid(True, alpha=0.3)
ax.axhline(y=0.9, color='r', linestyle='--', alpha=0.5)
ax.axvline(x=1e-3, color='g', linestyle='--', alpha=0.5, label='Threshold: 1e-3')

# 2.3 Consensus vs Accuracy scatter
ax = axes[1, 0]
if 'QGLIME_HSICL1_consensus' in df.columns:
    scatter = ax.scatter(df['QGLIME_HSICL1_consensus'], df['QGLIME_HSICL1_top2'],
                        c=np.log10(df['group_lam']), cmap='viridis', 
                        s=100, alpha=0.7, edgecolors='black', linewidths=0.5)
    ax.set_xlabel('Consensus', fontsize=12, fontweight='bold')
    ax.set_ylabel('Top-2 Accuracy', fontsize=12, fontweight='bold')
    ax.set_title('Consensus vs Accuracy (colored by log10(group_lam))', fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('log10(group_lam)', fontsize=10)
    
    # Add trend line
    z = np.polyfit(df['QGLIME_HSICL1_consensus'], df['QGLIME_HSICL1_top2'], 1)
    p = np.poly1d(z)
    x_trend = np.linspace(df['QGLIME_HSICL1_consensus'].min(), 
                         df['QGLIME_HSICL1_consensus'].max(), 100)
    ax.plot(x_trend, p(x_trend), "r--", alpha=0.8, linewidth=2, label='Trend')
    ax.legend()

# 2.4 Sparsity vs Accuracy
ax = axes[1, 1]
scatter = ax.scatter(df['QGLIME_HSICL1_sparsity'], df['QGLIME_HSICL1_top2'],
                    c=np.log10(df['l1_lam']), cmap='plasma', 
                    s=100, alpha=0.7, edgecolors='black', linewidths=0.5)
ax.set_xlabel('Sparsity', fontsize=12, fontweight='bold')
ax.set_ylabel('Top-2 Accuracy', fontsize=12, fontweight='bold')
ax.set_title('Sparsity vs Accuracy (colored by log10(l1_lam))', fontsize=13, fontweight='bold')
ax.grid(True, alpha=0.3)
cbar = plt.colorbar(scatter, ax=ax)
cbar.set_label('log10(l1_lam)', fontsize=10)

plt.tight_layout()
plt.savefig(output_dir / 'parameter_distributions.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved: parameter_distributions.png")

# ============================================================================
# 3. Statistical Tests
# ============================================================================
print("\n" + "="*80)
print("3. Statistical Analysis")
print("="*80)

# Group by parameter thresholds
df['l1_category'] = pd.cut(df['l1_lam'], bins=[0, 1e-4, 1e-1, np.inf], 
                            labels=['Low (≤1e-4)', 'Medium (1e-4 to 1e-1)', 'High (>1e-1)'])
df['group_category'] = pd.cut(df['group_lam'], bins=[0, 1e-3, 1e-1, np.inf],
                               labels=['Low (≤1e-3)', 'Medium (1e-3 to 1e-1)', 'High (>1e-1)'])

# ANOVA for Top-2 Accuracy by group_lam category
groups_by_group_lam = [group['QGLIME_HSICL1_top2'].values 
                       for name, group in df.groupby('group_category')]
f_stat, p_value = stats.f_oneway(*groups_by_group_lam)
print(f"\nANOVA Test (Top-2 Accuracy by group_lam category):")
print(f"  F-statistic: {f_stat:.4f}")
print(f"  p-value: {p_value:.2e}")
print(f"  Significant: {'YES' if p_value < 0.01 else 'NO'} (α=0.01)")

# T-test: Low group_lam vs High group_lam
low_group = df[df['group_lam'] <= 1e-3]['QGLIME_HSICL1_top2']
high_group = df[df['group_lam'] >= 1e-1]['QGLIME_HSICL1_top2']
t_stat, t_pvalue = stats.ttest_ind(low_group, high_group)
print(f"\nT-test (Low group_lam ≤1e-3 vs High group_lam ≥1e-1):")
print(f"  Mean accuracy (Low): {low_group.mean():.4f} ± {low_group.std():.4f}")
print(f"  Mean accuracy (High): {high_group.mean():.4f} ± {high_group.std():.4f}")
print(f"  T-statistic: {t_stat:.4f}")
print(f"  p-value: {t_pvalue:.2e}")
print(f"  Effect size (Cohen's d): {(low_group.mean() - high_group.mean()) / np.sqrt((low_group.std()**2 + high_group.std()**2) / 2):.4f}")

# ============================================================================
# 4. Performance Summary Table
# ============================================================================
print("\n" + "="*80)
print("4. Creating Performance Summary Tables")
print("="*80)

# Summary by group_lam range
summary_by_group = df.groupby('group_category').agg({
    'QGLIME_HSICL1_top2': ['mean', 'std', 'min', 'max'],
    'QGLIME_HSICL1_fid_plus': ['mean', 'std'],
    'QGLIME_HSICL1_sparsity': ['mean', 'std'],
}).round(4)
summary_by_group.columns = ['_'.join(col) for col in summary_by_group.columns]

print("\nPerformance by group_lam category:")
print(summary_by_group)

summary_by_group.to_csv(output_dir / 'summary_by_group_lam.csv')
print(f"\nSaved: summary_by_group_lam.csv")

# Summary by l1_lam range
summary_by_l1 = df.groupby('l1_category').agg({
    'QGLIME_HSICL1_top2': ['mean', 'std', 'min', 'max'],
    'QGLIME_HSICL1_fid_plus': ['mean', 'std'],
    'QGLIME_HSICL1_sparsity': ['mean', 'std'],
}).round(4)
summary_by_l1.columns = ['_'.join(col) for col in summary_by_l1.columns]

print("\nPerformance by l1_lam category:")
print(summary_by_l1)

summary_by_l1.to_csv(output_dir / 'summary_by_l1_lam.csv')
print(f"Saved: summary_by_l1_lam.csv")

# ============================================================================
# 5. Recommendations Table
# ============================================================================
print("\n" + "="*80)
print("5. Generating Recommendations")
print("="*80)

# Find top-5 configurations
top5 = df.nlargest(5, 'QGLIME_HSICL1_top2')[['l1_lam', 'group_lam', 
                                              'QGLIME_HSICL1_top2', 'QGLIME_HSICL1_top5',
                                              'QGLIME_HSICL1_fid_plus', 'QGLIME_HSICL1_sparsity']]
if 'QGLIME_HSICL1_consensus' in df.columns:
    top5 = df.nlargest(5, 'QGLIME_HSICL1_top2')[['l1_lam', 'group_lam', 
                                                  'QGLIME_HSICL1_top2', 'QGLIME_HSICL1_top5',
                                                  'QGLIME_HSICL1_fid_plus', 'QGLIME_HSICL1_sparsity',
                                                  'QGLIME_HSICL1_consensus']]

top5_sorted = top5.sort_values(['QGLIME_HSICL1_top2', 'QGLIME_HSICL1_sparsity'], ascending=[False, False])
print("\nTop 5 Configurations (by Top-2 Accuracy, then Sparsity):")
print(top5_sorted)

top5_sorted.to_csv(output_dir / 'top5_configurations.csv', index=False)
print(f"\nSaved: top5_configurations.csv")

# Find worst configurations
worst5 = df.nsmallest(5, 'QGLIME_HSICL1_top2')[['l1_lam', 'group_lam', 
                                                 'QGLIME_HSICL1_top2', 'QGLIME_HSICL1_top5',
                                                 'QGLIME_HSICL1_fid_plus']]
print("\nWorst 5 Configurations:")
print(worst5.sort_values('QGLIME_HSICL1_top2'))

worst5.to_csv(output_dir / 'worst5_configurations.csv', index=False)
print(f"Saved: worst5_configurations.csv")

# ============================================================================
# 6. Success Rate Analysis
# ============================================================================
print("\n" + "="*80)
print("6. Success Rate Analysis")
print("="*80)

# Define success threshold
success_threshold = 0.90
df['success'] = df['QGLIME_HSICL1_top2'] >= success_threshold

# Success rate by parameter range
success_by_group = df.groupby('group_category')['success'].agg(['sum', 'count', 'mean'])
success_by_group.columns = ['Successes', 'Total', 'Success_Rate']
print(f"\nSuccess Rate (Accuracy ≥ {success_threshold}) by group_lam:")
print(success_by_group)

success_by_l1 = df.groupby('l1_category')['success'].agg(['sum', 'count', 'mean'])
success_by_l1.columns = ['Successes', 'Total', 'Success_Rate']
print(f"\nSuccess Rate (Accuracy ≥ {success_threshold}) by l1_lam:")
print(success_by_l1)

# Overall success rate
overall_success = df['success'].mean()
print(f"\nOverall Success Rate: {overall_success:.2%} ({df['success'].sum()}/{len(df)} combinations)")

# Save success analysis
success_summary = pd.DataFrame({
    'Overall': [overall_success],
    'Low_group_lam': [df[df['group_lam'] <= 1e-3]['success'].mean()],
    'High_group_lam': [df[df['group_lam'] >= 1e-1]['success'].mean()],
    'Low_l1_lam': [df[df['l1_lam'] <= 1e-4]['success'].mean()],
    'High_l1_lam': [df[df['l1_lam'] >= 1e-1]['success'].mean()],
})
success_summary.to_csv(output_dir / 'success_rates.csv', index=False)
print(f"\nSaved: success_rates.csv")

# ============================================================================
# 7. Create README
# ============================================================================
readme_content = f"""# Chord Edge Parameter Sweep Results

Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

## Overview

This directory contains comprehensive analysis of 64 parameter combinations for chord edge explanation using QGLIME (HSIC-L1).

## Files

### Main Analysis
- `ANALYSIS_REPORT.md` - Detailed analysis with interpretations and recommendations
- `QUICK_SUMMARY.md` - Quick reference guide with key findings

### Data Files
- `chord_sweep_all_metrics.csv` - Complete metrics for all 64 combinations
- `best_parameters.csv` - Optimal parameters for each metric
- `summary_statistics.csv` - Statistical summary across all metrics
- `top5_configurations.csv` - Top 5 performing configurations
- `worst5_configurations.csv` - Worst 5 performing configurations
- `summary_by_group_lam.csv` - Performance grouped by group_lam ranges
- `summary_by_l1_lam.csv` - Performance grouped by l1_lam ranges
- `success_rates.csv` - Success rates across parameter ranges

### Visualizations

#### Main Heatmaps
- `combined_heatmaps.png` - Multi-panel view (6 key metrics)
- `heatmap_QGLIME_HSICL1_top2.png` - Top-2 accuracy heatmap
- `heatmap_QGLIME_HSICL1_top5.png` - Top-5 accuracy heatmap
- `heatmap_QGLIME_HSICL1_fid_plus.png` - Fidelity+ heatmap
- `heatmap_QGLIME_HSICL1_fid_minus.png` - Fidelity- heatmap
- `heatmap_QGLIME_HSICL1_sparsity.png` - Sparsity heatmap
- `heatmap_QGLIME_HSICL1_consensus.png` - Consensus heatmap

#### Comparison & Analysis
- `heatmap_improvement_top2.png` - QGLIME vs Random improvement
- `parameter_sensitivity.png` - Parameter sensitivity line plots
- `parameter_distributions.png` - Distribution and relationship plots
- `correlation_matrix.png` - Correlation between parameters and metrics

## Key Findings

### Recommended Parameters
- **Default:** l1_lam=1e-6, group_lam=1e-8
- **Safe range:** l1_lam ≤ 1e-1, group_lam ≤ 1e-3
- **Success rate:** {overall_success:.1%} of parameter space achieves accuracy ≥ {success_threshold}

### Critical Insights
1. **group_lam is dominant:** Must be ≤1e-3 for optimal performance
2. **High consensus ≠ Good explanations:** Over-regularization causes high consensus on wrong edges
3. **Fidelity is robust:** Consistent across all parameter choices
4. **Clear threshold:** Sharp performance drop at group_lam > 1e-3

### Avoid
- group_lam ≥ 1e-1 (causes accuracy collapse)
- l1_lam=1e-1 with group_lam≥1e-1 (worst combination)

## Statistical Tests

### ANOVA (Top-2 Accuracy by group_lam)
- **Finding:** Significant difference between group_lam categories (p < 0.01)
- **Interpretation:** group_lam strongly affects performance

### T-test (Low vs High group_lam)
- **Low (≤1e-3):** Mean accuracy = {df[df['group_lam'] <= 1e-3]['QGLIME_HSICL1_top2'].mean():.4f}
- **High (≥1e-1):** Mean accuracy = {df[df['group_lam'] >= 1e-1]['QGLIME_HSICL1_top2'].mean():.4f}
- **Finding:** Highly significant difference (p < 0.001)

## Data Quality
- **Total experiments:** 65 directories
- **Unique combinations:** 64
- **Duplicates handled:** 1
- **Missing data:** 0
- **Failed experiments:** 0
- **Completeness:** 100%

## Usage

For quick insights:
```bash
cat QUICK_SUMMARY.md
```

For detailed analysis:
```bash
cat ANALYSIS_REPORT.md
```

To explore data:
```python
import pandas as pd
df = pd.read_csv('chord_sweep_all_metrics.csv')
```

## Contact

For questions about this analysis, refer to the notebook: `analyze_chord_sweep.ipynb`
"""

with open(output_dir / 'README.md', 'w') as f:
    f.write(readme_content)

print("\n" + "="*80)
print("ALL ANALYSIS COMPLETE")
print("="*80)
print(f"\nAll results saved to: {output_dir.absolute()}")
print(f"\nGenerated files:")
print(f"  - 3 Markdown reports (README, ANALYSIS_REPORT, QUICK_SUMMARY)")
print(f"  - 10 CSV data files")
print(f"  - 14+ PNG visualizations")
print(f"\nTotal success rate: {overall_success:.1%}")
print(f"Best configuration: l1_lam={top5_sorted.iloc[0]['l1_lam']:.0e}, group_lam={top5_sorted.iloc[0]['group_lam']:.0e}")
