import csv
from pathlib import Path
import math
import matplotlib.pyplot as plt
import numpy as np


# Apply SciencePlots style if available, otherwise continue
try:
    import SciencePlots  # registers styles with matplotlib
    plt.style.use(['science', 'notebook'])
except Exception:
    # fall back gracefully if SciencePlots is not installed
    pass

# VERY VERY BIG FONTS (no bold)
plt.rcParams['font.size'] = 2000
plt.rcParams['legend.fontsize'] = 2200
plt.rcParams['font.weight'] = 'normal'


OUTPUT_DIR = Path('saved_graphs_all')
OUTPUT_DIR.mkdir(exist_ok=True)


def write_csv(path: Path, rows):
    headers = ['case', 'method', 'metric', 'mean', 'std']
    with path.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(headers)
        for r in rows:
            w.writerow([r['case'], r['method'], r['metric'], r['mean'], r['std']])


def prepare_data():
    # Hardcoded values taken from the provided LaTeX tables
    rows = []

    # Case 1 and Case 2: accuracy table (same table used for both cases in the provided snippet)
    acc_cols = ['One@1', 'One@3', 'Both@2', 'Both@6', 'One@2', 'One@6']

    values_case12 = {
        'Random Explainer': [(0.10, 0.30), (0.30, 0.46), (0.10, 0.30), (0.30, 0.46), (0.40, 0.49), (0.80, 0.40)],
        'QGLIME (HSIC-L1)':   [(1.00, 0.00), (1.00, 0.00), (0.90, 0.30), (1.00, 0.00), (0.90, 0.30), (1.00, 0.00)],
        'QGLIME (HSIC-G)':    [(1.00, 0.00), (1.00, 0.00), (0.90, 0.30), (0.90, 0.30), (0.90, 0.30), (0.90, 0.30)],
    }

    # We'll assume the same accuracy table applies to Case 1 and Case 2 separately
    for case in [1, 2]:
        for method, vals in values_case12.items():
            for col, (mean, std) in zip(acc_cols, vals):
                rows.append({'case': f'Case {case}', 'method': method, 'metric': col, 'mean': mean, 'std': std})

    # Case 3 and Case 4: accuracy table (two sets of Both@2 and Both@5)
    # Columns: [Both@2, Both@5] for Case3 and then [Both@2, Both@5] for Case4
    values_case34 = {
        'Random Explainer': {
            'Case 3': [('Both@2', 0.40, 0.37), ('Both@5', 0.70, 0.24)],
            'Case 4': [('Both@2', 0.30, 0.33), ('Both@5', 0.90, 0.20)],
        },
        'QGLIME (HSIC-L1)': {
            'Case 3': [('Both@2', 1.00, 0.00), ('Both@5', 1.00, 0.00)],
            'Case 4': [('Both@2', 0.60, 0.00), ('Both@5', 1.00, 0.00)],
        },
        'QGLIME (HSIC-G)': {
            'Case 3': [('Both@2', 1.00, 0.00), ('Both@5', 1.00, 0.00)],
            'Case 4': [('Both@2', 0.60, 0.00), ('Both@5', 1.00, 0.00)],
        },
    }

    for method, cases in values_case34.items():
        for case_name, metrics in cases.items():
            for metric_name, mean, std in metrics:
                rows.append({'case': case_name, 'method': method, 'metric': metric_name, 'mean': mean, 'std': std})

    # Fidelity/other metrics from the 2nd and 4th tables
    # Table 2: Case 1 (Single-Target) and Case 2 (Dual-Target)
    # Metrics: fidm, fidp, spars, cons, ri
    table2 = {
        'Case 1': {
            'QGLIME (HSIC-L1)': {'fidm': (0.963, 0.030), 'fidp': (0.844, 0.256), 'spars': (0.726, 0.363), 'cons': (1.0, 0.0), 'ri': (7.690, 0.0)},
            'QGLIME (HSIC-G)':  {'fidm': (0.975, 0.030), 'fidp': (0.866, 0.265), 'spars': (0.746, 0.327), 'cons': (1.0, 0.0), 'ri': (8.456, 0.0)},
        },
        'Case 2': {
            'QGLIME (HSIC-L1)': {'fidm': (0.001, 0.000), 'fidp': (0.863, 0.290), 'spars': (0.544, 0.231), 'cons': (0.240, 0.0), 'ri': (0.834, 0.0)},
            'QGLIME (HSIC-G)':  {'fidm': (0.001, 0.000), 'fidp': (0.873, 0.285), 'spars': (0.467, 0.253), 'cons': (0.180, 0.0), 'ri': (0.426, 0.0)},
        }
    }

    for case_name, methods in table2.items():
        for method, metrics in methods.items():
            for metric, (mean, std) in metrics.items():
                rows.append({'case': case_name, 'method': method, 'metric': metric, 'mean': mean, 'std': std})

    # Table 4: Case 3 (Bridge) and Case 4 (Chord)
    table4 = {
        'Case 3': {
            'QGLIME (HSIC-L1)': {'fidm': (-0.001, 0.018), 'fidp': (0.969, 0.030), 'spars': (0.290, 0.144), 'cons': (0.204, 0.118), 'ri': (0.638, 0.668)},
            'QGLIME (HSIC-G)':  {'fidm': (-0.013, 0.018), 'fidp': (0.969, 0.030), 'spars': (0.560, 0.018), 'cons': (0.196, 0.118), 'ri': (0.637, 0.268)},
        },
        'Case 4': {
            'QGLIME (HSIC-L1)': {'fidm': (0.000, 0.000), 'fidp': (0.495, 0.494), 'spars': (0.625, 0.125), 'cons': (0.256, 0.163), 'ri': (0.280, 0.199)},
            'QGLIME (HSIC-G)':  {'fidm': (0.000, 0.000), 'fidp': (0.495, 0.494), 'spars': (0.638, 0.118), 'cons': (0.406, 0.098), 'ri': (0.229, 0.179)},
        }
    }

    for case_name, methods in table4.items():
        for method, metrics in methods.items():
            for metric, (mean, std) in metrics.items():
                rows.append({'case': case_name, 'method': method, 'metric': metric, 'mean': mean, 'std': std})

    return rows


def plot_accuracies(rows):
    # Compute a simple mean accuracy per (case, method) by averaging available accuracy metrics
    acc_metrics = set(['One@1', 'One@3', 'Both@2', 'Both@6', 'One@2', 'One@6', 'Both@5'])
    data = {}
    for r in rows:
        if r['metric'] in acc_metrics:
            key = (r['case'], r['method'])
            data.setdefault(key, []).append(r['mean'])

    cases = sorted({k[0] for k in data.keys()}, key=lambda s: int(s.split()[1]))
    methods = sorted({k[1] for k in data.keys()})

    # Prepare bar positions
    x = np.arange(len(cases))
    width = 0.8 / max(1, len(methods))

    fig, ax = plt.subplots(figsize=(30, 12))

    for i, method in enumerate(methods):
        means = []
        for case in cases:
            vals = data.get((case, method), [])
            means.append(np.nan if not vals else float(np.mean(vals)))
        ax.bar(x + i * width - (len(methods)-1)*width/2, means, width, label=method)

    ax.set_xticks(x)
    ax.set_xticklabels(cases)
    ax.set_ylabel('Mean Accuracy')
    ax.set_title('Case-wise Mean Accuracy (averaged across available accuracy metrics)')
    ax.legend()
    plt.tight_layout()
    out = OUTPUT_DIR / 'accuracies_casewise.png'
    fig.savefig(out, dpi=300, bbox_inches='tight')
    print('Saved:', out)
    plt.close(fig)


def plot_metrics(rows):
    metrics = ['fidm', 'fidp', 'spars', 'cons', 'ri']
    cases = ['Case 1', 'Case 2', 'Case 3', 'Case 4']
    methods = sorted({r['method'] for r in rows if r['metric'] in metrics})

    fig, axes = plt.subplots(len(metrics), 1, figsize=(30, 40), sharex=True)

    for ax, metric in zip(axes, metrics):
        for i, method in enumerate(methods):
            vals = []
            for case in cases:
                # find row
                found = [r for r in rows if r['case'] == case and r['method'] == method and r['metric'] == metric]
                if found:
                    vals.append(found[0]['mean'])
                else:
                    vals.append(np.nan)
            x = np.arange(len(cases)) + i * 0.2 - (len(methods)-1)*0.2/2
            ax.bar(x, vals, width=0.2, label=method)
        ax.set_ylabel(metric)
        ax.legend()

    axes[-1].set_xticks(np.arange(len(cases)))
    axes[-1].set_xticklabels(cases)
    plt.suptitle('Fidelity and other explainability metrics per case', y=0.92)
    plt.tight_layout(rect=[0,0,1,0.95])
    out = OUTPUT_DIR / 'metrics_casewise.png'
    fig.savefig(out, dpi=300, bbox_inches='tight')
    print('Saved:', out)
    plt.close(fig)


def main():
    rows = prepare_data()
    csv_path = OUTPUT_DIR / 'case_metrics.csv'
    write_csv(csv_path, rows)
    print('Wrote CSV:', csv_path)

    plot_accuracies(rows)
    plot_metrics(rows)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print('Error running script:', e)
        raise
