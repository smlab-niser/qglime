"""
Merge the per-GPU explanation slices produced by run_explain_tmux.sh.

Each slice directory holds records for a disjoint set of graphs. This script
concatenates them, checks that no graph was explained twice, re-runs the
aggregation over the union, and writes a combined directory plus figures.

Usage:
    python merge_explanations.py <model_dir> [--out_dir DIR]
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

from explain_real import aggregate, write_csv, write_summary_csv
from train_real import NumpyEncoder


def main() -> None:
    ap = argparse.ArgumentParser(description="Merge explanation slices")
    ap.add_argument("model_dir", help="Directory containing explanations_*_partN_* subdirs")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--pattern", default="explanations_*part*")
    args = ap.parse_args()

    model_dir = Path(args.model_dir)
    parts = sorted(p for p in model_dir.glob(args.pattern) if (p / "records.json").exists())
    if not parts:
        raise SystemExit(f"no slice directories matching {args.pattern!r} under {model_dir}")

    records: List[dict] = []
    seen: Dict[tuple, str] = {}
    for part in parts:
        rs = json.loads((part / "records.json").read_text())
        dupes = 0
        for r in rs:
            key = (r.get("graph"), r.get("level"), r.get("method"))
            if key in seen:
                dupes += 1
                continue
            seen[key] = part.name
            records.append(r)
        print(f"  {part.name}: {len(rs)} records" + (f" ({dupes} duplicates skipped)" if dupes else ""))

    out_dir = Path(args.out_dir or model_dir / "explanations_merged")
    out_dir.mkdir(parents=True, exist_ok=True)

    graphs = sorted({r["graph"] for r in records})
    failures = [r for r in records if "error" in r]
    print(f"\nmerged: {len(records)} records over {len(graphs)} graphs from {len(parts)} slices")
    if failures:
        print(f"  WARNING: {len(failures)} failed records (kept in records.json with their error)")

    summary = aggregate(records)
    (out_dir / "records.json").write_text(json.dumps(records, indent=2, cls=NumpyEncoder))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, cls=NumpyEncoder))
    write_csv(records, out_dir / "records.csv")
    write_summary_csv(summary, out_dir / "summary.csv")

    print(f"\nwrote {out_dir}")
    for level, methods in summary.items():
        print(f"\nLEVEL: {level}")
        for method, m in methods.items():
            auc = m.get("auc_mean")
            print(
                f"  {method:26s} n={m['n']:3d} "
                f"fid+ {m.get('fidelity_plus_mean', float('nan')):+.3f} "
                f"fid- {m.get('fidelity_minus_mean', float('nan')):+.3f} "
                f"sp {m.get('sparsity_mean', float('nan')):.3f} "
                f"auc {'n/a' if auc is None else f'{auc:.3f}'}"
            )
    print(f"\nNext: python plots_real.py --explanation_dir {out_dir} --model_dir {model_dir}")


if __name__ == "__main__":
    main()
