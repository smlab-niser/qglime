"""
Pick explainer regularisation strengths from a VALIDATION sweep.

Conservative protocol: lambda is chosen to maximise the *baseline*
(StGraphLIME) ground-truth ROC-AUC on validation graphs, and the same value is
then used for QGraphLIME. The baseline, not our method, gets the benefit of
tuning. HSIC-L1 and StGraphLIME (L1) share the L1 surrogate; HSIC-Group and
StGraphLIME (Group) share the group surrogate.

Criterion per lambda: mean over validation graphs and both levels (node, edge)
of the ground-truth AUC. Ties go to the larger lambda (sparser explanation).

Input : <sweep_root>/lam_<l1>_<group>/slices/*/records.json
Output: <sweep_root>/selected_lambdas.json

Usage:
    python select_lambdas.py results/bz14arom_eqgc_s46/lambda_sweep
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def main(root: Path) -> None:
    table = {"l1": defaultdict(list), "group": defaultdict(list)}
    for d in sorted(root.glob("lam_*")):
        _, l1, grp = d.name.split("_")
        for rf in d.glob("slices/*/records.json"):
            for r in json.loads(rf.read_text()):
                if "error" in r or r.get("auc") is None:
                    continue
                if r["method"] == "StGraphLIME (L1)":
                    table["l1"][float(l1)].append(float(r["auc"]))
                elif r["method"] == "StGraphLIME (Group)":
                    table["group"][float(grp)].append(float(r["auc"]))

    out = {"criterion": "mean validation GT ROC-AUC of the StGraphLIME baseline (node+edge)",
           "sweep": {}, "selected": {}}
    for fam, rows in table.items():
        if not rows:
            raise SystemExit(f"no records for {fam} under {root}")
        stats = {lam: (float(np.mean(v)), len(v)) for lam, v in rows.items()}
        out["sweep"][fam] = {f"{lam:g}": {"auc_mean": m, "n": n} for lam, (m, n) in sorted(stats.items())}
        best = max(stats, key=lambda lam: (round(stats[lam][0], 6), lam))
        out["selected"][fam] = best
        print(f"{fam:5s}: " + "  ".join(f"{lam:g}->{m:.3f}" for lam, (m, _) in sorted(stats.items()))
              + f"   => {best:g}")
    (root / "selected_lambdas.json").write_text(json.dumps(out, indent=2))
    print(f"saved {root / 'selected_lambdas.json'}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
