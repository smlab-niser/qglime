"""
One table across the four cases: accuracy against query cost.

An explainer's accuracy means little without the budget that bought it, so every
method is reported with the number of model queries it used. The budgets are
matched by construction in run_baselines_cases.py:

    QGraphLIME            B*m   = 5000 queries
    KernelSHAP-matched    B*m   = the same budget, for a like-for-like comparison
    KernelSHAP-cheap      m     = StGraphLIME's budget
    StGraphLIME           m     = 200
    Occlusion             a*T
    Random/Degree/Betweenness   0 -- structural floors that a hub task must beat

Reads only the saved per-graph output; safe to run while cases are still going.

Usage:
    python summarise_baselines.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parent / "results"
CASES = ["case1", "case2", "case3", "case4"]
LABEL = {"case1": "1 (hub node)", "case2": "2 (two hubs)",
         "case3": "3 (bridge edge)", "case4": "4 (chord edge)"}


def case_rows(case, tag=""):
    fp = RES / f"baselines_{case}{('_' + tag) if tag else ''}.json"
    if not fp.exists():
        return None, None
    d = json.loads(fp.read_text())
    out = {}
    for meth in d["graphs"][0]["metrics"]:
        auc = [g["metrics"][meth].get("auc") for g in d["graphs"]]
        auc = [x for x in auc if x is not None]
        # gt_metrics() calls this "top1_in_gt", not "one_at_1"
        o1 = [g["metrics"][meth].get("top1_in_gt") for g in d["graphs"]]
        o1 = [x for x in o1 if x is not None]
        pk = [g["metrics"][meth].get("precision@k") for g in d["graphs"]]
        pk = [x for x in pk if x is not None]
        hw = [g.get("gradient_cost", {}).get(meth, {}).get("hw_equivalent_circuits")
              for g in d["graphs"]]
        hw = [x for x in hw if x is not None]
        out[meth] = {
            "hw_circuits": int(np.mean(hw)) if hw else None,
            "auc": float(np.mean(auc)) if auc else float("nan"),
            "auc_sd": float(np.std(auc)) if auc else float("nan"),
            "one1": float(np.mean(o1)) if o1 else float("nan"),
            "prec_at_k": float(np.mean(pk)) if pk else float("nan"),
            "queries": d["graphs"][0]["queries"][meth],
            "sec": float(np.mean([g["seconds"][meth] for g in d["graphs"]])),
        }
    return out, len(d["graphs"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="", help="read baselines_<case>_<tag>.json")
    args = ap.parse_args()
    data, ns = {}, {}
    for c in CASES:
        r, n = case_rows(c, args.tag)
        if r:
            data[c], ns[c] = r, n
    if not data:
        print("no baseline results yet"); return

    methods = []
    for c in data:
        for m in data[c]:
            if m not in methods:
                methods.append(m)

    L = ["# Baselines at matched query budgets", "",
         "Ground-truth AUC (mean ± sd over explained graphs) with the model queries each "
         "method spent. Queries, not seconds, are the portable cost: on a QPU each query is "
         "a circuit execution.", "",
         "For the gradient methods a simulated query is **not** one circuit: there is no "
         "backward pass on a QPU, so each partial derivative needs a parameter-shift pair and "
         "one step costs ~2|E| executions. The 'circuits on HW' column gives that number; for "
         "every other method it equals the query count.", "",
         "Cases: " + ", ".join(f"{LABEL[c]} — n={ns[c]}" for c in data), ""]

    hdr = ["method", "queries"] + [f"case {c[-1]} AUC" for c in data]
    L += ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for m in methods:
        q = next((data[c][m]["queries"] for c in data if m in data[c]), "")
        cells = []
        for c in data:
            if m in data[c]:
                r = data[c][m]
                cells.append(f"{r['auc']:.3f} ± {r['auc_sd']:.3f}")
            else:
                cells.append("—")
        L.append("| " + " | ".join([m, f"{q:,}"] + cells) + " |")

    L += ["", "## Accuracy per query", "",
          "The comparison that matters for the complexity discussion: whether the extra "
          "budget buys anything.", ""]
    for c in data:
        rows = sorted(data[c].items(), key=lambda kv: -kv[1]["auc"])
        L += [f"**Case {c[-1]} ({LABEL[c]})**", "",
              "| method | queries | circuits on HW | GT-AUC | top-1 in GT | precision@\\|T\\| |",
              "|---|---|---|---|---|---|"]
        for m, r in rows:
            hwc = f"{r['hw_circuits']:,}" if r.get("hw_circuits") else f"{r['queries']:,}"
            L.append(f"| {m} | {r['queries']:,} | {hwc} | {r['auc']:.3f} ± {r['auc_sd']:.3f} | "
                     f"{r['one1']:.2f} | {r['prec_at_k']:.2f} |")
        L.append("")
        free = [(m, r) for m, r in rows if r["queries"] == 0]
        best_free = max((r["auc"] for _, r in free), default=float("nan"))
        qg = [(m, r) for m, r in rows if m.startswith("QGLIME")]
        best_qg = max((r["auc"] for _, r in qg), default=float("nan"))
        if free and qg:
            L += [f"_Best query-free floor {best_free:.3f}; best QGraphLIME {best_qg:.3f} "
                  f"at {qg[0][1]['queries']:,} queries._", ""]

    out = RES / f"baselines_summary{('_' + args.tag) if args.tag else ''}.md"
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
