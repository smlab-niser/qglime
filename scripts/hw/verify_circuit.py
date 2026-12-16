"""
Prove the Qiskit EQGC circuit IS the trained model, before spending QPU time.

For each published model and a sample of its own test graphs, compare:
  * the Hamming-weight distribution (the only thing the readout consumes),
  * the resulting logit,
  * sigmoid(logit) and the predicted label.
The model computes in complex64 (float32), the statevector simulation in
complex128, so exact agreement is not expected; what must hold is that the
differences sit at the float32 noise floor and never change a prediction.

Writes results/verify_circuit.json for reporting.
"""
import json, sys
from pathlib import Path
import numpy as np
import torch

SCRIPTS = Path(__file__).resolve().parent.parent
for p in (SCRIPTS / "node", SCRIPTS / "hw"):
    sys.path.insert(0, str(p))
from eqgc_qiskit import load_published_model, build_circuit, _aggregate_ratios  # noqa: E402
import data as node_data                                                        # noqa: E402
from qiskit_aer import AerSimulator                                             # noqa: E402

dev = torch.device("cpu")
MODELS = {
    "case1_hub": SCRIPTS / "node/final_results/node/xeqgc_20260104_232922_seed49_case1_1_random/20260104_232922/case_1_1/eqgc_model_case_1_1.pt",
    "case2_twohub": SCRIPTS / "node/final_results/node/xeqgc_20260105_004735_seed49_case1_2_random/20260105_004735/case_1_2/eqgc_model_case_1_2.pt",
    "case3_bridge": SCRIPTS / "edge/results_case_2_edge/xeqgc_20260104_220405_seed49_case2_edge/metrics/eqgc_model_case_2_edge_20260104_220405_seed49.pt",
}


def graphs_for(kind):
    if kind == "case1_hub":
        return [node_data.create_wheel_graph(n, device=dev)[0] for n in (5, 9, 12, 13) for _ in range(2)]
    if kind == "case2_twohub":
        return [node_data.create_two_connected_wheel_graph(a, b, device=dev, randomize_hubs=False)[0]
                for a, b in ((5, 5), (5, 8), (8, 5))]
    import importlib.util
    spec = importlib.util.spec_from_file_location("edge_data", SCRIPTS / "edge" / "data.py")
    ed = importlib.util.module_from_spec(spec); spec.loader.exec_module(ed)
    _, te, _, _ = ed.gen_stratified_data(train_node_counts=[6], test_node_counts=[9, 11, 12],
                                         samples_per_config=2, seed=49, verbose=False)
    return te


def main():
    sim = AerSimulator(method="statevector")
    report = {}
    for kind, path in MODELS.items():
        model, extra = load_published_model(path, dev)
        rows = []
        for g in graphs_for(kind):
            n = int(g.x.size(0))
            qc = build_circuit(model, g.edge_index, n, measure=False)
            qc.save_statevector()
            sv = np.asarray(sim.run(qc).result().get_statevector())
            probs = np.abs(sv) ** 2
            w_circ = np.zeros(n + 1)
            for idx, p in enumerate(probs):
                w_circ[bin(idx).count("1")] += p
            with torch.no_grad():
                w_torch = model.quantum_circuit(g.to(dev)).detach().cpu().numpy()
                w_torch_bins = np.zeros(n + 1)
                for idx, p in enumerate(w_torch):
                    w_torch_bins[bin(idx).count("1")] += float(p)
                logit_torch = float(model(g, sample_in_eval=False).squeeze())
            logit_circ = float(_aggregate_ratios(model, torch.tensor(w_circ, dtype=torch.float32), n))
            rows.append({
                "n_qubits": n,
                "max_abs_diff_weight_hist": float(np.abs(w_circ - w_torch_bins).max()),
                "logit_circuit": logit_circ, "logit_model": logit_torch,
                "abs_diff_logit": abs(logit_circ - logit_torch),
                "prob_circuit": float(torch.sigmoid(torch.tensor(logit_circ))),
                "prob_model": float(torch.sigmoid(torch.tensor(logit_torch))),
                "label_agrees": (logit_circ > 0) == (logit_torch > 0),
            })
        report[kind] = {
            "model_path": str(path), "architecture": {k: extra[k] for k in
                ("n_layers", "qb_per_node", "mlp_hidden_dim", "mlp_n_outputs")},
            "init_u3": bool(extra.get("init_u3", False)),
            "n_graphs": len(rows),
            "qubits": sorted({r["n_qubits"] for r in rows}),
            "max_abs_diff_weight_hist": max(r["max_abs_diff_weight_hist"] for r in rows),
            "max_abs_diff_logit": max(r["abs_diff_logit"] for r in rows),
            "max_abs_diff_prob": max(abs(r["prob_circuit"] - r["prob_model"]) for r in rows),
            "all_labels_agree": all(r["label_agrees"] for r in rows),
            "per_graph": rows,
        }
        r = report[kind]
        print(f"{kind:14s} qubits {r['qubits']} n={r['n_graphs']:2d} | "
              f"max|d hist| {r['max_abs_diff_weight_hist']:.2e} | max|d logit| {r['max_abs_diff_logit']:.2e} | "
              f"max|d prob| {r['max_abs_diff_prob']:.2e} | labels agree: {r['all_labels_agree']}")
    out = Path("results"); out.mkdir(exist_ok=True)
    (out / "verify_circuit.json").write_text(json.dumps(report, indent=2))
    print("saved results/verify_circuit.json")


if __name__ == "__main__":
    main()
