"""Print the run_baselines_cases.py command that reruns ONLY 'Q-LIME (ensemble)' with the exact
config of an existing run (same model, graphs, perturbation, removal count, shots, seed)."""
import json, sys, shlex
from pathlib import Path
R = Path(__file__).resolve().parent.parent / "baselines" / "results"
src_prefix, new_prefix, qgnn, case, seed, device = sys.argv[1:7]
c = json.loads((R / f"baselines_{case}_{src_prefix}{qgnn}_s{seed}.json").read_text())["config"]
args = ["--case", case, "--device", device, "--n-graphs", str(c["n_graphs"]),
        "--surrogates", str(c["surrogates"]), "--perturbations", str(c["perturbations"]),
        "--shots", str(c["shots"]), "--seed", str(c["seed"]), "--qgnn", c["qgnn"],
        "--graph-seed", str(c["graph_seed"]), "--mp-j", str(c["mp_j"]),
        "--model-seed", str(c.get("model_seed", 49)), "--tag", f"{new_prefix}{qgnn}_s{seed}",
        "--only", "Q-LIME (ensemble)"]
if c.get("perturbation"): args += ["--perturbation", c["perturbation"]]
if c.get("exact"): args.append("--exact")
if c.get("uniform_hp"): args.append("--uniform-hp")
if c.get("num_remove") is not None: args += ["--num-remove", str(c["num_remove"])]
if c.get("output_temperature", 1.0) != 1.0: args += ["--output-temperature", str(c["output_temperature"])]
if c.get("qg_group_lam") is not None: args += ["--qg-group-lam", str(c["qg_group_lam"])]
print("python run_baselines_cases.py " + " ".join(shlex.quote(x) for x in args))
