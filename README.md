# QGraphLIME: Uncertainty-Aware Explanations for Quantum Graph Neural Networks

QGraphLIME is a model-agnostic, post-hoc explainer for quantum graph neural networks
(QGNNs). It fits an ensemble of HSIC-Lasso surrogates on perturbed graphs and reports,
for every node or edge, an importance score together with its uncertainty
(top-k inclusion probability, interquartile range, flip probability).

Haribandhu Jena, Jyotirmaya Shivottam, Subhankar Mishra
School of Computer Sciences, NISER, An OCC of Homi Bhabha National Institute

Paper: [arXiv:2510.05683](https://arxiv.org/abs/2510.05683).

## Setup

```bash
conda env create -f conda-environment.yml
conda activate qgxai
```

The message-passing QGNN experiments also need
[mp-qgnns](https://github.com/SnehalRaj/mp-qgnns) (Raj et al., arXiv:2606.26873),
installed with `pip install -e`. A CUDA GPU is recommended.

## Layout

| Folder | Contents |
|---|---|
| `scripts/node` | Node-level cases (single hub, dual hub) on the EQGC |
| `scripts/edge`, `scripts/edge/chord` | Edge-level cases (bridge, chord) |
| `scripts/baselines` | Baseline explainers: KernelSHAP, Q-LIME, GNNExplainer, Saliency, Integrated Gradients, StGraphLIME |
| `scripts/real` | QM9 and other molecular or feature datasets, MP-QGNN |
| `scripts/hw` | IBM quantum hardware runs |
| `scripts/complexity` | Runtime, circuit-count and ensemble-size measurements |
| `scripts/uncertainty` | Sources of variability in the ensemble |
| `scripts/values` | Recomputes the reported metrics from saved runs |
| `final_results`, `scripts/**/*.pt`, `*.model` | Trained models and datasets used in the paper |

## Running

Run each script from its own folder; `--help` lists the options.

```bash
cd scripts/node && python run_eqgc.py --case both            # train and explain, node level
cd scripts/edge && python run_eqgc_edge.py                   # bridge
cd scripts/edge/chord && python run_eqgc_edge_chord.py       # chord
cd scripts/baselines && python run_baselines_cases.py --case case1
```

Some analysis scripts in `scripts/values` read saved run outputs, which are not stored
in this repository; generate them with the scripts above first.
QM9 and other downloaded datasets are not included.

For hardware runs, set your own IBM Quantum token in the `IBMQ_TOKEN` environment
variable.

## Citation

```bibtex
@article{jena2025qgraphlime,
  title   = {QGraphLIME - Explaining Quantum Graph Neural Networks},
  author  = {Jena, Haribandhu and Shivottam, Jyotirmaya and Mishra, Subhankar},
  journal = {arXiv preprint arXiv:2510.05683},
  year    = {2025}
}
```

## License

MIT, see [LICENSE](LICENSE).
