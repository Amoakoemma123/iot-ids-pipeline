# Paper 3: number script

The manuscript, supplement, figure and build scripts and review reports are not in this repository; this folder holds only the script that computes every number the paper reports and its inputs.

* `compute_values.py` computes every value from the result files in `experiments/paper3_continual/` (`results_v3/`,
  the final round `results_p3final/`, recall at a fixed benign FPR in `results_p3fpr/`, and the rework runs in
  `results_p3final/<dataset>/strongcl/` summarised in `results_p3final/strongcl_summary.json`) and writes `values.json`.

Run from the repository root: `python papers/paper3/compute_values.py`.

Rework runs (DER++, nearest-mean and weight-aligning read-outs of ER-2000, multilayer perceptron):
`python -m experiments.paper3_continual.run_p3_strongcl --dataset D --group tune_derpp|derpp|ermods|mlp`, then
`python -m experiments.paper3_continual.analyze_p3_strongcl`. The per-record score files (`*.npz`, 80 MB) that the
summary reads for recall at a fixed benign FPR are not in the repository and are available from the author on request.
