# Paper 1: number script

The manuscript, supplement, figure and build scripts and review reports are not in this repository; this folder holds only the script that computes every number the paper reports and its inputs.

* `compute_values.py` computes every value and the accuracy-size points (`points.json`) from the result files in
  `experiments/baseline/` (`results_v2/` and the final round `results_p1final/`, including `latency.json`) and writes `values.json`.

Run from the repository root: `python papers/paper1/compute_values.py`.

Experiments (from the repository root): `python -m experiments.baseline.run_p1_v2 --dataset D --group trees|nets|ports`,
then `python -m experiments.baseline.run_p1_final --dataset D --group G` (gb_rollback, gb_ports, nets_val0, trees_val,
gb_capped, small_trees, gb_extval) and `python -m experiments.baseline.bench_p1_final --dataset D --lgbm-proxy` on an
otherwise idle machine. The trained models (about 4.8 GB) are not in the repository.
