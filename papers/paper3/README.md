# Paper 3: number script

The manuscript, supplement, figure and build scripts and review reports are not in this repository; this folder holds only the script that computes every number the paper reports and its inputs.

* `compute_values.py` computes every value from the result files in `experiments/paper3_continual/` (`results_v3/` and
  the final round `results_p3final/`) and writes `values.json`.

Run from the repository root: `python papers/paper3/compute_values.py`.
