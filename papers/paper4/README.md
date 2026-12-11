# Paper 4: number script

The manuscript, supplement, figure and build scripts and review reports are not in this repository; this folder holds only the script that computes every number the paper reports and its inputs.

* `compute_values.py` computes every value from the result files in `experiments/paper4_federated/` (`results_v2/`,
  `results_p4final/`) and writes `values.json`. It imports the pipeline code in `src/`, so run it with the repository
  root on the Python path. `values.json` holds all values as used.
