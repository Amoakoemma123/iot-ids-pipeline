# Paper 5: number script

The manuscript, supplement, figure and build scripts and review reports are not in this repository; this folder holds only the script that computes every number the paper reports and its inputs.

* `compute_values.py` computes every value from the result files in `experiments/paper5_xai/` (`results_guided/` for the
  field-ordered counterfactual hardening) and writes `values.json`. A few values (dataset sizes, the earlier-pipeline
  comparison) need the datasets or earlier results that are not in this repository; `values.json` holds all values as used.
