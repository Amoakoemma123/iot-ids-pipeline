# Paper 7: number script, original result files and re-runs of published code

The manuscript, supplement, figure and build scripts and review reports are not in this repository; this folder holds only the script that computes every number the paper reports and its inputs.

* `compute_values.py` copies the values of Papers 1-6 (`papers/paper1..6/values.json`) as `PX:key` and computes the
  `P7:` values, mostly from the original (version-1) result files in `original_v1/experiments/`. The external audit
  (Section 5.3), the literature-audit coding files (Section 5.4) and the review-outcome table are not released; for
  those keys (`P7:ext_*`, `P7:lit_*`, `P7:rev_*`) the script keeps the released values in `values.json`.
* `original_v1/`: the original result files. The original model files are not included; their sizes and SHA-256 are in
  `original_v1/experiments/baseline/results/models/model_file_sizes.json`.
* `benchmark/partB/`: the re-runs of three published code releases (Section 5.5): protocol, run log, interventions,
  per-run results and `analysis_partB.py`.
* `checks/ids_checks.py`: the check library of Section 6 (plain arrays, no dependency on this pipeline);
  `checks/reproduce_headline.py` reproduces the evidence for F4, F5, F7 and F17 in seconds on a CPU.

Run from this folder: `python compute_values.py`.
