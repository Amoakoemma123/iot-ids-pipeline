# Paper 6: number script

The manuscript, supplement, figure and build scripts and review reports are not in this repository; this folder holds only the script that computes every number the paper reports and its inputs.

* `compute_values.py` computes every value from the result files in `experiments/paper6_multimodal/` (`results_v4/`,
  `results_p6gb/` = GBDTs re-evaluated at their best validation iteration, `results_v2/` and `results_v3/` = input-scaling
  comparison) and from the Paper 1 random forests in `experiments/baseline/results_v2/`; writes `values.json`.
* `data_stats.json` (dataset statistics) and `rfecv_scores.json` (cross-validated RFECV scores of the Paper 1
  pre-processing pipelines, which are not in the repository) are inputs it reads.

Experiment code: `experiments/paper6_multimodal/run_p6_v2.py`, `run_p6_gb_rollback.py`, `bench_latency.py`.
