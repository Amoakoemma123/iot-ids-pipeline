# Paper 5: number script

The manuscript, supplement, figure and build scripts and review reports are not in this repository; this folder holds only the script that computes every number the paper reports and its inputs.

* `compute_values.py` computes every value from the result files in `experiments/paper5_xai/` (`results_guided/` for the
  field-ordered counterfactual hardening) and writes `values.json`. A few values (dataset sizes, the earlier-pipeline
  comparison) need the datasets or earlier results that are not in this repository; `values.json` holds all values as used.

## Reachable-set augmentation (RSA) rework, 2026-12-12

- `experiments/paper5_xai/run_p5_rsa.py` produces `results_guided/<dataset>/seed<s>/rsa.json` (RSA arms and ablations) and,
  with `--groot-only`, `groot.json` (GROOT robust forest baseline). TON-IoT seeds 42-46, UNSW-NB15 seeds 42-44.
- `papers/paper5/rsa/analyze_rsa.py` pairs them with the stored baselines (controls, A2PM, mech, mech2), applies the
  decision rule fixed before the runs, and writes `values_rsa.json` (committed), `decision.md` and LaTeX tables.

## Selection-rule study (2026-12): "Which evasions should a tree-based intrusion detector be trained on?"

Scripts (experiments/paper5_xai): `run_p5_which.py` (five selection rules, one round; `--restrict` for the
restricted attacker; `--model xgb`), `run_p5_compare.py` (greedy adversarial training, A2PM, GROOT, two rounds,
coverage-at-minimal-size ablation, leaf statistics), `run_p5_atg400.py` (greedy adversarial training with 400 donors),
`analyse_p5_which.py`, `analyse_p5_dose.py`, `prep_p5_which_ref.py`, `prep_nslkdd_named.py`, `fit_pipeline_ds.py`.
Results: `results_guided/<dataset>/seed<s>/which*.json`, `compare.json`, `compare_atg400.json`, and the summaries
`which_summary*.json`, `dose_summary*.json`.

Every number in the paper is produced by `papers/paper5/jcst/p5_values.py` (run it from that folder) and is listed in
`papers/paper5/jcst/values_p5.json`. A few dataset counts that need local data files not in this repository are
recorded in `data_facts.json`.
