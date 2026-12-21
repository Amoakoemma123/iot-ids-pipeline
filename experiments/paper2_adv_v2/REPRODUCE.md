# Paper 2: reproducing the results

"What Can an Attacker Actually Change? How Evaluation Choices Decide the Measured Robustness of Flow-Based Intrusion Detectors"

## Environment

Every result was computed with the versions in `requirements_paper2.txt`:
- Python 3.10.11 on Windows 11.
- An NVIDIA GTX 1650 (4 GB) with driver 610.60, used for the networks.

Retraining on another GPU, driver or TensorFlow version will not reproduce the networks bit for bit.

The scikit-learn version matters for the gradient-boosted trees. `HistGradientBoostingClassifier` stops early on an internal 10% validation split, so a different scikit-learn version can stop at a different iteration.

## Data

TON-IoT and UNSW-NB15 are read by the shared pipeline of this repository (`experiments/baseline/config.py`).
CIC-IDS2017 is first reduced to a deduplicated, class-capped file (seed 42, written once):

    python -m experiments.paper2_adv_v2.prep_cicids2017
    python -m experiments.paper2_adv_v2.fit_pipeline_cicids

The first writes `dataset3/cicids2017_p2.parquet`; the second fits the shared preprocessing (feature selection, min–max scaling, SMOTE) on it.
`test_cic_space.py` checks the CICFlowMeter action-to-feature map (`cic_space.py`) against a direct recomputation on synthetic flows with known packet lists.

## Saved models

All 295 trained models (TON-IoT 106, UNSW-NB15 114, CIC-IDS2017 75) are listed with their SHA-256 hashes in `MODELS_SHA256.txt`. The `.keras` files are the networks and the `.joblib` files are the trees. Together they take 1.6 GB, too much for this repository; they are available from the authors on request.

Every result file can be checked against the model it came from. `run_adv_r2.py` asserts that a loaded model reproduces the detected-flow set stored in the matching `results_v3` file.

## Run order

Run all commands from the repository root with `python -m experiments.paper2_adv_v2.<script> ...`. Every step skips work that has already finished, so an interrupted queue can simply be restarted. The queues that produced the results in this repository (in `queues/`; they were run from the pipeline folder and write their logs to `logs/`) are `queues/p2f32_gpu.sh` (networks and undefended models), `queues/p2f32_cpu.sh` (trees), `queues/p2f32_nottl.sh` (UNSW-NB15 without TTL features), started by `queues/p2f32_start.sh`, and `queues/p2exact_*.sh` (exact evaluation). They give the exact groups, tags, parts and seeds of every run.

**1. Train and evaluate (`run_adv_v3.py --dataset D --group G`)** writes `models_v3/` and `results_v3/`. Groups: `base`, `defend_nets`, `defend_trees`, `more_seeds`, `fr2_atcs`; on TON-IoT and UNSW-NB15 also `r2_nets`, `r2_trees`, `splits`; `r3_sweep` (TON-IoT) and `nottl` (UNSW-NB15).

**2. Further evaluation of the saved models (`run_adv_r2.py --dataset D --tags T --parts P`)** writes `results_r2/` without retraining:
- `union`, `fs`, `op`, `feas`, `roc` for every model; `sat` for the trees (`--seeds 0,1,2`);
- `opu` (undefended model under the threshold rule), `relax` (consistency-relaxed attack) for the undefended models;
- `bpa` for the networks (BPDA action-space PGD);
- `reply` (one destination reply per added packet; TON-IoT and UNSW-NB15).
Add `--nottl` for the detectors without TTL features. The feature-space part (`fs`) batches the sign-pattern search; each batch is re-checked against unbatched calls on a sample and falls back to them on any difference.

**3. Exact evaluation of the trees (`exact_trees.py`)** writes `results_exact/`: TON-IoT, all detected flows, five seeds, undefended and augmented RF and GBDT (`queues/p2exact_ton_full.sh`); UNSW-NB15, 200 detected flows of seed 0, undefended trees, any TTL (`queues/p2exact_unsw_gb*.sh`). Not run on CIC-IDS2017, where the feature map is not monotone in the actions.

**3b. Exact search-vs-hardening study (2026-12).** Further exact runs: TON-IoT, two rounds of augmentation (`rf_augment2`, `gb_augment2`, seeds 0-2, all detected flows); UNSW-NB15, the first 1,500 detected flows of the GBDT without hardening (seeds 0, 1), after one round (seed 0) and after two rounds (seeds 0, 1), every TTL 1-255. Command per run: `python -m experiments.paper2_adv_v2.exact_trees --dataset <ds> --tag <tag> --seed <s> --n <0|1500> --batch 2048 --split feat --out-suffix _feat`. A run can be split over processes with `--shard i --nshards k` (each writes `results_exact/<ds>/<tag>/shards/`) and merged with `python -m experiments.paper2_adv_v2.merge_exact_shards --dataset <ds> --tag <tag> --seed <s> --n 1500 --nshards k --out-suffix _feat`; a split run gives the same per-flow status as a single run. `ttl_sweep_union.py` recomputes the per-flow TTL sweep (1-255, no other action) for the same flows and writes `*_ttlsweep.json`, which the number script adds to the search union.

`tree_capacity.py` writes the tree sizes reported in the supplement (`results_r2/<dataset>/tree_capacity.json`).

**4. Tables, figures and checks** (`papers/paper2/`, from the repository root):
1. `compute_values.py` (reads `cic_data_values.json` and `cost_per_class.json`; `cic_data_values.py` and `cost_per_class.py` regenerate them from the data)
2. `make_figures.py`, `make_pipeline_figure.py`
3. `build.py`, then `build.py --supp`
4. `verify.py`

`verify.py` re-checks every quantitative statement in the text against the result files and the code. Its exit code is the number of failures. In this layout `compute_values.py` reproduces `values.json` byte for byte.
