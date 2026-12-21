# Paper 2: number script

The manuscript, supplement, figure and build scripts and review reports are not in this repository; this folder holds only the script that computes every number the paper reports and its inputs.

* `compute_values.py` computes every value from the result files in `experiments/paper2_adv_v2/` (`results_v3/`,
  `results_r2/`, `results_exact/`) and writes `values.json` and `asr.json`; `ablsum.py` is a helper it imports.
* `cic_data_values.json` (CIC-IDS2017 dataset counts), `cost_per_class.json` (size and duration of the evaded flows) and
  `packet_validation.json` (packet-level check on CIC-IDS2017) are inputs it reads.

Run from the repository root: `python papers/paper2/compute_values.py`.

* `jcs/jcs_values.py` computes every number of the short exact-evaluation paper (search vs exact attack success before
  and after adversarial augmentation of tree ensembles) from `results_exact/` and `results_v3/` and writes
  `jcs/values_jcs.json`. Run: `python papers/paper2/jcs/jcs_values.py`.

How the experiments were run and the SHA-256 hashes of the 295 trained models: `experiments/paper2_adv_v2/REPRODUCE.md`
and `MODELS_SHA256.txt`. The models (1.6 GB) are available from the authors on request.
