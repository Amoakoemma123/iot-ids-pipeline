# IREAP IoT IDS — Papers Pipeline, version 2 (corrected pipeline and revised experiments)

This is version 2 of the code-and-results archive for the IoT intrusion-detection paper series by
E. K. Amoako et al. It supersedes version 1 (2026-08-07), whose UNSW-NB15 results were affected by a
data-pipeline error described below. Version 1 is archived on Zenodo:
https://doi.org/10.5281/zenodo.21844113

## What changed since version 1

* **Data pipeline (`src/data/loader.py`).** The UNSW-NB15 row index `id` was used as a feature and,
  because every row was unique, it also disabled duplicate removal. Version 2 drops identifier columns,
  removes duplicates after all column drops, fits every cleaning statistic on the training split only,
  and removes validation/test records identical to a training record. TON-IoT data are unchanged.
* **Paper 5 (explainability)** — `experiments/paper5_xai/run_xai_v3.py`, `leakage_decomposition*.py`,
  `feature_space_copies.py`; results in `experiments/paper5_xai/results_v3/` (and `results_v2/` for global
  SHAP and the port check).
  Final-round analyses (paired decomposition intervals, LIME configuration sensitivity, monotone counterfactuals,
  paired hardening with per-record outcomes) are in `run_xai_final.py` and `twin_mask.py`; results in `results_final/`.
* **Paper 4 (federated learning)** — rebuilt in `experiments/paper4_federated/run_fl_v2.py`: validation-based
  round selection, client partitions redrawn per repetition, tuned baselines, matched centralised and
  local-only references, group normalisation, record-level DP-SGD with an RDP accountant, natural
  device-level partitions (TON-IoT by destination host, redrawn per repetition; N-BaIoT one client per device),
  per-site evaluation on each site's own traffic, local fine-tuning, FedLC, and batch normalisation with federated
  re-estimation of its statistics. Results in `experiments/paper4_federated/results_v2/<dataset>/<experiment>/seed<r>.json`
  (superseded runs kept in `_bn_superseded/`, `_superseded_r2/` and `_stale/` for transparency). N-BaIoT is prepared by
  `experiments/paper4_federated/prepare_nbaiot.py` (3% sample per device–class file, seed 42; counts in `dataset4/`).
  Final-round diagnostics (blocked per-site split, label-prior correction, DP-SGD with SGD-momentum and a larger batch)
  are in `experiments/paper4_federated/run_p4final.py`, results in `results_p4final/<dataset>/<experiment>/seed<r>.json`.
  **Version 3 (2026-12)**: `run_p4v3.py` (leak-free federated protocol: client-side feature selection and scaling,
  vector-disjoint evaluation sets, blocked per-site splits in capture order; site partitions, label-matched controls,
  Dirichlet partitions; FedAvg, FedProx, FedAdam, SCAFFOLD, FedLC, FedBN, Ditto, fine-tuning; joint tuning on separate
  repetitions; partial participation; DP-SGD; MLP, permuted-feature and tree references), `analyze_p4v3.py`
  (pre-declared primary family H1-H4, Holm correction, TOST equivalence; writes the macros and tables),
  `figures_p4v3.py`, `deploy_p4v3.py` (CPU latency, memory, communication), `edge/profile_edge.py` (Edge-IIoTset host
  structure) and the queue `p4v3_queue.sh`. Every run record is in `results_v3/<dataset>/<variant>/<experiment>/seed<r>.json`
  with `summary.json` from the analysis; the cached arrays in `results_v3/_data/` are not included (only their JSON
  descriptions), so the runs rebuild them from the original datasets.
* **Paper 3 (class-incremental learning)** — `experiments/paper3_continual/run_cl_v2.py` (replaces the
  version-1 `experiments/continual_learning/`): benign traffic in every task, pre-processing fitted on Task 0
  only, fine-tuning, joint retraining, online EWC, LwF, A-GEM and experience replay, five seeds and four random
  task orders, random-forest reference. Metrics in `analyze_cl_v2.py`. Results in
  `experiments/paper3_continual/results_v3/<dataset>/<group>/<strategy>_o<order>_s<seed>.json` (groups: tune, main,
  orders, oracle, rf, and on TON-IoT factorial and benignbuf; `tuned.json` holds the selected EWC/LwF weights,
  `tuned_pre_ext.json` the selection before the LwF grid was extended). `results_v2/` keeps the earlier
  configuration (min–max inputs, shorter budget) that the factorial group reconstructs; `results_v3/<dataset>/budget/`
  holds ER-2000 with the full training budget. The final review round is in `results_p3final/<dataset>/<group>/`
  (corrected A-GEM `agemfix`, replay-weighting ablation `replayabl`, random forest on the replay memory `rfmem`,
  range-share diagnostic `rangeshare`; queue `experiments/paper3_continual/p3final_queue.sh`). The script that
  computes the paper's numbers is `papers/paper3/compute_values.py`.
* **Papers 1, 2, 6 and 7** — Paper 1: `experiments/baseline/run_p1_v2.py`, `run_p1_final.py`, `bench_p1_final.py`;
  Paper 2: `experiments/paper2_adv_v2/` (see its `REPRODUCE.md`); Paper 6: `experiments/paper6_multimodal/run_p6_v2.py`,
  `run_p6_gb_rollback.py`; Paper 7: `papers/paper7/` (original version-1 result files, the check library and the
  re-runs of published code in `benchmark/partB/`). The folders `experiments/ablation`, `adversarial_robustness`,
  `continual_learning`, `paper7_integrated` and `transfer_attack` hold version-1 code, kept for reference.

## Repository scope

This repository holds the experiment code, the result files and, for each paper, the script that computes every
number the paper reports (`papers/paper<k>/compute_values.py`, output `values.json`, plus the small JSON files it
reads). Manuscripts, supplements, figure and document build scripts, internal review reports and the coding files of
the Paper 7 literature audit are not published here (author decision, 2026-12-11).

## Commit hashes changed on 2026-12-11

On 2026-12-11 the manuscript texts were removed from the whole history of this repository, which changed the hash of
every commit after `2a1c16a`. Code and result files are unchanged. A paper that cites one of the old hashes refers to
the commit in the second column. The tags `commit-3c8c3b3` and `commit-243b1e6` point to the new commits for the two
hashes cited in papers under review.

| Commit cited before 2026-12-11 | New commit (same code and results) | Commit message |
|---|---|---|
| `ce87e5d` | `ce87e5d` | IREAP IoT IDS pipeline, version 2 (corrected data pipeline; Paper 4 and Paper 5 experiment |
| `748d7e9` | `748d7e9` | Paper 4 round 5: N-BaIoT device partition, redrawn TON host partition, own-traffic site ev |
| `08673aa` | `08673aa` | Paper 4 round 6: N-BaIoT float32 dedup and cross-split guard (BASHLITE tcp/udp dropped), t |
| `9dcc063` | `9dcc063` | Paper 5 round 3: LIME ranked by contribution w*(x-mu)/sigma (local_c, deletion_c with exac |
| `efe0d32` | `efe0d32` | Paper 3 v2: class-incremental learning code (run_cl_v2, analyze_cl_v2) and results (result |
| `2a1c16a` | `2a1c16a` | Paper 4 final round: blocked per-site split, label-prior correction and DP-SGD optimiser/b |
| `b6b0a13` | `b6b0a13` | Paper 5 final round: decomposition CIs, LIME sensitivity, monotone counterfactuals, paired |
| `a730a67` | `e67de12` | Paper 5 manuscript scripts: placeholder text, compute_values, values.json, filled text and |
| `3c05adc` | `9c5b9f4` | Paper 5: Supplementary Material (detail moved from the main text for the 12,000-word cap), |
| `56e7c4a` | `3bac289` | Paper 3 final round: corrected A-GEM, replay-weighting ablation (ER-2000-pool), RF on the  |
| `708e452` | `3273eb8` | Paper 3 pre-submission revision: RF vs both replay variants, RF detection-level check, RF/ |
| `6b9e8b6` | `f848d5b` | Paper 5 (ESWA): transfer test of the hardened RFs - greedy score-guided and partial-move s |
| `5a23c8a` | `d9058f1` | Paper 5 (ESWA): manuscript scripts and values with the transfer test (Table 6) |
| `4d9059b` | `fb8305d` | Paper 2 (JISA): realistic-threat-model adversarial evaluation - run_adv_v3/run_adv_r2, res |
| `b1d31d6` | `61aa3fa` | Paper 6 (Internet of Things): final code and results - run_p6_v2, GBDT rollback (results_p |
| `79c4113` | `f14b2d7` | Paper 1 (Computer Networks): final code and results - run_p1_v2, run_p1_final (GBDT rollba |
| `473a0d9` | `d25e2b3` | Paper 6 (Internet of Things): final-review-2 runs - symmetric network grid for early/late  |
| `3c8c3b3` | `02411c0` | Paper 1: data-split replicates (results_p1final/*_split1-5), resplit text and checks; per- |
| `68a74ce` | `aa12a9b` | Paper 2 (JISA): final-review-2 runs - corner-start AT-threat (models not tracked), destina |
| `03dbad0` | `7368ae4` | Paper 2: model SHA-256 list regenerated (220 models incl. corner-start AT-threat) |
| `24078a9` | `cd01240` | Papers 1, 2, 6: added figures (P1 Figs 2-4, P2 Fig 4 ROC, P6 Figs 2-3) and their scripts;  |
| `e592ce8` | `7c60232` | Paper 7 (IJIS): manuscript scripts, check library, headline reproduction script, original  |
| `243b1e6` | `518f078` | Paper 3: recall at a fixed benign FPR (run_p3_fixed_fpr.py, results_p3fpr summaries and ru |
| `02a07b8` | `8a0686a` | Paper 5 (JISA): field-ordered counterfactual hardening code and results |
| `59c430c` | `6264b1a` | Paper 5 (JISA): mech2 controls (filled exactly-k, exhaustive-attack adversarial training,  |
| `0d36fb2` | `3eadc41` | Paper 2 (Computer Communications): CIC-IDS2017 third dataset (prep, CICFlowMeter action ma |
| `2caae67` | `21bdae3` | Paper 2: novelty-forward framing; packet-level check on CIC-IDS2017 (code, results, Sectio |
| `1535d66` | `a0b6c92` | Paper 3 and Paper 5 rework code (runs pending) |
| `e64a7e0` | `a22ea3b` | Paper 7 (EMSE): literature audit (Sec 5.4) and re-runs of published code (Sec 5.5) |
| `8da1224` | `06e025e` | Paper 7 (EMSE): comparison table with earlier correction studies (Table 7); landscape wide |
| `479aab5` | `1c5240d` | Remove manuscript, supplement and highlights texts (papers 1-7); add Paper 7 figures and m |

## Not included

The datasets are not redistributed; obtain them from their providers and place them as configured in
`experiments/baseline/config.py`:
* TON_IoT network data — N. Moustafa, UNSW Canberra (`dataset/train_test_network.csv`)
* UNSW-NB15 training set — N. Moustafa and J. Slay (`dataset2/UNSW_NB15.csv`)
* CICIDS2017 — Canadian Institute for Cybersecurity
* N-BaIoT — Y. Meidan et al., UCI Machine Learning Repository dataset 442 (extract to `dataset4/raw/<device>/`)

Trained model files (`*.pkl`, `*.h5`) and run logs are not included; every result can be regenerated.

## Environment

Python 3.10, TensorFlow 2.10, scikit-learn, SHAP 0.49, LIME, dp_accounting, imbalanced-learn.
Experiments were run on a laptop (Intel i5-10200H, 16 GB RAM, NVIDIA GTX 1650 4 GB).

## Reproducing

From the archive root:

    python -m experiments.baseline.run_experiment --dataset UNSW_NB15        # corrected baseline + pipeline.pkl
    python -m experiments.paper5_xai.run_xai_v3 --dataset all                # Paper 5
    python -m experiments.paper4_federated.run_fl_v2 --dataset TON_IoT --group core --seeds 0,1,2,3,4   # Paper 4
    python -m experiments.paper4_federated.prepare_nbaiot                                           # N-BaIoT sample
    python -m experiments.paper4_federated.run_fl_v2 --dataset N_BaIoT --group device --seeds 0,1,2,3,4
    python -m experiments.paper4_federated.run_p4v3 --dataset TON_IoT --group tune --seeds 0  # Paper 4 v3 (then main, models, partial, dp ...; order in p4v3_queue.sh)
    python -m experiments.paper4_federated.analyze_p4v3                                             # H1-H4, tables
    python -m experiments.paper3_continual.run_cl_v2 --dataset TON_IoT --group tune     # Paper 3 (then main, orders, oracle, rf)

See the docstrings of each script for the experiment groups.

## License

CC BY 4.0 (as version 1).

## Licence

Code: MIT (`LICENSE`). Result files: CC BY 4.0 (`LICENSE-RESULTS.md`). The datasets are not included and stay under their providers' terms.
