# Part B: as-released reproduction log

Protocol: ../PROTOCOL.md. Candidates are tried in audit order (P1..P9). A release qualifies if, run as released, it
reproduces its own paper's headline within 2 points. Only the edits needed to make the code run on current libraries
are allowed; each one is listed. Selection on the test file and other audited behaviour is left exactly as released.

Data: official UNSW-NB15 partition files (175,341 / 82,332 records; training file byte-identical to the series copy).
AOC-IDS and SSF ship their own preprocessed copy (UNSW_pre_data/UNSWTrain.csv, UNSWTest.csv); git blob SHA
efc952de... / d384cb1e... are identical in both repos and in the local download (2026-12-09).

Environments (partB/envs): releaseA, releaseB = TF 2.10 / Keras 2.10 (ids_env packages via .pth; + category_encoders
2.8.1, tabulate for B); releaseC = torch 1.13.1+cpu (the repo's pinned version), also used for SSF (same requirements.txt).

| Audit id | Release | Paper headline (source) | Status |
|---|---|---|---|
| candidate 1 | - | - | skipped: input files not in the repository |
| Release A | <owner> @<commit> | acc > 98%, false-alarm rate 1.8% (abstract) | run 2026-12-09: NOT REPRODUCED (below) |
| candidate 3 | - | - | skipped: notebooks chain hard-coded intermediate files from the four raw CSVs |
| P4 Zhang 2024 (AOC-IDS, INFOCOM) | xinchen930 @41bfd75 | acc 89.19, P 90.65, R 89.70, F1 90.14 (Table I, mean of 5 rounds, no SD) | running |
| P5 Dlamini 2021 (DGM, NCA) | Gci04 @c46288e | repo results/performance_GAN_5validations.txt (RF weighted-F1 0.750 +/- 0.003) | running |
| P6 Zhang 2025 (SSF, INFOCOM) | xinchen930 @3f0678d | acc 90.27, P 89.06, R 93.89, F1 91.40 (Table I, arXiv v1 = v4, mean of 5 rounds) | running |

## P2 Release A: compatibility edits
1. data.py: `//` comments -> `#` (a Python syntax error as released).
2. model.py: `from keras.layers.normalization import BatchNormalization` -> `from keras.layers import BatchNormalization`.
3. stage2.py, stage1.py: monitor `val_acc` -> `val_accuracy` (TF 2.x metric name; otherwise no checkpoint is saved).
Order run: stage1.py (pre-training stage), then stage2.py (sequence model). GPU, one run.

## P2 Release A: result as released (2026-12-09)
- Stage 1 (SSAE + DNN, checkpoint on test accuracy): best test accuracy 0.887; test confusion normal row [[28906 8094] ...] -> false-alarm rate 21.9%.
- Stage 2 (sequence model, the paper's model; checkpoint on test accuracy):
  test confusion [[21848 14740] [189 45143]] (81,920 windowed records), accuracy 0.82, macro-F1 0.80,
  false-alarm rate 14740/36588 = 40.3%, attack recall 0.996.
- Paper: accuracy > 98%, false-alarm 1.8%. Gap ~16 points -> does not reproduce; not carried into the intervention step.

## P5 Dlamini 2021: compatibility edits
1. utils/preprocessing.py: removed unused `pandas_profiling` import (package retired; never called).
2. test.py: re-indented the SMOTE loop (mis-indented by one space as released -> IndentationError).
Runs on CPU (CUDA_VISIBLE_DEVICES=-1).

First attempt, exactly as released (train = official TESTING file, test = official TRAINING file, `preprocessing.py:15-16`):
train.py exit 0, then test.py crashed: `RandomUnderSampler(sampling_strategy={Generic:20000, Exploits:20000})`
(`utils.py:55`) asks for 20,000 Generic but the loaded training file has 18,871 -> ValueError. Logs kept in
runs/releaseB_asis/asis_swapped_attempt/.
Evidence that the authors ran the opposite roles: the supports in the repo's own results/orig.txt (45,332 attack
test records: Generic 18871, Exploits 11132, Fuzzers 6062, DoS 4089, Reconnaissance 3496, Analysis 677, Backdoor 583,
Shellcode 378, Worms 44) are exactly the attack records of the official TESTING file.
3. utils/preprocessing.py:15-16: file roles swapped back (train = training file, test = testing file), the one change
   that makes the release consistent with its own reported results. Reported as a deviation: the released code does not
   produce the released results as shipped.
Second attempt with edits 1-3: launched 2026-12-09.

## P4 AOC-IDS: result as released (CPU, OMP_NUM_THREADS=4, seeds 5009-5013, 2026-12-09)
Per-seed accuracy 86.64, 90.07, 89.97, 89.72, 90.10. Mean (SD): accuracy 89.30 (1.49), attack F1 89.77 (1.94),
macro-F1 89.25 (1.47), benign FPR 6.57 (3.60). Paper: accuracy 89.19, F1 90.14 -> REPRODUCED (|diff| 0.11 / 0.37).
Summary: runs/releaseC_asis/run.log.summary.json (interventions/parse_online.py).

## P6 SSF: result as released (CPU, OMP_NUM_THREADS=3, seeds 5011-5015, 2026-12-09)
After the stream, mean (SD): accuracy 89.94 (0.20), attack F1 91.27 (0.13), macro-F1 89.70 (0.24),
benign FPR 16.81 (1.81). Paper: accuracy 90.27, F1 91.40 -> REPRODUCED (|diff| 0.33 / 0.13).
Initial model before the stream: accuracy 81.7-81.9 on the test file.

## GPU note
torch 1.13.1+cu117 installed in envs/torch_gpu (user approved 2026-12-09). On the GTX 1650 AOC-IDS ran at
13 epochs/min vs ~30 on CPU (batch 128, small AE, 25% GPU utilisation), so the GPU chain was stopped after
~1 min and all AOC-IDS/SSF runs stay on CPU; the CPU as-released runs are the paired controls (same device, seeds).

## P5 DGM: third attempt
test.py (roles fixed) then failed at `utils.py:98` `DataFrame.append` (removed in pandas 2).
4. utils/utils.py:98: `tempdf = tempdf.append(to_append)` -> `tempdf = pd.concat([tempdf, to_append])` (same result).
The authors' committed results/*.txt were copied to runs/releaseB_asis/results_authors/ and removed from results/
(test.py appends to them). Relaunched 2026-12-09 09:54.

## Intervention runs, AOC-IDS (runs/aoc_cpu, chain.sh, CPU)
Variants dedup, dropttl, prep, all (= dropttl + dedup + prep). Data from interventions/make_variants.py
(variants/aoc/variants.json). Edits on top of the release in every variant: `input_dim = x_train.shape[1]`
(the release hard-codes 196). prep/all: MinMaxScaler fitted on the first `SplitData.transform` call (training
file) and reused for the test file (`utils.py:48`; released code refits on the test file).
Intervention 4 (select on validation) does not apply: no test-based selection or early stopping (audit: A).

## P4 / P6: compatibility edits
None. Run with the README command lines, CPU. SSF has no requirements of its own beyond AOC-IDS's, so it uses envs/releaseC.

Setting note (P6, as designed by the authors, not an edit): the online stream is the unused 80% of the training file
followed by the whole test file (`ssf.py:163`, 140,273 + 82,332 = 222,605 records). Test records are pseudo-labelled
(and ~1% given true labels) during the stream and used to update the model; the reported score is over test records
that were not given true labels, scored with the pseudo-labels assigned in the stream (`ssf.py:360-369`). The
initial-model score (before the stream) is also printed: seed 5011 acc 0.819, F1 0.858, benign FPR 14446/37000 = 39.0%.
P4 likewise evaluates after an online pass over the training remainder; its test file is scored once at the end
(`online_training.py:174`).

## Intervention results (filled as runs finish; compare.py = two-level seed+record bootstrap, 10k reps)
Tree baseline (intervention 5, interventions/tree_baseline.py; XGBoost hist on GPU, grid depth {4,6,8,10} x
trees {200,500} x lr {0.05,0.1}, chosen on a stratified 20% validation slice of the training file; seeds 0-4):
- AOC data as released (196 feats, 175,341/82,332): acc 87.03 (0.12), F1 89.30, macro-F1 86.43, FPR 26.67 (0.22).
  vs AOC-IDS as released: acc -2.26 [-3.06, -1.00], macro-F1 -2.82 [-3.61, -1.58], FPR +20.09 [17.45, 23.18].
  (Seeds paired by index only: the tree seeds are not the release's seeds.)
- AOC data, all fixes (193 feats, 101,267/52,827): acc 81.92 (0.14), F1 79.19, macro-F1 81.60, FPR 25.81 (0.25).

AOC-IDS intervention 1 (dedup + cross-split removal), CPU, seeds 5009-5013, finished 14:39:
acc 66.16 (2.75), F1 68.04, macro-F1 66.02 (2.86), FPR 52.84 (4.29).
vs as released: acc -23.14 [-24.99, -21.48], macro-F1 -23.23 [-25.18, -21.48], FPR +46.27 [40.64, 52.14]; 5/5 seeds.
Data check: train 175,341 -> 101,269 (normal 56,000 -> 51,890; attack 119,341 -> 49,379); test 82,332 -> 52,829
(normal 37,000 -> 33,832; attack 45,332 -> 18,997); 229 feature vectors carry both labels in the released training
file (kept, one row per label). Note: the test set itself changes under intervention 1 (class mix 55% -> 36% attack),
so accuracy moves partly through the base rate; FPR and macro-F1 are less sensitive to that.

## P5 DGM: result as released (edits 1-4; CPU; 2026-12-09)
results/performance_DGM_5validations.txt (5 repeats of the GAN-balanced comparison, one trained cGAN):
RandomForest weighted-F1 0.766 +- 0.001 (authors 0.750 +- 0.003, +1.7 pts) -> REPRODUCED (headline = RF, the
paper's best classifier). DecisionTree 0.742 (authors 0.731, +1.0); MLP 0.674 (0.677, -0.2); SVC 0.636 (0.576, +6.0).
Macro-F1 over the 9 attack classes: RF 0.463 (authors' file 0.421). interventions/parse_dgm.py; *.compare.json.
test.py then crashed in the SMOTE comparisons: `utils.py:40` hard-codes NSL-KDD classes
(`label_mapping["probe"]`, "r2l", "u2r") -> KeyError on UNSW-NB15. The released code cannot produce the authors'
committed SMOTE/ADASYN/BorderlineSMOTE/SMOTEENN result files. Not needed for the headline; not fixed.

## P5 DGM interventions (interventions/dgm_partb.py; runs/dgm; GPU chain)
Driver re-uses the release's modules and repeats train.py preprocessing + the DGM branch of compare_classifiers
for the headline classifier only (RF), with 5 real seeds (cGAN retrained per seed; numpy + TF seeded).
Not applicable: intervention 3 (row-wise unit norm needs no fit; RobustScaler and the constant-feature drop are
fitted on training data only), intervention 4 (no selection on test). Outcome: weighted-F1 (headline) and macro-F1
over the 9 attack categories; benign FPR is undefined (Normal is removed from the task by the release).
GAN on GPU (GTX 1650): 3.4 it/s vs 1.37 on CPU.
Tree (intervention 5) seed 0: tuned XGBoost (selected from RF/ExtraTrees/XGBoost grid on a 20% validation slice of
the training attacks), weighted-F1 0.753, macro-F1 0.437.

### 2026-12-09 21:05 — DGM dedup: RUS cap fix
dgm_partb.py dedup s0–s3 failed: after dedup the training file has 4,180 Generic rows, below the released fixed 20,000-row RandomUnderSampler target. Deviation: cap = min(20000, class count) (a no-op cap when the class is already smaller; unchanged for asis/dropttl where counts exceed 20,000). dedup s0–s4 are re-run by runs/dgm/chain2.sh after the main chain prints ALLDONE.

### 2026-12-09 21:10 — AOC-IDS (Release C in paper) interventions, 5 seeds each, vs as released (acc 89.30, mF1 89.25, FPR 6.57)
| Variant | acc | macro-F1 | FPR | Δacc [95% CI] | ΔFPR [95% CI] | seeds same sign |
|---|---|---|---|---|---|---|
| 1 dedup + test∩train removed | 66.16 (2.75) | 66.02 | 52.84 (4.29) | −23.14 [−24.99, −21.48] | +46.27 [40.64, 52.14] | 5/5 |
| 2 drop TTL fields | 85.79 (1.58) | 85.67 | 11.34 (7.12) | −3.51 [−4.31, −2.82] | +4.77 [1.56, 7.83] | 5/5 (FPR 4/5) |
| 3 scaler fit on train only | 89.09 (2.07) | 89.07 | 3.75 (2.39) | −0.21 [−0.76, 0.29] | −2.82 [−3.82, −1.68] | 3/5 (FPR 5/5) |
| all (2+1+3) | 61.87 (5.62) | 61.33 | 59.45 (8.84) | −27.43 [−31.77, −23.69] | +52.88 [45.22, 61.34] | 5/5 |
Intervention 4 n/a (no model selection on test in the release).
Intervention 5 on all-fixes data: tuned XGBoost (5 seeds) acc 81.92, mF1 81.60, FPR 25.81 vs AOC-IDS all 61.87/61.33/59.45 → tree − AOC: Δacc +20.05 [15.68, 24.51], ΔFPR −33.64 [−40.61, −26.85], 5/5. (On the data as released AOC-IDS beat the tree by 2.26 acc points.)

### 2026-12-09 21:15 — SSF (after-stream) dedup, 5 seeds, vs as released (acc 89.94, mF1 89.70, FPR 16.81)
dedup: acc 82.66 (1.58), F1 78.85, mF1 82.07, FPR 21.35 (3.89); Δacc −7.28 [−8.48, −6.06], ΔmF1 −7.64 [−8.71, −6.53], ΔFPR +4.54 [1.20, 8.34]; 5/5 seeds.
DGM as released, 5 retrained-GAN seeds: weighted-F1 0.7652–0.7663 (all ≈0.766), macro-F1 ≈0.46.
SSF dropttl: acc 86.10 (2.15), F1 88.07, mF1 85.64, FPR 22.16 (8.96); Δacc −3.85 [−5.85, −2.37] 5/5, ΔmF1 −4.06 [−6.43, −2.32], ΔFPR +5.35 [−1.93, 13.35] 4/5 (FPR change not resolved).
DGM dropttl s0–s3: weighted-F1 0.761, 0.762, 0.763, 0.763.
DGM dropttl s4: 0.7627 → dropttl 5 seeds ≈0.762 (asis ≈0.766).
DGM all s0–s3: weighted-F1 0.6965, 0.6961, 0.6949, 0.6950 (rows after: 107,330 train / 53,825 test; attacks 55,477 / 20,519).

### 2026-12-10 — machine restart 06:00 (Windows restart, event 1074)
Killed SSF `all` (seeds 5011-5013 done, 5014 mid-stream; partial log kept as runs/ssf_cpu/all/run_killed_by_reboot_2026-12-10.log).
Full rerun of SSF `all` (5 seeds) launched 12:12 via runs/ssf_cpu/chain_all_rerun.sh. P3/P5 queues relaunched (stale locks removed); P3 again waits for Part B.

### 2026-12-10 — SSF prep (scaler fitted on training data only), 5 seeds, vs as released
acc 90.20 (1.06), F1 91.43, mF1 89.98, FPR 15.54 (3.57); Δacc +0.25 [−0.67, 1.04], ΔmF1 +0.28 [−0.70, 1.12], ΔFPR −1.27 [−3.83, 1.34]; 3/5 seeds. No detectable effect.

### 2026-12-10 — DGM summary (interventions/compare_dgm.py: seed + record bootstrap from saved predictions, 10k reps; results/dgm/*.json)
Control = as released (5 seeds): weighted-F1 76.55 (0.06), macro-F1 46.33 (0.20).
| Variant | wF1 | mF1 | ΔwF1 [95% CI] | ΔmF1 [95% CI] | seeds |
|---|---|---|---|---|---|
| 1 dedup + test∩train removed | 70.51 | 46.81 | −6.04 [−6.51, −5.55] | +0.48 [−0.99, 1.93] | 5/5 |
| 2 drop TTL | 76.24 | 44.26 | −0.31 [−0.64, 0.02] | −2.07 [−3.23, −0.83] | 5/5 |
| all (2+1) | 69.55 | 44.13 | −7.00 [−7.48, −6.53] | −2.21 [−3.41, −0.92] | 5/5 |
| 5 tree, data as released | 75.43 | 44.12 | −1.12 [−1.47, −0.77] | −2.21 [−3.58, −0.78] | 5/5 |
Dedup changes the test set (45,332 -> 20,535 attack records; Generic drops most), so the weighted-F1 fall is partly class mix; macro-F1 is unchanged.
tree_all (tree on the all-fixes data) added 2026-12-10: driver variant `tree_all` (diff vs dgm_partb_before_treeall.py = 3 condition lines), runs/dgm/chain3.sh.
