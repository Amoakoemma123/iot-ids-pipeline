#!/bin/bash
# P2 exact verification, TON-IoT, all detected flows: seed 0 of all four tree models first, then seeds 1-4. Resumable.
cd "/e/Research_Works/IDS_IOT_Research/Papers pipeline"
export NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=-1
echo "P2EXACT FULL START $(date)" >> logs/p2exact.log
for seed in 0 1 2 3 4; do
  for tag in rf_none gb_none rf_augment gb_augment; do
    ls experiments/paper2_adv_v2/results_exact/TON_IoT/$tag/seed${seed}_n*_feat.json 2>/dev/null | grep -qv n200_ && { echo "P2EXACT FULL $tag s$seed skip" >> logs/p2exact.log; continue; }
    ../ids_env/Scripts/python.exe -m experiments.paper2_adv_v2.exact_trees --dataset TON_IoT --tag $tag --seed $seed --n 0 --batch 2048 --split feat --out-suffix _feat >> logs/p2exact_ton_full.log 2>&1
    echo "P2EXACT FULL $tag s$seed exit $? $(date)" >> logs/p2exact.log
  done
done
echo "P2EXACT FULL DONE $(date)" >> logs/p2exact.log
