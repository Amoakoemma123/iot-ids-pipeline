#!/bin/bash
# Paper 2 FULL RERUN after the float32 fix: tree defences, tree evaluation, then exact tree evaluation (CPU).
# Resumable. Markers in logs/p2f32_queue.log; end "P2F32 CPU DONE".
export OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=-1 P2_SEARCH_ROWS=150000
cd "/e/Research_Works/IDS_IOT_Research/Papers pipeline" || exit 1
PY="/e/Research_Works/IDS_IOT_Research/ids_env/Scripts/python.exe"
L=logs/p2f32_queue.log; M=experiments.paper2_adv_v2
run() {
  local lab=$1 lf=$2; shift 2
  for att in 1 2 3; do
    $PY -m "$@" >> logs/$lf 2>&1; rc=$?
    echo "P2F32 $lab attempt $att exit $rc $(date)" >> $L
    [ $rc -eq 0 ] && return 0; sleep 120
  done
  return 1
}
until grep -q "P2F32 smoke ok\|P2F32 SMOKE FAILED" $L 2>/dev/null; do sleep 60; done
grep -q "P2F32 SMOKE FAILED" $L && exit 1
echo "P2F32 CPU START $(date)" >> $L
for DS in TON_IoT UNSW_NB15 CICIDS2017_P2; do
  run "$DS v3 defend_trees" p2f32_trees_$DS.log $M.run_adv_v3 --dataset $DS --group defend_trees
  [ $DS != CICIDS2017_P2 ] && run "$DS v3 r2_trees" p2f32_trees_$DS.log $M.run_adv_v3 --dataset $DS --group r2_trees
  until grep -q "P2F32 BASE DONE $DS" $L 2>/dev/null; do sleep 120; done
  T="rf_none gb_none rf_augment gb_augment"; [ $DS != CICIDS2017_P2 ] && T="$T rf_augment_nobytes gb_augment_nobytes"
  for tag in $T; do
    run "$DS r2 $tag" p2f32_r2trees_$DS.log $M.run_adv_r2 --dataset $DS --tags $tag --seeds 0,1,2 --parts union,fs,op,feas,sat,roc
  done
  for tag in rf_none gb_none; do
    run "$DS r2 $tag opu,relax" p2f32_r2trees_$DS.log $M.run_adv_r2 --dataset $DS --tags $tag --parts opu,relax
  done
  if [ $DS != CICIDS2017_P2 ]; then
    for tag in rf_none gb_none rf_augment gb_augment; do run "$DS reply $tag" p2f32_r2trees_$DS.log $M.run_adv_r2 --dataset $DS --tags $tag --parts reply; done
  fi
  if [ $DS = UNSW_NB15 ]; then
    for tag in rf_none gb_none; do run "$DS nottl r2 $tag" p2f32_r2trees_$DS.log $M.run_adv_r2 --dataset $DS --nottl --tags $tag --seeds 0,1,2 --parts union,fs,op; done
  fi
  echo "P2F32 CPU DATASET DONE $DS $(date)" >> $L
done
# exact tree evaluation (TON-IoT all seeds/tags; UNSW-NB15 seed 0, 200 flows, then the free-TTL extension)
for seed in 0 1 2 3 4; do
  for tag in rf_none gb_none rf_augment gb_augment; do
    run "exact TON $tag s$seed" p2f32_exact.log $M.exact_trees --dataset TON_IoT --tag $tag --seed $seed --n 0 --batch 2048 --split feat --out-suffix _feat
  done
done
for tag in rf_none gb_none; do
  run "exact UNSW $tag s0" p2f32_exact.log $M.exact_trees --dataset UNSW_NB15 --tag $tag --seed 0 --n 200 --batch 512 --split feat --out-suffix _feat
done
run "exact UNSW gb_none free-TTL" p2f32_exact.log $M.exact_trees --dataset UNSW_NB15 --tag gb_none --seed 0 --n 200 --batch 512 --split feat --out-suffix _feat --reuse
echo "P2F32 CPU DONE $(date)" >> $L
