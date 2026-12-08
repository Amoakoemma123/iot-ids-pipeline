#!/bin/bash
# Catch-up 2026-12-02: the CPU queue ran 'UNSW nottl r2 rf/gb' before the GPU queue's v3 'nottl' group had trained the
# no-TTL models / written attack_set_nottl.json, so both failed. The GPU queue's own cnn/mlp nottl r2 runs are fine.
# Waits for "P2F32 NETS TRAINED UNSW_NB15", then reruns the two tree runs. End marker "P2F32 NOTTL TREES DONE".
export OMP_NUM_THREADS=4 P2_SEARCH_ROWS=150000
cd "/e/Research_Works/IDS_IOT_Research/Papers pipeline" || exit 1
PY="/e/Research_Works/IDS_IOT_Research/ids_env/Scripts/python.exe"
L=logs/p2f32_queue.log; M=experiments.paper2_adv_v2
run() { local lab=$1 lf=$2; shift 2
  for att in 1 2 3; do CUDA_VISIBLE_DEVICES=-1 $PY -m "$@" >> logs/$lf 2>&1; rc=$?
    echo "P2F32 $lab attempt $att exit $rc $(date)" >> $L; [ $rc -eq 0 ] && return 0; sleep 120; done; return 1; }
until grep -q "P2F32 NETS TRAINED UNSW_NB15" $L 2>/dev/null; do sleep 300; done
for tag in rf_none gb_none; do run "UNSW_NB15 nottl r2 $tag (catch-up)" p2f32_r2trees_UNSW_NB15.log $M.run_adv_r2 --dataset UNSW_NB15 --nottl --tags $tag --seeds 0,1,2 --parts union,fs,op; done
echo "P2F32 NOTTL TREES DONE $(date)" >> $L
