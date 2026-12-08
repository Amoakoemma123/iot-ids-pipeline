#!/bin/bash
# 2026-12-04 (user request): once the GPU queue is finished, run the exact tree evaluation (last block of p2f32_cpu.sh,
# TON/UNSW only, independent of CIC) in parallel with the CPU queue. Trees run on the CPU only.
# v2 (13:30): the CPU queue walks the exact block FORWARD; this helper walks it BACKWARD and stops when it reaches an
# item the CPU queue has finished or is running ("met"). Same commands/output files; markers "P2F32 HELPER ...".
# After "P2F32 HELPER EXACT DONE (met ...)", every exact item has been run once; the CPU queue's remaining items are
# repeats and the queue can be stopped once values are computed.
export OMP_NUM_THREADS=3 NUMBA_NUM_THREADS=3 CUDA_VISIBLE_DEVICES=-1
cd "/e/Research_Works/IDS_IOT_Research/Papers pipeline" || exit 1
PY="/e/Research_Works/IDS_IOT_Research/ids_env/Scripts/python.exe"
L=logs/p2f32_queue.log; M=experiments.paper2_adv_v2
# items in the CPU queue's order: label|args
ITEMS=()
for seed in 0 1 2 3 4; do for tag in rf_none gb_none rf_augment gb_augment; do
  ITEMS+=("exact TON $tag s$seed|--dataset TON_IoT --tag $tag --seed $seed --n 0 --batch 2048 --split feat --out-suffix _feat")
done; done
for tag in rf_none gb_none; do
  ITEMS+=("exact UNSW $tag s0|--dataset UNSW_NB15 --tag $tag --seed 0 --n 200 --batch 512 --split feat --out-suffix _feat")
done
ITEMS+=("exact UNSW gb_none free-TTL|--dataset UNSW_NB15 --tag gb_none --seed 0 --n 200 --batch 512 --split feat --out-suffix _feat --reuse")

queue_has() {  # CPU queue finished this item, or is running it now
  local lab=$1 args=$2
  grep -q "^P2F32 $lab attempt [0-9] exit 0" $L && return 0
  powershell -NoProfile -c "if (Get-CimInstance Win32_Process -Filter \"name like 'python%'\" | ? { \$_.CommandLine -like '*exact_trees $args' }) { exit 0 } else { exit 1 }"
}
until grep -q "P2F32 GPU DONE" $L 2>/dev/null; do sleep 300; done
echo "P2F32 HELPER START $(date)" >> $L
for ((i=${#ITEMS[@]}-1; i>=0; i--)); do
  lab=${ITEMS[$i]%%|*}; args=${ITEMS[$i]#*|}
  if queue_has "$lab" "$args"; then echo "P2F32 HELPER EXACT DONE (met CPU queue at $lab) $(date)" >> $L; exit 0; fi
  for att in 1 2 3; do
    $PY -m $M.exact_trees $args >> logs/p2f32_exact_helper.log 2>&1; rc=$?
    echo "P2F32 HELPER $lab attempt $att exit $rc $(date)" >> $L
    [ $rc -eq 0 ] && break; sleep 120
  done
done
echo "P2F32 HELPER EXACT DONE (all items) $(date)" >> $L
