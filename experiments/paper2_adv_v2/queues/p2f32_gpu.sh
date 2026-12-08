#!/bin/bash
# Paper 2 FULL RERUN after the float32 fix (2026-11-26; see STATUS.md). Networks + base models, all three datasets.
# Resumable: finished runs/parts are skipped, so after a reboot just start p2f32_start.sh again.
# Markers in logs/p2f32_queue.log; end "P2F32 GPU DONE". Trees: p2f32_cpu.sh (parallel).
export OMP_NUM_THREADS=4 P2_SEARCH_ROWS=150000
cd "/e/Research_Works/IDS_IOT_Research/Papers pipeline" || exit 1
PY="/e/Research_Works/IDS_IOT_Research/ids_env/Scripts/python.exe"
L=logs/p2f32_queue.log; M=experiments.paper2_adv_v2
run() {  # run <label> <logfile> <args...> : up to 3 attempts
  local lab=$1 lf=$2; shift 2
  for att in 1 2 3; do
    $PY -m "$@" >> logs/$lf 2>&1; rc=$?
    echo "P2F32 $lab attempt $att exit $rc $(date)" >> $L
    [ $rc -eq 0 ] && return 0; sleep 120
  done
  return 1
}
echo "P2F32 GPU START $(date)" >> $L
if ! grep -q "P2F32 smoke ok" $L; then
  $PY -m $M.run_adv_v3 --dataset TON_IoT --group base --smoke >> logs/p2f32_smoke.log 2>&1 \
    && $PY -m $M.run_adv_v3 --dataset CICIDS2017_P2 --group base --smoke >> logs/p2f32_smoke.log 2>&1
  if [ $? -ne 0 ]; then echo "P2F32 SMOKE FAILED $(date)" >> $L; exit 1; fi
  echo "P2F32 smoke ok $(date)" >> $L
fi
for DS in TON_IoT UNSW_NB15 CICIDS2017_P2; do
  run "$DS v3 base" p2f32_v3_$DS.log $M.run_adv_v3 --dataset $DS --group base
  grep -q "P2F32 BASE DONE $DS" $L || echo "P2F32 BASE DONE $DS $(date)" >> $L
  G="defend_nets more_seeds fr2_atcs"
  [ $DS != CICIDS2017_P2 ] && G="$G r2_nets splits"
  [ $DS = TON_IoT ] && G="$G r3_sweep"
  [ $DS = UNSW_NB15 ] && G="$G nottl"
  for g in $G; do run "$DS v3 $g" p2f32_v3_$DS.log $M.run_adv_v3 --dataset $DS --group $g; done
  grep -q "P2F32 NETS TRAINED $DS" $L || echo "P2F32 NETS TRAINED $DS $(date)" >> $L
  for tag in cnn_none mlp_none cnn_at_threat cnn_at_threat_cs cnn_clean_loop cnn_at_all cnn_ccat cnn_trades mlp_at_threat; do
    run "$DS r2 $tag" p2f32_r2_$DS.log $M.run_adv_r2 --dataset $DS --tags $tag --parts union,fs,op,feas,opu,bpa,roc
  done
  if [ $DS != CICIDS2017_P2 ]; then
    run "$DS r2 cnn_at_all_bpda" p2f32_r2_$DS.log $M.run_adv_r2 --dataset $DS --tags cnn_at_all_bpda --parts union,fs,op,feas,bpa
    for tag in cnn_at_all_e0.02 cnn_at_all_e0.1 cnn_at_threat_b0.25 cnn_at_threat_b1.0; do
      run "$DS r2 $tag" p2f32_r2_$DS.log $M.run_adv_r2 --dataset $DS --tags $tag --seeds 0 --parts union,fs,op,feas
    done
    [ $DS = TON_IoT ] && run "$DS r2 cnn_at_all_e0.1 s1-4" p2f32_r2_$DS.log $M.run_adv_r2 --dataset $DS --tags cnn_at_all_e0.1 --seeds 1,2,3,4 --parts union,op,feas,bpa
    for tag in cnn_none mlp_none cnn_at_threat cnn_at_threat_cs; do
      run "$DS reply $tag" p2f32_r2_$DS.log $M.run_adv_r2 --dataset $DS --tags $tag --parts reply
    done
  fi
  if [ $DS = UNSW_NB15 ]; then
    for tag in cnn_none mlp_none; do run "$DS nottl r2 $tag" p2f32_r2_$DS.log $M.run_adv_r2 --dataset $DS --nottl --tags $tag --parts union,fs,op; done
  fi
  for tag in cnn_none mlp_none; do
    CUDA_VISIBLE_DEVICES=-1 run "$DS relax $tag" p2f32_r2_$DS.log $M.run_adv_r2 --dataset $DS --tags $tag --parts relax
  done
  echo "P2F32 GPU DATASET DONE $DS $(date)" >> $L
done
echo "P2F32 GPU DONE $(date)" >> $L
