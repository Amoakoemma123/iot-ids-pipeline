#!/bin/bash
# Paper 4 v3 rework queue (2026-12-13). Code: experiments/paper4_federated/run_p4v3.py; plan Revision_v2/Paper4/REWORK_V3_PLAN.md.
# Waits for the ngids GPU queue ("SWQ RERUN DONE" in ngids/results/P1/logs/p1_swap_queue.log), then:
#   tuning (seeds 100,101) + finalize per dataset -> stats -> main (seeds 0-9) -> secondary groups -> DP (CPU).
# Every run is resumable (results_v3/<ds>/<variant>/<exp>/seed<r>.json skipped when present).
# Launch:  nohup bash logs/p4v3_queue.sh > /dev/null 2>&1 &     Markers in logs/p4v3_queue.log: "P4Q START", "P4Q DONE".
cd "<pipeline>"
PY=../ids_env/Scripts/python.exe; L=logs/p4v3_queue.log; M=experiments.paper4_federated.run_p4v3
export TF_CUDNN_USE_AUTOTUNE=0
mkdir logs/p4v3.lock 2>/dev/null || { echo "P4Q already running $(date)" >> $L; exit 0; }
trap 'rmdir logs/p4v3.lock' EXIT
SWQ="<other-queue-log>"
echo "P4Q WAITING for SWQ RERUN DONE $(date)" >> $L
until grep -q "SWQ RERUN DONE" "$SWQ" 2>/dev/null; do sleep 300; done
echo "P4Q START $(date)" >> $L
run() {   # run <tag> <args...>; up to 2 retries (finished runs are cached, so a retry only fills in what is missing)
  local tag=$1; shift; local e=1 t
  for t in 1 2 3; do
    $PY -m $M "$@" >> logs/p4v3_$tag.log 2>&1; e=$?
    echo "P4Q $tag [$*] try $t exit $e $(date)" >> $L
    [ $e = 0 ] && break; sleep 30
  done
}
TON="--dataset TON_IoT --variant blocked"; NB="--dataset N_BaIoT --variant blocked"; UN="--dataset UNSW_NB15 --variant random"; ED="--dataset Edge_IIoT --variant blocked"
# 1. tuning (FedAvg/FedBN/SCAFFOLD 9 configs; Amendments 2+3, 2026-12-15: FedAdam 12, FedProx/Ditto 18, FedLC 24)
run tune_TON  $TON --group tune --seeds 100,101;  run fin_TON $TON --group finalize
run tune_NB   $NB  --group tune --seeds 100,101;  run fin_NB  $NB  --group finalize
run tune_UN   $UN  --group tune --seeds 100,101;  run fin_UN  $UN  --group finalize
run tune_ED   $ED  --group tune --seeds 100,101;  run fin_ED  $ED  --group finalize
# 2. partition statistics
run stats_TON $TON --group stats --seeds 0-2; run stats_NB $NB --group stats --seeds 0-2; run stats_UN $UN --group stats --seeds 0-2; run stats_ED $ED --group stats --seeds 0-2
# 3. main comparison, 10 repetitions (primary family)
run main_TON $TON --group main --seeds 0-9
run main_NB  $NB  --group main --seeds 0-9
run main_UN  $UN  --group main --seeds 0-9
run main_ED  $ED  --group main --seeds 0-9
# 4. secondary
run src_TON    $TON --group src --seeds 0-9
run models_TON $TON --group models --seeds 0-4; run models_NB $NB --group models --seeds 0-4; run models_UN $UN --group models --seeds 0-4; run models_ED $ED --group models --seeds 0-4
run bn_TON $TON --group bn --seeds 0-4; run bn_NB $NB --group bn --seeds 0-4
run a01_TON $TON --group alpha01 --seeds 0-4; run a01_NB $NB --group alpha01 --seeds 0-4; run a01_ED $ED --group alpha01 --seeds 0-9
run partial_TON $TON --group partial --seeds 0-4
for v in random blocked_noports; do cp -n experiments/paper4_federated/results_v3/TON_IoT/blocked/tuned.json experiments/paper4_federated/results_v3/TON_IoT/$v/ 2>/dev/null || { mkdir -p experiments/paper4_federated/results_v3/TON_IoT/$v; cp experiments/paper4_federated/results_v3/TON_IoT/blocked/tuned.json experiments/paper4_federated/results_v3/TON_IoT/$v/; }
  run own_TON_$v --dataset TON_IoT --variant $v --group own --seeds 0-4; done
for v in random blocked_g0 blocked_g0.1 blocked_g0.2; do mkdir -p experiments/paper4_federated/results_v3/N_BaIoT/$v; cp experiments/paper4_federated/results_v3/N_BaIoT/blocked/tuned.json experiments/paper4_federated/results_v3/N_BaIoT/$v/
  run own_NB_$v --dataset N_BaIoT --variant $v --group own --seeds 0-4; done
mkdir -p experiments/paper4_federated/results_v3/Edge_IIoT/random; cp experiments/paper4_federated/results_v3/Edge_IIoT/blocked/tuned.json experiments/paper4_federated/results_v3/Edge_IIoT/random/
run main_ED_random --dataset Edge_IIoT --variant random --group main --seeds 0-4 --only central,local_a0.5,fedavg_a0.5
echo "P4Q GPU PART DONE $(date)" >> $L
# 5. DP-SGD on the CPU (diagnostics)
P4_THREADS=6 run dp_TON $TON --group dp --seeds 0-4 --cpu
P4_THREADS=6 run dp_UN  $UN  --group dp --seeds 0-4 --cpu
# 6. E8 deployment cost (CPU, one thread; at the end so the machine is otherwise idle from this queue)
$PY -m experiments.paper4_federated.deploy_p4v3 >> logs/p4v3_deploy.log 2>&1; echo "P4Q deploy exit $? $(date)" >> $L
echo "P4Q DONE $(date)" >> $L
