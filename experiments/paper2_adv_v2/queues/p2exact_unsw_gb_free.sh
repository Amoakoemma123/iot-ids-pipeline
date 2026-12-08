#!/bin/bash
# UNSW gb_none seed0 n200: free-TTL extension (reuses the candidate-TTL status). Waits for the CIC GPU queue to finish.
cd "/e/Research_Works/IDS_IOT_Research/Papers pipeline"
export NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=-1
until grep -q "P2CIC GPU DONE" logs/p2cic_queue.log || [ $(grep -c FAILED logs/p2cic_queue.log) -gt 1 ]; do sleep 120; done
echo "P2EXACT UNSW gb_none free-TTL START $(date)" >> logs/p2exact.log
../ids_env/Scripts/python.exe -m experiments.paper2_adv_v2.exact_trees --dataset UNSW_NB15 --tag gb_none --seed 0 --n 200 --batch 512 --split feat --out-suffix _feat --reuse > logs/p2exact_unsw_gb_free.log 2>&1
echo "P2EXACT UNSW gb_none free-TTL exit $? $(date)" >> logs/p2exact.log
