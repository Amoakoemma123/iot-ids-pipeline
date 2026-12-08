#!/bin/bash
cd "/e/Research_Works/IDS_IOT_Research/Papers pipeline"
export NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=-1
echo "P2EXACT GB FEAT START $(date)" >> logs/p2exact.log
../ids_env/Scripts/python.exe -m experiments.paper2_adv_v2.exact_trees --dataset TON_IoT --tag gb_none --seed 0 --n 200 --batch 2048 --split feat --out-suffix _feat > logs/p2exact_gb_feat.log 2>&1
echo "P2EXACT GB FEAT exit $? $(date)" >> logs/p2exact.log
