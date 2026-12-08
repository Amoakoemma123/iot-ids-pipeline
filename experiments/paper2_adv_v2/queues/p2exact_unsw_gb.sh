#!/bin/bash
cd "/e/Research_Works/IDS_IOT_Research/Papers pipeline"
export NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=-1
echo "P2EXACT UNSW gb_none START $(date)" >> logs/p2exact.log
../ids_env/Scripts/python.exe -m experiments.paper2_adv_v2.exact_trees --dataset UNSW_NB15 --tag gb_none --seed 0 --n 200 --batch 512 --split feat --out-suffix _feat > logs/p2exact_unsw_gb.log 2>&1
echo "P2EXACT UNSW gb_none exit $? $(date)" >> logs/p2exact.log
