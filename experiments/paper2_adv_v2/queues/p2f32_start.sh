#!/bin/bash
# start (or, after a reboot, resume) both P2 float32-fix rerun queues detached
cd "/e/Research_Works/IDS_IOT_Research/Papers pipeline" || exit 1
nohup bash logs/p2f32_gpu.sh > logs/p2f32_gpu.out 2>&1 &
nohup bash logs/p2f32_cpu.sh > logs/p2f32_cpu.out 2>&1 &
echo "started gpu+cpu queues $(date)"
