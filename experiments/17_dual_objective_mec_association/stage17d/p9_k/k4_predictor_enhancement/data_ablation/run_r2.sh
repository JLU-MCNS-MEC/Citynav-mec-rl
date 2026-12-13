#!/usr/bin/env bash
set -u
P9K=/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k
PY=/home/zhangty/envs/citynav-mec/bin/python
S=$P9K/k4_predictor_enhancement/data_ablation/gen_dataset_r2.py
LOGD=/data/citynav_mec/logs/p9_k4
mkdir -p "$LOGD"
for i in 0 1 2; do
  S17C_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    setsid "$PY" -I "$S" --device "cuda:$i" --shard "$i" --num-shards 3 \
    >> "$LOGD/r2_shard$i.log" 2>&1 &
  echo "r2 shard=$i gpu=$i pid=$!"
done
