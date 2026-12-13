#!/usr/bin/env bash
set -u
P9K=/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k
PY=/home/zhangty/envs/citynav-mec/bin/python
S=$P9K/k4_predictor_enhancement/distribution_shift/collect_k2_states.py
LOGD=/data/citynav_mec/logs/p9_k4
mkdir -p "$LOGD"
declare -A GPU=( [dqn]=0 [sac]=0 [ppo]=1 [td3]=1 [ddpg]=2 )
for a in dqn sac ppo td3 ddpg; do
  S17C_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    setsid "$PY" -I "$S" --algorithm "$a" --device "cuda:${GPU[$a]}" \
    >> "$LOGD/collect_$a.log" 2>&1 &
  echo "$a gpu=${GPU[$a]} pid=$!"
done
