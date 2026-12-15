#!/usr/bin/env bash
set -u
P=/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k6_reward_weight_ablation/k6b_val_seen_evaluation
PY=/home/zhangty/envs/citynav-mec/bin/python
while true; do
  "$PY" -I "$P/scripts/monitor_val_unseen.py" >> /data/citynav_mec/logs/p9_k6unseen/monitor_loop.log 2>&1
  sleep 1800
done
