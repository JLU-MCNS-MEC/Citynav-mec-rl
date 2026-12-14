#!/usr/bin/env bash
set -u
P9K=/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k
PY=/home/zhangty/envs/citynav-mec/bin/python
while true; do
  "$PY" -I "$P9K/k6_reward_weight_ablation/scripts/monitor_k6.py" >> /data/citynav_mec/logs/p9_k6/monitor_loop.log 2>&1
  "$PY" -I "$P9K/k6_reward_weight_ablation/scripts/trend_k6.py" >> /data/citynav_mec/logs/p9_k6/trend_loop.log 2>&1
  sleep 1800
done
