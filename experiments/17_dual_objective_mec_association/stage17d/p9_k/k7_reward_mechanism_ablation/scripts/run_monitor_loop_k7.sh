#!/usr/bin/env bash
set -u
P9K=/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k
PY=/home/zhangty/envs/citynav-mec/bin/python
while true; do
  "$PY" -I "$P9K/k7_reward_mechanism_ablation/scripts/monitor_k7.py" >> /data/citynav_mec/logs/p9_k7/monitor_loop.log 2>&1
  "$PY" -I "$P9K/k7_reward_mechanism_ablation/scripts/trend_k7.py" >> /data/citynav_mec/logs/p9_k7/trend_loop.log 2>&1
  sleep 1800
done
