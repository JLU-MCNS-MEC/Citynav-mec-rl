#!/usr/bin/env bash
set -u
P9K=/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k
PY=/home/zhangty/envs/citynav-mec/bin/python
while true; do
  "$PY" -I "$P9K/k6_reward_weight_ablation/k6_def_extension/scripts/monitor_k6ext.py" >> /data/citynav_mec/logs/p9_k6ext/monitor_loop.log 2>&1
  "$PY" -I "$P9K/k6_reward_weight_ablation/k6_def_extension/scripts/trend_k6ext.py" >> /data/citynav_mec/logs/p9_k6ext/trend_loop.log 2>&1
  sleep 1800
done
