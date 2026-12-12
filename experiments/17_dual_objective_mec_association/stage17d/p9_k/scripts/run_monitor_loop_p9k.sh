#!/usr/bin/env bash
set -u
P9K=/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k
PY=/home/zhangty/envs/citynav-mec/bin/python
mkdir -p /data/citynav_mec/logs/p9k
while true; do
  $PY -I "$P9K/scripts/monitor_p9k.py" >> /data/citynav_mec/logs/p9k/monitor_loop.log 2>&1
  $PY -I "$P9K/scripts/k_trend.py" >> /data/citynav_mec/logs/p9k/trend_loop.log 2>&1
  sleep 1800
done
