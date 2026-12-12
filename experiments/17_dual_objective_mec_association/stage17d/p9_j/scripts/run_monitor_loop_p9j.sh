#!/usr/bin/env bash
set -u
P9J=/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_j
PY=/home/zhangty/envs/citynav-mec/bin/python
mkdir -p /data/citynav_mec/logs/p9j
while true; do
  $PY -I "$P9J/scripts/monitor_p9j.py" >> /data/citynav_mec/logs/p9j/monitor_loop.log 2>&1
  sleep 1800
done
