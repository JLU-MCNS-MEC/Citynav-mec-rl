#!/usr/bin/env bash
set -u
P9I=/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_i
PY=/home/zhangty/envs/citynav-mec/bin/python
mkdir -p /data/citynav_mec/logs/p9i
while true; do
  $PY -I "$P9I/scripts/monitor_p9i.py" >> /data/citynav_mec/logs/p9i/monitor_loop.log 2>&1
  sleep 1800
done
