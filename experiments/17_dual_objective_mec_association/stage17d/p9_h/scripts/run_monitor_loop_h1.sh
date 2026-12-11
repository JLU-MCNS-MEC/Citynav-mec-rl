#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
PY=/home/zhangty/envs/citynav-mec/bin/python
mkdir -p /data/citynav_mec/logs/p9h
while true; do
  $PY -I scripts/monitor_h1.py --runs "$(pwd)/runs" --logs /data/citynav_mec/logs/p9h --state "$(pwd)/runs/monitor_state.json" >> /data/citynav_mec/logs/p9h/monitor_loop.log 2>&1
  sleep 1800
done
