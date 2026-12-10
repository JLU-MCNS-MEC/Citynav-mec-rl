#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
PY=/home/zhangty/envs/citynav-mec/bin/python
mkdir -p /data/citynav_mec/logs/p9g
while true; do
  $PY -I scripts/monitor_p9g_revised.py >> /data/citynav_mec/logs/p9g/monitor_loop.log 2>&1
  sleep 1800
done
