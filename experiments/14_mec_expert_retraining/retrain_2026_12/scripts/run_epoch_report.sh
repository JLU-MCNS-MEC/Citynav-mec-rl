#!/usr/bin/env bash
# Cron wrapper: per-epoch reports. Read-only; never touches training.
set -u
PY=/home/zhangty/envs/citynav-mec/bin/python
HERE=$(cd "$(dirname "$0")" && pwd)
exec 8>/data/citynav_mec/runs/stage14/.epoch_report.lock
flock -n 8 || exit 0
exec "$PY" -I "$HERE/epoch_report.py" "$@"
