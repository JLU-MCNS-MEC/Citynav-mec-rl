#!/usr/bin/env bash
# Cron wrapper: 30-minute health report. Read-only.
set -u
PY=/home/zhangty/envs/citynav-mec/bin/python
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p /data/citynav_mec/logs/health
exec 8>/data/citynav_mec/logs/health/.lock
flock -n 8 || exit 0
exec "$PY" -I "$HERE/health_report.py" "$@"
