#!/usr/bin/env bash
# Cron wrapper: one-shot Stage 14 event/timer check. Read-only.
set -u
PY=/home/zhangty/envs/citynav-mec/bin/python
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p /data/citynav_mec/logs/monitor
exec "$PY" -I "$HERE/event_monitor.py" "$@"
