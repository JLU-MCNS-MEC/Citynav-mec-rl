#!/usr/bin/env bash
# Explicit two-GPU Stage 14 training launcher. NEVER called by cron/boot.
# Usage: run_stage14_queues.sh [--dry-run] [--gpu 0|2] [--model KEY]
set -eu
PY=/home/zhangty/envs/citynav-mec/bin/python
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p /data/citynav_mec/runs/stage14 /data/citynav_mec/logs/stage14
RUNTIME=/data/citynav_mec/runs/stage14/schedule_runtime.json
# Snapshot free memory at launch so each GPU starts a model that fits now.
"$PY" -I "$HERE/prepare_runtime_schedule.py" --out "$RUNTIME" \
  >/dev/null 2>&1 || true
SCHED="${STAGE14_SCHEDULE:-$RUNTIME}"
ARGS=("$@")
if [ -n "$SCHED" ] && [ -f "$SCHED" ]; then
  ARGS=(--schedule "$SCHED" "${ARGS[@]}")
fi
exec "$PY" -I "$HERE/queue_stage14.py" "${ARGS[@]}"
