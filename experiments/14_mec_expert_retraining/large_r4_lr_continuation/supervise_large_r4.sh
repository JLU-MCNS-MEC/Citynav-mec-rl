#!/usr/bin/env bash
# Auto-restart supervisor for Stage 14-R4.
#
# Waits for any running Large trainer to exit, then relaunches from the last
# epoch-boundary checkpoint until Epoch 19 is reached. A GPU hang (e.g. Xid 8)
# then costs only the current partial epoch instead of hours of idle time.
# The resume script recomputes the cosine offset from training_history.jsonl,
# so LR stays continuous across restarts.
set -u
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
cd "$SCRIPT_DIR/.." || exit 1
PY=/home/jlu-mcns/miniconda3/envs/citynav-mec/bin/python
R4=large_r4_lr_continuation
PROG="$R4/runs/large/seed42/train_progress.json"
LOG="$R4/supervisor.log"
MAX_ATTEMPTS=20

echo "=== SUPERVISOR START $(date -Is) ===" >> "$LOG"
attempt=0
while true; do
  # wait until no Large trainer process is alive (DataLoader workers inherit
  # the same cmdline, so match the main script path, not a single PID)
  while pgrep -f "stability_revision/train_stable.py --model large" >/dev/null; do
    sleep 60
  done
  epoch=$($PY -I -c "import json;print(json.load(open('$PROG'))['epoch'])" 2>/dev/null || echo -1)
  if [ "$epoch" -ge 19 ]; then
    echo "SUPERVISOR_DONE epoch=$epoch $(date -Is)" >> "$LOG"
    exit 0
  fi
  attempt=$((attempt + 1))
  if [ "$attempt" -gt "$MAX_ATTEMPTS" ]; then
    echo "SUPERVISOR_GIVE_UP attempts=$attempt epoch=$epoch $(date -Is)" >> "$LOG"
    exit 1
  fi
  echo "SUPERVISOR_LAUNCH attempt=$attempt after_epoch=$epoch $(date -Is)" >> "$LOG"
  bash "$R4/run_large_r4_resume.sh"
  rc=$?
  echo "SUPERVISOR_CHILD_EXIT rc=$rc $(date -Is)" >> "$LOG"
  sleep 90
done
