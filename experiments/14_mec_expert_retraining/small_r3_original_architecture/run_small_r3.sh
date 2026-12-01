#!/usr/bin/env bash
# Formal Small-R3 launch: Stage 11 SmallMEC4 under the Stage 14 protocol.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
export CITYNAV_DATA=${CITYNAV_DATA:-/home/20261024_1/Workspace/DATA}
PY=/home/jlu-mcns/miniconda3/envs/citynav-mec/bin/python
LOG="$HERE/train.log"
echo "=== SMALL_R3_START $(date -Is) ===" >> "$LOG"
"$PY" -I "$HERE/train_small_r3.py" --epochs 20 --patience 10 --workers 8 "$@" >> "$LOG" 2>&1
rc=$?
echo "SMALL_R3_EXIT $rc $(date -Is)" >> "$LOG"
exit $rc
