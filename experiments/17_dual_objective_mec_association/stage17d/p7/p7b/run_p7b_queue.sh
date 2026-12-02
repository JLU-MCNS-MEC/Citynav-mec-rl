#!/bin/bash
# P7-B fixed-policy controls, 1000 tasks each, two policies in parallel.
set -u
cd "$(dirname "$0")"
PY=/home/jlu-mcns/miniconda3/envs/citynav-mec/bin/python
export CITYNAV_DATA=/home/20261024_1/Workspace/DATA
export S17C_THREADS=4
OUT="$PWD/runs"
mkdir -p "$OUT"
POLICIES=(random max_rate min_latency max_quality fixed_small fixed_ts fixed_large frozen_ppo)
active() { pgrep -f "fixed_policy_eval.py" | wc -l; }
for pol in "${POLICIES[@]}"; do
  while [ "$(active)" -ge 2 ]; do sleep 30; done
  mkdir -p "$OUT/$pol"
  echo "=== start $pol $(date -Iseconds) ==="
  "$PY" -I "$PWD/fixed_policy_eval.py" --policy "$pol" --limit 1000 \
    --out "$OUT/$pol" > "$OUT/$pol/train.log" 2>&1 &
done
while [ "$(active)" -gt 0 ]; do sleep 60; done
echo "=== p7b queue done $(date -Iseconds) ==="
