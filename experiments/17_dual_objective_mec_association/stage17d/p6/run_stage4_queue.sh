#!/bin/bash
# P6 stage 4: best reward R3, DDPG/TD3/SAC from scratch, 4000 episodes.
set -u
cd "$(dirname "$0")"
PY=/home/jlu-mcns/miniconda3/envs/citynav-mec/bin/python
export CITYNAV_DATA=/home/20261024_1/Workspace/DATA
export S17C_THREADS=4
OUT="$PWD/runs/stage4"
CFG="$PWD/configs/reward_R3.json"
mkdir -p "$OUT"
RUNS=(ddpg td3 sac)
active() { pgrep -f "train_p6.py.*--algorithm" | wc -l; }
for algo in "${RUNS[@]}"; do
  while [ "$(active)" -ge 2 ]; do sleep 60; done
  mkdir -p "$OUT/$algo"
  echo "=== start $algo $(date -Iseconds) ==="
  "$PY" -I "$PWD/train_p6.py" --algorithm "$algo" --reward R3 \
    --episodes 4000 --eval-every 100 --out "$OUT/$algo" \
    --reward-config "$CFG" >> "$OUT/$algo/train.log" 2>&1 &
done
while [ "$(active)" -gt 0 ]; do sleep 60; done
echo "=== stage4 queue done $(date -Iseconds) ==="
