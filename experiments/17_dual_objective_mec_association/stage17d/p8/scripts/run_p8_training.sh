#!/bin/bash
set -u
cd "$(dirname "$0")/.."
PY=/home/jlu-mcns/miniconda3/envs/citynav-mec/bin/python
export CITYNAV_DATA=/home/20261024_1/Workspace/DATA S17C_THREADS=4
RUNS=(dqn ppo sac td3 ddpg)
active(){ pgrep -f "train_p8.py.*--algorithm" | wc -l; }
for a in "${RUNS[@]}"; do
  while [ "$(active)" -ge 2 ]; do sleep 60; done
  mkdir -p "runs/$a"
  echo "=== start $a $(date -Iseconds) ==="
  "$PY" -I scripts/train_p8.py --algorithm "$a" --episodes 4000 \
    --eval-every 500 --out "runs/$a" > "runs/$a/train.log" 2>&1 &
done
while [ "$(active)" -gt 0 ]; do sleep 60; done
echo "=== P8 training done $(date -Iseconds) ==="
