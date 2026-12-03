#!/bin/bash
set -u
cd "$(dirname "$0")/.."
PY=/home/jlu-mcns/miniconda3/envs/citynav-mec/bin/python
export CITYNAV_DATA=/home/20261024_1/Workspace/DATA S17C_THREADS=4
for a in ppo sac; do
  rm -rf "runs/smoke_$a"; mkdir -p "runs/smoke_$a"
  echo "=== smoke $a $(date -Iseconds) ==="
  "$PY" -I scripts/train_p9.py --algorithm "$a" --episodes 40 --eval-every 1000 \
    --out "runs/smoke_$a" > "runs/smoke_$a/train.log" 2>&1 &
done
wait
echo "=== smoke done $(date -Iseconds) ==="
