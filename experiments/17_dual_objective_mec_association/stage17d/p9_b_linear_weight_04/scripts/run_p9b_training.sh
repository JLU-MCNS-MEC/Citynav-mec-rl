#!/bin/bash
set -u
cd "$(dirname "$0")/../.."
PY=/home/jlu-mcns/miniconda3/envs/citynav-mec/bin/python
export CITYNAV_DATA=/home/20261024_1/Workspace/DATA S17C_THREADS=4
active(){ pgrep -f 'p9_b_linear_weight_04/scripts/train_p9b.py' | wc -l; }
for a in dqn ppo sac; do
  while [ "$(active)" -ge 2 ]; do sleep 30; done
  mkdir -p "p9_b_linear_weight_04/$a"
  echo "=== start B $a $(date -Iseconds) ==="
  "$PY" -I p9_b_linear_weight_04/scripts/train_p9b.py --algorithm "$a" --delay-weight 0.4 \
    --episodes 4000 --eval-every 500 --out "p9_b_linear_weight_04/$a" \
    > "p9_b_linear_weight_04/$a/train.log" 2>&1 &
done
while [ "$(active)" -gt 0 ]; do sleep 60; done
echo "=== P9-B queue done $(date -Iseconds) ==="
