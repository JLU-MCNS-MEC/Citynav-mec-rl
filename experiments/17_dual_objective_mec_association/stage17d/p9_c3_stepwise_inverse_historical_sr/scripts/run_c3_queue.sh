#!/bin/bash
set -u
cd "$(dirname "$0")/../.."
PY=/home/jlu-mcns/miniconda3/envs/citynav-mec/bin/python
export CITYNAV_DATA=/home/20261024_1/Workspace/DATA S17C_THREADS=4
while [ ! -f p9_c3_stepwise_inverse_historical_sr/C3_SMOKE_DONE ]; do sleep 20; done
active(){ pgrep -f 'train_p9c.py|train_c3.py|p9/scripts/train_p9.py' | wc -l; }
for algo in dqn ppo sac; do
 d="p9_c3_stepwise_inverse_historical_sr/runs/$algo"; mkdir -p "$d"; rm -f "$d/DONE" "$d/FAILED"
 while [ "$(active)" -ge 2 ]; do sleep 30; done
 echo "=== start c3 $algo $(date -Iseconds) ==="
 "$PY" -I p9_c3_stepwise_inverse_historical_sr/scripts/train_c3.py --algorithm "$algo" \
  --episodes 4000 --eval-every 500 --out "$d" > "$d/train.log" 2>&1 &
done
while [ "$(active)" -gt 0 ]; do sleep 60; done
for algo in dqn ppo sac; do
 d="p9_c3_stepwise_inverse_historical_sr/runs/$algo"; n=$(wc -l < "$d/history.jsonl" 2>/dev/null || echo 0)
 [ "$n" -ge 4000 ] && touch "$d/DONE" || touch "$d/FAILED"
done
echo "=== C3 queue finished $(date -Iseconds) ==="
