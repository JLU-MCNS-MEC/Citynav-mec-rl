#!/bin/bash
set -u
cd "$(dirname "$0")/../.."
PY=/home/jlu-mcns/miniconda3/envs/citynav-mec/bin/python
export CITYNAV_DATA=/home/20261024_1/Workspace/DATA S17C_THREADS=4
active(){ pgrep -f 'train_p9d[.]py' | wc -l; }
for a in ppo ddpg td3; do
 d="p9_d_repeated_task_training/runs/$a"; mkdir -p "$d"
 [ -f "$d/DONE" ] && continue
 while [ "$(active)" -ge 2 ]; do sleep 60; done
 if [ ! -f "$d/smoke/DONE" ]; then
  mkdir -p "$d/smoke"
  "$PY" -I p9_d_repeated_task_training/scripts/train_p9d.py --algorithm "$a" --delay-weight 1.0 --episodes 40 --save-every 20 --out "$d/smoke" > "$d/smoke/train.log" 2>&1
  n=$(wc -l < "$d/smoke/history.jsonl" 2>/dev/null || echo 0)
  [ "$n" -ge 40 ] && touch "$d/smoke/DONE" || { touch "$d/FAILED"; continue; }
 fi
 while [ "$(active)" -ge 2 ]; do sleep 60; done
 echo "=== start p9d $a $(date -Iseconds) ==="
 "$PY" -I p9_d_repeated_task_training/scripts/train_p9d.py --algorithm "$a" --delay-weight 1.0 --episodes 4000 --save-every 100 --out "$d" > "$d/train.log" 2>&1 &
done
while [ "$(active)" -gt 0 ]; do sleep 60; done
for a in ppo ddpg td3; do
 d="p9_d_repeated_task_training/runs/$a"; n=$(wc -l < "$d/history.jsonl" 2>/dev/null || echo 0)
 [ "$n" -ge 4000 ] && touch "$d/DONE" || touch "$d/FAILED"
done
