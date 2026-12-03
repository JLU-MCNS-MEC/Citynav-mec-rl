#!/bin/bash
set -u
cd "$(dirname "$0")/../.."
PY=/home/jlu-mcns/miniconda3/envs/citynav-mec/bin/python
export CITYNAV_DATA=/home/20261024_1/Workspace/DATA S17C_THREADS=4
active(){ a=$(pgrep -f 'p9_c_shared/scripts/train_p9c.py' | wc -l); b=$(pgrep -f 'scripts/train_p9.py --algorithm sac' | wc -l); echo $((a+b)); }
RUNS=("c1 dqn" "c2 dqn" "c1 ppo" "c2 ppo" "c1 sac" "c2 sac")
for spec in "${RUNS[@]}"; do
  set -- $spec; mode=$1; algo=$2
  if [ "$mode" = c1 ]; then root=p9_c1_inverse_success_gated; else root=p9_c2_inverse_no_success_gate; fi
  while [ "$(active)" -ge 2 ]; do sleep 30; done
  d="$root/$algo"; mkdir -p "$d"; rm -f "$d/DONE" "$d/FAILED"
  echo "=== start $mode $algo $(date -Iseconds) ==="
  "$PY" -I p9_c_shared/scripts/train_p9c.py --algorithm "$algo" --reward-mode "$mode" \
    --episodes 4000 --eval-every 500 --out "$d" > "$d/train.log" 2>&1 &
done
while [ "$(active)" -gt 0 ]; do sleep 60; done
for spec in "${RUNS[@]}"; do
  set -- $spec; mode=$1; algo=$2
  if [ "$mode" = c1 ]; then root=p9_c1_inverse_success_gated; else root=p9_c2_inverse_no_success_gate; fi
  d="$root/$algo"
  n=$(wc -l < "$d/history.jsonl" 2>/dev/null || echo 0)
  if [ "$n" -ge 4000 ]; then touch "$d/DONE"; else touch "$d/FAILED"; fi
done
echo "=== P9-C queue finished $(date -Iseconds) ==="
touch p9_c_shared/C_QUEUE_DONE
