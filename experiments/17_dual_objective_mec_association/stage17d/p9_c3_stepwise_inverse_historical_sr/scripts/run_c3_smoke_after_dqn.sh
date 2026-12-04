#!/bin/bash
set -u
cd "$(dirname "$0")/../.."
PY=/home/jlu-mcns/miniconda3/envs/citynav-mec/bin/python
export CITYNAV_DATA=/home/20261024_1/Workspace/DATA S17C_THREADS=4
while :; do
 a=$(wc -l < p9_c1_inverse_success_gated/dqn/history.jsonl 2>/dev/null || echo 0)
 b=$(wc -l < p9_c2_inverse_no_success_gate/dqn/history.jsonl 2>/dev/null || echo 0)
 [ "$a" -ge 4000 ] || [ "$b" -ge 4000 ] && break
 sleep 30
done
for algo in dqn ppo sac; do
 d="p9_c3_stepwise_inverse_historical_sr/runs/$algo/smoke"; rm -rf "$d"; mkdir -p "$d"
 echo "=== c3 smoke $algo $(date -Iseconds) ==="
 "$PY" -I p9_c3_stepwise_inverse_historical_sr/scripts/train_c3.py --algorithm "$algo" \
  --episodes 40 --eval-every 1000 --out "$d" > "$d/train.log" 2>&1
 echo "=== done c3 $algo $(date -Iseconds) ==="
done
touch p9_c3_stepwise_inverse_historical_sr/C3_SMOKE_DONE
