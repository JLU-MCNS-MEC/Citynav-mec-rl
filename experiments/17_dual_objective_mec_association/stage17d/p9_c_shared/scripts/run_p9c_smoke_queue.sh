#!/bin/bash
set -u
cd "$(dirname "$0")/../.."
PY=/home/jlu-mcns/miniconda3/envs/citynav-mec/bin/python
export CITYNAV_DATA=/home/20261024_1/Workspace/DATA S17C_THREADS=4
RUNS=("c1 ppo" "c2 dqn" "c2 ppo" "c1 sac" "c2 sac")
for spec in "${RUNS[@]}"; do
  set -- $spec; mode=$1; algo=$2
  if [ "$mode" = c1 ]; then root=p9_c1_inverse_success_gated; else root=p9_c2_inverse_no_success_gate; fi
  d="$root/$algo/smoke"; rm -rf "$d"; mkdir -p "$d"
  echo "=== smoke $mode $algo $(date -Iseconds) ==="
  "$PY" -I p9_c_shared/scripts/train_p9c.py --algorithm "$algo" --reward-mode "$mode" \
    --episodes 40 --eval-every 1000 --out "$d" > "$d/train.log" 2>&1
  echo "=== done $mode $algo rc=$? $(date -Iseconds) ==="
done
