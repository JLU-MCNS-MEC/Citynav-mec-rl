#!/bin/bash
# P7-E extension: DDPG/TD3/SAC x S0/S1/S2, same fixed 20 tasks, 500 episodes.
set -u
cd "$(dirname "$0")"
PY=/home/jlu-mcns/miniconda3/envs/citynav-mec/bin/python
export CITYNAV_DATA=/home/20261024_1/Workspace/DATA
export S17C_THREADS=4
OUT="$PWD/runs/p7e"
mkdir -p "$OUT"
RUNS=("ddpg S0" "ddpg S1" "ddpg S2" "td3 S0" "td3 S1" "td3 S2" "sac S0" "sac S1" "sac S2")
active() {
  p=$(pgrep -f "train_p7.py" | wc -l)
  q=$(pgrep -f "run_p7e_queue.sh" | wc -l)
  echo $((p + q))
}
for spec in "${RUNS[@]}"; do
  set -- $spec; algo=$1; space=$2
  while [ "$(active)" -ge 2 ]; do sleep 30; done
  d="$OUT/${algo}_${space}"
  mkdir -p "$d"
  echo "=== start $algo $space $(date -Iseconds) ==="
  "$PY" -I "$PWD/train_p7.py" --algorithm "$algo" --space "$space" \
    --episodes 500 --tasks 20 --eval-every 50 --out "$d" \
    > "$d/train.log" 2>&1 &
done
while [ "$(active)" -gt 0 ]; do sleep 60; done
echo "=== p7e extra queue done $(date -Iseconds) ==="
