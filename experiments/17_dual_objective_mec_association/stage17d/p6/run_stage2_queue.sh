#!/bin/bash
# P6 stage 2: continue the two selected reward candidates (R2 length, R3
# success) with both DQN and PPO from 1000 to 2000, resuming stage-1 state.
set -u
cd "$(dirname "$0")"
PY=/home/jlu-mcns/miniconda3/envs/citynav-mec/bin/python
export CITYNAV_DATA=/home/20261024_1/Workspace/DATA
export S17C_THREADS=4
OUT="$PWD/runs/stage2"
CFG="$PWD/configs"
mkdir -p "$OUT"

RUNS=(R2_dqn R2_ppo_fixed R3_dqn R3_ppo_fixed)
active() { pgrep -f "train_p6.py.*--algorithm" | wc -l; }

for name in "${RUNS[@]}"; do
  while [ "$(active)" -ge 2 ]; do sleep 60; done
  case "$name" in
    R2_dqn|R2_ppo_fixed) reward=R2 ;;
    R3_dqn|R3_ppo_fixed) reward=R3 ;;
  esac
  case "$name" in
    *_dqn) algo=dqn ;;
    *) algo=ppo ;;
  esac
  src="$PWD/runs/stage1/$name"
  dst="$OUT/$name"
  mkdir -p "$dst"
  # copy stage-1 records for append-only continuation
  for f in history.jsonl dev.jsonl convergence.jsonl; do
    [ -f "$src/$f" ] && cp "$src/$f" "$dst/$f"
  done
  args=("$PY" -I "$PWD/train_p6.py" --algorithm "$algo" --reward "$reward"
        --episodes 2000 --eval-every 100 --out "$dst"
        --resume "$src/last.pt")
  if [ -f "$CFG/reward_${reward}.json" ]; then
    args+=(--reward-config "$CFG/reward_${reward}.json")
  fi
  echo "=== start $name $(date -Iseconds) ==="
  "${args[@]}" >> "$dst/train.log" 2>&1 &
done
while [ "$(active)" -gt 0 ]; do sleep 60; done
echo "=== stage2 queue done $(date -Iseconds) ==="
