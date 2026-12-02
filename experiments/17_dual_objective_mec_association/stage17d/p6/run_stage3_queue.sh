#!/bin/bash
# P6 stage 3: R3 best reward, continue DQN and PPO from 2000 to 4000.
set -u
cd "$(dirname "$0")"
PY=/home/jlu-mcns/miniconda3/envs/citynav-mec/bin/python
export CITYNAV_DATA=/home/20261024_1/Workspace/DATA
export S17C_THREADS=4
OUT="$PWD/runs/stage3"
SRC="$PWD/runs/stage2"
CFG="$PWD/configs"
mkdir -p "$OUT"
RUNS=(R3_dqn R3_ppo_fixed)
active() { pgrep -f "train_p6.py.*--algorithm" | wc -l; }
for name in "${RUNS[@]}"; do
  while [ "$(active)" -ge 2 ]; do sleep 60; done
  case "$name" in *_dqn) algo=dqn ;; *) algo=ppo ;; esac
  mkdir -p "$OUT/$name"
  for f in history.jsonl dev.jsonl convergence.jsonl; do
    [ -f "$SRC/$name/$f" ] && cp "$SRC/$name/$f" "$OUT/$name/$f"
  done
  args=("$PY" -I "$PWD/train_p6.py" --algorithm "$algo" --reward R3
        --episodes 4000 --eval-every 100 --out "$OUT/$name"
        --resume "$SRC/$name/last.pt"
        --reward-config "$CFG/reward_R3.json")
  echo "=== start $name $(date -Iseconds) ==="
  "${args[@]}" >> "$OUT/$name/train.log" 2>&1 &
done
while [ "$(active)" -gt 0 ]; do sleep 60; done
echo "=== stage3 queue done $(date -Iseconds) ==="
