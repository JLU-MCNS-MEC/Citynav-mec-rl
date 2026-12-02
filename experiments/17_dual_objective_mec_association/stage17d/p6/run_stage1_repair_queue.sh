#!/bin/bash
# After the R2-PPO NaN incident: rerun R2 PPO with the guarded trainer and
# finish R4 DQN/PPO. At most two concurrent trainers; R3 runs are left intact.
set -u
cd "$(dirname "$0")"
PY=/home/jlu-mcns/miniconda3/envs/citynav-mec/bin/python
export CITYNAV_DATA=/home/20261024_1/Workspace/DATA
export S17C_THREADS=4
OUT="$PWD/runs/stage1"
CFG="$PWD/configs"

RUNS=(R2_ppo_fixed R4_dqn R4_ppo)

active() { pgrep -f "train_p6.py.*--algorithm" | wc -l; }

for name in "${RUNS[@]}"; do
  while [ "$(active)" -ge 2 ]; do sleep 60; done
  case "$name" in
    R2_ppo_fixed) reward=R2; algo=ppo ;;
    R4_dqn) reward=R4; algo=dqn ;;
    R4_ppo) reward=R4; algo=ppo ;;
  esac
  mkdir -p "$OUT/$name"
  args=("$PY" -I "$PWD/train_p6.py" --algorithm "$algo" --reward "$reward"
        --episodes 1000 --eval-every 100 --out "$OUT/$name")
  if [ -f "$CFG/reward_${reward}.json" ]; then
    args+=(--reward-config "$CFG/reward_${reward}.json")
  fi
  echo "=== start $name $(date -Iseconds) ==="
  "${args[@]}" >> "$OUT/$name/train.log" 2>&1 &
done
while [ "$(active)" -gt 0 ]; do sleep 60; done
echo "=== repair queue done $(date -Iseconds) ==="
