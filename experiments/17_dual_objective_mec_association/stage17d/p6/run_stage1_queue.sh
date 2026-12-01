#!/bin/bash
# P6 stage-1 screening queue: R1-R4 x {DQN,PPO}, 1000 episodes, at most two
# concurrent trainers. R1_dqn is already running and is counted as active.
set -u
cd "$(dirname "$0")"
PY=/home/jlu-mcns/miniconda3/envs/citynav-mec/bin/python
export CITYNAV_DATA=/home/20261024_1/Workspace/DATA
export S17C_THREADS=4
OUT="$PWD/runs/stage1"
CFG="$PWD/configs"

RUNS=(R1_ppo R2_dqn R2_ppo R3_dqn R3_ppo R4_dqn R4_ppo)

active() {
  pgrep -f "train_p6.py.*--algorithm" | wc -l
}

for name in "${RUNS[@]}"; do
  while [ "$(active)" -ge 2 ]; do sleep 60; done
  reward=${name%%_*}
  algo=${name##*_}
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
echo "=== stage1 queue done $(date -Iseconds) ==="
