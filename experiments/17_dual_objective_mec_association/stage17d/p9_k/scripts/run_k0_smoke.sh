#!/usr/bin/env bash
# P9-K0: smoke all five algorithms in both state modes (updates triggered).
set -u
P9K=/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k
PY=/home/zhangty/envs/citynav-mec/bin/python
LOGD=/data/citynav_mec/logs/p9k
OUT=/tmp/p9k_smoke
mkdir -p "$LOGD" "$OUT"
export S17C_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run(){ gpu=$1; algo=$2; mode=$3
  $PY -I "$P9K/scripts/train_p9k.py" --algorithm "$algo" --state-mode "$mode" \
    --episodes 4 --device "cuda:$gpu" --out "$OUT/${algo}_${mode}" \
    --save-every 2 --schedule 6000 --warmup 100 --batch 32 \
    --ppo-rollout 128 > "$LOGD/k0_smoke_${algo}_${mode}.log" 2>&1
  echo "[$(date '+%F %T')] ${algo}_${mode} rc=$?" >> "$LOGD/k0_smoke.log"; }
(
  run 0 dqn base; run 0 sac base; run 0 dqn pred; run 0 sac pred
) &
(
  run 1 ppo base; run 1 td3 base; run 1 ppo pred; run 1 td3 pred
) &
(
  run 2 ddpg base; run 2 ddpg pred
) &
wait
echo "[$(date '+%F %T')] K0_SMOKE_DONE" >> "$LOGD/k0_smoke.log"
