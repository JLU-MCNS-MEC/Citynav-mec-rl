#!/usr/bin/env bash
# P9-J2 full 2498 Val-Seen evaluation for a frozen predictor config.
# usage: run_j2_full.sh <run-name> <model-relative-dir> <tau> <gate-thr>
set -u
P9J=/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_j
PY=/home/zhangty/envs/citynav-mec/bin/python
LOGD=/data/citynav_mec/logs/p9j
OUT=/data/citynav_mec/runs/p9_j/j2_eval
NAME=$1; MODEL=$2; TAU=$3; GATE=$4
mkdir -p "$LOGD" "$OUT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export S17C_THREADS=6
free_mib(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | head -1; }
wait_mem(){ while :; do fm=$(free_mib "$1"); [ "${fm:-0}" -ge 8500 ] && break; sleep 120; done; }
lane(){ gpu=$1; shard=$2
  wait_mem "$gpu"
  $PY -I "$P9J/scripts/eval_pred.py" \
    --model-dir "$P9J/j1_predictors/$MODEL" --tau "$TAU" --gate-thr "$GATE" \
    --shard "$shard" --num-shards 3 --device "cuda:$gpu" \
    --out-dir "$OUT/$NAME/shard$shard" >> "$LOGD/j2_${NAME}_s${shard}.log" 2>&1
  echo "[$(date '+%F %T')] $NAME shard$shard rc=$?" >> "$LOGD/j2_full.log"; }
lane 0 0 & lane 1 1 & lane 2 2 & wait
echo "[$(date '+%F %T')] J2_FULL_DONE $NAME" >> "$LOGD/j2_full.log"
