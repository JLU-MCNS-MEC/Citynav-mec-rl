#!/bin/bash
# K11-A-PPO-Gradient-Diagnostic formal reproduction worker (single official training process).
set -u
E="/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_gradient_diagnostic"
OUT="/data/citynav_mec/runs/p9_k/k11a_ppo_gradient_diagnostic/runs/K11-A-PPO-Gradient-Diagnostic"
LOGD="/data/citynav_mec/runs/p9_k/k11a_ppo_gradient_diagnostic/logs"
OPS="/data/citynav_mec/runs/p9_k/k11a_ppo_gradient_diagnostic/ops"
PY="/home/zhangty/envs/citynav-mec/bin/python"
export CUDA_VISIBLE_DEVICES="${GD_GPU:-2}"
export CITYNAV_DATA="/data/citynav_mec/datasets/citynav_data"
export S17C_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONUNBUFFERED=1
mkdir -p "$OUT" "$LOGD" "$OPS"
exec 9>"$OPS/train.lock"
if ! flock -n 9; then echo "ANOTHER TRAIN HOLDS LOCK $(date '+%F %T')" >> "$LOGD/train_console.log"; exit 9; fi
RESUME_ARG=""
if [ -f "$OUT/last.pt" ] && [ ! -f "$OUT/DONE" ]; then
  RESUME_ARG="--resume $OUT/last.pt"
fi
echo "START $(date '+%F %T %Z') gpu=$CUDA_VISIBLE_DEVICES pid=$$ resume=${RESUME_ARG:-none}" >> "$LOGD/train_console.log"
"$PY" -I "$E/scripts/gd_train.py" --variant K11-A --algorithm ppo --episodes 4000 --seed 42 \
  --device cuda --out "$OUT" --save-every 100 --schedule 4000 --ppo-rollout 2048 \
  --grad-log-dir "$OUT/gradient_logs" --run-tag formal $RESUME_ARG >> "$LOGD/train_console.log" 2>&1 &
CPID=$!
echo "$CPID" > "$OPS/train.pid"
echo "python_pid=$CPID" >> "$LOGD/train_console.log"
wait "$CPID"; RC=$?
echo "EXIT $(date '+%F %T %Z') rc=$RC" >> "$LOGD/train_console.log"
exit "$RC"
