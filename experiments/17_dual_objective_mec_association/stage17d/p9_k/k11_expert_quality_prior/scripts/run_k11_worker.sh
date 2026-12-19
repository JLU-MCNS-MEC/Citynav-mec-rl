#!/bin/bash
# Persistent K11 training worker wrapper: independent lock/log/out/rng.
set -u
ID="$1"; GPU="$2"; VARIANT="$3"; ALGO="$4"
K11_ROOT="/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior"
LOGD="/data/citynav_mec/logs/p9_k11"
OUT="/data/citynav_mec/runs/p9_k/k11/${VARIANT}/D_${ALGO}"
LOCK="$LOGD/locks/${ID}.lock"
LOG="$LOGD/logs/${ID}.log"
PY="/home/zhangty/envs/citynav-mec/bin/python"
exec 9>"$LOCK"
if ! flock -n 9; then echo "LOCKED $ID $(date '+%F %T')" >> "$LOG"; exit 9; fi
export CUDA_VISIBLE_DEVICES="$GPU"
export S17C_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
mkdir -p "$OUT" "$LOGD/logs" "$LOGD/workers"
RESUME_ARG=""
if [ -f "$LOGD/workers/${ID}.resume_path" ]; then
  RP="$(cat "$LOGD/workers/${ID}.resume_path")"
  if [ -f "$RP" ]; then RESUME_ARG="--resume $RP"; fi
fi
cd "$K11_ROOT"
echo "START id=$ID variant=$VARIANT algo=$ALGO gpu=$GPU pid=$$ time=$(date '+%F %T %Z') resume=${RESUME_ARG:-none}" >> "$LOG"
"$PY" -I scripts/train_p9k11.py --variant "$VARIANT" --algorithm "$ALGO" --episodes 5000 --seed 42 --device cuda:0 --out "$OUT" --save-every 100 $RESUME_ARG >> "$LOG" 2>&1 &
CPID=$!
echo "$CPID" > "$LOGD/workers/${ID}.pid"
echo "python_pid=$CPID" >> "$LOG"
wait "$CPID"; RC=$?
echo "EXIT id=$ID rc=$RC time=$(date '+%F %T %Z')" >> "$LOG"
echo "$RC" > "$LOGD/workers/${ID}.exit"
exit "$RC"
