#!/usr/bin/env bash
# P9-J2 dev screening on the 100 held-out (predictor test split) tasks.
set -u
P9J=/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_j
PY=/home/zhangty/envs/citynav-mec/bin/python
LOGD=/data/citynav_mec/logs/p9j
OUT=/data/citynav_mec/runs/p9_j/j2_dev
DEVT="$P9J/configs/dev_test_tasks.json"
BASE="$P9J/j1_predictors"
mkdir -p "$LOGD" "$OUT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export S17C_THREADS=6

free_mib(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | head -1; }
wait_mem(){ while :; do fm=$(free_mib "$1"); [ "${fm:-0}" -ge 8500 ] && break; sleep 120; done; }

stock(){ gpu=$1; pol=$2
  wait_mem "$gpu"
  $PY -I "$P9J/../p9_g_revised/scripts/eval_p9g_revised.py" --force \
    --policy "$pol" --tasks-json "$DEVT" --device "cuda:$gpu" \
    --out-dir "$OUT/base_$pol" >> "$LOGD/j2dev_${pol}.log" 2>&1
  echo "[$(date '+%F %T')] base_$pol rc=$?" >> "$LOGD/j2dev.log"; }

pred(){ gpu=$1; name=$2; model=$3; tau=$4; gate=$5
  [ -f "$BASE/$model/best.pt" ] || { echo "skip $name (no model)" >> "$LOGD/j2dev.log"; return; }
  wait_mem "$gpu"
  $PY -I "$P9J/scripts/eval_pred.py" \
    --model-dir "$BASE/$model" --tau "$tau" --gate-thr "$gate" \
    --tasks-json "$DEVT" --device "cuda:$gpu" --out-dir "$OUT/$name" \
    >> "$LOGD/j2dev_${name}.log" 2>&1
  echo "[$(date '+%F %T')] $name rc=$?" >> "$LOGD/j2dev.log"; }

(
  stock 0 max_quality; stock 0 weighted05; stock 0 min_latency
) &
(
  pred 1 BC_M_t095 "disagreement_detection/J1BC_M" 0.95 0
  pred 1 BC_M_t099 "disagreement_detection/J1BC_M" 0.99 0
  pred 1 BC_M_t095_g05 "disagreement_detection/J1BC_M" 0.95 0.5
) &
(
  pred 2 B_M_t095 "agreement_prediction/J1B_M" 0.95 0
  pred 2 A_M_t095 "action_prediction/J1A_M" 0.95 0
) &
wait
echo "[$(date '+%F %T')] J2_DEV_DONE" >> "$LOGD/j2dev.log"
