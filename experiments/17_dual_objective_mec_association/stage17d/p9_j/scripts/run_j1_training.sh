#!/usr/bin/env bash
# P9-J1: train the six lightweight predictors sequentially on GPU0.
set -u
P9J=/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_j
PY=/home/zhangty/envs/citynav-mec/bin/python
LOGD=/data/citynav_mec/logs/p9j
BASE=$P9J/j1_predictors
mkdir -p "$LOGD"
export S17C_THREADS=6

run() {
  name=$1; task=$2; mode=$3; extra=$4; out=$5
  echo "[$(date '+%F %T')] start $name" >> "$LOGD/j1_queue.log"
  $PY -I "$P9J/scripts/train_predictor.py" --task "$task" --mode "$mode" \
    $extra --device cuda:0 --out-dir "$out" \
    >> "$LOGD/j1_${name}.log" 2>&1
  echo "[$(date '+%F %T')] done $name rc=$?" >> "$LOGD/j1_queue.log"
}

run J1A_S action S "" "$BASE/action_prediction/J1A_S"
run J1A_M action M "" "$BASE/action_prediction/J1A_M"
run J1B_S agreement S "" "$BASE/agreement_prediction/J1B_S"
run J1B_M agreement M "" "$BASE/agreement_prediction/J1B_M"
run J1BC_S agreement S "--disagree-head" "$BASE/disagreement_detection/J1BC_S"
run J1BC_M agreement M "--disagree-head" "$BASE/disagreement_detection/J1BC_M"
echo "[$(date '+%F %T')] J1_QUEUE_DONE" >> "$LOGD/j1_queue.log"
