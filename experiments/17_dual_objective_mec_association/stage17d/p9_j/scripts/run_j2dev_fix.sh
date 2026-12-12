#!/usr/bin/env bash
# Lean baselines + fixed A_M candidate on the dev test tasks.
set -u
P9J=/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_j
PY=/home/zhangty/envs/citynav-mec/bin/python
LOGD=/data/citynav_mec/logs/p9j
OUT=/data/citynav_mec/runs/p9_j/j2_dev
DEVT="$P9J/configs/dev_test_tasks.json"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export S17C_THREADS=6
python3 - <<PY
import json
from pathlib import Path
p=json.loads(Path("$DEVT").read_text())
print(len(p))
PY
runbase(){ gpu=$1; pol=$2
  $PY -I "$P9J/scripts/eval_fixed_lean.py" --policy "$pol" --tasks-json "$DEVT" \
    --device "cuda:$gpu" --out-dir "$OUT/base_$pol" >> "$LOGD/j2dev_base_${pol}_lean.log" 2>&1
  echo "[$(date '+%F %T')] base_$pol rc=$?" >> "$LOGD/j2dev_fix.log"; }
(
  runbase 0 max_quality
  $PY -I "$P9J/scripts/eval_pred.py" --model-dir "$P9J/j1_predictors/action_prediction/J1A_M" \
    --tau 0.95 --gate-thr 0 --tasks-json "$DEVT" --device cuda:0 \
    --out-dir "$OUT/A_M_t095" >> "$LOGD/j2dev_A_M_t095.log" 2>&1
  echo "[$(date '+%F %T')] A_M_t095 rc=$?" >> "$LOGD/j2dev_fix.log"
) &
runbase 1 weighted05 &
runbase 2 min_latency &
wait
echo "[$(date '+%F %T')] J2DEV_FIX_DONE" >> "$LOGD/j2dev_fix.log"
