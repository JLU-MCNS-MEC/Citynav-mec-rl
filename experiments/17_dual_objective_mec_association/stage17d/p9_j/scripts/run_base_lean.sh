#!/usr/bin/env bash
set -u
P9J=/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_j
PY=/home/zhangty/envs/citynav-mec/bin/python
LOGD=/data/citynav_mec/logs/p9j
OUT=/data/citynav_mec/runs/p9_j/j2_dev
DEVT="$P9J/configs/dev_test_tasks.json"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export S17C_THREADS=6
(
  $PY -I "$P9J/scripts/eval_fixed_lean.py" --policy max_quality --tasks-json "$DEVT" \
    --device cuda:1 --out-dir "$OUT/base_max_quality" >> "$LOGD/j2dev_base_max_quality_lean.log" 2>&1
  echo "[$(date '+%F %T')] base_max_quality rc=$?" >> "$LOGD/j2dev_fix.log"
) &
(
  $PY -I "$P9J/scripts/eval_fixed_lean.py" --policy weighted05 --tasks-json "$DEVT" \
    --device cuda:2 --out-dir "$OUT/base_weighted05" >> "$LOGD/j2dev_base_weighted05_lean.log" 2>&1
  echo "[$(date '+%F %T')] base_weighted05 rc=$?" >> "$LOGD/j2dev_fix.log"
) &
wait
$PY -I "$P9J/scripts/eval_fixed_lean.py" --policy min_latency --tasks-json "$DEVT" \
  --device cuda:1 --out-dir "$OUT/base_min_latency" >> "$LOGD/j2dev_base_min_latency_lean.log" 2>&1
echo "[$(date '+%F %T')] base_min_latency rc=$?" >> "$LOGD/j2dev_fix.log"
echo "[$(date '+%F %T')] BASE_LEAN_DONE" >> "$LOGD/j2dev_fix.log"
