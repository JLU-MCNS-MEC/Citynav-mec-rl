#!/usr/bin/env bash
set -u
P9H=/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_h
EVAL=/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_g_revised/scripts/eval_p9g_revised.py
TASKS=/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_g_positive_linear_reward/configs/train1000_tasks.json
OUT=/data/citynav_mec/runs/p9h_h3_screen
LOGD=/data/citynav_mec/logs/p9h
PY=/home/zhangty/envs/citynav-mec/bin/python
mkdir -p "$OUT" "$LOGD"
run_job() {
  gpu=$1; dep=$2; pol=$3; pfile=$4
  mkdir -p "$OUT/$dep/$pol"
  [ -f "$OUT/$dep/$pol/summary.json" ] && return 0
  echo "[$(date '+%F %T')] start $dep/$pol gpu=$gpu"
  if [ -n "$pfile" ]; then export MEC_POSITIONS_FILE="$pfile"; else unset MEC_POSITIONS_FILE; fi
  CITYNAV_DATA=/data/citynav_mec/datasets/citynav_data S17C_THREADS=8 \
    "$PY" -I "$EVAL" --force --policy "$pol" --tasks-json "$TASKS" --limit 300 \
    --device "cuda:$gpu" --out-dir "$OUT/$dep/$pol" \
    >> "$LOGD/h3_screen_${dep}_${pol}.log" 2>&1
  echo "[$(date '+%F %T')] done $dep/$pol rc=$?"
}
P1=$P9H/h3_deployment/candidate_analysis/positions_M1_uniform.json
P2=$P9H/h3_deployment/candidate_analysis/positions_M2_mixed.json
(
  run_job 0 M0 min_latency ""
  run_job 0 M1 min_latency "$P1"
  run_job 0 M2 min_latency "$P2"
) &
(
  run_job 1 M0 max_quality ""
  run_job 1 M1 max_quality "$P1"
  run_job 1 M2 max_quality "$P2"
) &
(
  run_job 2 M0 weighted05 ""
  run_job 2 M1 weighted05 "$P1"
  run_job 2 M2 weighted05 "$P2"
) &
wait
echo "[$(date '+%F %T')] fixed screen finished"
