#!/usr/bin/env bash
# P9-J: Dataset-T sampling after the full J2 evaluation (does not block J2).
set -u
P9J=/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_j
PY=/home/zhangty/envs/citynav-mec/bin/python
LOGD=/data/citynav_mec/logs/p9j
mkdir -p "$LOGD"
until grep -q "J2_CHAIN_DONE" "$LOGD/j2_chain.log" 2>/dev/null; do sleep 120; done
echo "[$(date '+%F %T')] J2 done; Dataset-T" >> "$LOGD/t_chain.log"
$PY -I "$P9J/scripts/gen_dataset_t.py" --n 20000 --device cuda:0 >> "$LOGD/dataset_t.log" 2>&1
echo "[$(date '+%F %T')] dataset_t rc=$?" >> "$LOGD/t_chain.log"
$PY -I "$P9J/scripts/j0_dataset_report.py" >> "$LOGD/j0_report_t.log" 2>&1
$PY -I "$P9J/scripts/final_report.py" >> "$LOGD/final_report_t.log" 2>&1
echo "[$(date '+%F %T')] T_CHAIN_DONE" >> "$LOGD/t_chain.log"
