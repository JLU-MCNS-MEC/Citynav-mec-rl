#!/usr/bin/env bash
# Stream the 11B episode cache into the training memmap (~90 GB) and create
# ep_ranges.json.  CPU/disk only.
set -euo pipefail
PY=/home/zhangty/envs/citynav-mec/bin/python
REPO=/home/zhangty/workspaces/Citynav-mec-rl
B11="$REPO/experiments/11_teacher_geometry_ablation/11B_transformer_m_v4"
LOG=/data/citynav_mec/logs/features
mkdir -p "$LOG"
CACHE="$B11/results/cache/train_seen"
[ -f "$CACHE/states.csv" ] || { echo "BLOCKED: $CACHE/states.csv missing"; exit 2; }
[ -d "$B11/results/data/train_seen_memmap" ] && {
  echo "train_seen_memmap already exists; refusing to overwrite"; exit 2; }

cd "$B11/scripts"
echo "[$(date -Is)] materialize_11b start"
"$PY" -I materialize_11b.py --split train_seen 2>&1 | tee "$LOG/materialize_11b.log"
echo "[$(date -Is)] ep_ranges"
"$PY" -I "$REPO/experiments/14_mec_expert_retraining/retrain_2026_12/scripts/make_ep_ranges.py" \
    2>&1 | tee -a "$LOG/materialize_11b.log"
echo "[$(date -Is)] materialize_11b done"
