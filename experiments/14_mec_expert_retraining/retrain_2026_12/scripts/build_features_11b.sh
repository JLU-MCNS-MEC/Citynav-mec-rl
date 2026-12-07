#!/usr/bin/env bash
# Build the Stage 11B feature cache for train_seen (GPU, ~85 GB).
# Refuses to start if any required map raster is missing.
set -euo pipefail
export CITYNAV_DATA=/data/citynav_mec/datasets/citynav_data
GPU="${GPU:-0}"
PY=/home/zhangty/envs/citynav-mec/bin/python
REPO=/home/zhangty/workspaces/Citynav-mec-rl
B11="$REPO/experiments/11_teacher_geometry_ablation/11B_transformer_m_v4"
LOG=/data/citynav_mec/logs/features
mkdir -p "$LOG"

"$PY" -I - <<'PY'
import json, os
from pathlib import Path
rgbd = Path('/data/citynav_mec/datasets/rgbd')
splits = Path('/data/citynav_mec/datasets/citynav_data/sbfnav-data/original_citynav')
need = set()
for split in ('train_seen',):
    for r in json.loads((splits / f'citynav_{split}.json').read_text()):
        need.add(f"{r['area']}_block_{r['block']}")
have = {p.stem for p in rgbd.glob('*.png')}
missing = sorted(need - have)
if missing:
    print('BLOCKED: missing rasters for required train maps:')
    for m in missing:
        print('  ', m)
    raise SystemExit(2)
print(f'all {len(need)} required train maps have rasters')
PY

[ -f "$REPO/experiments/03_fixed50m_four_action_teacher/results/four_action_labels.npz" ] || {
  echo "BLOCKED: Stage03 four_action_labels.npz missing"; exit 2; }
[ -f "$B11/results/data/train_seen_memmap/meta.json" ] && {
  echo "train_seen_memmap already exists; refusing to overwrite"; exit 2; }

cd "$B11/scripts"
# GPUS is a space-separated list with one GPU index per worker, e.g.
# "1 1 1 2 2 0" for six workers.  Unset -> one worker on $GPU.
read -r -a GPU_ARR <<< "${GPUS:-$GPU}"
N_WORKERS=${#GPU_ARR[@]}
echo "[$(date -Is)] build_features_11b train_seen start workers=${N_WORKERS} gpus=${GPU_ARR[*]}" \
    | tee "$LOG/build_features_11b.log"
pids=()
for ((i = 0; i < N_WORKERS; i++)); do
  g=${GPU_ARR[$i]}
  wlog="$LOG/build_features_11b.worker${i}.log"
  echo "worker ${i} gpu ${g} log ${wlog}" | tee -a "$LOG/build_features_11b.log"
  "$PY" -I build_features_11b.py --split train_seen --worker-id "$i" \
      --n-workers "$N_WORKERS" --device "cuda:${g}" > "$wlog" 2>&1 &
  pids+=("$!")
done
rc=0
remaining=${#pids[@]}
while [ "$remaining" -gt 0 ]; do
  if wait -n; then
    remaining=$((remaining - 1))
  else
    rc=1
    break
  fi
done
if [ "$rc" -ne 0 ]; then
  echo "[$(date -Is)] worker failed; stopping remaining workers" \
      | tee -a "$LOG/build_features_11b.log"
  for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
  wait || true
  exit 1
fi
echo "[$(date -Is)] assemble" | tee -a "$LOG/build_features_11b.log"
"$PY" -I build_features_11b.py --split train_seen --assemble 2>&1 | tee -a "$LOG/build_features_11b.log"
echo "[$(date -Is)] build_features_11b done" | tee -a "$LOG/build_features_11b.log"
