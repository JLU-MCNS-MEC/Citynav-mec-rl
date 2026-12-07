#!/usr/bin/env bash
# Build the Stage 11B feature cache for train_seen (GPU, ~85 GB).
# Refuses to start if any required map raster is missing.
set -eu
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
echo "[$(date -Is)] build_features_11b train_seen start"
"$PY" -I build_features_11b.py --split train_seen --worker-id 0 --n-workers 1 \
    --device "cuda:${GPU}" 2>&1 | tee "$LOG/build_features_11b.log"
echo "[$(date -Is)] assemble"
"$PY" -I build_features_11b.py --split train_seen --assemble 2>&1 | tee -a "$LOG/build_features_11b.log"
echo "[$(date -Is)] build_features_11b done"
