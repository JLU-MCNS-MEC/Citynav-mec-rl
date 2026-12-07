#!/usr/bin/env bash
# Recompute Train-only normalization on the new memmap (no GPU needed).
set -eu
PY=/home/zhangty/envs/citynav-mec/bin/python
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=/data/citynav_mec/features/normalization_statistics_stage14_retrain.json
"$PY" -I "$HERE/recompute_normalizer.py" --out "$OUT" 2>&1 \
  | tee /data/citynav_mec/logs/features/recompute_normalizer.log
