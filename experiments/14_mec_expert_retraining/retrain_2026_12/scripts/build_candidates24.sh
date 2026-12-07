#!/usr/bin/env bash
set -eu
export CITYNAV_DATA=/data/citynav_mec/datasets/citynav_data
GPU="${GPU:-0}"
PY=/home/zhangty/envs/citynav-mec/bin/python
HERE=$(cd "$(dirname "$0")" && pwd)
LOG=/data/citynav_mec/logs/features
mkdir -p "$LOG"
"$PY" -I "$HERE/build_candidates24.py" --device "cuda:${GPU}" \
    2>&1 | tee "$LOG/build_candidates24.log"
