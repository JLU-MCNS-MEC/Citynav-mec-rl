#!/usr/bin/env bash
# Independent Stage 14 dual monitor. Read-only; no GPU/model loading.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
PY=/home/jlu-mcns/miniconda3/envs/citynav-mec/bin/python
exec "$PY" -I "$HERE/monitor_large_small.py" >> "$HERE/monitor.log" 2>&1
