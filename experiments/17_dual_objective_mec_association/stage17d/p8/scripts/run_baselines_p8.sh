#!/bin/bash
set -u
cd "$(dirname "$0")/.."
PY=/home/jlu-mcns/miniconda3/envs/citynav-mec/bin/python
export CITYNAV_DATA=/home/20261024_1/Workspace/DATA S17C_THREADS=4
POL=(max_quality fixed_large max_rate min_latency random)
active(){ pgrep -f "eval_fixed_p8.py" | wc -l; }
for p in "${POL[@]}"; do
  while [ "$(active)" -ge 2 ]; do sleep 15; done
  mkdir -p "runs/baselines/$p"
  echo "=== baseline $p $(date -Iseconds) ==="
  "$PY" -I scripts/eval_fixed_p8.py --policy "$p" --out "runs/baselines/$p" \
    > "runs/baselines/$p/eval.log" 2>&1 &
done
while [ "$(active)" -gt 0 ]; do sleep 30; done
echo "=== baselines done $(date -Iseconds) ==="
