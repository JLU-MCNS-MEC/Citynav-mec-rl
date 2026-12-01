#!/bin/bash
# Wait for A1-A3, then refresh the P5-A analysis outputs.
set -u
cd "$(dirname "$0")"
while pgrep -f "run_p5a_queue.sh" >/dev/null || \
      pgrep -f "train17c.py.*p5/p5a/runs/A[123]" >/dev/null; do
  sleep 60
done
for a in A1 A2 A3; do
  n=$(wc -l < "runs/$a/history.jsonl" 2>/dev/null || echo 0)
  echo "$a history=$n"
done
/home/jlu-mcns/miniconda3/envs/citynav-mec/bin/python -I analyze_p5a.py
echo "P5A_FINALIZE_DONE $(date -Iseconds)"
