#!/bin/bash
# Run P5-A DQN A2/A3 after A1 completes. A0 is reused from P4 DQN (first 1000).
set -u
cd "$(dirname "$0")"
PY=/home/jlu-mcns/miniconda3/envs/citynav-mec/bin/python
ROOT=$(cd ../../.. && pwd)
OUT="$ROOT/stage17d/p5/p5a/runs"
CFG="$ROOT/stage17d/p5/p5a/configs"
TRAIN="$ROOT/stage17c/train17c.py"
export CITYNAV_DATA=/home/20261024_1/Workspace/DATA
export S17C_THREADS=4

while pgrep -f "train17c.py.*p5/p5a/runs/A1" >/dev/null; do
  sleep 60
done
if [ "$(wc -l < "$OUT/A1/history.jsonl" 2>/dev/null || echo 0)" -lt 1000 ]; then
  echo "A1 did not finish 1000 episodes; aborting queue" >&2
  exit 1
fi

for name in A2 A3; do
  case $name in
    A2) lam=2 ;; A3) lam=4 ;;
  esac
  mkdir -p "$OUT/$name"
  echo "=== start $name lambda_latency=$lam $(date -Iseconds) ==="
  "$PY" -I "$TRAIN" --algorithm dqn --pool p4 --episodes 1000 --seed 42 \
    --out "$OUT/$name" \
    --train-config "$CFG/dqn_${name}_lambda${lam}.json" --eval-every 100 \
    >> "$OUT/$name/train.log" 2>&1
  echo "=== finish $name rc=$? $(date -Iseconds) ==="
done
