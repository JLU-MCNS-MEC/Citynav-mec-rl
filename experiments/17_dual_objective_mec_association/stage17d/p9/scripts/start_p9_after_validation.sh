#!/bin/bash
set -u
cd "$(dirname "$0")/.."
for i in $(seq 1 120); do
  ok=1
  for a in dqn ppo sac; do
    [ -f "runs/resume_test/$a/RESULT" ] && grep -q '"ok": true' "runs/resume_test/$a/RESULT" || ok=0
  done
  [ "$ok" -eq 1 ] && break
  [ -f runs/resume_queue.log ] && grep -q "resume failed\|ALL P9 RESUME" runs/resume_queue.log && { grep -q "ALL P9 RESUME TESTS PASS" runs/resume_queue.log && break || exit 1; }
  sleep 20
done
[ "$ok" -eq 1 ] || { echo "validation incomplete"; exit 1; }
echo "=== validation passed; starting P9 training $(date -Iseconds) ==="
if command -v tmux >/dev/null; then
  tmux new-session -d -s p9_train "./scripts/run_p9_training.sh > runs/training_queue.log 2>&1"
else
  setsid nohup ./scripts/run_p9_training.sh > runs/training_queue.log 2>&1 &
fi
