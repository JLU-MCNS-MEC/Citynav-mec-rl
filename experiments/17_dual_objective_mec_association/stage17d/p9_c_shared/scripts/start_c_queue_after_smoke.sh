#!/bin/bash
set -u
cd "$(dirname "$0")/../.."
while [ ! -f p9_c_shared/C2_SMOKE_DONE ]; do sleep 10; done
n=$(wc -l < p9_c2_inverse_no_success_gate/dqn/smoke/history.jsonl 2>/dev/null || echo 0)
[ "$n" -ge 40 ] || { echo "C2 DQN smoke short"; exit 1; }
if command -v tmux >/dev/null; then
 tmux new-session -d -s p9c_queue "cd $(pwd) && ./p9_c_shared/scripts/resume_p9c_queue.sh > p9_c_shared/resume_queue.log 2>&1"
else
 setsid nohup ./p9_c_shared/scripts/resume_p9c_queue.sh > p9_c_shared/resume_queue.log 2>&1 &
fi
