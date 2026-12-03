#!/bin/bash
set -u
cd "$(dirname "$0")/../.."
while [ ! -f p9_c_shared/C_QUEUE_DONE ]; do sleep 60; done
ok=1
for spec in "p9_c1_inverse_success_gated dqn" "p9_c1_inverse_success_gated ppo" "p9_c1_inverse_success_gated sac" "p9_c2_inverse_no_success_gate dqn" "p9_c2_inverse_no_success_gate ppo" "p9_c2_inverse_no_success_gate sac"; do
  set -- $spec; [ -f "$1/$2/DONE" ] || ok=0
done
[ "$ok" -eq 1 ] || { echo "P9-C not all DONE; B not started"; exit 1; }
if command -v tmux >/dev/null; then
 tmux new-session -d -s p9b_train "cd $(pwd) && ./p9_b_linear_weight_04/scripts/run_p9b_training.sh > p9_b_linear_weight_04/training_queue.log 2>&1"
else
 setsid nohup ./p9_b_linear_weight_04/scripts/run_p9b_training.sh > p9_b_linear_weight_04/training_queue.log 2>&1 &
fi
