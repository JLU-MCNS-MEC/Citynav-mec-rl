#!/usr/bin/env bash
# Start only K12-Joint-E-Branch-6000 own services in independent tmux session.
set -euo pipefail
ROOT="/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_branch6000"
PY="/home/zhangty/envs/citynav-mec/bin/python"
LOG="/data/citynav_mec/logs/p9_k/k12_joint_e_branch6000"
mkdir -p "$LOG"
SESSION="citynav_k12_joint_e_branch6000"
if tmux has-session -t "$SESSION" 2>/dev/null; then echo "session already exists"; exit 0; fi
tmux new-session -d -s "$SESSION" -n ops "cd '$ROOT' && exec '$PY' -I scripts/s_ops.py --interval 10 >> '$LOG/ops_stdout.log' 2>&1"
tmux new-window -t "$SESSION" -n reporter "cd '$ROOT' && exec '$PY' -I scripts/s_reporter.py --interval 1800 >> '$LOG/reporter.log' 2>&1"
tmux new-window -t "$SESSION" -n watchdog "cd '$ROOT' && exec '$PY' -I scripts/s_watchdog.py --interval 300 >> '$LOG/watchdog.log' 2>&1"
tmux list-windows -t "$SESSION"
