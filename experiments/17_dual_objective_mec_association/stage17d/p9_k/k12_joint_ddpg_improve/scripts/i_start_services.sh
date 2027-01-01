#!/usr/bin/env bash
set -euo pipefail
EXP="/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_improve"
LOG="/data/citynav_mec/logs/p9_k/k12_joint_ddpg_improve"
PY="/home/zhangty/envs/citynav-mec/bin/python"
SESSION="citynav_k12_joint_ddpg_improve"
mkdir -p "$LOG"
if tmux has-session -t "$SESSION" 2>/dev/null; then echo "tmux session $SESSION already exists"; else
  tmux new-session -d -s "$SESSION" -n ops "cd $EXP && exec $PY -I -u scripts/i_ops.py --interval 10 >> $LOG/ops.log 2>&1"
  tmux new-window -t "$SESSION" -n reporter "cd $EXP && exec $PY -I -u scripts/i_reporter.py --interval 1800 >> $LOG/reporter.log 2>&1"
  tmux new-window -t "$SESSION" -n watchdog "cd $EXP && exec $PY -I -u scripts/i_watchdog.py --interval 300 >> $LOG/watchdog.log 2>&1"
fi
tmux ls | grep "$SESSION"
