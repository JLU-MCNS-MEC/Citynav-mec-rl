#!/usr/bin/env bash
# Start K12-Joint-E-DDPG-A-Eval own services in independent tmux session (idempotent per window check).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=/home/zhangty/envs/citynav-mec/bin/python
SESSION=citynav_k12_joint_e_ddpg_a_eval
SLOG=/data/citynav_mec/logs/p9_k/k12_joint_e_ddpg_a_eval
mkdir -p "$SLOG"
cd "$ROOT"
if ! tmux has-session -t "$SESSION" 2>/dev/null; then
  tmux new-session -d -s "$SESSION" -n ops "cd '$ROOT' && PYTHONUNBUFFERED=1 exec '$PY' -I -u scripts/a_ops.py --interval 10 >> '$SLOG/ops_console.log' 2>&1"
fi
if ! tmux list-windows -t "$SESSION" -F '#{window_name}' 2>/dev/null | grep -qx reporter; then
  tmux new-window -t "$SESSION" -n reporter "cd '$ROOT' && PYTHONUNBUFFERED=1 exec '$PY' -I -u scripts/a_reporter.py --interval 1800 >> '$SLOG/reporter.log' 2>&1"
fi
if ! tmux list-windows -t "$SESSION" -F '#{window_name}' 2>/dev/null | grep -qx watchdog; then
  tmux new-window -t "$SESSION" -n watchdog "cd '$ROOT' && PYTHONUNBUFFERED=1 exec '$PY' -I -u scripts/a_watchdog.py --interval 300 >> '$SLOG/watchdog.log' 2>&1"
fi
tmux list-windows -t "$SESSION" -F '#{window_index} #{window_name} #{pane_pid}'
