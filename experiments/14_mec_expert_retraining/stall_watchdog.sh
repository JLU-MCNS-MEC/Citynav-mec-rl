#!/bin/bash
# Stage 14 stall watchdog: alert if a running training process has not written
# a progress line to its log for >15 min (1000-step lines appear every 3-6 min).
# Alerts at most once per 30 min per model. Appends to logs/watchdog.log.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"
mkdir -p logs
while true; do
  now=$(date +%s)
  for key in small medium ts tm large; do
    pid=$(pgrep -f "train_expert[.]py --model $key" | head -1)
    [ -z "$pid" ] && continue
    f="logs/train_${key}.log"
    [ -f "$f" ] || continue
    m=$(stat -c %Y "$f" 2>/dev/null || echo "$now")
    age=$((now - m))
    if [ "$age" -gt 900 ]; then
      marker="logs/.stall_${key}"
      last=$(cat "$marker" 2>/dev/null || echo 0)
      if [ $((now - last)) -gt 1800 ]; then
        echo "[$(date '+%F %T')] STALL key=$key pid=$pid log_age=${age}s" \
          >> logs/watchdog.log
        echo "$now" > "$marker"
      fi
    else
      rm -f "logs/.stall_${key}" 2>/dev/null
    fi
  done
  sleep 300
done
