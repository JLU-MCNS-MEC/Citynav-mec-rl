#!/usr/bin/env bash
set -u
P9K=/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k
LOGD=/data/citynav_mec/logs/p9k
bash "$P9K/scripts/run_k_phase.sh" k1 base
echo "[$(date '+%F %T')] K1_ALL_DONE" >> "$LOGD/queue.log"
bash "$P9K/scripts/run_k_phase.sh" k2 pred
echo "[$(date '+%F %T')] K2_ALL_DONE" >> "$LOGD/queue.log"
echo "[$(date '+%F %T')] K_ALL_DONE" >> "$LOGD/queue.log"
