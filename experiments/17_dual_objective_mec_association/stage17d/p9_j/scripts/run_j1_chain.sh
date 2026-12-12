#!/usr/bin/env bash
# P9-J after J0: prepare memmaps, J1 training (GPU0) + Dataset-T (GPU1) in parallel.
set -u
P9J=/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_j
PY=/home/zhangty/envs/citynav-mec/bin/python
LOGD=/data/citynav_mec/logs/p9j
mkdir -p "$LOGD"
until grep -q "J0_QUEUE_DONE" "$LOGD/j0_queue.log" 2>/dev/null; do sleep 120; done
# completeness guard: 3 shards, expected 1000/1000/1000 episode files
for attempt in 1 2 3 4 5; do
  n0=$(find /data/citynav_mec/runs/p9_j/dataset_r/shard0 -name '*.npz' 2>/dev/null | wc -l)
  n1=$(find /data/citynav_mec/runs/p9_j/dataset_r/shard1 -name '*.npz' 2>/dev/null | wc -l)
  n2=$(find /data/citynav_mec/runs/p9_j/dataset_r/shard2 -name '*.npz' 2>/dev/null | wc -l)
  echo "[$(date '+%F %T')] completeness s0=$n0 s1=$n1 s2=$n2" >> "$LOGD/j1_chain.log"
  if [ "$n0" -ge 1000 ] && [ "$n1" -ge 999 ] && [ "$n2" -ge 999 ]; then break; fi
  [ "$n0" -lt 1000 ] && $PY -I "$P9J/scripts/gen_dataset_r.py" --shard 0 --num-shards 3 --device cuda:0 --out /data/citynav_mec/runs/p9_j/dataset_r >> "$LOGD/j0_shard0.log" 2>&1
  [ "$n1" -lt 999 ] && $PY -I "$P9J/scripts/gen_dataset_r.py" --shard 1 --num-shards 3 --device cuda:1 --out /data/citynav_mec/runs/p9_j/dataset_r >> "$LOGD/j0_shard1.log" 2>&1
  [ "$n2" -lt 999 ] && $PY -I "$P9J/scripts/gen_dataset_r.py" --shard 2 --num-shards 3 --device cuda:2 --out /data/citynav_mec/runs/p9_j/dataset_r >> "$LOGD/j0_shard2.log" 2>&1
done
echo "[$(date '+%F %T')] J0 data verified; prepare J1 data" >> "$LOGD/j1_chain.log"
$PY -I "$P9J/scripts/prepare_j1_data.py" >> "$LOGD/j1_prepare.log" 2>&1
echo "[$(date '+%F %T')] prepare rc=$?" >> "$LOGD/j1_chain.log"
$PY -I "$P9J/scripts/j0_dataset_report.py" >> "$LOGD/j0_report.log" 2>&1
echo "[$(date '+%F %T')] j0 report rc=$?" >> "$LOGD/j1_chain.log"
( $PY -I "$P9J/scripts/gen_dataset_t.py" --n 20000 --device cuda:1 \
    >> "$LOGD/dataset_t.log" 2>&1
  echo "[$(date '+%F %T')] dataset_t rc=$?" >> "$LOGD/j1_chain.log" ) &
( bash "$P9J/scripts/run_j1_training.sh" >> "$LOGD/j1_train_outer.log" 2>&1
  echo "[$(date '+%F %T')] j1_train rc=$?" >> "$LOGD/j1_chain.log" ) &
wait
$PY -I "$P9J/scripts/j1_report.py" >> "$LOGD/j1_report.log" 2>&1
echo "[$(date '+%F %T')] J1_CHAIN_DONE" >> "$LOGD/j1_chain.log"
