#!/usr/bin/env bash
# P9-J0 Dataset-R generation: one process per GPU, task-sharded, resumable.
set -u
P9J=/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_j
PY=/home/zhangty/envs/citynav-mec/bin/python
LOGD=/data/citynav_mec/logs/p9j
OUT=/data/citynav_mec/runs/p9_j/dataset_r
mkdir -p "$LOGD" "$OUT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export S17C_THREADS=6

lane() {
  gpu=$1
  echo "[$(date '+%F %T')] start J0 shard=$gpu gpu=$gpu" >> "$LOGD/j0_queue.log"
  "$PY" -I "$P9J/scripts/gen_dataset_r.py" \
    --shard "$gpu" --num-shards 3 --device "cuda:$gpu" \
    --policies max_quality,weighted05,min_latency --out "$OUT" \
    >> "$LOGD/j0_shard${gpu}.log" 2>&1
  echo "[$(date '+%F %T')] done J0 shard=$gpu rc=$?" >> "$LOGD/j0_queue.log"
}
lane 0 &
lane 1 &
lane 2 &
wait
echo "[$(date '+%F %T')] J0_QUEUE_DONE" >> "$LOGD/j0_queue.log"
