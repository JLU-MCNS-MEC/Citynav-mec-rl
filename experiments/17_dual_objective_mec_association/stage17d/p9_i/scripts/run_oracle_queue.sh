#!/usr/bin/env bash
# P9-I1 oracle evaluation queue: 3 GPU lanes, 3 shards, per-ref replay+closed.
set -u
P9I=/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_i
PY=/home/zhangty/envs/citynav-mec/bin/python
OUT=/data/citynav_mec/runs/p9_i
LOGD=/data/citynav_mec/logs/p9i
mkdir -p "$OUT" "$LOGD"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export S17C_THREADS=6

free_mib() {
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" 2>/dev/null | head -1
}

run_job() {
  gpu=$1; ref=$2; mode=$3; shard=$4; nsh=$5
  log="$LOGD/${ref}_${mode}_s${shard}.log"
  done_marker="$OUT/$ref/$mode/shard$shard/DONE"
  [ -f "$done_marker" ] && return 0
  for attempt in 1 2 3 4 5; do
    # 14 GB peak observed for one oracle eval process (five experts + encoder)
    while :; do
      fm=$(free_mib "$gpu"); fm=${fm:-0}
      if [ "$fm" -ge 15500 ]; then break; fi
      echo "[$(date '+%F %T')] gpu$gpu free=${fm}MiB waiting (<15500)" >> "$LOGD/queue.log"
      sleep 300
    done
    echo "[$(date '+%F %T')] start $ref/$mode shard$shard/$nsh gpu=$gpu attempt=$attempt" >> "$LOGD/queue.log"
    "$PY" -I "$P9I/scripts/eval_oracle.py" \
      --ref "$ref" --mode "$mode" --shard "$shard" --num-shards "$nsh" \
      --device "cuda:$gpu" --out-dir "$OUT/$ref/$mode/shard$shard" \
      >> "$log" 2>&1
    rc=$?
    if [ "$rc" -eq 0 ]; then
      touch "$done_marker"
      echo "[$(date '+%F %T')] done $ref/$mode shard$shard rc=0" >> "$LOGD/queue.log"
      return 0
    fi
    if tail -50 "$log" | grep -qi "out of memory"; then
      echo "[$(date '+%F %T')] OOM $ref/$mode shard$shard gpu=$gpu; retry in 600s" >> "$LOGD/queue.log"
      sleep 600
    else
      echo "[$(date '+%F %T')] FAIL $ref/$mode shard$shard rc=$rc" >> "$LOGD/queue.log"
      sleep 120
    fi
  done
  return 1
}

lane() {
  gpu=$1; shard=$2
  for ref in weighted05 max_quality; do
    for mode in replay closed; do
      run_job "$gpu" "$ref" "$mode" "$shard" 2
    done
  done
  echo "[$(date '+%F %T')] lane gpu$gpu shard$shard finished" >> "$LOGD/queue.log"
}

# Two lanes on GPU0/GPU1 (>=15.5 GB free each); GPU2 has <14 GB free from
# another user and is not used to avoid OOM pressure.
lane 0 0 &
lane 1 1 &
wait
echo "[$(date '+%F %T')] oracle queue finished" >> "$LOGD/queue.log"
