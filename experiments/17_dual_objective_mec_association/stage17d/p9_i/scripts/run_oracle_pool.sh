#!/usr/bin/env bash
# P9-I1 dynamic oracle pool: 4 workers (GPU0 x2, GPU1, GPU2) claim jobs.
set -u
P9I=/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_i
PY=/home/zhangty/envs/citynav-mec/bin/python
OUT=/data/citynav_mec/runs/p9_i
LOGD=/data/citynav_mec/logs/p9i
mkdir -p "$OUT" "$LOGD"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export S17C_THREADS=6

JOBS=(
  "weighted05 replay 0"
  "weighted05 replay 1"
  "weighted05 closed 0"
  "weighted05 closed 1"
  "max_quality replay 0"
  "max_quality replay 1"
  "max_quality closed 0"
  "max_quality closed 1"
)
IDX=$LOGD/pool_index.txt
LOCK=$LOGD/pool.lock
echo 0 > "$IDX"

free_mib() {
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" 2>/dev/null | head -1
}

claim() {
  local i
  exec 9>"$LOCK"
  flock 9
  i=$(cat "$IDX")
  if [ "$i" -ge "${#JOBS[@]}" ]; then
    flock -u 9
    return 1
  fi
  echo $((i + 1)) > "$IDX"
  flock -u 9
  printf '%s' "$i"
  return 0
}

wait_mem() {
  local gpu=$1 minfree=$2 name=$3
  while :; do
    fm=$(free_mib "$gpu"); fm=${fm:-0}
    [ "$fm" -ge "$minfree" ] && return 0
    echo "[$(date '+%F %T')] $name gpu$gpu free=${fm}MiB waiting (<${minfree})" >> "$LOGD/pool.log"
    sleep 120
  done
}

run_job() {
  local gpu=$1 name=$2 ref=$3 mode=$4 shard=$5
  local log="$LOGD/${ref}_${mode}_s${shard}.log"
  local d="$OUT/$ref/$mode/shard$shard"
  local done_marker="$d/DONE"
  [ -f "$done_marker" ] && return 0
  for attempt in 1 2 3 4 5; do
    wait_mem "$gpu" "$6" "$name"
    echo "[$(date '+%F %T')] $name start $ref/$mode s$shard gpu=$gpu attempt=$attempt" >> "$LOGD/pool.log"
    "$PY" -I "$P9I/scripts/eval_oracle.py" \
      --ref "$ref" --mode "$mode" --shard "$shard" --num-shards 2 \
      --device "cuda:$gpu" --out-dir "$d" >> "$log" 2>&1
    rc=$?
    if [ "$rc" -eq 0 ]; then
      touch "$done_marker"
      echo "[$(date '+%F %T')] $name done $ref/$mode s$shard rc=0" >> "$LOGD/pool.log"
      return 0
    fi
    if tail -60 "$log" | grep -qi "out of memory"; then
      echo "[$(date '+%F %T')] $name OOM $ref/$mode s$shard gpu=$gpu; wait 600s" >> "$LOGD/pool.log"
      sleep 600
    else
      echo "[$(date '+%F %T')] $name FAIL $ref/$mode s$shard rc=$rc" >> "$LOGD/pool.log"
      sleep 120
    fi
  done
}

worker() {
  local gpu=$1 name=$2 minfree=$3
  while :; do
    # secure memory before claiming so a blocked GPU never hoards jobs
    wait_mem "$gpu" "$minfree" "$name"
    i=$(claim) || { echo "[$(date '+%F %T')] $name no jobs left" >> "$LOGD/pool.log"; break; }
    set -- ${JOBS[$i]}
    ref=$1; mode=$2; shard=$3
    d="$OUT/$ref/$mode/shard$shard"
    if [ -f "$d/DONE" ]; then
      echo "[$(date '+%F %T')] $name skip completed $ref/$mode s$shard" >> "$LOGD/pool.log"
      continue
    fi
    run_job "$gpu" "$name" "$ref" "$mode" "$shard" "$minfree"
  done
}

# One process needs ~12 GB (measured 11.9 GB).  GPU0 has two slots, GPU1 one,
# GPU2 one (leaves ~3 GB for the other user).  We never queue two jobs on GPU2.
worker 0 gpu0a 12500 &
worker 0 gpu0b 12500 &
worker 1 gpu1 12500 &
worker 2 gpu2 13500 &
wait
echo "[$(date '+%F %T')] oracle pool finished" >> "$LOGD/pool.log"
