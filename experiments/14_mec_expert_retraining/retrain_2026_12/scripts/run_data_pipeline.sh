#!/usr/bin/env bash
# Autonomous data preparation:
#   download archive -> extract c6/7/9 -> rebuild rgbd -> wait for a free GPU
#   -> candidates24 -> 11B features -> memmap -> Train-only normalizer
#   -> validate full pool -> (only then) launch the formal training queues.
# Runs inside tmux citynav_data_prep; survives SSH disconnect.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
LOG=/data/citynav_mec/logs/data_pipeline.log
mkdir -p "$(dirname "$LOG")" /data/citynav_mec/runs/stage14
exec >> "$LOG" 2>&1
echo "=== data pipeline start $(date -Is) ==="

bash "$HERE/install_sensaturban_extra.sh"
rc=$?
echo "install rc=$rc"
[ "$rc" -eq 0 ] || { echo "PIPELINE_STOP install failed"; exit "$rc"; }

# Wait for all 24 required train rasters.
while :; do
  missing=$(/home/zhangty/envs/citynav-mec/bin/python -I - <<'PY'
import json,os
req=set()
for r in json.load(open('/data/citynav_mec/datasets/citynav_data/sbfnav-data/original_citynav/citynav_train_seen.json')):
    req.add(f"{r['area']}_block_{r['block']}")
have={p[:-4] for p in os.listdir('/data/citynav_mec/datasets/rgbd') if p.endswith('.png')}
print(' '.join(sorted(req-have)))
PY
)
  [ -z "$missing" ] && break
  echo "waiting for rasters: $missing"
  sleep 60
done

pick_gpu() {
  for g in 2 1 0; do
    line=$(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits | awk -F, -v g="$g" '$1+0==g {gsub(/ /,"",$2);gsub(/ /,"",$3);print $2","$3}')
    [ -z "$line" ] && continue
    free=${line%,*}; util=${line#*,}
    if [ "$free" -ge 12000 ] && [ "$util" -le 25 ]; then echo "$g"; return 0; fi
  done
  return 1
}
while :; do
  GPU=$(pick_gpu) && break
  echo "waiting for free GPU (need >=12GB free and <=25% util on GPU 0/1/2)"
  sleep 120
done
echo "using GPU $GPU"

if [ ! -d "$ROOT/../../11_teacher_geometry_ablation/11B_transformer_m_v4/results/data/train_seen_memmap" ]; then
  GPU=$GPU nice -n 10 bash "$HERE/build_candidates24.sh"
  rc=$?; echo "candidates rc=$rc"; [ "$rc" -eq 0 ] || exit "$rc"
  # Parallel feature workers: 6 shards across the three authorized GPUs
  # (GPU 1 is fully free; GPU 2 has room; one light worker on GPU 0).
  GPUS="1 1 1 2 2 0" nice -n 10 bash "$HERE/build_features_11b.sh"
  rc=$?; echo "features rc=$rc"; [ "$rc" -eq 0 ] || exit "$rc"
  bash "$HERE/materialize_11b.sh"
  rc=$?; echo "materialize rc=$rc"; [ "$rc" -eq 0 ] || exit "$rc"
  bash "$HERE/recompute_normalizer.sh"
  rc=$?; echo "normalizer rc=$rc"; [ "$rc" -eq 0 ] || exit "$rc"
else
  echo "memmap already exists; skip build"
fi

/home/zhangty/envs/citynav-mec/bin/python -I "$HERE/validate_data_ready.py"
rc=$?
echo "validate rc=$rc"
[ "$rc" -eq 0 ] || { echo "PIPELINE_STOP validation failed"; exit "$rc"; }
touch /data/citynav_mec/datasets/.data_ready

RUNTIME=/data/citynav_mec/runs/stage14/schedule_runtime.json
/home/zhangty/envs/citynav-mec/bin/python -I "$HERE/prepare_runtime_schedule.py" \
  --out "$RUNTIME" || echo "runtime schedule preparation failed; using default queues"

echo "=== data ready; launching formal training queues $(date -Is) ==="
if tmux has-session -t citynav_stage14_train 2>/dev/null; then
  echo "training tmux session already exists; not relaunching"
else
  tmux new-session -d -s citynav_stage14_train \
    "cd '$ROOT' && STAGE14_SCHEDULE='$RUNTIME' bash scripts/run_stage14_queues.sh --wait-gpu 86400"
fi
echo "=== data pipeline done $(date -Is) ==="
