#!/usr/bin/env bash
# P9-K one phase (k1|k2): five algorithms, static lane assignment with resume.
set -u
P9K=/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k
PY=/home/zhangty/envs/citynav-mec/bin/python
LOGD=/data/citynav_mec/logs/p9k
RUNS=/data/citynav_mec/runs/p9_k
GROUP=$1          # k1 | k2
MODE=$2           # base | pred
mkdir -p "$LOGD" "$RUNS/$GROUP"
export S17C_THREADS=6
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
declare -A NEED=([dqn]=10500 [sac]=13500 [ppo]=14500 [td3]=13000 [ddpg]=13000)
if [ "$GROUP" = "k2" ]; then for k in "${!NEED[@]}"; do NEED[$k]=$(( ${NEED[$k]} + 1000 )); done; fi
free_mib(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | head -1; }

run_job(){ gpu=$1; algo=$2
  out="$RUNS/$GROUP/$algo"; log="$LOGD/${GROUP}_${algo}.log"
  [ -f "$out/DONE" ] && return 0
  for attempt in 1 2 3 4 5 6; do
    need=${NEED[$algo]}
    while :; do fm=$(free_mib "$gpu"); fm=${fm:-0}
      [ "$fm" -ge "$need" ] && break
      echo "[$(date '+%F %T')] $GROUP/$algo gpu$gpu free=${fm}<${need} waiting" >> "$LOGD/queue.log"
      sleep 300
    done
    args=(--algorithm "$algo" --state-mode "$MODE" --episodes 6000
          --schedule 4000 --save-every 100 --device "cuda:$gpu" --out "$out")
    [ -f "$out/last.pt" ] && args+=(--resume "$out/last.pt")
    echo "[$(date '+%F %T')] start $GROUP/$algo gpu=$gpu attempt=$attempt resume=$([ -f "$out/last.pt" ] && echo yes || echo no)" >> "$LOGD/queue.log"
    "$PY" -I "$P9K/scripts/train_p9k.py" "${args[@]}" >> "$log" 2>&1
    rc=$?
    if [ "$rc" -eq 0 ] && tail -5 "$log" | grep -q "DONE $algo"; then
      touch "$out/DONE"
      echo "[$(date '+%F %T')] done $GROUP/$algo rc=0" >> "$LOGD/queue.log"
      return 0
    fi
    if tail -80 "$log" | grep -qi "out of memory"; then
      echo "[$(date '+%F %T')] OOM $GROUP/$algo gpu=$gpu; wait 600s" >> "$LOGD/queue.log"
      sleep 600
    else
      echo "[$(date '+%F %T')] FAIL $GROUP/$algo rc=$rc; wait 300s" >> "$LOGD/queue.log"
      sleep 300
    fi
  done
  echo "[$(date '+%F %T')] GIVEUP $GROUP/$algo" >> "$LOGD/queue.log"
}

lane(){ gpu=$1; shift
  for algo in "$@"; do run_job "$gpu" "$algo"; done
  echo "[$(date '+%F %T')] lane gpu$gpu finished ($GROUP)" >> "$LOGD/queue.log"
}

lane 0 dqn sac &
lane 1 ppo &
lane 2 td3 ddpg &
wait
echo "[$(date '+%F %T')] ${GROUP^^}_PHASE_DONE" >> "$LOGD/queue.log"
