#!/bin/bash
set -u
cd "$(dirname "$0")/../.."
PY=/home/jlu-mcns/miniconda3/envs/citynav-mec/bin/python
export CITYNAV_DATA=/home/20261024_1/Workspace/DATA S17C_THREADS=4
active(){ pgrep -f 'train_p9[d-e][.]py' | wc -l; }
launch_done(){ # algo
 a=$1; d="p9_e_dynamic_coverage_300m/runs/$a"; mkdir -p "$d"
 [ -f "$d/FORMAL_STARTED" ] && return
 while [ "$(active)" -ge 2 ]; do sleep 45; done
 if [ ! -f "$d/smoke/DONE" ]; then
  mkdir -p "$d/smoke"
  if [ "$a" = sac ]; then EXTRA="--sac-alpha-init 0.01 --sac-alpha-max 0.02"; else EXTRA=""; fi
  "$PY" -I p9_e_dynamic_coverage_300m/scripts/train_p9e.py --algorithm "$a" --delay-weight 1.0 $EXTRA --episodes 40 --save-every 20 --out "$d/smoke" > "$d/smoke/train.log" 2>&1
  n=$(wc -l < "$d/smoke/history.jsonl" 2>/dev/null || echo 0)
  [ "$n" -ge 40 ] && touch "$d/smoke/DONE" || { touch "$d/FAILED"; return; }
 fi
 while [ "$(active)" -ge 2 ]; do sleep 45; done
 touch "$d/FORMAL_STARTED"
 if [ "$a" = sac ]; then EXTRA="--sac-alpha-init 0.01 --sac-alpha-max 0.02"; else EXTRA=""; fi
 "$PY" -I p9_e_dynamic_coverage_300m/scripts/train_p9e.py --algorithm "$a" --delay-weight 1.0 $EXTRA --episodes 4000 --save-every 100 --out "$d" > "$d/train.log" 2>&1 &
}
while :; do
 dn=$(wc -l < p9_d_repeated_task_training/runs/dqn/history.jsonl 2>/dev/null || echo 0)
 sn=$(wc -l < p9_d_repeated_task_training/runs/sac_fix/history.jsonl 2>/dev/null || echo 0)
 [ "$dn" -ge 4000 ] && launch_done dqn
 [ "$sn" -ge 4000 ] && launch_done sac
 sleep 60
done
