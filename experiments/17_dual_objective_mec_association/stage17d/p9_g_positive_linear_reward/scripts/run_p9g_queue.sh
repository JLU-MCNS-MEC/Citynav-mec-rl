#!/bin/bash
set -u
cd "$(dirname "$0")/../.."
PY=/home/jlu-mcns/miniconda3/envs/citynav-mec/bin/python
export CITYNAV_DATA=/home/20261024_1/Workspace/DATA S17C_THREADS=4
active(){ pgrep -f 'train_p9[efg][.]py' | wc -l; }
launch_done(){
 a=$1; d="p9_g_positive_linear_reward/runs/$a"; mkdir -p "$d"
 [ -f "$d/FORMAL_STARTED" ] && return
 while [ "$(active)" -ge 2 ]; do sleep 45; done
 if [ ! -f "$d/smoke/DONE" ]; then
  mkdir -p "$d/smoke"
  EXTRA=""; [ "$a" = sac ] && EXTRA="--sac-alpha-init 0.01 --sac-alpha-max 0.02"
  "$PY" -I p9_g_positive_linear_reward/scripts/train_p9g.py --algorithm "$a" --delay-weight 2.0 --delay-ref-ms 35000 $EXTRA --episodes 40 --save-every 20 --out "$d/smoke" > "$d/smoke/train.log" 2>&1
  n=$(wc -l < "$d/smoke/history.jsonl" 2>/dev/null || echo 0)
  [ "$n" -ge 40 ] && touch "$d/smoke/DONE" || { touch "$d/FAILED"; return; }
 fi
 while [ "$(active)" -ge 2 ]; do sleep 45; done
 touch "$d/FORMAL_STARTED"
 EXTRA=""; [ "$a" = sac ] && EXTRA="--sac-alpha-init 0.01 --sac-alpha-max 0.02"
 "$PY" -I p9_g_positive_linear_reward/scripts/train_p9g.py --algorithm "$a" --delay-weight 2.0 --delay-ref-ms 35000 $EXTRA --episodes 4000 --save-every 100 --out "$d" > "$d/train.log" 2>&1 &
}
while :; do
 dn=$(wc -l < p9_f_partial_historical_sr/runs/dqn/history.jsonl 2>/dev/null || echo 0)
 sn=$(wc -l < p9_f_partial_historical_sr/runs/sac/history.jsonl 2>/dev/null || echo 0)
 [ "$dn" -ge 4000 ] && launch_done dqn
 [ "$sn" -ge 4000 ] && launch_done sac
 sleep 60
done
