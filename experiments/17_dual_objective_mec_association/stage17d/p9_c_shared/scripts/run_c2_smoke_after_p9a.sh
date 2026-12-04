#!/bin/bash
set -u
cd "$(dirname "$0")/../.."
PY=/home/jlu-mcns/miniconda3/envs/citynav-mec/bin/python
export CITYNAV_DATA=/home/20261024_1/Workspace/DATA S17C_THREADS=4
while pgrep -f 'p9/scripts/train_p9.py' >/dev/null; do sleep 20; done
for a in dqn ppo sac; do
 d="p9_c2_inverse_no_success_gate/$a/smoke"; rm -rf "$d"; mkdir -p "$d"
 echo "=== c2 smoke $a $(date -Iseconds) ==="
 "$PY" -I p9_c_shared/scripts/train_p9c.py --algorithm "$a" --reward-mode c2 --episodes 40 --eval-every 1000 --out "$d" > "$d/train.log" 2>&1
 echo "=== done c2 $a $(date -Iseconds) ==="
done
touch p9_c_shared/C2_SMOKE_DONE
