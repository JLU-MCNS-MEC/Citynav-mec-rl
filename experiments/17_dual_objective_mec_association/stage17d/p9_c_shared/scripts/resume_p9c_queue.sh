#!/bin/bash
set -u
cd "$(dirname "$0")/../.."
PY=/home/jlu-mcns/miniconda3/envs/citynav-mec/bin/python
export CITYNAV_DATA=/home/20261024_1/Workspace/DATA S17C_THREADS=4
active(){ a=$(pgrep -f 'p9_c_shared/scripts/train_p9c.py' | wc -l); b=$(pgrep -f 'p9/scripts/train_p9.py' | wc -l); echo $((a+b)); }
RUNS=("c1 dqn" "c2 dqn" "c1 ppo" "c2 ppo" "c1 sac" "c2 sac")
for spec in "${RUNS[@]}"; do
 set -- $spec; mode=$1; algo=$2
 root=$( [ "$mode" = c1 ] && echo p9_c1_inverse_success_gated || echo p9_c2_inverse_no_success_gate )
 d="$root/$algo"
 [ -f "$d/DONE" ] && continue
 pgrep -f "train_p9c.py.*--out $d" >/dev/null && continue
 while [ "$(active)" -ge 2 ]; do sleep 30; done
 mkdir -p "$d"; rm -f "$d/FAILED"
 args=(--algorithm "$algo" --reward-mode "$mode" --episodes 4000 --eval-every 500 --out "$d")
 if [ -f "$d/last.pt" ]; then
  $PY -I - "$d" <<'PY2'
import json,sys,shutil,torch
from pathlib import Path
d=Path(sys.argv[1]); c=torch.load(d/'last.pt',map_location='cpu',weights_only=False); ep=int(c.get('episode',0))
h=d/'history.jsonl'
if h.exists():
 rows=[]; drop=0
 for line in h.read_text(errors='ignore').splitlines():
  try:
   x=json.loads(line)
   if x.get('episode',0)<=ep: rows.append(x)
   else: drop+=1
  except Exception: pass
 if drop:
  shutil.copy2(h,d/'history.pre_resume.jsonl')
  h.write_text(''.join(json.dumps(x)+'\n' for x in rows))
  print('trimmed',drop,'to',ep)
PY2
  args+=(--resume "$d/last.pt")
 fi
 echo "=== start $mode $algo $(date -Iseconds) resume=$([ -f "$d/last.pt" ] && echo yes || echo no) ==="
 "$PY" -I p9_c_shared/scripts/train_p9c.py "${args[@]}" > "$d/train.log" 2>&1 &
done
while [ "$(active)" -gt 0 ]; do sleep 60; done
for spec in "${RUNS[@]}"; do
 set -- $spec; mode=$1; algo=$2
 root=$( [ "$mode" = c1 ] && echo p9_c1_inverse_success_gated || echo p9_c2_inverse_no_success_gate )
 d="$root/$algo"; n=$(wc -l < "$d/history.jsonl" 2>/dev/null || echo 0)
 [ "$n" -ge 4000 ] && touch "$d/DONE" || touch "$d/FAILED"
done
touch p9_c_shared/C_QUEUE_DONE
echo "=== C queue finished $(date -Iseconds) ==="
