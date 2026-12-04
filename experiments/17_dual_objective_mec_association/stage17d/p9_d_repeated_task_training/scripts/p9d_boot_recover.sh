#!/bin/bash
set -u
cd "$(dirname "$0")/../.."
PY=/home/jlu-mcns/miniconda3/envs/citynav-mec/bin/python
export CITYNAV_DATA=/home/20261024_1/Workspace/DATA S17C_THREADS=4
for a in dqn sac; do
 pgrep -f "train_p9d[.]py --algorithm $a" >/dev/null && continue
 d="p9_d_repeated_task_training/runs/$a"; mkdir -p "$d"
 n=$(wc -l < "$d/history.jsonl" 2>/dev/null || echo 0)
 [ "$n" -ge 4000 ] && continue
 if [ -f "$d/last.pt" ]; then
  $PY -I - "$d" "$a" <<'PY2'
import json,shutil,torch,sys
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
  shutil.copy2(h,d/'history.pre_resume.jsonl'); h.write_text(''.join(json.dumps(x)+'\n' for x in rows))
  print('trim',sys.argv[2],drop,'to',ep)
PY2
  tmux new-session -d -s p9d_resume_$a "cd $(pwd) && $PY -I p9_d_repeated_task_training/scripts/train_p9d.py --algorithm $a --delay-weight 1.0 --episodes 4000 --save-every 100 --out $d --resume $d/last.pt > $d/train_resume.log 2>&1"
 else
  [ -f "$d/history.jsonl" ] && mv "$d/history.jsonl" "$d/history.pre_restart.jsonl"
  tmux new-session -d -s p9d_resume_$a "cd $(pwd) && $PY -I p9_d_repeated_task_training/scripts/train_p9d.py --algorithm $a --delay-weight 1.0 --episodes 4000 --save-every 100 --out $d > $d/train.log 2>&1"
 fi
done
