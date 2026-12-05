#!/bin/bash
set -u
cd "$(dirname "$0")/../.."
PY=/home/jlu-mcns/miniconda3/envs/citynav-mec/bin/python
export CITYNAV_DATA=/home/20261024_1/Workspace/DATA S17C_THREADS=4
for a in dqn sac; do
 d="p9_g_positive_linear_reward/runs/$a"
 [ -f "$d/FORMAL_STARTED" ] || continue
 pgrep -f "train_p9g[.]py --algorithm $a" >/dev/null && continue
 n=$(wc -l < "$d/history.jsonl" 2>/dev/null || echo 0); [ "$n" -ge 4000 ] && continue
 [ -f "$d/last.pt" ] || continue
 $PY -I - "$d" <<'PY2'
import json,shutil,torch,sys
from pathlib import Path
d=Path(sys.argv[1]); c=torch.load(d/'last.pt',map_location='cpu',weights_only=False); ep=int(c.get('episode',0)); h=d/'history.jsonl'
if h.exists():
 rows=[];drop=0
 for line in h.read_text(errors='ignore').splitlines():
  try:
   x=json.loads(line)
   if x.get('episode',0)<=ep: rows.append(x)
   else: drop+=1
  except Exception: pass
 if drop:
  shutil.copy2(h,d/'history.pre_resume.jsonl'); h.write_text(''.join(json.dumps(x)+'\n' for x in rows))
PY2
 EXTRA=""; [ "$a" = sac ] && EXTRA="--sac-alpha-init 0.01 --sac-alpha-max 0.02"
 tmux new-session -d -s p9g_resume_$a "cd $(pwd) && $PY -I p9_g_positive_linear_reward/scripts/train_p9g.py --algorithm $a --delay-weight 2.0 --delay-ref-ms 35000 $EXTRA --episodes 4000 --save-every 100 --out $d --resume $d/last.pt > $d/train_resume.log 2>&1"
done
if ! tmux has-session -t p9g_queue 2>/dev/null; then
 tmux new-session -d -s p9g_queue "cd $(pwd) && ./p9_g_positive_linear_reward/scripts/run_p9g_queue.sh > p9_g_positive_linear_reward/queue.log 2>&1"
fi
