#!/bin/bash
set -u
cd "$(dirname "$0")/../.."
PY=/home/jlu-mcns/miniconda3/envs/citynav-mec/bin/python
export CITYNAV_DATA=/home/20261024_1/Workspace/DATA S17C_THREADS=4
# P9-A SAC resume if incomplete
if ! pgrep -f 'p9/scripts/train_p9.py' >/dev/null; then
 n=$(wc -l < p9/runs/sac/history.jsonl 2>/dev/null || echo 0)
 if [ "$n" -lt 4000 ] && [ -f p9/runs/sac/last.pt ]; then
  $PY -I - <<'PY2'
import json,shutil,torch
from pathlib import Path
d=Path('p9/runs/sac'); c=torch.load(d/'last.pt',map_location='cpu',weights_only=False); ep=int(c.get('episode',0))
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
  print('p9a trimmed',drop,'to',ep)
PY2
  tmux new-session -d -s p9_recovery "cd $(pwd) && $PY -I p9/scripts/train_p9.py --algorithm sac --episodes 4000 --eval-every 500 --out p9/runs/sac --resume p9/runs/sac/last.pt > p9/runs/sac/train_resume.log 2>&1"
 fi
fi
# C2 smoke if not completed with the corrected denominator
if [ ! -f p9_c_shared/C2_SMOKE_DONE ] && ! tmux has-session -t c2_smoke 2>/dev/null; then
 tmux new-session -d -s c2_smoke "cd $(pwd) && ./p9_c_shared/scripts/run_c2_smoke_after_p9a.sh > p9_c_shared/c2_smoke.log 2>&1"
fi
if ! tmux has-session -t c_queue_wait 2>/dev/null; then
 tmux new-session -d -s c_queue_wait "cd $(pwd) && ./p9_c_shared/scripts/start_c_queue_after_smoke.sh > p9_c_shared/c_queue_start.log 2>&1"
fi
if ! pgrep -f 'start_b_after_c.sh' >/dev/null; then
 setsid nohup ./p9_b_linear_weight_04/scripts/start_b_after_c.sh > p9_b_linear_weight_04/start_after_c.log 2>&1 &
fi
