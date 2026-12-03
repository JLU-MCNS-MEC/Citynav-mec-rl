#!/bin/bash
set -u
cd "$(dirname "$0")/../.."
while ! grep -q "=== done c2 sac" p9_c_shared/smoke_queue.log 2>/dev/null; do sleep 10; done
# verify 40-episode smoke records and finite last update
/home/jlu-mcns/miniconda3/envs/citynav-mec/bin/python - <<'PY' || exit 1
import json,sys
from pathlib import Path
base=Path('.')
for mode,root in [('c1','p9_c1_inverse_success_gated'),('c2','p9_c2_inverse_no_success_gate')]:
 for a in ('dqn','ppo','sac'):
  p=base/root/a/'smoke/history.jsonl'
  if not p.exists(): raise SystemExit(f'missing {p}')
  rows=[json.loads(x) for x in p.read_text().splitlines() if x.strip()]
  if len(rows)<40: raise SystemExit(f'short {p}: {len(rows)}')
  if not any(r.get('effective_updates',0)>0 for r in rows):
   raise SystemExit(f'no updates {p}')
print('C smoke verified')
PY
if command -v tmux >/dev/null; then
 tmux new-session -d -s p9c_train "cd $(pwd) && ./p9_c_shared/scripts/run_p9c_training.sh > p9_c_shared/training_queue.log 2>&1"
else
 setsid nohup ./p9_c_shared/scripts/run_p9c_training.sh > p9_c_shared/training_queue.log 2>&1 &
fi
