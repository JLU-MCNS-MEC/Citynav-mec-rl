#!/usr/bin/env python3
"""Independent P9 monitor: writes a local snapshot every run."""
import json,os,subprocess,datetime
from pathlib import Path
import numpy as np,pandas as pd
BASE=Path(__file__).resolve().parents[2]
RUNS=[('P9-A','dqn','p9/runs/dqn'),('P9-A','ppo','p9/runs/ppo'),('P9-A','sac','p9/runs/sac'),
('C1','dqn','p9_c1_inverse_success_gated/dqn'),('C1','ppo','p9_c1_inverse_success_gated/ppo'),('C1','sac','p9_c1_inverse_success_gated/sac'),
('C2','dqn','p9_c2_inverse_no_success_gate/dqn'),('C2','ppo','p9_c2_inverse_no_success_gate/ppo'),('C2','sac','p9_c2_inverse_no_success_gate/sac'),
('B','dqn','p9_b_linear_weight_04/dqn'),('B','ppo','p9_b_linear_weight_04/ppo'),('B','sac','p9_b_linear_weight_04/sac')]
now=datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
lines=[f'P9 monitor {now}']
try:
 out=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.free,utilization.gpu','--format=csv,noheader'],text=True).strip(); lines.append('GPU '+out)
except Exception as e: lines.append('GPU ERR '+str(e))
try:
 p=subprocess.check_output(['bash','-lc',"pgrep -af 'train_p9|train_p9c|train_p9b'"],text=True).strip(); lines.append('PROCS\n'+p)
except Exception: lines.append('PROCS none')
lines.append('| exp | algo | ep | reward_ma100 | sr_ma100 | e2e_ma100 | regret_ma100 | lr | eps/entropy/alpha | checkpoint |')
for exp,a,d in RUNS:
 h=Path(d)/'history.jsonl'
 if not h.exists(): lines.append(f'| {exp} | {a} | 0 | - | - | - | - | - | - | - |'); continue
 rows=[]
 for line in h.read_text(errors='ignore').splitlines():
  try: rows.append(json.loads(line))
  except Exception: pass
 if not rows: lines.append(f'| {exp} | {a} | 0 | - | - | - | - | - | - | - |'); continue
 df=pd.DataFrame(rows); last=df.tail(100); ep=int(df.episode.max())
 def mm(c): return float(last[c].mean()) if c in last else float('nan')
 lr=float(df.lr.dropna().iloc[-1]) if 'lr' in df and df.lr.notna().any() else float('nan')
 eps=float(df.epsilon.dropna().iloc[-1]) if 'epsilon' in df and df.epsilon.notna().any() else float('nan')
 ent=float(df.entropy.dropna().iloc[-1]) if 'entropy' in df and df.entropy.notna().any() else float('nan')
 alpha=float(df.alpha.dropna().iloc[-1]) if 'alpha' in df and df.alpha.notna().any() else float('nan')
 ck=''
 for f in ('last.pt','best.pt'):
  if (Path(d)/f).exists(): ck+=f+','
 lines.append(f'| {exp} | {a} | {ep}/4000 | {mm("reward"):.4f} | {mm("success"):.3f} | {mm("d_sum_ms"):.0f} | {mm("latency_regret_mean"):.1f} | {lr:.2e} | {eps:.3f}/{ent:.3f}/{alpha:.5f} | {ck} |')
text='\n'.join(lines)+'\n'
(BASE/'p9_c_shared/reports/monitor/latest.txt').write_text(text)
(BASE/f'p9_c_shared/reports/monitor/monitor_{datetime.datetime.now():%Y%m%d_%H%M}.txt').write_text(text)
print(text)
