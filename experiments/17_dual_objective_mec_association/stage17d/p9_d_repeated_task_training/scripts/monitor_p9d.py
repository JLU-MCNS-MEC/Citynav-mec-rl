#!/usr/bin/env python3
import json,subprocess,datetime
from pathlib import Path
import numpy as np,pandas as pd
BASE=Path(__file__).resolve().parents[1]
rows=[]
for a in ('dqn','sac_fix'):
 p=BASE/'runs'/a/'history.jsonl'
 if not p.exists(): rows.append((a,0,0,None,None,None,None,None,None,None)); continue
 h=pd.DataFrame([json.loads(l) for l in p.read_text().splitlines() if l.strip()])
 if not len(h): rows.append((a,0,0,None,None,None,None,None,None,None)); continue
 t=h.tail(100); ep=int(h.episode.max()); rnd=(ep-1)//1000+1
 def m(c): return float(t[c].mean()) if c in t else float('nan')
 lr=float(h.lr.dropna().iloc[-1]); eps=float(h.epsilon.dropna().iloc[-1]) if h.epsilon.notna().any() else float('nan')
 alpha=float(h.alpha.dropna().iloc[-1]) if 'alpha' in h and h.alpha.notna().any() else float('nan')
 ent=float(h.entropy.dropna().iloc[-1]) if 'entropy' in h and h.entropy.notna().any() else float('nan')
 try:
  import torch; ck=int(torch.load(BASE/'runs'/a/'last.pt',map_location='cpu',weights_only=False).get('episode',-1))
 except Exception: ck=-1
 rows.append((a,ep,rnd,m('reward'),m('reward_ref'),m('success'),m('d_sum_ms'),m('latency_regret_mean'),lr,eps,alpha,ent,ck))
try: gpu=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.free,utilization.gpu','--format=csv,noheader'],text=True).strip()
except Exception: gpu='ERR'
try: procs=subprocess.check_output(['bash','-lc',"pgrep -af 'train_p9d.py'"],text=True).strip()
except Exception: procs='none'
lines=[f'P9-D monitor {datetime.datetime.now():%Y-%m-%d %H:%M:%S}',f'GPU {gpu}','PROCS\n'+procs,
'| algo | ep | round | reward_ma100 | gref_ma100 | sr_ma100 | e2e_ma100 | regret_ma100 | lr | eps | alpha | entropy | ckpt |']
for r in rows:
 a,ep,rnd,R,G,S,D,Reg,lr,eps,alpha,ent,ck=r
 def f(x,nd=3): return '-' if x is None or (isinstance(x,float) and not np.isfinite(x)) else f'{x:.{nd}f}'
 lrs=f'{lr:.2e}' if isinstance(lr,float) else '-'
 lines.append(f'| {a} | {ep}/4000 | {rnd} | {f(R)} | {f(G)} | {f(S)} | {f(D,0)} | {f(Reg,1)} | {lrs} | {f(eps)} | {f(alpha,6)} | {f(ent)} | {ck} |')
txt='\n'.join(lines)+'\n'; (BASE/'reports').mkdir(exist_ok=True)
(BASE/'reports/monitor_latest.txt').write_text(txt)
(BASE/f'reports/monitor_{datetime.datetime.now():%Y%m%d_%H%M}.txt').write_text(txt)
print(txt)
