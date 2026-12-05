#!/usr/bin/env python3
import json
from pathlib import Path
import pandas as pd, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
BASE=Path(__file__).resolve().parents[2]
RUNS=[
 ('P9-D DQN','p9_d_repeated_task_training/runs/dqn','#257de0','-'),
 ('P9-D SAC-fix','p9_d_repeated_task_training/runs/sac_fix','#00b894','-'),
 ('P9-E DQN','p9_e_dynamic_coverage_300m/runs/dqn','#257de0','--'),
 ('P9-E SAC','p9_e_dynamic_coverage_300m/runs/sac','#00b894','--'),
]
COLS=[('reward','Reward MA100'),('reward_ref','G_ref MA100'),('success','SR MA100'),
      ('d_sum_ms','Cumulative E2E MA100 (ms)'),('latency_regret_mean','Latency Regret MA100 (ms)'),
      ('mean_step_latency_ms','Mean step latency MA100 (ms)')]
S={}; rows=[]
for name,rel,c,ls in RUNS:
 p=BASE/rel/'history.jsonl'
 df=pd.DataFrame([json.loads(l) for l in p.read_text().splitlines() if l.strip()])
 df=df.sort_values('episode')
 for col,out in COLS: df[out+'_M100']=df[col].rolling(100,min_periods=100).mean()
 S[name]=df
 for _,r in df.iterrows():
  if np.isfinite(r['Reward MA100_M100']):
   rows.append({'experiment':name,'episode':int(r.episode),**{o+'_M100':r[o+'_M100'] for _,o in COLS}})
pd.DataFrame(rows).to_csv(BASE/'p9_e_dynamic_coverage_300m/reports/p9de_ma100.csv',index=False)
fig,axes=plt.subplots(2,3,figsize=(16.5,8.4))
for ax,(col,title) in zip(axes.flat,COLS):
 for name,_,c,ls in RUNS:
  df=S[name]; ax.plot(df.episode,df[title+'_M100'],ls,color=c,lw=1.5,label=name)
 for b in (1000,2000,3000): ax.axvline(b,ls=':',color='#999',lw=.8)
 ax.set_title(title); ax.set_xlabel('Episode'); ax.grid(axis='y',color='#e9e9e9'); ax.set_axisbelow(True)
 ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False); ax.set_xlim(0,4000)
axes.flat[0].legend(frameon=False,fontsize=8)
fig.suptitle('P9-D (500 m) vs P9-E (300 m) — continuous MA100; vertical lines at round boundaries')
fig.tight_layout(); fig.savefig(BASE/'p9_e_dynamic_coverage_300m/figures/p9de_ma100.png',dpi=200); plt.close(fig)
print('wrote',len(rows),'rows')
