#!/usr/bin/env python3
import json
from pathlib import Path
import pandas as pd, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
BASE=Path(__file__).resolve().parents[2]
RUNS=[
 ('P9-A DQN','p9/runs/dqn','#257de0','-'),
 ('P9-A PPO','p9/runs/ppo','#f47230','-'),
 ('P9-A SAC','p9/runs/sac','#00b894','-'),
 ('C1-DQN','p9_c1_inverse_success_gated/dqn','#6a4ce2','--'),
 ('C2-DQN','p9_c2_inverse_no_success_gate/dqn','#d63031','--'),
 ('C3-SAC','p9_c3_stepwise_inverse_historical_sr/runs/sac','#8e44ad',':'),
]
series={}
for name,rel,c,ls in RUNS:
 p=BASE/rel/'history.jsonl'
 if not p.exists(): continue
 df=pd.DataFrame([json.loads(l) for l in p.read_text().splitlines() if l.strip()])
 if len(df)<500: continue
 df=df.sort_values('episode')
 for col,out in [('reward','reward'),('success','sr'),('d_sum_ms','e2e'),('latency_regret_mean','regret'),('mean_step_latency_ms','step_lat')]:
  df[out+'_m100']=df[col].rolling(100,min_periods=100).mean()
 cols=['episode','reward_m100','sr_m100','e2e_m100','regret_m100','step_lat_m100']
 for c in ('r_lat_sum','r_success_sum'):
  if c in df:
   df[c+'_m100']=df[c].rolling(100,min_periods=100).mean(); cols.append(c+'_m100')
 series[name]=df[cols]
# CSV
rows=[]
for name,df in series.items():
 for _,r in df.iterrows():
  if np.isfinite(r['reward_m100']): rows.append({'experiment':name,'episode':int(r.episode),**{k:r[k] for k in ['reward_m100','sr_m100','e2e_m100','regret_m100','step_lat_m100'] if k in r}})
pd.DataFrame(rows).to_csv(BASE/'p9/reports/completed_ma100.csv',index=False)
fig,axes=plt.subplots(2,4,figsize=(19,8.2))
panels=[('reward_m100','Reward MA100 (P9-A linear 0.3)',['P9-A DQN','P9-A PPO','P9-A SAC']),
 ('reward_m100','Reward MA100 (C1/C2 inverse)',['C1-DQN','C2-DQN']),
 ('reward_m100','Reward MA100 (C3 stepwise)',['C3-SAC']),
 ('sr_m100','SR MA100',list(series)),
 ('e2e_m100','Cumulative E2E MA100 (ms)',list(series)),
 ('regret_m100','Latency Regret MA100 (ms)',list(series)),
 ('step_lat_m100','Mean step latency MA100 (ms)',list(series)),
 ('r_lat_sum_m100','C3-SAC reward components MA100',['C3-SAC'])]
styles={n:(c,ls) for n,_,c,ls in RUNS}
for ax,(col,title,names) in zip(axes.flat,panels):
 for name in names:
  if name not in series: continue
  df=series[name]; c,ls=styles[name]
  ax.plot(df.episode,df[col],ls,color=c,lw=1.5,label=name)
  if col=='r_lat_sum_m100' and 'r_success_sum_m100' in df:
   ax.plot(df.episode,df['r_success_sum_m100'],'-',color='#e17055',lw=1.2,label='success term')
 ax.set_title(title); ax.set_xlabel('Episode'); ax.grid(axis='y',color='#e8e8e8'); ax.set_axisbelow(True)
 ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False); ax.set_xlim(0,4000)
 ax.legend(frameon=False,fontsize=7)
fig.suptitle('P9 completed results — MA100 (100-episode rolling mean)')
fig.tight_layout(); fig.savefig(BASE/'p9/figures/p9_completed_ma100.png',dpi=200); plt.close(fig)
print('experiments',list(series))
