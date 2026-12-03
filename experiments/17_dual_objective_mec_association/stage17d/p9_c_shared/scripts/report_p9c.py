#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
BASE=Path(__file__).resolve().parents[2]
ROOTS={'c1':BASE/'p9_c1_inverse_success_gated','c2':BASE/'p9_c2_inverse_no_success_gate'}
ALGOS=['dqn','ppo','sac']; COL={'dqn':'#257de0','ppo':'#f47230','sac':'#00b894'}
FIG=BASE/'p9_c_shared/figures'; FIG.mkdir(exist_ok=True)
def load(mode,a):
 p=ROOTS[mode]/a; hp=p/'history.jsonl'; dp=p/'dev.jsonl'
 if not hp.exists(): return None,None
 h=pd.DataFrame([json.loads(x) for x in hp.read_text().splitlines() if x.strip()])
 d=pd.DataFrame([json.loads(x) for x in dp.read_text().splitlines() if x.strip()]) if dp.exists() else pd.DataFrame()
 return (h,d) if len(h) else (None,None)
def blocks(h):
 out=[]
 for k in range(1,9):
  x=h[(h.episode>500*(k-1))&(h.episode<=500*k)]
  if len(x)==500:
   out.append({'block':k,'mean':float(x.reward.mean()),'sr':float(x.success.mean()),
    'delay':float(x.d_sum_ms.mean()),'step_lat':float(x.mean_step_latency_ms.mean()),
    'regret':float(x.latency_regret_mean.mean())})
 return out
def ma(h,c):
 s=h[c].rolling(100,min_periods=100).mean(); return {'mean':float(s.mean()),'std':float(s.std()),'min':float(s.min()),'max':float(s.max())}
def main():
 S={'experiments':{}}
 for mode in ROOTS:
  for a in ALGOS:
   h,d=load(mode,a)
   if h is None: continue
   key=f'{mode}-{a}'; last=h.tail(500)
   S['experiments'][key]={'mode':mode,'algorithm':a,'episodes':len(h),'blocks':blocks(h),
    'last500':{'mean':float(last.reward.mean()),'std':float(last.reward.std()),
      'p5':float(last.reward.quantile(.05)),'p95':float(last.reward.quantile(.95)),
      'sr':float(last.success.mean()),'delay':float(last.d_sum_ms.mean()),
      'step_lat':float(last.mean_step_latency_ms.mean()),'regret':float(last.latency_regret_mean.mean())},
    'ma100':{c:ma(h,c) for c in ('reward','success','d_sum_ms','mean_step_latency_ms','latency_regret_mean')},
    'dev':d.iloc[-1].to_dict() if len(d) else None}
 (BASE/'p9_c_shared/reports/P9_C_SNAPSHOT.json').write_text(json.dumps(S,indent=2,default=float))
 fig,axes=plt.subplots(4,1,figsize=(12,11),sharex=True)
 for mode in ROOTS:
  for a in ALGOS:
   h,d=load(mode,a)
   if h is None: continue
   ls='-' if mode=='c1' else '--'
   for ax,c in zip(axes,['reward','success','d_sum_ms','latency_regret_mean']):
    ax.plot(h.episode,h[c].rolling(100,min_periods=100).mean(),ls,color=COL[a],lw=1.3,label=f'{mode}-{a}')
 axes[0].legend(frameon=False,ncol=3,fontsize=8)
 axes[0].set_ylabel('Reward MA100'); axes[1].set_ylabel('SR MA100'); axes[2].set_ylabel('Delay MA100'); axes[3].set_ylabel('Regret MA100')
 axes[3].set_xlabel('Episode')
 for ax in axes: ax.grid(axis='y',color='#e6e6e6'); ax.set_axisbelow(True); ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False); ax.set_xlim(0,4000)
 fig.tight_layout(); fig.savefig(FIG/'p9c_ma100.png',dpi=180); plt.close(fig)
 print(json.dumps({k:{'ep':v['episodes'],'dev':v['dev']} for k,v in S['experiments'].items()},indent=2,default=float)[:4000])
if __name__=='__main__': main()
