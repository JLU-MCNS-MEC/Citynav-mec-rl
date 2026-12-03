#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
P9=Path(__file__).resolve().parents[1]; RUNS=P9/'runs'; FIG=P9/'figures'; FIG.mkdir(exist_ok=True)
ALGOS=['dqn','ppo','sac']; COL={'dqn':'#257de0','ppo':'#f47230','sac':'#00b894'}
def load(a):
 hp=RUNS/a/'history.jsonl'; dp=RUNS/a/'dev.jsonl'
 if not hp.exists(): return None,None
 h=pd.DataFrame([json.loads(x) for x in hp.read_text().splitlines() if x.strip()])
 d=pd.DataFrame([json.loads(x) for x in dp.read_text().splitlines() if x.strip()]) if dp.exists() else pd.DataFrame()
 return (h, d) if len(h) else (None,None)
def blocks(h):
 out=[]
 for k in range(1,9):
  x=h[(h.episode>500*(k-1))&(h.episode<=500*k)]
  if len(x): out.append({'block':k,'n':len(x),'mean':float(x.reward.mean()),
    'sr':float(x.success.mean()),'delay':float(x.d_sum_ms.mean()),
    'step_lat':float(x.mean_step_latency_ms.mean()),
    'regret':float(x.latency_regret_mean.mean())})
 return out
def main():
 S={'algorithms':{},'baselines':{}}
 for p in ['fixed_large','max_quality','max_rate','min_latency','random']:
  f=P9.parent/'p8/runs/baselines'/p/'history.jsonl'
  if f.exists():
   r=[json.loads(l) for l in f.read_text().splitlines() if l.strip()]
   S['baselines'][p]={'reward_p9':float(np.mean([float(x['success'])-0.3*float(x['d_sum_ms'])/10000 for x in r])),
    'reward_p8':float(np.mean([x['reward'] for x in r])),'sr':float(np.mean([x['success'] for x in r])),
    'delay':float(np.mean([x['d_sum_ms'] for x in r]))}
 for a in ALGOS:
  h,d=load(a)
  if h is None: continue
  ma=h.reward.rolling(100,min_periods=100).mean(); last=h.tail(500); bs=blocks(h)
  rec={'episodes':len(h),'blocks':bs,'last500':{'mean':float(last.reward.mean()),
   'std':float(last.reward.std()),'p5':float(last.reward.quantile(.05)),
   'p50':float(last.reward.median()),'p95':float(last.reward.quantile(.95)),
   'min':float(last.reward.min()),'max':float(last.reward.max()),
   'sr':float(last.success.mean()),'delay':float(last.d_sum_ms.mean()),
   'step_lat':float(last.mean_step_latency_ms.mean()),
   'regret':float(last.latency_regret_mean.mean())},
   'ma100':{'mean':float(ma.mean()),'std':float(ma.std()),'min':float(ma.min()),
    'max':float(ma.max()),'p5':float(ma.quantile(.05)),'p95':float(ma.quantile(.95))},
   'last500_extra':{
     'success_delay':float(last[last.success].d_sum_ms.mean()) if last.success.any() else None,
     'failure_delay':float(last[~last.success].d_sum_ms.mean()) if (~last.success).any() else None,
     'failure_counts':{k:int(v) for k,v in last.failure.value_counts().items()},
     'expert_share':(lambda tot:{k:float(sum(x.get(k,0) for x in last.expert_selection))/max(tot,1) for k in ('small','medium','ts','tm','large')})(sum(sum(x.values()) for x in last.expert_selection)),
     'node_share':(lambda ns:{str(i):float(ns[i]/max(sum(ns),1)) for i in range(10)})(np.sum(np.asarray(list(last.model_selection)),axis=0)),
     'last_diag':{k:float(last[k].dropna().iloc[-1]) for k in ('loss_q','loss_pi','loss_v','alpha','entropy','approx_kl','grad_q','grad_pi','td_error','target_updates','effective_updates') if k in last and last[k].notna().any()}},
   'ma100_by_metric':{c:{'mean':float(h[c].rolling(100,min_periods=100).mean().mean()),
     'std':float(h[c].rolling(100,min_periods=100).mean().std()),
     'min':float(h[c].rolling(100,min_periods=100).mean().min()),
     'max':float(h[c].rolling(100,min_periods=100).mean().max())} for c in ('reward','success','d_sum_ms','mean_step_latency_ms','latency_regret_mean')},
   'dev':d.iloc[-1].to_dict() if len(d) else None,
   'dev_history':d[['episode','reward','sr','delay_ms','latency_regret_mean']].to_dict('records') if len(d) else [],
   'update_fields':[k for k in h.columns if k in ('loss_q','loss_pi','loss_v','alpha','entropy','approx_kl','grad_q','grad_pi','critic_updates','target_updates','td_error')]}
  S['algorithms'][a]=rec
 (P9/'reports/P9_SNAPSHOT.json').write_text(json.dumps(S,indent=2,default=float))
 fig,axes=plt.subplots(4,1,figsize=(12,11),sharex=True)
 for a in ALGOS:
  h,d=load(a)
  if h is None: continue
  for ax,col in zip(axes,['reward','success','d_sum_ms','latency_regret_mean']):
   ax.plot(h.episode,h[col].rolling(100,min_periods=100).mean(),color=COL[a],lw=1.6,label=a)
  axes[0].legend(frameon=False,ncol=3)
 axes[0].set_ylabel('Reward MA100'); axes[1].set_ylabel('SR MA100')
 axes[2].set_ylabel('Cumulative delay MA100 (ms)'); axes[3].set_ylabel('Latency regret MA100 (ms)')
 axes[3].set_xlabel('Episode')
 for ax in axes: ax.grid(axis='y',color='#e6e6e6'); ax.set_axisbelow(True); ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False); ax.set_xlim(0,4000)
 fig.tight_layout(); fig.savefig(FIG/'p9_ma100.png',dpi=200); plt.close(fig)
 fig,ax=plt.subplots(figsize=(9,3.6))
 for a in ALGOS:
  h,d=load(a)
  if h is None: continue
  bs=blocks(h); ax.plot([b['block'] for b in bs],[b['mean'] for b in bs],marker='o',color=COL[a],label=a)
 ax.set_xlabel('500-episode block'); ax.set_ylabel('mean reward'); ax.legend(frameon=False,ncol=3)
 ax.grid(axis='y',color='#e6e6e6'); ax.set_axisbelow(True); ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
 fig.tight_layout(); fig.savefig(FIG/'p9_block_returns.png',dpi=200); plt.close(fig)
 print(json.dumps({a:{'ep':v['episodes'],'last500':v['last500'],'dev':v['dev']} for a,v in S['algorithms'].items()},indent=2,default=float)[:6000])
if __name__=='__main__': main()
