#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
BASE=Path(__file__).resolve().parents[1]
COLS=[('reward_m100','Reward MA100'),('reward_ref_m100','G_ref MA100'),('sr_m100','SR MA100'),
      ('e2e_m100','Cumulative E2E MA100'),('regret_m100','Latency Regret MA100'),('step_m100','Mean step latency MA100')]
data={}
for a in ('dqn','sac_fix'):
 p=BASE/'runs'/a/'history.jsonl'
 if not p.exists(): continue
 h=pd.DataFrame([json.loads(l) for l in p.read_text().splitlines() if l.strip()]).sort_values('episode')
 if len(h)<100: data[a]=h; continue
 for c,o in [('reward','reward'),('reward_ref','reward_ref'),('success','sr'),('d_sum_ms','e2e'),('latency_regret_mean','regret'),('mean_step_latency_ms','step')]:
  h[o+'_m100']=h[c].rolling(100,min_periods=100).mean()
 data[a]=h
out={'generated_at':pd.Timestamp.now().isoformat(),'algorithms':{}}
for a,h in data.items():
 rec={'episodes':int(h.episode.max()),'stages':[],'pairing':[]}
 if len(h)>=100:
  for k in range(1,9):
   start=500*(k-1)+1; end=min(500*k,int(h.episode.max()))
   if end-start+1<500: continue
   x=h[(h.episode>=start+99)&(h.episode<=end)]
   if len(x)<2: continue
   def slope(c): return float(np.polyfit(x.episode,x[c],1)[0]*100)
   rec['stages'].append({'stage':k,'start':start,'end':end,
    'reward_start':float(x.reward_m100.iloc[0]),'reward_end':float(x.reward_m100.iloc[-1]),
    'reward_slope_per100':slope('reward_m100'),'reward_std':float(x.reward_m100.std()),
    'gref_start':float(x.reward_ref_m100.iloc[0]),'gref_end':float(x.reward_ref_m100.iloc[-1]),
    'sr_start':float(x.sr_m100.iloc[0]),'sr_end':float(x.sr_m100.iloc[-1]),
    'e2e_start':float(x.e2e_m100.iloc[0]),'e2e_end':float(x.e2e_m100.iloc[-1]),
    'regret_start':float(x.regret_m100.iloc[0]),'regret_end':float(x.regret_m100.iloc[-1]),
    'step_start':float(x.step_m100.iloc[0]),'step_end':float(x.step_m100.iloc[-1])})
 # round pairing
 for r in range(2,5):
  cur=h[(h.episode>(r-1)*1000)&(h.episode<=r*1000)]
  if len(cur)<1000: break
  cur=cur.sort_values('round_pos')
  for prev in range(1,r):
   pv=h[(h.episode>(prev-1)*1000)&(h.episode<=prev*1000)].sort_values('round_pos')
   if len(pv)<1000: continue
   # align by task_index/round_pos (all 1000)
   m=pv.set_index('task_index')
   pairs=[]; succ=[]
   for _,c in cur.iterrows():
    if c.task_index not in m.index: continue
    p=m.loc[c.task_index]; pairs.append((c,p)); succ.append((bool(p.success),bool(c.success)))
   dg=np.array([c.reward_ref-p.reward_ref for c,p in pairs]); dd=np.array([p.d_sum_ms-c.d_sum_ms for c,p in pairs])
   dr=np.array([p.latency_regret_mean-c.latency_regret_mean for c,p in pairs])
   f2s=sum(1 for x,y in succ if not x and y); s2f=sum(1 for x,y in succ if x and not y)
   rec['pairing'].append({'round':r,'prev_round':prev,'n':len(pairs),
    'gref_improved_frac':float(np.mean(dg>0)),'delay_decreased_frac':float(np.mean(dd>0)),
    'both_success_delay_gain_mean_ms':float(np.mean(dd[[x and y for x,y in succ]])) if any(x and y for x,y in succ) else None,
    'success_fail_to_success':int(f2s),'success_success_to_fail':int(s2f),
    'gref_delta_mean':float(dg.mean()),'delay_delta_mean_ms':float(dd.mean()),
    'regret_decrease_mean_ms':float(dr.mean())})
 out['algorithms'][a]=rec
(BASE/'reports/analysis_latest.json').write_text(json.dumps(out,indent=2,default=float))
# markdown concise
lines=['# P9-D analysis snapshot',f"generated {out['generated_at']}",'']
for a,r in out['algorithms'].items():
 lines.append(f'## {a.upper()}  episodes={r["episodes"]}/4000')
 if r['stages']:
  lines.append('| Stage | Reward start→end | slope/100 | SR start→end | E2E start→end | Regret start→end |')
  lines.append('|---|---:|---:|---:|---:|---:|')
  for s in r['stages']:
   lines.append(f"| {s['start']}-{s['end']} | {s['reward_start']:.3f}→{s['reward_end']:.3f} | {s['reward_slope_per100']:+.3f} | {s['sr_start']:.3f}→{s['sr_end']:.3f} | {s['e2e_start']:.0f}→{s['e2e_end']:.0f} | {s['regret_start']:.1f}→{s['regret_end']:.1f} |")
 if r['pairing']:
  lines.append('| Round vs prev | n | Gref improved | Delay decreased | both-success delay gain | F→S | S→F |')
  lines.append('|---|---:|---:|---:|---:|---:|---:|')
  for p in r['pairing']:
   g=p['both_success_delay_gain_mean_ms']; lines.append(f"| {p['round']} vs {p['prev_round']} | {p['n']} | {p['gref_improved_frac']:.3f} | {p['delay_decreased_frac']:.3f} | {g:.1f} | {p['success_fail_to_success']} | {p['success_success_to_fail']} |" if g is not None else f"| {p['round']} vs {p['prev_round']} | {p['n']} | {p['gref_improved_frac']:.3f} | {p['delay_decreased_frac']:.3f} | - | {p['success_fail_to_success']} | {p['success_success_to_fail']} |")
(BASE/'reports/analysis_latest.md').write_text('\n'.join(lines)+'\n')
# figures
fig,axes=plt.subplots(2,3,figsize=(15,7.5))
for name,h in data.items():
 if len(h)<100: continue
 for ax,(c,title) in zip(axes.flat,COLS): ax.plot(h.episode,h[c],lw=1.4,label=name.upper())
for ax,(c,title) in zip(axes.flat,COLS):
 for b in (1000,2000,3000): ax.axvline(b,ls='--',color='#999',lw=.8)
 ax.set_title(title); ax.set_xlabel('Episode'); ax.grid(axis='y',color='#eee'); ax.legend(frameon=False)
 axes.flat[0].set_xlim(0,4000)
fig.tight_layout(); fig.savefig(BASE/'figures/p9d_ma100.png',dpi=180); plt.close(fig)
print((BASE/'reports/analysis_latest.md').read_text()[:4000])
