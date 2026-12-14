#!/usr/bin/env python3
import json,csv
from pathlib import Path
import numpy as np
RUNS=Path('/data/citynav_mec/runs/p9_k/k6')
META={'A_dqn':('K6-A','DQN'),'A_sac':('K6-A','SAC'),'B_dqn':('K6-B','DQN'),'B_sac':('K6-B','SAC'),'C_dqn':('K6-C','DQN'),'C_sac':('K6-C','SAC')}
OUT=Path(__file__).resolve().parents[1]/'reports'
def rows(run):
    p=RUNS/run/'history.jsonl'
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []
def ref(r):
    s=r.get('sr_hist_base',0.5) or 0.5; s=max(0.2,min(1.0,s))
    return 0.01*(1 if r['success'] else 0)+0.99*(1-r['d_sum_ms']/(80000*s))
def w(rs,key,n):
    v=[r[key] for r in rs[-n:] if r.get(key) is not None]
    return float(np.mean(v)) if v else float('nan')
out=[]
for run,(g,a) in META.items():
    rs=rows(run)
    if not rs: continue
    for n in (100,500,1000):
        rr=rs[-n:]; sr=float(np.mean([r['success'] for r in rr])); d=float(np.mean([r['d_sum_ms'] for r in rr]))
        succ=[r['d_sum_ms'] for r in rr if r['success']]; fail=[r['d_sum_ms'] for r in rr if not r['success']]
        out.append({'experiment':g,'algo':a,'window':f'last{n}','reward':float(np.mean([r['reward'] for r in rr])),
                    'ref_reward':float(np.mean([ref(r) for r in rr])),'sr':sr,'e2e':d,
                    'e2e_succ':float(np.mean(succ)) if succ else float('nan'),
                    'e2e_fail':float(np.mean(fail)) if fail else float('nan'),
                    'regret':float(np.mean([r.get('latency_regret_mean',0) for r in rr])),
                    'e2e_over_sr':d/sr if sr>0 else float('nan')})
p=OUT/'k6_final_metrics.csv'
with p.open('w',newline='') as f:
    wr=csv.DictWriter(f,fieldnames=list(out[0])); wr.writeheader(); wr.writerows(out)
print('wrote',p)
