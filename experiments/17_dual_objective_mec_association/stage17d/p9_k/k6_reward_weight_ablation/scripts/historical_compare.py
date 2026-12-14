#!/usr/bin/env python3
"""K6 vs K1/K2/K5 on the common 4001-5000 / 4501-5000 windows."""
import json, csv
from pathlib import Path
import numpy as np
ROOT=Path('/data/citynav_mec/runs/p9_k')
OUT=Path(__file__).resolve().parents[1]/'reports'
def rows(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []
def stat(rs,lo,hi):
    r=rs[lo:hi]
    if not r: return None
    sr=np.mean([x['success'] for x in r]); d=np.mean([x['d_sum_ms'] for x in r])
    ref=np.mean([0.01*(1 if x['success'] else 0)+0.99*(1-x['d_sum_ms']/80000) for x in r])
    succ=[x['d_sum_ms'] for x in r if x['success']]; fail=[x['d_sum_ms'] for x in r if not x['success']]
    return {'n':len(r),'sr':sr,'e2e':d,'ref':ref,'e2e_succ':np.mean(succ) if succ else float('nan'),'e2e_fail':np.mean(fail) if fail else float('nan'),
            'reg':np.mean([x.get('latency_regret_mean',0) for x in r])}
def main():
    L=['# K6 历史对比（共同训练区间）','','状态说明：K1=129 维；K2/K6=159 维（原预测器）；K5=164 维（+5 适用性）。','K1/K2/K5 与 K6-A 奖励形式不同；参考 Reward 统一定义为 0.01S+0.99(1-D/80000)。','']
    for lo,hi in ((4001,5001),(4501,5001)):
        L+= [f'## Episodes {lo}-{hi-1}','','| 实验 | 算法 | SR | E2E | E2E_succ | Ref Reward | Regret |','|---|---|---:|---:|---:|---:|---:|']
        for phase,path in (('K1',ROOT/'k1'),('K2',ROOT/'k2'),('K5',ROOT/'k5/k5'),('K6',ROOT/'k6')):
            algos=['dqn','sac'] if phase=='K6' else ['dqn','sac','ppo','td3','ddpg']
            for a in algos:
                if phase=='K6':
                    for g in ('A','B','C'):
                        s=stat(rows(path/f'{g}_{a}'/'history.jsonl'),lo,hi)
                        if s: L.append(f'| K6-{g} | {a.upper()} | {s["sr"]*100:.2f}% | {s["e2e"]:.0f} | {s["e2e_succ"]:.0f} | {s["ref"]:.4f} | {s["reg"]:.1f} |')
                else:
                    s=stat(rows(path/a/'history.jsonl'),lo,hi)
                    if s: L.append(f'| {phase} | {a.upper()} | {s["sr"]*100:.2f}% | {s["e2e"]:.0f} | {s["e2e_succ"]:.0f} | {s["ref"]:.4f} | {s["reg"]:.1f} |')
        L.append('')
    (OUT/'K6_HISTORICAL_COMPARISON.md').write_text('\n'.join(L)+'\n')
    print('wrote',OUT/'K6_HISTORICAL_COMPARISON.md')
if __name__=='__main__': main()
