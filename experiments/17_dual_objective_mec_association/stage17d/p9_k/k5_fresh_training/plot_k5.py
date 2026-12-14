#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R=Path('/data/citynav_mec/runs/p9_k/k5/k5')
OUT=Path(__file__).resolve().parent/'plots'
COL={'dqn':'#2a78d6','sac':'#eb6834','ppo':'#1baf7a','td3':'#6250d6','ddpg':'#8c564b'}
def m100(y,w=100):
    c=np.concatenate([[0.],np.cumsum(y)]); i=np.arange(1,len(y)+1); lo=np.maximum(1,i-w+1)
    return (c[i]-c[lo-1])/(i-lo+1)
def load(a):
    rows=[json.loads(l) for l in (R/a/'history.jsonl').read_text().splitlines() if l.strip()]
    ep=np.array([r['episode'] for r in rows],float)
    return ep,m100(np.array([r['reward'] for r in rows])),m100(np.array([1. if r['success'] else 0. for r in rows])),m100(np.array([r['d_sum_ms'] for r in rows])),m100(np.array([r.get('latency_regret_mean',0) for r in rows]))
def main():
    data={a:load(a) for a in COL}
    fig,axes=plt.subplots(2,2,figsize=(14,8.6)); fig.patch.set_facecolor('#fcfcfb')
    specs=[('Reward','reward'),('Success rate','sr'),('Cumulative E2E (ms)','d'),('Latency Regret (ms)','reg')]
    for ax,(title,key) in zip(axes.ravel(),specs):
        for a,(ep,rew,sr,d,reg) in data.items():
            y={'reward':rew,'sr':sr,'d':d,'reg':reg}[key]
            ax.plot(ep,y,color=COL[a],lw=1.2,label=a.upper())
        if key=='sr': ax.axhline(.5,color='#898781',ls='--',lw=.9)
        ax.set_title(title); ax.set_xlabel('Episode'); ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',color='#e1e0d9',lw=.7)
    axes[0,0].legend(ncol=5,frameon=False,fontsize=8,loc='upper center',bbox_to_anchor=(1.15,1.25))
    fig.suptitle('P9-K5: 164-d suitability state, SR-weighted delay reward, 6000 Episode',x=.06,ha='left',fontsize=13)
    fig.tight_layout(rect=(0,0,1,.94)); fig.savefig(OUT/'k5_ma100_4panel.png',dpi=160); print('wrote',OUT/'k5_ma100_4panel.png')
if __name__=='__main__': main()
