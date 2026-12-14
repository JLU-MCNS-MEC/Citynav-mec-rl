#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
RUNS=Path('/data/citynav_mec/runs/p9_k/k6')
OUT=Path(__file__).resolve().parents[1]/'plots'
COL={'dqn':'#2a78d6','sac':'#eb6834'}
GROUPS={'A':'0.01/0.99','B':'0.10/0.90','C':'0.20/0.80'}
def m100(y,w=100):
    c=np.concatenate([[0.],np.cumsum(y)]); i=np.arange(1,len(y)+1); lo=np.maximum(1,i-w+1)
    return (c[i]-c[lo-1])/(i-lo+1)
def load(g,a):
    p=RUNS/f'{g}_{a}'/'history.jsonl'
    rs=[json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []
    if not rs: return None
    ep=np.array([r['episode'] for r in rs],float)
    return ep,m100(np.array([r['reward'] for r in rs])),m100(np.array([1. if r['success'] else 0. for r in rs])),m100(np.array([r['d_sum_ms'] for r in rs]))
def main():
    data={(g,a):load(g,a) for g in GROUPS for a in ('dqn','sac')}
    fig,axes=plt.subplots(3,3,figsize=(15,10)); fig.patch.set_facecolor('#fcfcfb')
    titles=['Reward MA100','Success rate MA100','Cumulative E2E MA100']
    keys=['rew','sr','e2e']; letters='abcdefghi'; k=0
    for i in range(3):
        for j,g in enumerate(GROUPS):
            ax=axes[i,j]; k+=1
            for a in ('dqn','sac'):
                d=data[(g,a)]
                if d is None: continue
                ep,rew,sr,e2e=d; y={'rew':rew,'sr':sr,'e2e':e2e}[keys[i]]
                ax.plot(ep,y,color=COL[a],lw=1.2,label=a.upper())
            if keys[i]=='sr':
                ax.axhline(.5,color='#898781',ls='--',lw=.9); ax.set_ylim(0,1)
            ax.set_xlim(0,5000); ax.set_title(f'{"("+letters[k-1]+")"} K6-{g} ({GROUPS[g]}) {titles[i]}',fontsize=9)
            ax.grid(axis='y',color='#e1e0d9',lw=.7); ax.spines[['top','right']].set_visible(False)
            if i==2: ax.set_xlabel('Episode')
    axes[0,0].legend(frameon=False,ncol=2,fontsize=8)
    fig.tight_layout(); fig.savefig(OUT/'k6_ma100_9panel.png',dpi=300); fig.savefig(OUT/'k6_ma100_9panel.pdf'); plt.close(fig)
    for key,fn in (('rew','k6_reward_ma100.png'),('sr','k6_sr_ma100.png'),('e2e','k6_e2e_ma100.png')):
        fig,axs=plt.subplots(1,3,figsize=(15,4)); fig.patch.set_facecolor('#fcfcfb')
        for j,g in enumerate(GROUPS):
            for a in ('dqn','sac'):
                d=data[(g,a)]
                if d is None: continue
                ep,rew,sr,e2e=d; axs[j].plot(ep,{'rew':rew,'sr':sr,'e2e':e2e}[key],color=COL[a],lw=1.1,label=a.upper())
            axs[j].set_title(f'K6-{g} ({GROUPS[g]})'); axs[j].set_xlim(0,5000)
            axs[j].grid(axis='y',color='#e1e0d9',lw=.7); axs[j].spines[['top','right']].set_visible(False)
        axs[0].legend(frameon=False,fontsize=8); fig.tight_layout(); fig.savefig(OUT/fn,dpi=250); plt.close(fig)
    print('wrote plots',OUT)
if __name__=='__main__': main()
