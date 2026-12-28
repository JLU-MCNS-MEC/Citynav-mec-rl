#!/usr/bin/env python3
"""Figures 1-11 for K11-A-Baseline-Completion-TD3-Width (supplement-compliant).
All curves solid distinct colors; strict raw rolling windows M100/M150/M200;
training reward plots x0-5000 y0.5-0.8 (1x3 M100/M150/M200 convergence); no
secondary smoothing, no extrapolation; 300dpi PNG+PDF+source CSV+script.
"""
from __future__ import annotations
import argparse, csv, gzip, json, math, shutil, sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(HERE))
import bc_common as hc
import bc_metrics as bm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

DPI=300
plt.rcParams.update({'axes.grid':True,'grid.color':'#dddddd','grid.linewidth':0.6,'font.size':9,'axes.titlesize':10,
                     'axes.labelsize':9,'legend.fontsize':7.5,'figure.titlesize':12,'savefig.bbox':'tight','lines.linewidth':2.2,'lines.solid_capstyle':'round'})
COL={'PPO':'#0072B2','DDQN':'#E69F00','DQN':'#009E73','DDPG':'#CC79A7','SAC':'#D55E00'}
COL_FIX={'Min-Latency':'#6C7A89','Max-Quality-SR':'#90A4B5','RAGA-SR':'#B0BEC5'}
# fixed gray-blue palette for all 8 closed-loop strategies (supplement closed-loop plot spec)
PAL8={'PPO':'#2F4B6E','DDQN':'#416180','DQN':'#587C9B','DDPG':'#7594AE','SAC':'#93ACC1',
      'Min-Latency':'#30475E','Max-Quality-SR':'#5F7388','RAGA-SR':'#8797A8'}
COL_TD3={'T0':'#0072B2','T1':'#E69F00','T2':'#009E73','T3':'#D55E00','T4':'#CC79A7','FixedLR2x256':'#6C7A89','Orig2x256':'#000000'}
DRL=['PPO','DDQN','DQN','DDPG','SAC']
FIXED=['Min-Latency','Max-Quality-SR','RAGA-SR']
ALL8=DRL+FIXED
M_DER=[5]
MAN=[]
SERVER='/data/citynav_mec/runs/p9_k'

def fnum(x,d=None):
    try:
        if x is None: return d
        v=float(x); return v if math.isfinite(v) else d
    except Exception: return d
def reward_of(r): return fnum(r.get('episode_reward',r.get('reward',r.get('actual_episode_reward'))))
def succ_lat(r):
    if not r.get('success'): return None
    return fnum(r.get('success_single_step_latency_ms',r.get('avg_single_step_latency_ms')))
def succ_cum(r):
    if not r.get('success'): return None
    return fnum(r.get('success_cumulative_e2e_ms',r.get('cumulative_e2e_ms',r.get('cumulative_latency_ms'))))
def row_ent(r):
    v=fnum(r.get('normalized_action_entropy')); v=v if v is not None else fnum(r.get('action_distribution_entropy'))
    if v is not None: return v
    d=r.get('action_distribution')
    if isinstance(d,list) and d:
        p=np.asarray([max(0.0,float(x)) for x in d]); s=p.sum()
        if s>0:
            p=p/s; nz=p[p>0]; return float(-(nz*np.log(nz)).sum()/math.log(len(p))) if len(p)>1 else 0.0
    return None
def row_maxshare(r):
    v=fnum(r.get('max_node_share'))
    if v is not None: return v
    d=r.get('action_distribution')
    if isinstance(d,list) and d:
        p=np.asarray([max(0.0,float(x)) for x in d]); s=p.sum(); return float(p.max()/s) if s>0 else None
    return None

def load_hist(path,limit=None):
    p=Path(path); out=[]
    if not p.exists(): return out
    op=gzip.open if p.suffix=='.gz' else open
    with op(p,'rt',encoding='utf-8',errors='replace') as f:
        for ln in f:
            if not ln.strip(): continue
            try: r=json.loads(ln)
            except Exception: continue
            if limit is not None and int(r.get('episode',0))>limit: continue
            out.append(r)
    out.sort(key=lambda r:int(r.get('episode',0)))
    seen=set(); uq=[]
    for r in out:
        e=int(r.get('episode',0))
        if e in seen: continue
        seen.add(e); uq.append(r)
    return uq

def rolling(rows):
    n=len(rows); rw=np.array([np.nan if reward_of(r) is None else reward_of(r) for r in rows],float)
    su=np.array([1.0 if r.get('success') else 0.0 for r in rows]); lat=np.array([np.nan if succ_lat(r) is None else succ_lat(r) for r in rows]); cum=np.array([np.nan if succ_cum(r) is None else succ_cum(r) for r in rows])
    out={}
    for W in (100,150,200):
        rm=[None]*n; sr=[None]*n; lm=[None]*n; cm=[None]*n
        for i in range(n):
            if i+1<W: continue
            a=i+1-W; b=i+1
            v=rw[a:b]; v=v[np.isfinite(v)]; rm[i]=float(v.mean()) if len(v)==W else None
            sr[i]=float(su[a:b].mean())
            v=lat[a:b]; v=v[np.isfinite(v)]; lm[i]=float(v.mean()) if len(v) else None
            v=cum[a:b]; v=v[np.isfinite(v)]; cm[i]=float(v.mean()) if len(v) else None
        out[W]={'reward':rm,'sr':sr,'lat':lm,'cum':cm,'sle':[(sr[i]*(1-0.9*lm[i]/400.0) if (sr[i] is not None and lm[i] is not None) else None) for i in range(n)]}
    return out

def get_histories():
    t={x['id']:x for x in hc.CONFIG['training_tasks']}
    ref=hc.CONFIG['historical_references']; ALG=hc.CONFIG['eval_algorithms']
    paths={
     'PPO':ALG['ppo']['resume_history'],'DDQN':ALG['ddqn']['resume_history'],'DDPG':ALG['ddpg']['resume_history'],
     'DQN':t['dqn']['run_dir']+'/history.jsonl','SAC':t['sac_s3_resume']['run_dir']+'/history.jsonl',
     'S3':t['sac_s3_resume']['run_dir']+'/history.jsonl',
     'TD3_T0':ref['T0']['history'],'TD3_T1':ref['T1']['history'],'TD3_T2':ref['T2']['history'],
     'TD3_T3':t['td3_t3']['run_dir']+'/history.jsonl','TD3_T4':t['td3_t4']['run_dir']+'/history.jsonl',
     **{k:v['path'] for k,v in ref['TD3_history'].items()},
    }
    H={}
    for k,p in paths.items():
        lim=None if k=='S3' else 5000
        rows=load_hist(p,lim)
        H[k]={'rows':rows,'curves':rolling(rows),'path':p}
    return H

def save(fig,fig_id,stem,csvs,notes=''):
    png=hc.PLOTS/f'{stem}.png'; pdf=hc.PLOTS/f'{stem}.pdf'; src=hc.SRC/f'{stem}_source.py'; shutil.copyfile(__file__,src)
    fig.savefig(png,dpi=DPI); fig.savefig(pdf); plt.close(fig)
    rec={'figure':fig_id,'stem':stem,'png':str(png),'pdf':str(pdf),'source_csv':[str(p) for p in csvs if p],'source_script':str(src),'dpi':DPI,'time':hc.now_bjt(),'notes':notes}
    MAN.append(rec); return rec
def write_csv(path,fields,rows):
    hc.write_csv(path,rows,fieldnames=fields); return str(path)
def axis_clean(ax,title,xlab,ylab):
    if title: ax.set_title(title)
    if xlab: ax.set_xlabel(xlab)
    if ylab: ax.set_ylabel(ylab)
    ax.tick_params(labelsize=8)
    for sp in ('top','right'): ax.spines[sp].set_visible(False)

def fig5drl(H):
    # Figure1: 5 DRL 2x3 M100/M200 reward/SR/L (x0-5000, y reward 0.5-0.8)
    fig,axes=plt.subplots(2,3,figsize=(17,8.6),sharex=True)
    csv_rows=[]
    for alg in DRL:
        d=H[alg]; rows=d['rows']; c=d['curves']; col=COL[alg]
        for i,r in enumerate(rows):
            row={'algorithm':alg,'episode':int(r['episode']),'reward_raw':reward_of(r),'success':int(bool(r.get('success')))}
            for W in (100,200):
                row[f'reward_m{W}']=c[W]['reward'][i]; row[f'sr_m{W}']=c[W]['sr'][i]; row[f'latency_m{W}']=c[W]['lat'][i]
            csv_rows.append(row)
        ep=[int(r['episode']) for r in rows]
        for ri,W in enumerate((100,200)):
            xs=[ep[i] for i,v in enumerate(c[W]['reward']) if v is not None]; ys=[v for v in c[W]['reward'] if v is not None]
            axes[ri,0].plot(xs,ys,color=col,linestyle='-',linewidth=2.2,label=alg)
            xs=[ep[i] for i,v in enumerate(c[W]['sr']) if v is not None]; ys=[v*100 for v in c[W]['sr'] if v is not None]
            axes[ri,1].plot(xs,ys,color=col,linestyle='-',linewidth=2.2,label=alg)
            xs=[ep[i] for i,v in enumerate(c[W]['lat']) if v is not None]; ys=[v for v in c[W]['lat'] if v is not None]
            axes[ri,2].plot(xs,ys,color=col,linestyle='-',linewidth=2.2,label=alg)
    for ri,W in enumerate((100,200)):
        axis_clean(axes[ri,0],f'Reward M{W}',None,f'Reward (M{W})'); axes[ri,0].set_xlim(0,5000); axes[ri,0].set_ylim(0.5,0.8)
        axis_clean(axes[ri,1],f'Success rate M{W}',None,'SR (%)'); axes[ri,1].set_xlim(0,5000); axes[ri,1].set_ylim(0,100)
        axis_clean(axes[ri,2],f'Success single-step latency M{W}',None,'Latency (ms)'); axes[ri,2].set_xlim(0,5000)
        for j in range(3): axes[ri,j].set_xticks([0,1000,2000,3000,4000,5000]); axes[ri,j].legend(loc='best',frameon=False)
    for j in range(3): axes[1,j].set_xlabel('Episode')
    fig.suptitle('Figure 1. Five DRL algorithms training comparison (x 0–5000; Reward y 0.5–0.8; strict complete rolling windows)',y=1.01)
    fig.tight_layout()
    c=write_csv(hc.SRC/'fig1_five_drl_training_source.csv',['algorithm','episode','reward_raw','success','reward_m100','sr_m100','latency_m100','reward_m200','sr_m200','latency_m200'],csv_rows)
    return save(fig,'Figure1','fig1_five_drl_training_comparison',[c],'x=0-5000; reward ylim 0.5-0.8; solid lines; no smoothing/extrapolation.')

def fig_convergence(H):
    # Figure2 primary: 1x3 M100/M150/M200 reward y0.5-0.8 x0-5000; plus full-range and auto-zoom supplements if needed
    recs=[]
    for variant,ylim in (('primary',(0.5,0.8)),('full',None),('auto',None)):
        fig,axes=plt.subplots(1,3,figsize=(18,5.4),sharey=True)
        rows_out=[]; allvals=[]
        for alg in DRL:
            d=H[alg]; rows=d['rows']; c=d['curves']; col=COL[alg]; ep=[int(r['episode']) for r in rows]
            for i,r in enumerate(rows):
                rr={'algorithm':alg,'episode':ep[i]}
                for W in (100,150,200): rr[f'reward_m{W}']=c[W]['reward'][i]; rr[f'sr_m{W}']=c[W]['sr'][i]
                rows_out.append(rr)
            for ax,W in zip(axes,(100,150,200)):
                xs=[ep[i] for i,v in enumerate(c[W]['reward']) if v is not None]; ys=[v for v in c[W]['reward'] if v is not None]
                allvals+=ys
                ax.plot(xs,ys,color=col,linestyle='-',linewidth=2.2,label=alg)
        if ylim is None:
            lo=min(allvals); hi=max(allvals); pad=0.05*(hi-lo if hi>lo else 0.05); ylim=(lo-pad,hi+pad)
        for ax,W in zip(axes,(100,150,200)):
            axis_clean(ax,f'Reward M{W} (raw episode rolling mean)','Episode','Reward')
            ax.set_xlim(0,5000); ax.set_ylim(*ylim); ax.set_xticks([0,1000,2000,3000,4000,5000]); ax.legend(loc='best',frameon=False)
        fig.suptitle(f'Figure 2{"" if variant=="primary" else "-"+variant}. Five DRL reward convergence M100/M150/M200 (x 0–5000, y {ylim[0]:.3f}–{ylim[1]:.3f}; truncated display noted)' if variant!='primary' else 'Figure 2. Five DRL reward convergence M100/M150/M200 (x 0–5000, y 0.5–0.8; solid lines, strict complete windows)',y=1.02)
        fig.tight_layout()
        fields=['algorithm','episode','reward_m100','reward_m150','reward_m200','sr_m100','sr_m150','sr_m200']
        if variant=='primary': c=write_csv(hc.SRC/'fig2_five_drl_reward_convergence_source.csv',fields,rows_out)
        recs.append(save(fig,'Figure2' if variant=='primary' else f'Figure2-{variant}',f'fig2_five_drl_reward_m100_m150_m200{"_"+variant if variant!="primary" else ""}',[c],
            f'1x3 M100/M150/M200 reward; x0-5000; y={ylim}; raw strict rolling windows; solid lines. '+('If data exceeded 0.5-0.8 it is shown in full/auto variants.' if variant!='primary' else '')))
    return recs

def fig_dqn(H):
    # Figure3 DQN vs DDQN 2x3 reward/SR/L M100/M200; Figure4 value diagnostics 2x2
    fig,axes=plt.subplots(2,3,figsize=(17,8.6),sharex=True); rows_out=[]
    for alg in ('DDQN','DQN'):
        d=H[alg]; rows=d['rows']; c=d['curves']; col=COL[alg]; ep=[int(r['episode']) for r in rows]
        for i,r in enumerate(rows):
            rr={'algorithm':alg,'episode':ep[i]}
            for W in (100,200): rr[f'reward_m{W}']=c[W]['reward'][i]; rr[f'sr_m{W}']=c[W]['sr'][i]; rr[f'latency_m{W}']=c[W]['lat'][i]
            rows_out.append(rr)
        for ri,W in enumerate((100,200)):
            axes[ri,0].plot([ep[i] for i,v in enumerate(c[W]['reward']) if v is not None],[v for v in c[W]['reward'] if v is not None],color=col,linestyle='-',linewidth=2.2,label=alg)
            axes[ri,1].plot([ep[i] for i,v in enumerate(c[W]['sr']) if v is not None],[v*100 for v in c[W]['sr'] if v is not None],color=col,linestyle='-',linewidth=2.2,label=alg)
            axes[ri,2].plot([ep[i] for i,v in enumerate(c[W]['lat']) if v is not None],[v for v in c[W]['lat'] if v is not None],color=col,linestyle='-',linewidth=2.2,label=alg)
    for ri,W in enumerate((100,200)):
        axis_clean(axes[ri,0],f'Reward M{W}',None,f'Reward (M{W})'); axes[ri,0].set_ylim(0.5,0.8); axes[ri,0].set_xlim(0,5000)
        axis_clean(axes[ri,1],f'SR M{W}',None,'SR (%)'); axes[ri,1].set_ylim(0,100); axes[ri,1].set_xlim(0,5000)
        axis_clean(axes[ri,2],f'Success single-step latency M{W}',None,'Latency (ms)'); axes[ri,2].set_xlim(0,5000)
        for j in range(3): axes[ri,j].set_xticks([0,1000,2000,3000,4000,5000]); axes[ri,j].legend(loc='best',frameon=False)
    for j in range(3): axes[1,j].set_xlabel('Episode')
    fig.suptitle('Figure 3. Standard DQN vs DDQN-D3 training comparison (x 0–5000; Reward y 0.5–0.8; solid lines; supplement display window)',y=1.01)
    fig.tight_layout()
    c3=write_csv(hc.SRC/'fig3_dqn_vs_ddqn_source.csv',['algorithm','episode','reward_m100','sr_m100','latency_m100','reward_m200','sr_m200','latency_m200'],rows_out)
    recs=[save(fig,'Figure3','fig3_dqn_ddqn_comparison',[c3],'2x3 M100/M200 reward/SR/latency x0-5000 solid lines.')]
    # Figure4 value diagnostics
    fig,axes=plt.subplots(2,2,figsize=(13,8.2),sharex=True); diag_rows=[]
    for alg in ('DDQN','DQN'):
        d=H[alg]; rows=d['rows']; col=COL[alg]; ep=[int(r['episode']) for r in rows]
        qmean=[fnum(r.get('Q_mean',r.get('q_value',r.get('mean_q')))) for r in rows]
        qmax=[fnum(r.get('Q_max',r.get('q_value_max'))) for r in rows]
        tde=[fnum(r.get('TD_error',r.get('td_error'))) for r in rows]
        closs=[fnum(r.get('critic_loss',r.get('q_loss'))) for r in rows]
        def roll100(vals):
            out=[None]*len(vals); acc=0.0; cnt=0; bad=0; q=[]; qbad=[]
            for i,v in enumerate(vals):
                q.append(v)
                if v is None: bad+=1
                else: acc+=v; cnt+=1
                if len(q)>100:
                    oldv=q.pop(0)
                    if oldv is None: bad-=1
                    else: acc-=oldv; cnt-=1
                if i>=99 and bad==0 and cnt==100: out[i]=acc/100.0
            return out
        series={'Q_mean':qmean,'Q_max':qmax,'TD_error':tde,'Critic_loss':closs}
        roll_series={k:roll100(v) for k,v in series.items()}
        for i,r in enumerate(rows):
            rr={'algorithm':alg,'episode':ep[i]}
            for k,v in series.items():
                rr[k+'_raw']=v[i]; rr[k+'_roll100']=roll_series[k][i]
            diag_rows.append(rr)
        for ax,(k,title) in zip(axes.flat,(('Q_mean','Q mean'),('Q_max','Q max'),('TD_error','TD error'),('Critic_loss','Critic loss'))):
            y=roll_series[k]; xs=[ep[i] for i,v in enumerate(y) if v is not None]; ys=[v for v in y if v is not None]
            ax.plot(xs,ys,color=col,linestyle='-',linewidth=2.2,label=alg)
        for i,(k,title) in enumerate((('Q_mean','Q mean'),('Q_max','Q max'),('TD_error','TD error'),('Critic_loss','Critic loss'))):
            ax=axes.flat[i]; axis_clean(ax,title,'Episode','Rolling100 mean'); ax.set_xlim(0,5000); ax.set_xticks([0,1000,2000,3000,4000,5000]); ax.legend(loc='best',frameon=False)
    fig.suptitle('Figure 4. DQN vs DDQN value-estimation diagnostics (strict rolling100 mean; available fields; raw values in source CSV)',y=1.01)
    fig.tight_layout()
    fields=['algorithm','episode']+[f'{k}_{s}' for k in ('Q_mean','Q_max','TD_error','Critic_loss') for s in ('raw','roll100')]
    c4=write_csv(hc.SRC/'fig4_dqn_ddqn_value_diagnostics_source.csv',fields,diag_rows)
    recs.append(save(fig,'Figure4','fig4_dqn_ddqn_value_diagnostics',[c4],'Q mean/Q max/TD error/Critic loss; missing fields left blank; rolling100 for display; raw CSV retained.'))
    # training reward table ep4501-5000
    tr=[]
    for alg in DRL:
        rows=H[alg]['rows']; vals=[reward_of(r) for r in rows if 4501<=int(r['episode'])<=5000]; vals=[v for v in vals if v is not None]
        tr.append({'algorithm':alg,'training_reward_ep4501_5000':float(np.mean(vals)) if len(vals)==500 else None,'n':len(vals),'definition':'mean(raw episode_reward episodes 4501..5000 exactly 500 rows, no M100/M200 substituted'})
    hc.write_csv(hc.DATA/'training_reward_summary_ep4501_5000.csv',tr,fieldnames=['algorithm','training_reward_ep4501_5000','n','definition'])
    return recs

def fig_td3(H):
    # Figure5 TD3 width: T0(3x256 fixedLR B128),T3,T4,Historical FixedLR2x256 fixed1e-4
    ids=[('T0','T0 3×256','TD3_T0'),('T3','T3 128×128×128','TD3_T3'),('T4','T4 128×256×128','TD3_T4'),('FixedLR2x256','Historical 2x256 fixed1e-4','orig_two_layer_fixed1e4')]
    fig,axes=plt.subplots(2,3,figsize=(17,8.6),sharex=True); rows_out=[]
    for lab,label,key in ids:
        if key not in H: continue
        d=H[key]; rows=d['rows']; c=d['curves']; col=COL_TD3.get(lab,'#0072B2'); ep=[int(r['episode']) for r in rows]
        for i,r in enumerate(rows):
            rr={'series':lab,'label':label,'episode':ep[i]}
            for W in (100,200): rr[f'reward_m{W}']=c[W]['reward'][i]; rr[f'sr_m{W}']=c[W]['sr'][i]; rr[f'latency_m{W}']=c[W]['lat'][i]
            rows_out.append(rr)
        for ri,W in enumerate((100,200)):
            axes[ri,0].plot([ep[i] for i,v in enumerate(c[W]['reward']) if v is not None],[v for v in c[W]['reward'] if v is not None],color=col,linestyle='-',linewidth=2.1,label=label)
            axes[ri,1].plot([ep[i] for i,v in enumerate(c[W]['sr']) if v is not None],[v*100 for v in c[W]['sr'] if v is not None],color=col,linestyle='-',linewidth=2.1,label=label)
            axes[ri,2].plot([ep[i] for i,v in enumerate(c[W]['lat']) if v is not None],[v for v in c[W]['lat'] if v is not None],color=col,linestyle='-',linewidth=2.1,label=label)
    for ri,W in enumerate((100,200)):
        axis_clean(axes[ri,0],f'Reward M{W}',None,f'Reward (M{W})'); axes[ri,0].set_ylim(0.5,0.8); axes[ri,0].set_xlim(0,5000)
        axis_clean(axes[ri,1],f'SR M{W}',None,'SR (%)'); axes[ri,1].set_ylim(0,100); axes[ri,1].set_xlim(0,5000)
        axis_clean(axes[ri,2],f'Success single-step latency M{W}',None,'Latency (ms)'); axes[ri,2].set_xlim(0,5000)
        for j in range(3): axes[ri,j].set_xticks([0,1000,2000,3000,4000,5000]); axes[ri,j].legend(loc='best',frameon=False)
    for j in range(3): axes[1,j].set_xlabel('Episode')
    fig.suptitle('Figure 5. TD3 network width experiments (T0 3×256 vs T3 128-128-128 vs T4 128-256-128 vs historical 2×256 fixed1e-4; x 0–5000)',y=1.01)
    fig.tight_layout()
    c5=write_csv(hc.SRC/'fig5_td3_width_source.csv',['series','label','episode','reward_m100','sr_m100','latency_m100','reward_m200','sr_m200','latency_m200'],rows_out)
    recs=[save(fig,'Figure5','fig5_td3_width_comparison',[c5],'2x3 M100/M200 reward/SR/latency; x0-5000; y reward0.5-0.8; solid lines.')]
    # Figure6 all historical hyperparam reward 1x2 M100/M200
    order=[('Orig2x256','orig_two_layer_decay','256-256 decay LR'),('netsize128_decay','netsize128_decay','128-128 decay LR'),('netsize256_decay','netsize256_decay','256-128 decay LR'),('orig_two_layer_fixed1e4','orig_two_layer_fixed1e4','256-256 fixed 1e-4'),('T0','TD3_T0','T0 3×256 fixed1e-4 B128'),('T1','TD3_T1','T1 3×256 LR5e-5 B128'),('T2','TD3_T2','T2 3×256 LR1e-4 B64'),('T3','TD3_T3','T3 128-128-128'),('T4','TD3_T4','T4 128-256-128')]
    # key mapping: history config keys are orig_two_layer_decay etc; TD3 histories in H use raw keys for config entries, plus TD3_T0 etc
    fig,axes=plt.subplots(1,2,figsize=(14,5.8),sharex=True); rows6=[]
    for lab,key,label in order:
        if key not in H: continue
        d=H[key]; c=d['curves']; rows=d['rows']; ep=[int(r['episode']) for r in rows]; col=COL_TD3.get(lab,'#000000')
        for i,r in enumerate(rows):
            rows6.append({'series':lab,'label':label,'episode':ep[i],'reward_m100':c[100]['reward'][i],'reward_m200':c[200]['reward'][i],'reward_raw':reward_of(r)})
        for ax,W in zip(axes,(100,200)):
            ax.plot([ep[i] for i,v in enumerate(c[W]['reward']) if v is not None],[v for v in c[W]['reward'] if v is not None],color=col,linestyle='-',linewidth=2.0,label=label)
    for ax,W in zip(axes,(100,200)):
        axis_clean(ax,f'TD3 Reward M{W} (x 0–5000; true recordings clipped to 5000 for display)', 'Episode','Reward')
        ax.set_xlim(0,5000); ax.set_xticks([0,1000,2000,3000,4000,5000]); ax.set_ylim(0.5,0.8); ax.legend(loc='best',frameon=False,fontsize=6.5)
    fig.suptitle('Figure 6. TD3 all historical hyperparameter reward comparison (M100/M200; heavily overlapping curves preserved, no artificial separation; true endpoints noted)',y=1.02)
    fig.tight_layout()
    c6=write_csv(hc.SRC/'fig6_td3_historical_hyperparam_source.csv',['series','label','episode','reward_raw','reward_m100','reward_m200'],rows6)
    recs.append(save(fig,'Figure6','fig6_td3_all_historical_hyperparam',[c6],'1x2 M100/M200 x0-5000 y0.5-0.8; true recorded endpoints in source; overlaps preserved. 256-256 decay original history endpoint 5000; NetSize endpoints 4000; others up to recorded.'))
    # Figure7 collapse diagnostics
    probe=hc.read_json(hc.DATA/'td3_offline_probe.json',{}) or {}
    fig,axes=plt.subplots(2,3,figsize=(19,10.5))
    # heatmaps MEC segment shares for T3,T4
    for ax,tid in zip(axes[0,:2],('T3','T4')):
        rows=H['TD3_'+tid]['rows']; seglen=500; nodes=[]
        for s in range(0,min(5000,len(rows)),seglen):
            sub=rows[s:s+seglen]
            sh=np.zeros(10); n=0
            for r in sub:
                d=r.get('action_distribution')
                if isinstance(d,list) and len(d)==10:
                    p=np.asarray([max(0.,float(x)) for x in d]); tot=p.sum()
                    if tot>0: sh+=p/tot; n+=1
            nodes.append(sh/max(n,1))
        mat=np.array(nodes).T if nodes else np.zeros((10,1))
        im=ax.imshow(mat,aspect='auto',cmap='Blues',vmin=0,vmax=max(0.15,float(mat.max())))
        ax.set_xticks(range(mat.shape[1])); ax.set_xticklabels([f'{s+1}-{min(s+500,5000)}' for s in range(0,min(5000,len(rows)),500)],rotation=45,ha='right',fontsize=7)
        ax.set_yticks(range(10)); ax.set_yticklabels([f'node{i}' for i in range(10)],fontsize=7)
        ax.set_title(f'({tid}) {"TD3-T3" if tid=="T3" else "TD3-T4"} MEC node selection share heatmap (500-ep segments)'); ax.set_xlabel('Episode segment'); ax.set_ylabel('MEC node'); ax.grid(False)
        fig.colorbar(im,ax=ax,fraction=0.046,pad=0.03,label='Share')
    # expert selection bars last500 for T0,T3,T4
    exps=['small','medium','ts','tm','large']; xs=np.arange(len(exps)); width=0.25
    for k,(tid,lab) in enumerate((('T0','T0'),('T3','T3'),('T4','T4'))):
        rows=H['TD3_'+tid]['rows'][-500:]; cnt={e:0 for e in exps}; tot=0
        for r in rows:
            ec=r.get('expert_selection_counts') or r.get('selected_expert_counts')
            if isinstance(ec,dict):
                for e in exps:
                    try: cnt[e]+=int(ec.get(e,0)); tot+=int(ec.get(e,0))
                    except Exception: pass
        vals=[(cnt[e]/max(tot,1))*100 for e in exps]
        axes[0,2].bar(xs+(k-1)*width,vals,width=width-0.02,color=COL_TD3[lab],label=lab)
    axes[0,2].set_xticks(xs); axes[0,2].set_xticklabels(exps); axes[0,2].set_ylim(0,100); axis_clean(axes[0,2],'(c) Expert selection proportions Ep4501–5000 (%)','Expert','Share (%)'); axes[0,2].legend(loc='best',frameon=False)
    # maxshare & entropy vs episode rolling100 for T0,T3,T4 (+T1,T2 optional)
    for k,key in enumerate(('TD3_T0','TD3_T1','TD3_T2','TD3_T3','TD3_T4')):
        tid=key.replace('TD3_',''); rows=H[key]['rows']; ep=[int(r['episode']) for r in rows]
        msh=[row_maxshare(r) for r in rows]; ent=[row_ent(r) for r in rows]
        def rmean(vals):
            out=[None]*len(vals)
            for i in range(len(vals)):
                if i<99: continue
                sub=vals[i-99:i+1]
                if all(v is not None for v in sub): out[i]=float(np.mean(sub))
            return out
        mm=rmean(msh); ee=rmean(ent)
        axes[1,0].plot([ep[i] for i,v in enumerate(mm) if v is not None],[v for v in mm if v is not None],color=COL_TD3[tid],linestyle='-',linewidth=2.0,label=tid)
        axes[1,1].plot([ep[i] for i,v in enumerate(ee) if v is not None],[v for v in ee if v is not None],color=COL_TD3[tid],linestyle='-',linewidth=2.0,label=tid)
    axis_clean(axes[1,0],'(d) Max node share (rolling100)','Episode','Max node share'); axes[1,0].axhline(0.8,color='#666',lw=1); axes[1,0].set_xlim(0,5000); axes[1,0].set_ylim(0,1); axes[1,0].legend(loc='lower right',frameon=False); axes[1,0].text(0.02,0.96,'T0–T4 curves overlap (identical)',transform=axes[1,0].transAxes,fontsize=7,va='top')
    axis_clean(axes[1,1],'(e) Normalized action entropy (rolling100)','Episode','Normalized action entropy'); axes[1,1].axhline(0.3,color='#666',lw=1); axes[1,1].set_xlim(0,5000); axes[1,1].set_ylim(0,1); axes[1,1].legend(loc='lower left',frameon=False); axes[1,1].text(0.02,0.96,'T0–T4 curves overlap (identical)',transform=axes[1,1].transAxes,fontsize=7,va='top')
    # offline deterministic action share heatmap T0..T4 aggregated ep3000-5000
    mat=[]; rowlabels=[]
    for tid in ('T0','T1','T2','T3','T4'):
        counts=np.zeros(10)
        for ep in (3000,3500,4000,4500,5000):
            rec=(probe.get('per_label',{}).get(tid,{}).get('checkpoints',{}) or {}).get(str(ep)) or {}
            if rec.get('available'): counts+=np.asarray(rec['action_counts'],float)
        s=counts.sum(); mat.append(counts/s if s>0 else counts); rowlabels.append(tid)
    mat=np.asarray(mat); im=axes[1,2].imshow(mat,aspect='auto',cmap='Blues',vmin=0,vmax=1)
    axes[1,2].set_xticks(range(10)); axes[1,2].set_xticklabels([f'n{i}' for i in range(10)],fontsize=7); axes[1,2].set_yticks(range(len(rowlabels))); axes[1,2].set_yticklabels(rowlabels)
    for i in range(mat.shape[0]):
        for j in range(10):
            if mat[i,j]>=0.005: axes[1,2].text(j,i,f'{mat[i,j]:.2f}',ha='center',va='center',fontsize=6,color='white' if mat[i,j]>0.55 else 'black')
    axes[1,2].set_title('(f) Offline deterministic action share (fixed probe, Ep3000-5000)'); axes[1,2].set_xlabel('MEC node'); axes[1,2].grid(False); fig.colorbar(im,ax=axes[1,2],fraction=0.046,pad=0.03,label='Share')
    fig.suptitle('Figure 7. TD3 action concentration & deterministic collapse diagnostics (training heatmaps/lines + fixed offline probe; probe is not closed-loop)',y=1.01)
    fig.tight_layout()
    # source csv: segment stats + probe
    rows7=[]; probe_rows=[]
    for tid in ('T0','T1','T2','T3','T4'):
        rows=H['TD3_'+tid]['rows']
        for s in range(0,min(5000,len(rows)),500):
            sub=rows[s:s+500]; ms=[row_maxshare(r) for r in sub]; ms=[x for x in ms if x is not None]; en=[row_ent(r) for r in sub]; en=[x for x in en if x is not None]
            rows7.append({'task':tid,'seg_start':int(sub[0]['episode']),'seg_end':int(sub[-1]['episode']),'max_node_share_mean':float(np.mean(ms)) if ms else None,'action_entropy_mean':float(np.mean(en)) if en else None})
        for ep in (3000,3500,4000,4500,5000):
            rec=(probe.get('per_label',{}).get(tid,{}).get('checkpoints',{}) or {}).get(str(ep)) or {}
            if rec.get('available'):
                probe_rows.append({'task':tid,'episode':ep,'checkpoint_sha256':rec.get('checkpoint_sha256'),'checkpoint_param_sha256':rec.get('checkpoint_param_sha256'),'max_node_share':rec.get('max_node_share'),'normalized_action_entropy':rec.get('normalized_action_entropy'),'unique_actions':rec.get('unique_actions'),'collapse_risk_flag':rec.get('collapse_risk_flag')})
    c7a=write_csv(hc.SRC/'fig7_td3_diagnostics_segment_source.csv',['task','seg_start','seg_end','max_node_share_mean','action_entropy_mean'],rows7)
    c7b=write_csv(hc.SRC/'fig7_td3_offline_probe_source.csv',['task','episode','checkpoint_sha256','checkpoint_param_sha256','max_node_share','normalized_action_entropy','unique_actions','collapse_risk_flag'],probe_rows)
    recs.append(save(fig,'Figure7','fig7_td3_action_collapse_diagnostics',[c7a,c7b],'MEC/expert heatmaps, rolling100 concentration, offline deterministic probe T0-T4; solid lines.'))
    return recs

def fig_sac(H):
    d=H['S3']; rows=d['rows']; c=d['curves']; ep=[int(r['episode']) for r in rows]; col=COL['SAC']
    fig,axes=plt.subplots(2,3,figsize=(18,8.8))
    alpha=[fnum(r.get('sac_alpha')) if fnum(r.get('sac_alpha')) is not None else fnum(r.get('actual_alpha')) for r in rows]
    pent=[fnum(r.get('actual_policy_entropy_mean_updates')) for r in rows]; tent=[fnum(r.get('target_entropy',r.get('sac_target_entropy'))) for r in rows]
    rows8=[]
    for i,r in enumerate(rows):
        rows8.append({'episode':ep[i],'reward_raw':reward_of(r),'reward_m100':c[100]['reward'][i],'reward_m200':c[200]['reward'][i],'sr_m100':c[100]['sr'][i],'latency_m100':c[100]['lat'][i],'sle_train_m200':c[200]['sle'][i],'alpha':alpha[i],'policy_entropy':pent[i],'target_entropy':tent[i]})
    axes[0,0].plot([ep[i] for i,v in enumerate(c[100]['reward']) if v is not None],[v for v in c[100]['reward'] if v is not None],color=col,linestyle='-',linewidth=2.2,label='SAC-S3 M100')
    axes[0,0].set_title('Reward M100 (1→6000; resume at 4000)'); axes[0,0].set_ylim(0.5,0.8); axes[0,0].set_xlim(0,6000)
    axes[0,1].plot([ep[i] for i,v in enumerate(c[100]['sr']) if v is not None],[v*100 for v in c[100]['sr'] if v is not None],color=col,linestyle='-',linewidth=2.2); axes[0,1].set_title('Success rate M100 (%)'); axes[0,1].set_ylim(0,100); axes[0,1].set_xlim(0,6000)
    axes[0,2].plot([ep[i] for i,v in enumerate(c[100]['lat']) if v is not None],[v for v in c[100]['lat'] if v is not None],color=col,linestyle='-',linewidth=2.2); axes[0,2].set_title('Success single-step latency M100 (ms)'); axes[0,2].set_xlim(0,6000)
    axes[1,0].plot([ep[i] for i,v in enumerate(alpha) if v is not None],[v for v in alpha if v is not None],color=col,linestyle='-',linewidth=2.2); axes[1,0].set_title('Actual alpha (temperature)'); axes[1,0].set_xlim(0,6000)
    axes[1,1].plot([ep[i] for i,v in enumerate(pent) if v is not None],[v for v in pent if v is not None],color=col,linestyle='-',linewidth=2.2,label='policy entropy'); axes[1,1].plot([ep[i] for i,v in enumerate(tent) if v is not None],[v for v in tent if v is not None],color='#000000',linestyle='-',linewidth=1.2,label='target entropy'); axes[1,1].set_title('Policy entropy vs target entropy'); axes[1,1].set_xlim(0,6000); axes[1,1].legend(loc='best',frameon=False)
    axes[1,2].plot([ep[i] for i,v in enumerate(c[200]['sle']) if v is not None],[v for v in c[200]['sle'] if v is not None],color=col,linestyle='-',linewidth=2.2); axes[1,2].set_title('SLE_train M200 (training proxy)'); axes[1,2].set_xlim(0,6000); axes[1,2].set_ylim(0,0.6)
    for ax in axes.flat:
        ax.axvline(4000,color='#666666',linestyle='-',linewidth=0.8,alpha=0.7)
        ax.set_xlabel('Episode'); ax.set_xticks([0,1000,2000,3000,4000,5000,6000]); axis_clean(ax,ax.get_title(),'Episode',ax.get_ylabel())
    fig.suptitle('Figure 8. SAC-S3 full training from Episode 1 to 6000 (strict resume at 4000 marked with vertical line; raw alpha/entropy; solid lines)',y=1.01)
    fig.tight_layout()
    c8=write_csv(hc.SRC/'fig8_sac_s3_resume_source.csv',['episode','reward_raw','reward_m100','reward_m200','sr_m100','latency_m100','sle_train_m200','alpha','policy_entropy','target_entropy'],rows8)
    return [save(fig,'Figure8','fig8_sac_s3_resume',[c8],'SAC full 1-6000; vline at4000; reward/SR/latency/alpha/entropy; solid lines.')]

def load_val_rows():
    rows=[]
    for lab in DRL:
        alg=lab.lower()
        p=hc.VAL_SEEN/alg/'val_seen_metrics.csv'
        if not p.exists(): raise RuntimeError(f'missing val export {p}')
        r=list(csv.DictReader(open(p)))[0]
        rows.append({'algorithm':lab,'label':lab,'group':'DRL','result_source':r.get('result_source'),'selected_episode':r.get('selected_checkpoint_episode'),
                     'avg_reward':float(r['avg_reward']),'sr_pct':float(r['sr_pct']),'sr':float(r['sr']),'L_success_ms':float(r['L_success_ms']),'C_success_ms':float(r['C_success_ms']),'sle':float(r['sle']),
                     'n_tasks':int(r['n_tasks'])})
    fp=hc.VAL_SEEN/'fixed_strategies_metrics.csv'
    for r in csv.DictReader(open(fp)):
        name=r['strategy_label']; rows.append({'algorithm':name,'label':name,'group':'FIXED','result_source':'historical_fixed_policy_reused','selected_episode':'',
                     'avg_reward':float(r['avg_reward']),'sr_pct':float(r['sr_pct']),'sr':float(r['sr']),'L_success_ms':float(r['L_success_ms']),'C_success_ms':float(r['C_success_ms']),'sle':float(r['sle']),'n_tasks':int(r['n_tasks'])})
    return rows

def fig_val(H):
    rows=load_val_rows(); by={r['algorithm']:r for r in rows}
    # ensure all 8 present in order
    ordered=[by[a] for a in ALL8]
    def color(a): return PAL8.get(a,'#6C7A89')
    # Figure9 2x2 bars
    fig,axes=plt.subplots(2,2,figsize=(15,11))
    metrics=[('avg_reward','(a) Average Reward ↑',lambda v:f'{v:.4f}'),('sle','(b) SLE ↑',lambda v:f'{v:.4f}'),('sr_pct','(c) Success Rate ↑ (%)',lambda v:f'{v:.2f}%'),('L_success_ms','(d) Successful-task Mean Single-step Latency ↓ (ms)',lambda v:f'{v:.2f}')]
    for ax,(m,title,fmt) in zip(axes.flat,metrics):
        vals=[r[m] for r in ordered]; xs=np.arange(len(ordered)); cols=[color(r['algorithm']) for r in ordered]
        bars=ax.bar(xs,vals,color=cols,edgecolor='none')
        for b,v in zip(bars,vals):
            ax.text(b.get_x()+b.get_width()/2, b.get_height(), fmt(v), ha='center', va='bottom', fontsize=8, rotation=0)
        ax.set_xticks(xs); ax.set_xticklabels([r['algorithm'] for r in ordered],rotation=30,ha='right',fontsize=8)
        ax.set_ylim(bottom=0); axis_clean(ax,title,None,title.split(') ')[1]); ax.grid(axis='x',visible=False)
    fig.suptitle('Figure 9. Val-Seen 8-strategy closed-loop comparison (2498 tasks each; fixed gray-blue palette; DRL C1-selected checkpoints in [3500..5000]; fixed historical policies)',y=1.01)
    fig.tight_layout()
    fields=['algorithm','label','group','result_source','selected_episode','n_tasks','avg_reward','sr_pct','sr','L_success_ms','C_success_ms','sle']
    c9=write_csv(hc.SRC/'fig9_val_seen_8strategies_source.csv',fields,ordered)
    recs=[save(fig,'Figure9','fig9_val_seen_8strategies_2x2',[c9],'2x2 vertical bars with value labels; zero baseline; fixed gray-blue palette for all 8 strategies; 4/2/2/2 decimals.')]
    # Figure10 SLE/reward专项 1x2 horizontal sorted with values+rank
    fig,axes=plt.subplots(1,2,figsize=(15,6.4))
    for ax,m,title in zip(axes,('avg_reward','sle'),('AvgReward','SLE')):
        srt=sorted(ordered,key=lambda r:r[m],reverse=True)
        ys=np.arange(len(srt))[::-1]; vals=[r[m] for r in srt]; cols=[color(r['algorithm']) for r in srt]
        ax.barh(ys,vals,color=cols); ax.set_yticks(ys)
        for y,v in zip(ys,vals): ax.text(v,y,f'{v:.4f}',va='center',ha='left',fontsize=8)
        ax.set_xlim(0,max(vals)*1.18 if vals else 1); axis_clean(ax,f'{title} (all 8 strategies, best at top)','Value',None); ax.grid(axis='y',visible=False)
        ax.set_yticklabels([f'#{i+1} {r["algorithm"]}' for i,r in enumerate(srt)])
    fig.suptitle('Figure 10. Val-Seen AvgReward and SLE comparison (all 8 strategies; numeric labels & ranks; fixed policies included)',y=1.02)
    fig.tight_layout()
    recs.append(save(fig,'Figure10','fig10_val_seen_reward_sle',[c9],'1x2 horizontal bars sorted with values and ranks; all8 included.'))
    # Figure11 Pareto
    fig,ax=plt.subplots(figsize=(10.5,7.4))
    pts=[(r['L_success_ms'],r['sr_pct'],r) for r in ordered]
    def dominated(p,pts):
        x,y,_=p
        for q in pts:
            if q is p: continue
            if q[0]<=x and q[1]>=y and ((q[0]<x) or (q[1]>y)): return True
        return False
    nd=[p for p in pts if not dominated(p,pts)]
    offs={'Min-Latency':(8,-26),'RAGA-SR':(8,8),'Max-Quality-SR':(-10,12),'DQN':(8,4),'PPO':(8,4),'DDQN':(8,5),'SAC':(8,5),'DDPG':(8,5)}
    for x,y,r in pts:
        is_nd=any(p is (x,y,r) or (p[0]==x and p[1]==y) for p in nd)
        ax.scatter(x,y,s=90 if is_nd else 60,color=color(r['algorithm']),marker='o' if is_nd else 's',edgecolor='black',linewidth=1.2 if is_nd else 0.5,zorder=3)
        dx,dy=offs.get(r['algorithm'],(6,5))
        ha='right' if r['algorithm']=='Max-Quality-SR' else 'left'
        ax.annotate(f"{r['algorithm']}\nSR={y:.2f}%, L={x:.2f}ms",(x,y),textcoords='offset points',xytext=(dx,dy),fontsize=8,ha=ha,va='bottom')
    nds=sorted(nd,key=lambda p:p[0])
    if len(nds)>1: ax.plot([p[0] for p in nds],[p[1] for p in nds],color='#333333',linestyle='-',linewidth=1.1,zorder=1,label='nondominated front')
    axis_clean(ax,'Figure 11. SR vs Successful-task Mean Single-step Latency Pareto scatter (8 strategies)','Successful-task mean single-step latency (ms; lower better)','SR (%)')
    ax.legend(loc='best',frameon=False); ax.set_xlim(min(x for x,_,_ in pts)*0.9,max(x for x,_,_ in pts)*1.08); ax.set_ylim(min(y for _,y,_ in pts)*0.92,min(100,max(y for _,y,_ in pts)*1.08))
    fig.tight_layout()
    recs.append(save(fig,'Figure11','fig11_val_seen_pareto',[c9],'Pareto nondominated computed strictly; dominated points marked squares not front.'))
    return recs

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--all',action='store_true'); args=ap.parse_args()
    hc.ensure_dirs(); hc.SRC.mkdir(parents=True,exist_ok=True)
    H=get_histories()
    fig5drl(H); fig_convergence(H); fig_dqn(H); fig_td3(H); fig_sac(H); fig_val(H)
    hc.write_json_atomic(hc.PLOTS/'plots_manifest.json',{'schema':'k11a_bc_plots_v1','time':hc.now_bjt(),'dpi':DPI,'n_figures':len(MAN),'figures':MAN})
    # markdown source manifest
    L=['# Figures source manifest — K11-A-Baseline-Completion-TD3-Width','',f'Generated: {hc.now_bjt()}','',
       'All figures 300 dpi PNG + PDF, source CSV + script in plots/source. Solid distinct-colour lines; white background, light gray grid; strict rolling raw windows; no extrapolation (display clipped x<=5000 per supplement).','',
       '| Figure | PNG | PDF | Source CSV | Script | Notes |','|---|---|---|---|---|---|']
    for r in MAN:
        L.append(f"| {r['figure']} | `{Path(r['png']).name}` | `{Path(r['pdf']).name}` | {', '.join('`'+Path(p).name+'`' for p in r['source_csv'])} | `{Path(r['source_script']).name}` | {r['notes']} |")
    hc.write_text_atomic(hc.SRC/'README.md','\n'.join(L)+'\n')
    print(json.dumps({'ok':True,'figures':len(MAN)},ensure_ascii=False))
    return 0
if __name__=='__main__': sys.exit(main())
