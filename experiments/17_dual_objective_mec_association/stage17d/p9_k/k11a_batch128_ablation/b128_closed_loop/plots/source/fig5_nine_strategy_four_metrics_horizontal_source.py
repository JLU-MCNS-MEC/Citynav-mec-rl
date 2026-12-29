#!/usr/bin/env python3
"""Figures 1-5 for K11-A B128 DDQN/DQN closed-loop supplement.
White background; light gray grid; uniform font; large figures; clear legends; solid lines; fixed colors; lw~2.4; 300dpi PNG+PDF+source CSV+script."""
from __future__ import annotations
import argparse,csv,json,math,shutil,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import b128cl_common as hc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
DPI=300
plt.rcParams.update({'axes.grid':True,'grid.color':'#dddddd','grid.linewidth':0.6,'font.size':10,'axes.titlesize':11,'axes.labelsize':10,'legend.fontsize':8.5,'figure.titlesize':13,'savefig.bbox':'tight','lines.linewidth':2.4})
COL={'PPO':'#1F4E79','SAC':'#2E8B57','DDPG':'#C2185B','DDQN':'#6A3D9A','DQN':'#D35400','TD3':'#5F7A8A'}
B64='#1F4E79'; B128='#D35400'; FIXED_PAL={'Min-Latency':'#5F7A8A','Max-Quality-SR':'#89A2B3','RAGA-SR':'#B5C7D3'}
ORDER9=['PPO','SAC','DDQN','DDPG','DQN','TD3','Min-Latency','Max-Quality-SR','RAGA-SR']
STRAT_LABEL={'PPO':'PPO-LR5-Decay','SAC':'SAC-S3','DDQN':'DDQN-D3-B128','DDPG':'DDPG-D2-B64','DQN':'Standard-DQN-B128','TD3':'TD3-T0',
             'Min-Latency':'Min-Latency','Max-Quality-SR':'Max-Quality-SR','RAGA-SR':'RAGA-SR'}
ALG_META={'DDQN':{'id':'ddqn_b128','base':'ddqn'},'DQN':{'id':'dqn_b128','base':'dqn'}}
SRC=hc.SRC; SRC.mkdir(parents=True,exist_ok=True); hc.PLOTS.mkdir(parents=True,exist_ok=True); MAN=[]
def save(fig,fig_id,stem,csvs,notes=''):
    png=hc.PLOTS/f'{stem}.png'; pdf=hc.PLOTS/f'{stem}.pdf'; src=SRC/f'{stem}_source.py'; shutil.copyfile(__file__,src)
    fig.savefig(png,dpi=DPI); fig.savefig(pdf); plt.close(fig)
    rec={'figure':fig_id,'stem':stem,'png':str(png),'pdf':str(pdf),'source_csv':[str(x) for x in csvs],'source_script':str(src),'dpi':DPI,'time':hc.now_bjt(),'notes':notes}; MAN.append(rec); return rec
def wcsv(name,rows,fields=None):
    p=SRC/name
    if fields is None: fields=list(rows[0].keys()) if rows else []
    hc.write_csv(p,rows,fieldnames=fields); return p
def ax_clean(ax,title,xlab,ylab):
    if title: ax.set_title(title)
    if xlab: ax.set_xlabel(xlab)
    if ylab: ax.set_ylabel(ylab)
    for sp in ('top','right'): ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=9)
def fn(x,d=None):
    try:
        if x is None or str(x).strip() in ('','None','nan','NaN'): return d
        v=float(x); return v if math.isfinite(v) else d
    except Exception: return d
def load_csv(path): return list(csv.DictReader(open(path,encoding='utf-8')))
def c1_data():
    out={}
    for alg in ['DDQN','DQN']:
        aid=ALG_META[alg]['id']
        p128=hc.DEV300/aid/f'{aid}_dev300_all_candidates.csv'
        if not p128.exists(): p128=hc.DATA/f'c1_{aid}_dev300_all_candidates.csv'
        p64=Path(hc.ALG_BY[aid]['b64_dev300_csv'])
        def parse(p):
            d={}
            if p.exists():
                for r in load_csv(p):
                    ep=int(fn(r.get('episode',r.get('checkpoint_episode')),0) or 0)
                    v=fn(r.get('dev300_avg_reward'),fn(r.get('average_reward')))
                    if ep in hc.CANDIDATES and v is not None: d[ep]=v
            return d
        d64=parse(p64); d128=parse(p128)
        sel128=hc.read_json(hc.DEV300/aid/'selected.json',{}) or {}
        sel64={}
        # B64 selected from parent selected json if available
        b64sel=hc.read_json(hc.PARENT/'dev300'/f'{ALG_META[alg]['base']}_selected.json',{}) or {}
        best64=b64sel.get('selected_episode')
        if best64 is None and d64: best64=int(max(d64,key=lambda e:d64[e]))
        best128=sel128.get('selected_episode')
        if best128 is None and d128: best128=int(max(d128,key=lambda e:d128[e]))
        out[alg]={'b64':d64,'b128':d128,'best64':int(best64) if best64 is not None else None,'best128':int(best128) if best128 is not None else None,'sel128':sel128}
    return out
def fig1():
    C=c1_data(); fig,axes=plt.subplots(1,2,figsize=(15,5.6),sharey=True); rows=[]
    for ax,alg in zip(axes,['DDQN','DQN']):
        d=C[alg]
        for tag,vals,col,marker in [('Batch64',d['b64'],B64,'o'),('Batch128',d['b128'],B128,'s')]:
            xs=[e for e in hc.CANDIDATES if e in vals]; ys=[vals[e] for e in xs]
            ax.plot(xs,ys,color=col,linestyle='-',linewidth=2.4,marker=marker,markersize=6,label=tag)
            best=d['best64'] if tag=='Batch64' else d['best128']
            if best in vals:
                ax.scatter([best],[vals[best]],s=160,facecolors='none',edgecolors='black',linewidths=1.6,zorder=5)
                off=(8,10) if tag=='Batch64' else (8,-18)
                ax.annotate(f"{tag} best Ep{best}\n{vals[best]:.6f}",(best,vals[best]),textcoords='offset points',xytext=off,fontsize=8.5,bbox=dict(boxstyle='round,pad=0.25',fc='white',ec='#cccccc',alpha=0.85))
            for e in xs: rows.append({'algorithm':alg,'batch_size':int(tag.replace('Batch','')),'checkpoint_episode':e,'dev300_avg_reward':vals[e],'selected_flag':int(e==best)})
        ax_clean(ax,f'{alg} — Dev-300 C1 candidates','Checkpoint episode','Dev-300 Average Reward'); ax.set_xticks(hc.CANDIDATES); ax.set_xlim(3400,6100); ax.legend(loc='best',frameon=False)
    fig.suptitle('Figure 1. DDQN / DQN Dev-300 C1 candidate comparison: Batch64 (deep blue) vs Batch128 (orange)',y=1.02); fig.tight_layout()
    c=wcsv('fig1_c1_candidates_source.csv',rows,['algorithm','batch_size','checkpoint_episode','dev300_avg_reward','selected_flag'])
    return save(fig,'Figure1','fig1_dev300_c1_candidates_b64_vs_b128',[c],'1x2; cols DDQN/DQN; candidates 3500-6000; B64 deep blue vs B128 orange solid; best checkpoints circled/annotated; source CSV.')
def val_metrics():
    out={}
    for alg in ['DDQN','DQN']:
        aid=ALG_META[alg]['id']; meta=hc.ALG_BY[aid]
        p128=hc.VAL_SEEN/aid/'val_seen_metrics.csv'; p64=Path(meta['b64_val_metrics'])
        m128=load_csv(p128)[0] if p128.exists() else {}
        m64=load_csv(p64)[0] if p64.exists() else {}
        out[alg]={'b64':m64,'b128':m128}
    # reused + fixed
    parent=hc.PARENT/'val_seen'; nine={}
    for key,disp in [('ppo','PPO'),('sac','SAC'),('ddpg','DDPG'),('td3','TD3')]:
        p=parent/key/'val_seen_metrics.csv'
        if p.exists():
            r=load_csv(p)[0]; nine[disp]={'label':STRAT_LABEL[disp],'group':'DRL','checkpoint_episode':r.get('selected_checkpoint_episode'),'avg_reward':fn(r.get('avg_reward')),'sr':fn(r.get('sr')),'sr_pct':fn(r.get('sr_pct')),'L_success_ms':fn(r.get('L_success_ms')),'C_success_ms':fn(r.get('C_success_ms')),'sle':fn(r.get('sle')),'max_node_share':fn(r.get('max_node_share')),'entropy':fn(r.get('aggregate_normalized_entropy')),'result_source':r.get('result_source')}
    for alg in ['DDQN','DQN']:
        aid=ALG_META[alg]['id']; m=out[alg]['b128']
        if m:
            nine[alg]={'label':STRAT_LABEL[alg],'group':'DRL','checkpoint_episode':m.get('selected_checkpoint_episode'),'avg_reward':fn(m.get('avg_reward')),'sr':fn(m.get('sr')),'sr_pct':fn(m.get('sr_pct')),'L_success_ms':fn(m.get('L_success_ms')),'C_success_ms':fn(m.get('C_success_ms')),'sle':fn(m.get('sle')),'max_node_share':fn(m.get('max_node_share')),'entropy':fn(m.get('aggregate_normalized_entropy')),'result_source':m.get('result_source')}
    fp=parent/'fixed_strategies_metrics.csv'
    if fp.exists():
        for r in load_csv(fp):
            nm=r.get('strategy_label')
            nine[nm]={'label':nm,'group':'FIXED','checkpoint_episode':'','avg_reward':fn(r.get('avg_reward')),'sr':fn(r.get('sr')),'sr_pct':fn(r.get('sr_pct')),'L_success_ms':fn(r.get('L_success_ms')),'C_success_ms':fn(r.get('C_success_ms')),'sle':fn(r.get('sle')),'max_node_share':fn(r.get('max_node_share')),'entropy':fn(r.get('aggregate_normalized_entropy')),'result_source':r.get('result_source')}
    out['nine']=nine
    return out
def fig2():
    V=val_metrics(); fig,axes=plt.subplots(2,2,figsize=(13,10)); rows=[]
    algos=['DDQN','DQN']; xs=np.arange(len(algos)); width=0.36
    metrics=[('avg_reward','(a) Average Reward','Average Reward',4),('sle','(b) SLE','SLE',4),('sr','(c) Navigation Success Rate','Success Rate (%)',2),('L_success_ms','(d) Successful Mean Single-step Latency','Latency (ms)',2)]
    for idx,(key,title,ylab,dec) in enumerate(metrics):
        ax=axes[idx//2,idx%2]; v64=[]; v128=[]
        for alg in algos:
            m64=V[alg]['b64']; m128=V[alg]['b128']
            def val(m):
                if not m: return float('nan')
                if key=='sr': return fn(m.get('sr_pct'),fn(m.get('sr')) and fn(m.get('sr'))*100)
                if key=='sle': return fn(m.get('sle'),fn(m.get('sle_primary'),fn(m.get('swse'))))
                return fn(m.get(key))
            a=val(m64); b=val(m128); v64.append(a); v128.append(b)
            rows.append({'algorithm':alg,'batch_size':64,'metric':key,'value':a}); rows.append({'algorithm':alg,'batch_size':128,'metric':key,'value':b})
        b1=ax.bar(xs-width/2,v64,width,color=B64,label='Batch64',edgecolor='white',linewidth=0.6)
        b2=ax.bar(xs+width/2,v128,width,color=B128,label='Batch128',edgecolor='white',linewidth=0.6)
        for bars in (b1,b2):
            for b in bars:
                h=b.get_height()
                if math.isfinite(h): ax.annotate(f'{h:.{dec}f}',xy=(b.get_x()+b.get_width()/2,h),xytext=(0,3),textcoords='offset points',ha='center',va='bottom',fontsize=8.5)
        ax_clean(ax,title,'Algorithm',ylab); ax.set_xticks(xs); ax.set_xticklabels(algos); finite=[x for x in v64+v128 if math.isfinite(x)]; ax.set_ylim(0,max(finite)*1.25 if finite and max(finite)>0 else 1); ax.legend(loc='best',frameon=False)
    fig.suptitle('Figure 2. Batch adjustment closed-loop effect: Batch64 vs Batch128 (DDQN / DQN; Val-Seen 2498 tasks each)',y=1.01); fig.tight_layout()
    c=wcsv('fig2_batch_adjustment_closed_loop_source.csv',rows,['algorithm','batch_size','metric','value'])
    return save(fig,'Figure2','fig2_batch_adjustment_closed_loop_effect',[c],'2x2 grouped bars: Average Reward, SLE, Navigation Success Rate, Successful Mean Single-step Latency; DDQN/DQN; B64 deep blue vs B128 orange; values labeled.')
def derive_row(r):
    reward=fn(r.get('episode_reward',r.get('actual_episode_reward',r.get('reward'))))
    succ=bool(r.get('success'))
    T=fn(r.get('valid_mec_service_count',r.get('valid_service_steps',r.get('valid_service_count'))),0) or 0
    D=fn(r.get('cumulative_e2e_ms',r.get('cumulative_latency_ms',r.get('cumulative_e2e_latency_ms'))),0.0) or 0.0
    L_task=(D/T) if T>0 else None
    lat_succ=fn(r.get('success_single_step_latency_ms')) if succ else None
    if succ and lat_succ is None: lat_succ=L_task
    return {'reward_raw':reward,'success':succ,'L_success_single':lat_succ,'episode_time_sec':fn(r.get('episode_time_sec',r.get('training_time_sec')),0.0) or 0.0}
def rolling_m200(rows):
    rows=sorted(rows,key=lambda r:int(r.get('episode',0))); dd={int(r['episode']):r for r in rows}; rows=[dd[e] for e in sorted(dd)]
    n=len(rows); der=[derive_row(r) for r in rows]; ep=[int(r['episode']) for r in rows]
    rw=np.array([np.nan if d['reward_raw'] is None else d['reward_raw'] for d in der],float); su=np.array([1.0 if d['success'] else 0.0 for d in der])
    lat=np.array([np.nan if d['L_success_single'] is None else d['L_success_single'] for d in der],float)
    W=200; rm=[None]*n; sr=[None]*n; lm=[None]*n
    for i in range(n-1,W-2,-1):
        a=i-W+1; b=i+1
        v=rw[a:b]; vv=v[np.isfinite(v)]
        if len(vv)==W: rm[i]=float(vv.mean())
        sr[i]=float(su[a:b].mean())
        v=lat[a:b]; vv=v[np.isfinite(v)]; lm[i]=float(vv.mean()) if len(vv) else None
    return ep,{'reward':rm,'sr':sr,'lat':lm}
def fig3():
    hist={
      'PPO-LR5-Decay':('/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/runs/K11-A-PPO-LR5-Decay/history.jsonl','PPO'),
      'SAC-S3':('/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/runs/K11-A-SAC-S3-Eta03-AlphaMax003-6000/history.jsonl','SAC'),
      'DDPG-D2-B64':('/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDPG-B64-LR5e5-6000/history.jsonl','DDPG'),
      'DDQN-D3-B128':('/data/citynav_mec/runs/p9_k/k11a_batch128_ablation/runs/K11-A-DDQN-D3-B128/history.jsonl','DDQN'),
      'Standard-DQN-B128':('/data/citynav_mec/runs/p9_k/k11a_batch128_ablation/runs/K11-A-DQN-B128/history.jsonl','DQN'),
      'TD3-T0':('/data/citynav_mec/runs/p9_k/k11a_baseline_final/runs/K11-A-NetDepth-FixedLR-TD3/history.jsonl','TD3')}
    fig,axes=plt.subplots(1,3,figsize=(20,6),sharex=True); allrows=[]
    for name,(hp,ckey) in hist.items():
        ep,c=rolling_m200(hc.read_jsonl(hp)); col=COL[ckey]
        for ax,W,key,scale in [(axes[0],200,'reward',1.0),(axes[1],200,'sr',100.0),(axes[2],200,'lat',1.0)]:
            vals=c[key]; xs=[ep[i] for i,v in enumerate(vals) if v is not None and math.isfinite(v)]; ys=[float(vals[i])*scale for i,v in enumerate(vals) if v is not None and math.isfinite(v)]
            ax.plot(xs,ys,color=col,linestyle='-',linewidth=2.4,label=name)
        for i,x in enumerate(ep):
            if i%100==0 or i==len(ep)-1:
                allrows.append({'algorithm':name,'window':'M200','episode':x,'reward_m200':c['reward'][i],'sr_m200':c['sr'][i],'successful_latency_m200':c['lat'][i]})
    ax_clean(axes[0],'(a) Reward M200','Episode','Reward'); axes[0].set_xlim(0,6000); axes[0].set_ylim(0.5,0.8); axes[0].set_xticks([0,1000,2000,3000,4000,5000,6000]); axes[0].legend(loc='best',frameon=False,fontsize=7.5)
    ax_clean(axes[1],'(b) SR M200','Episode','Success Rate (%)'); axes[1].set_xlim(0,6000); axes[1].set_ylim(0,100); axes[1].set_xticks([0,1000,2000,3000,4000,5000,6000])
    ax_clean(axes[2],'(c) Successful Mean Single-step Latency M200','Episode','Latency (ms)'); axes[2].set_xlim(0,6000); lats=[r['successful_latency_m200'] for r in allrows if r['successful_latency_m200'] is not None]; axes[2].set_ylim(min(lats)*0.95,max(lats)*1.05); axes[2].set_xticks([0,1000,2000,3000,4000,5000,6000])
    fig.suptitle('Figure 3. Formal six DRL algorithms training convergence (M200 strict backward window): DDPG-D2-B64, DDQN-D3-B128, Standard-DQN-B128, others original',y=1.02); fig.tight_layout()
    c=wcsv('fig3_formal_six_training_m200_source.csv',allrows,['algorithm','window','episode','reward_m200','sr_m200','successful_latency_m200'])
    return save(fig,'Figure3','fig3_formal_six_training_convergence_m200',[c],'1x3 panels Reward M200, SR M200, Successful Mean Single-step Latency M200; x0-6000; reward y0.5-0.8; six formal DRL colors; solid lw2.4.')
def fig4_fig5():
    V=val_metrics(); nine=V['nine']
    miss=[k for k in ORDER9 if k not in nine]
    if miss: raise RuntimeError(f'missing nine strategy metrics: {miss}')
    rows=[]
    for k in ORDER9:
        r=nine[k]; rows.append({'strategy_order':ORDER9.index(k)+1,'strategy':k,'display_name':STRAT_LABEL[k],'group':r['group'],'checkpoint_episode':r.get('checkpoint_episode'),'avg_reward':r['avg_reward'],'sle':r['sle'],'sr':r['sr'],'sr_pct':r['sr_pct'],'L_success_ms':r['L_success_ms'],'C_success_ms':r['C_success_ms'],'max_node_share':r.get('max_node_share'),'action_entropy':r.get('entropy')})
    csrc=wcsv('fig4_fig5_nine_strategy_closed_loop_source.csv',rows,list(rows[0].keys()))
    # Figure 4 combined 1x2
    fig,axes=plt.subplots(1,2,figsize=(26,10.5)); xs=np.arange(len(rows))
    ax=axes[0]; greys=[]; fixed_centers=[]
    for i,r in enumerate(rows):
        if r['group']=='FIXED': fixed_centers.append(i); ax.axvspan(i-0.5,i+0.5,color='#E8EBEE',alpha=0.9,zorder=0)
    bars=ax.bar(xs,rows[0] and [r['sle'] for r in rows],width=0.58,color='#3B6FB6',alpha=0.85,label='SLE',zorder=2)
    ax.plot(xs,[r['avg_reward'] for r in rows],color='#D9822B',linestyle='-',linewidth=2.4,marker='o',markersize=9,label='Average Reward',zorder=4)
    ax.plot(xs,[r['sr'] for r in rows],color='#2E8B57',linestyle='-',linewidth=2.4,marker='D',markersize=8,label='SR',zorder=5)
    for i,r in enumerate(rows):
        ax.annotate(f"{r['sle']:.4f}",(i,r['sle']),xytext=(0,-16 if i%2==0 else 9),textcoords='offset points',ha='center',va='top' if i%2==0 else 'bottom',fontsize=7.5,color='#1F3F66')
        ax.annotate(f"{r['avg_reward']:.4f}",(i,r['avg_reward']),xytext=(0,12 if i%2==0 else -14),textcoords='offset points',ha='center',va='bottom' if i%2==0 else 'top',fontsize=7.5,color='#A65A12')
        ax.annotate(f"{r['sr_pct']:.2f}%",(i,r['sr']),xytext=(0,-18 if i%2==1 else 8),textcoords='offset points',ha='center',va='top' if i%2==1 else 'bottom',fontsize=7.5,color='#1F5E3A')
    ax_clean(ax,'(a) Average Reward, SLE, and Success Rate','Algorithm','Metric value (0–1 shared)'); ax.set_ylim(0,1.0); ax.set_xlim(-0.6,len(rows)-0.4); ax.set_xticks(xs); ax.set_xticklabels([r['display_name'] for r in rows],rotation=25,ha='right'); ax.legend(loc='upper left',frameon=True,facecolor='white',edgecolor='#cccccc',framealpha=0.9); ax.grid(axis='x',visible=False)
    ax2=axes[1]
    for i,r in enumerate(rows):
        if r['group']=='FIXED': ax2.axvspan(i-0.5,i+0.5,color='#E8EBEE',alpha=0.9,zorder=0)
    ax2.plot(xs,[r['L_success_ms'] for r in rows],color='#7B3F9E',linestyle='-',linewidth=2.4,marker='o',markersize=9,label='Successful Mean Single-step Latency',zorder=4)
    for i,r in enumerate(rows):
        ax2.annotate(f"{r['L_success_ms']:.2f} ms",(i,r['L_success_ms']),xytext=(0,11 if i%2==0 else -16),textcoords='offset points',ha='center',va='bottom' if i%2==0 else 'top',fontsize=8,color='#4F2468')
    ax_clean(ax2,'(b) Successful-task Mean Single-step Latency','Algorithm','Latency (ms)'); ax2.set_xlim(-0.6,len(rows)-0.4); ax2.set_xticks(xs); ax2.set_xticklabels([r['display_name'] for r in rows],rotation=25,ha='right'); ax2.legend(loc='upper left',frameon=True,facecolor='white',edgecolor='#cccccc',framealpha=0.9); ax2.grid(axis='x',visible=False)
    ymin=min(r['L_success_ms'] for r in rows); ymax=max(r['L_success_ms'] for r in rows); ax2.set_ylim(max(0,ymin-0.18*(ymax-ymin)),ymax+0.22*(ymax-ymin))
    fig.suptitle('Figure 4. Formal nine-strategy closed-loop comparison (2498 Val-Seen tasks each): six DRL (PPO/SAC/DDQN-B128/DDPG-B64/DQN-B128/TD3) + three fixed strategies',y=1.01); fig.tight_layout()
    rec=save(fig,'Figure4','fig4_nine_strategy_closed_loop_combined',[csrc],'1x2 combined: left SLE blue bars + AverageReward orange line/circle + SR green line/diamond (shared 0-1); right latency purple line/circle ms; fixed strategies light gray background; no checkpoint on x; labels 4/4/2% and 2ms.')
    # separate left/right exports
    for side,ax in [('left',axes[0]),('right',axes[1])]:
        fig2=plt.figure(figsize=(15,9)); axn=fig2.add_subplot(111)
        # re-plot by cloning artists is complex; build fresh from rows
        if side=='left':
            for i,r in enumerate(rows):
                if r['group']=='FIXED': axn.axvspan(i-0.5,i+0.5,color='#E8EBEE',alpha=0.9,zorder=0)
            axn.bar(xs,[r['sle'] for r in rows],width=0.58,color='#3B6FB6',alpha=0.85,label='SLE',zorder=2)
            axn.plot(xs,[r['avg_reward'] for r in rows],color='#D9822B',linestyle='-',linewidth=2.4,marker='o',markersize=9,label='Average Reward',zorder=4)
            axn.plot(xs,[r['sr'] for r in rows],color='#2E8B57',linestyle='-',linewidth=2.4,marker='D',markersize=8,label='SR',zorder=5)
            for i,r in enumerate(rows):
                axn.annotate(f"{r['avg_reward']:.4f}",(i,r['avg_reward']),xytext=(0,12 if i%2==0 else -14),textcoords='offset points',ha='center',va='bottom' if i%2==0 else 'top',fontsize=8,color='#A65A12')
                axn.annotate(f"{r['sr_pct']:.2f}%",(i,r['sr']),xytext=(0,-18 if i%2==1 else 8),textcoords='offset points',ha='center',va='top' if i%2==1 else 'bottom',fontsize=8,color='#1F5E3A')
                axn.annotate(f"{r['sle']:.4f}",(i,r['sle']),xytext=(0,-16 if i%2==0 else 9),textcoords='offset points',ha='center',va='top' if i%2==0 else 'bottom',fontsize=8,color='#1F3F66')
            ax_clean(axn,'(a) Average Reward, SLE, and Success Rate','Algorithm','Metric value (0–1 shared)'); axn.set_ylim(0,1.0); axn.legend(loc='upper left',frameon=False)
        else:
            for i,r in enumerate(rows):
                if r['group']=='FIXED': axn.axvspan(i-0.5,i+0.5,color='#E8EBEE',alpha=0.9,zorder=0)
            axn.plot(xs,[r['L_success_ms'] for r in rows],color='#7B3F9E',linestyle='-',linewidth=2.4,marker='o',markersize=9,label='Successful Mean Single-step Latency',zorder=4)
            for i,r in enumerate(rows): axn.annotate(f"{r['L_success_ms']:.2f} ms",(i,r['L_success_ms']),xytext=(0,11 if i%2==0 else -16),textcoords='offset points',ha='center',va='bottom' if i%2==0 else 'top',fontsize=8,color='#4F2468')
            ax_clean(axn,'(b) Successful-task Mean Single-step Latency','Algorithm','Latency (ms)'); axn.legend(loc='upper left',frameon=False); axn.set_ylim(max(0,ymin-0.18*(ymax-ymin)),ymax+0.22*(ymax-ymin))
        axn.set_xlim(-0.6,len(rows)-0.4); axn.set_xticks(xs); axn.set_xticklabels([r['display_name'] for r in rows],rotation=25,ha='right'); axn.grid(axis='x',visible=False); fig2.tight_layout()
        save(fig2,f'Figure4_{side}','fig4_nine_strategy_closed_loop_{side}',[csrc],f'Separate high-res {side} subplot of Figure 4.')
    # Figure 5 2x2 horizontal bars
    fig,axes=plt.subplots(2,2,figsize=(15,13)); metrics=[('avg_reward','(a) Average Reward ↑',lambda v:f'{v:.4f}'),('sle','(b) SLE ↑',lambda v:f'{v:.4f}'),('sr_pct','(c) Success Rate ↑ (%)',lambda v:f'{v:.2f}%'),('L_success_ms','(d) Successful Mean Single-step Latency ↓ (ms)',lambda v:f'{v:.2f}')]
    y=np.arange(len(rows))[::-1]
    def colr(r):
        if r['group']=='FIXED': return FIXED_PAL.get(r['strategy'],'#89A2B3')
        return {'PPO':COL['PPO'],'SAC':COL['SAC'],'DDQN':COL['DDQN'],'DDPG':COL['DDPG'],'DQN':COL['DQN'],'TD3':COL['TD3']}[r['strategy']]
    for ax,(m,title,fmt) in zip(axes.flat,metrics):
        for yy,r in zip(y,rows):
            if r['group']=='FIXED': ax.axhspan(yy-0.42,yy+0.42,color='#E8EEF2',zorder=0)
        vals=[r[m] for r in rows]; ax.barh(y,vals,color=[colr(r) for r in rows],zorder=2)
        for yy,v in zip(y,vals): ax.text(v,yy,fmt(v),va='center',ha='left',fontsize=8.5)
        ax_clean(ax,title,'Value',None); ax.set_yticks(y); ax.set_yticklabels([r['display_name'] for r in rows],fontsize=8.5); ax.set_xlim(0,max(vals)*1.22); ax.grid(axis='y',visible=False)
    fig.suptitle('Figure 5. Formal nine-strategy closed-loop four-metric horizontal comparison (Avg Reward, SLE, SR, Successful Mean Single-step Latency)',y=1.01); fig.tight_layout()
    recs=[save(fig,'Figure5','fig5_nine_strategy_four_metrics_horizontal',[csrc],'2x2 horizontal bars; nine strategies order PPO,SAC,DDQN,DDPG,DQN,TD3,Min-Latency,Max-Quality-SR,RAGA-SR; labels accurate; fixed gray-blue/light bands; zero baseline.')]
    return [rec]+recs
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--c1-only',action='store_true'); args=ap.parse_args(); hc.ensure_dirs(); MAN.clear(); recs=[]
    recs.append(fig1())
    if not args.c1_only:
        for fnc in [fig2,fig3,fig4_fig5]:
            r=fnc(); recs += (r if isinstance(r,list) else [r])
    hc.write_json_atomic(hc.PLOTS/'plots_manifest.json',{'time':hc.now_bjt(),'figures':MAN})
    L=['# B128 Closed-Loop Figures Source Manifest','',f'Generated: {hc.now_bjt()}','', 'All figures: white bg, light gray grid, uniform font, large size, solid lines, 300dpi PNG+PDF+source CSV+reproducible script.','', '| Figure | PNG | PDF | Source CSV | Script | Notes |','|---|---|---|---|---|---|']
    for m in MAN: L.append(f"| {m['figure']} | `{Path(m['png']).name}` | `{Path(m['pdf']).name}` | {', '.join('`'+Path(x).name+'`' for x in m['source_csv'])} | `{Path(m['source_script']).name}` | {m['notes']} |")
    hc.write_text_atomic(hc.REPORTS/'FIGURES_B128_CLOSED_LOOP_SOURCE_MANIFEST.md','\n'.join(L)+'\n')
    print(json.dumps({'ok':True,'c1_only':args.c1_only,'n_figures':len(MAN),'figures':[m['figure'] for m in MAN]},ensure_ascii=False))
if __name__=='__main__': main()
