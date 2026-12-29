#!/usr/bin/env python3
"""Figures 1-10 for K11-A Task-Scale 1500x4 + C1 6000.
Solid fixed-color lines, white bg, light gray grid, 300dpi PNG+PDF+source CSV+script.
Training reward curves x0-6000 y0.5-0.8; M100/M150/M200 strict backward windows; no secondary smoothing.
"""
from __future__ import annotations
import argparse,csv,json,math,shutil,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(HERE))
import ts_common as hc
import ts_train_export as te
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
DPI=300
plt.rcParams.update({'axes.grid':True,'grid.color':'#dddddd','grid.linewidth':0.6,'font.size':9,'axes.titlesize':10,'axes.labelsize':9,'legend.fontsize':7.5,'figure.titlesize':12,'savefig.bbox':'tight','lines.linewidth':2.2})
ALGOS=['ppo','sac','td3','ddqn','ddpg','dqn']; LAB={'ppo':'PPO','sac':'SAC','td3':'TD3','ddqn':'DDQN','ddpg':'DDPG','dqn':'DQN'}
TID={'ppo':'ppo_1500x4','sac':'sac_1500x4','td3':'td3_1500x4','ddqn':'ddqn_1500x4','ddpg':'ddpg_1500x4','dqn':'dqn_1500x4'}
COL={'PPO':'#1F4E79','SAC':'#2E8B57','TD3':'#D35400','DDQN':'#6A3D9A','DDPG':'#C2185B','DQN':'#E6B800'}
C_1000='#1F4E79'; C_1500='#D35400'
PAL_FIXED={'Min-Latency':'#5F7A8A','Max-Quality-SR':'#89A2B3','RAGA-SR':'#B5C7D3'}
MAN=[]; SRC=hc.SRC; SRC.mkdir(parents=True,exist_ok=True); hc.PLOTS.mkdir(parents=True,exist_ok=True)
def save(fig,fig_id,stem,csvs,notes='',manifest_list=None):
    png=hc.PLOTS/f'{stem}.png'; pdf=hc.PLOTS/f'{stem}.pdf'; src=SRC/f'{stem}_source.py'; shutil.copyfile(__file__,src)
    fig.savefig(png,dpi=DPI); fig.savefig(pdf); plt.close(fig)
    rec={'figure':fig_id,'stem':stem,'png':str(png),'pdf':str(pdf),'source_csv':[str(x) for x in csvs],'source_script':str(src),'dpi':DPI,'time':hc.now_bjt(),'notes':notes}
    (manifest_list if manifest_list is not None else MAN).append(rec); return rec
def wcsv(name,fields,rows):
    p=SRC/name; hc.write_csv(p,rows,fieldnames=fields); return p
def ax_clean(ax,title,xlab,ylab):
    if title: ax.set_title(title)
    if xlab: ax.set_xlabel(xlab)
    if ylab: ax.set_ylabel(ylab)
    for sp in ('top','right'): ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=8)
def load_plot_hist(key,scale):
    if scale=='1500x4':
        rows,hp=te.load_rows(TID[key]); rws=[r for r in rows]
    else:
        hp=Path(hc.CONFIG['historical_references'][{'ppo':'PPO_LR5','sac':'SAC_S3','td3':'TD3_T0','ddqn':'DDQN_D3','ddpg':'DDPG_D2','dqn':'DQN'}][key]['history'] if key!='td3' else '/data/citynav_mec/runs/p9_k/k11a_baseline_final/runs/K11-A-NetDepth-FixedLR-TD3/history.jsonl')
        rws=hc.read_jsonl(hp)
    rws=[r for r in rws if r.get('episode') is not None]; rws.sort(key=lambda r:int(r['episode']))
    # dedupe by episode keeping last
    dd={int(r['episode']):r for r in rws}; rws=[dd[e] for e in sorted(dd)]
    ep,curves,der=te.rolling_series(rws)
    return rws,ep,curves,der,str(hp)
def training_curves_csv(scale,key):
    rows,ep,curves,der,hp=load_plot_hist(key,scale); out=[]
    for i,r in enumerate(rows):
        out.append({'configuration':scale,'algorithm':LAB[key],'episode':ep[i],'reward_raw':der[i]['reward_raw'],'success':int(der[i]['success']),
                    'reward_m100':curves[100]['reward'][i],'reward_m150':curves[150]['reward'][i],'reward_m200':curves[200]['reward'][i],
                    'sr_m100':curves[100]['sr'][i],'sr_m150':curves[150]['sr'][i],'sr_m200':curves[200]['sr'][i],
                    'latency_success_m100':curves[100]['lat'][i],'latency_success_m150':curves[150]['lat'][i],'latency_success_m200':curves[200]['lat'][i],
                    'cumulative_success_m100':curves[100]['cum'][i],'sle_train_m100':curves[100]['sle'][i],'max_node_share':der[i]['maxshare'],'action_entropy':der[i]['entropy']})
    return out,rows,ep,curves,der,hp
def make_fig1_fig2():
    recs=[]
    for scale,figid,stem,title in [('1000x6','Figure1','fig1_1000x6_reward_m100_m150_m200','Figure 1. 1000x6 six-algorithm training reward M100/M150/M200 (x 0–6000, y 0.5–0.8; solid lines; strict windows)'),
                                   ('1500x4','Figure2','fig2_1500x4_reward_m100_m150_m200','Figure 2. 1500x4 six-algorithm training reward M100/M150/M200 (x 0–6000, y 0.5–0.8; solid lines; strict windows)')]:
        fig,axes=plt.subplots(1,3,figsize=(18,5.4),sharey=True); allrows=[]
        for key in ALGOS:
            rr,rows,ep,curves,der,hp=training_curves_csv(scale,key); allrows+=rr; col=COL[LAB[key]]
            for ax,W in zip(axes,(100,150,200)):
                xs=[ep[i] for i,v in enumerate(curves[W]['reward']) if v is not None]; ys=[v for v in curves[W]['reward'] if v is not None]
                ax.plot(xs,ys,color=col,linestyle='-',linewidth=2.2,label=LAB[key])
        for ax,W in zip(axes,(100,150,200)):
            ax_clean(ax,f'Reward M{W}','Episode','Reward'); ax.set_xlim(0,6000); ax.set_ylim(0.5,0.8); ax.set_yticks([0.5,0.55,0.6,0.65,0.7,0.75,0.8]); ax.set_xticks([0,1000,2000,3000,4000,5000,6000]); ax.legend(loc='best',frameon=False)
        fig.suptitle(title,y=1.02); fig.tight_layout()
        c=wcsv(f'{stem}_source.csv',list(allrows[0].keys()),allrows); recs.append(save(fig,figid,stem,[c],'1x3 M100/M150/M200 raw strict rolling; x0-6000; y0.5-0.8; six fixed colors; solid lines.'))
    return recs
def make_fig3():
    fig,axes=plt.subplots(2,3,figsize=(18,9.5),sharex=True,sharey=True); allrows=[]
    for ri,scale in enumerate(('1000x6','1500x4')):
        for key in ALGOS:
            rr,rows,ep,curves,der,hp=training_curves_csv(scale,key); allrows+=rr; col=COL[LAB[key]]
            for ci,W in enumerate((100,150,200)):
                ax=axes[ri,ci]; xs=[ep[i] for i,v in enumerate(curves[W]['reward']) if v is not None]; ys=[v for v in curves[W]['reward'] if v is not None]
                ax.plot(xs,ys,color=col,linestyle='-',linewidth=2.1,label=LAB[key])
    for ri,scale in enumerate(('1000x6','1500x4')):
        for ci,W in enumerate((100,150,200)):
            ax=axes[ri,ci]; ax_clean(ax,f'{scale} — Reward M{W}','Episode','Reward'); ax.set_xlim(0,6000); ax.set_ylim(0.5,0.8); ax.set_xticks([0,1000,2000,3000,4000,5000,6000]); ax.legend(loc='best',frameon=False,fontsize=6.5)
    fig.suptitle('Figure 3. 1000x6 (top) vs 1500x4 (bottom) reward convergence comparison (M100/M150/M200; x 0–6000, y 0.5–0.8)',y=1.01); fig.tight_layout()
    c=wcsv('fig3_reward_1000x6_vs_1500x4_source.csv',list(allrows[0].keys()),allrows); return [save(fig,'Figure3','fig3_reward_1000x6_vs_1500x4',[c],'2x3 core ablation: rows 1000x6/1500x4; cols M100/M150/M200 reward; x0-6000 y0.5-0.8.')]
def make_fig4_fig5():
    recs=[]
    for W,figid,stem,title in [(100,'Figure4','fig4_dual_objective_m100','Figure 4. Dual-objective training comparison 1000x6 vs 1500x4 (M100: Reward, SR, Successful single-step latency)'),
                                (200,'Figure5','fig5_dual_objective_m200','Figure 5. Dual-objective training comparison 1000x6 vs 1500x4 (M200: Reward, SR, Successful single-step latency)')]:
        fig,axes=plt.subplots(2,3,figsize=(18,9.5),sharex=True); allrows=[]; lat_all=[]
        cache=[]
        for ri,scale in enumerate(('1000x6','1500x4')):
            for key in ALGOS:
                rr,rows,ep,curves,der,hp=training_curves_csv(scale,key); allrows+=rr; cache.append((ri,key,ep,curves))
                lat_all += [v for v in curves[W]['lat'] if v is not None]
        lat_max=max(lat_all) if lat_all else 220; lat_lo=min(lat_all) if lat_all else 80; pad=max(5,0.05*(lat_max-lat_lo)); ylat=(max(0,lat_lo-pad),lat_max+pad)
        for ri,key,ep,curves in cache:
            col=COL[LAB[key]]
            axes[ri,0].plot([ep[i] for i,v in enumerate(curves[W]['reward']) if v is not None],[v for v in curves[W]['reward'] if v is not None],color=col,linestyle='-',linewidth=2.1,label=LAB[key])
            axes[ri,1].plot([ep[i] for i,v in enumerate(curves[W]['sr']) if v is not None],[v*100 for v in curves[W]['sr'] if v is not None],color=col,linestyle='-',linewidth=2.1,label=LAB[key])
            axes[ri,2].plot([ep[i] for i,v in enumerate(curves[W]['lat']) if v is not None],[v for v in curves[W]['lat'] if v is not None],color=col,linestyle='-',linewidth=2.1,label=LAB[key])
        for ri,scale in enumerate(('1000x6','1500x4')):
            axis0=f'{scale} Reward M{W}'; axis1=f'{scale} SR M{W} (%)'; axis2=f'{scale} Latency M{W} (ms)'
            ax_clean(axes[ri,0],axis0,'Episode','Reward'); axes[ri,0].set_xlim(0,6000); axes[ri,0].set_ylim(0.5,0.8); axes[ri,0].set_xticks([0,1000,2000,3000,4000,5000,6000]); axes[ri,0].legend(loc='best',frameon=False,fontsize=6.5)
            ax_clean(axes[ri,1],axis1,'Episode','SR (%)'); axes[ri,1].set_xlim(0,6000); axes[ri,1].set_ylim(0,100); axes[ri,1].set_xticks([0,1000,2000,3000,4000,5000,6000]); axes[ri,1].legend(loc='best',frameon=False,fontsize=6.5)
            ax_clean(axes[ri,2],axis2,'Episode','Success single-step latency (ms)'); axes[ri,2].set_xlim(0,6000); axes[ri,2].set_ylim(*ylat); axes[ri,2].set_xticks([0,1000,2000,3000,4000,5000,6000]); axes[ri,2].legend(loc='best',frameon=False,fontsize=6.5)
        fig.suptitle(title+' (reward y0.5–0.8; SR 0–100%; latency shared range covering all data)',y=1.01); fig.tight_layout()
        c=wcsv(f'{stem}_source.csv',list(allrows[0].keys()),allrows); recs.append(save(fig,figid,stem,[c],f'2x3 rows 1000x6/1500x4; cols Reward M{W}, SR M{W}, successful single-step latency M{W}; x0-6000.'))
    return recs
def make_fig6():
    fig,axes=plt.subplots(2,3,figsize=(18,9.5),sharex=True,sharey=True); allrows=[]
    for ax,key in zip(axes.flat,ALGOS):
        for scale,col in (('1000x6',C_1000),('1500x4',C_1500)):
            rr,rows,ep,curves,der,hp=training_curves_csv(scale,key); allrows+=rr
            ax.plot([ep[i] for i,v in enumerate(curves[200]['reward']) if v is not None],[v for v in curves[200]['reward'] if v is not None],color=col,linestyle='-',linewidth=2.2,label=scale)
        ax_clean(ax,f'({chr(97+ALGOS.index(key))}) {LAB[key]} — Reward M200','Episode','Reward'); ax.set_xlim(0,6000); ax.set_ylim(0.5,0.8); ax.set_xticks([0,1000,2000,3000,4000,5000,6000]); ax.legend(loc='best',frameon=False)
    fig.suptitle('Figure 6. Per-algorithm 1000x6 vs 1500x4 Reward M200 (1000x6 deep blue solid; 1500x4 orange solid; x 0–6000, y 0.5–0.8)',y=1.01); fig.tight_layout()
    c=wcsv('fig6_per_algorithm_m200_source.csv',list(allrows[0].keys()),allrows); return [save(fig,'Figure6','fig6_per_algorithm_m200',[c],'2x3 per-algorithm: 1000x6 deep-blue solid vs 1500x4 orange solid; Reward M200 only.')]
def last500_metrics_all():
    rows=[]
    for key in ALGOS:
        for scale in ('1000x6','1500x4'):
            rr,raw,ep,curves,der,hp=training_curves_csv(scale,key)
            sub=[r for r in raw if 5501<=int(r.get('episode',0))<=6000]
            # direct window metrics
            if scale=='1500x4': tid=TID[key]
            m=te.summarize_window(raw,5501,6000)
            rows.append({'algorithm':LAB[key],'configuration':scale,'n_rows':m['n'],'training_reward_mean':m['reward_mean'],'training_reward_std':m['reward_std'],'training_sr_pct':m['sr']*100 if math.isfinite(m['sr']) else None,
                         'training_successful_single_step_latency_ms':m['successful_single_step_latency_ms'],'training_sle':m['training_sle'],'training_max_node_share':m['max_node_share_mean'],'training_action_entropy':m['action_entropy_mean']})
    return rows
def make_fig7():
    rows=last500_metrics_all(); by={(r['algorithm'],r['configuration']):r for r in rows}
    fig,axes=plt.subplots(2,2,figsize=(15,11)); metrics=[('training_reward_mean','(a) Training Reward (mean raw Ep5501–6000)',lambda v:f'{v:.4f}'),('training_sr_pct','(b) Training SR (%)',lambda v:f'{v:.2f}%'),('training_successful_single_step_latency_ms','(c) Successful single-step Latency (ms)',lambda v:f'{v:.2f}'),('training_sle','(d) Training SLE (training-stage proxy)',lambda v:f'{v:.4f}')]
    algs=[LAB[k] for k in ALGOS]; x=np.arange(len(algs)); w=0.36
    for ax,(m,title,fmt) in zip(axes.flat,metrics):
        v100=[by[(a,'1000x6')][m] or 0 for a in algs]; v150=[by[(a,'1500x4')][m] or 0 for a in algs]
        b1=ax.bar(x-w/2,v100,w,color=C_1000,label='1000x6'); b2=ax.bar(x+w/2,v150,w,color=C_1500,label='1500x4')
        vals=v100+v150; mx=max(vals) if vals else 1
        for b,v in list(zip(b1,v100))+list(zip(b2,v150)):
            ax.text(b.get_x()+b.get_width()/2,b.get_height(),fmt(v),ha='center',va='bottom',fontsize=7,rotation=90)
        ax.set_xticks(x); ax.set_xticklabels(algs); ax.set_ylim(0,mx*1.22 if mx>0 else 1); axis_clean(ax,title,None,title.split(') ')[1]); ax.legend(loc='upper right',frameon=False); ax.grid(axis='x',visible=False)
    fig.suptitle('Figure 7. Last-500 training-stage comparison 1000x6 vs 1500x4 (Ep5501–6000 raw; TRAINING metrics only — NOT Val-Seen)',y=1.02); fig.tight_layout()
    c=wcsv('fig7_last500_training_bars_source.csv',list(rows[0].keys()),rows); return [save(fig,'Figure7','fig7_last500_training_bars',[c],'2x2 grouped bars last500 raw training metrics; exact labels; explicitly training-stage not Val-Seen.')]
def route_a_tables():
    order=['ppo','sac','ddqn','ddpg','dqn','td3']; drl=[]
    for a in order:
        p=hc.VAL_SEEN/a/'val_seen_metrics.csv'
        if not p.exists(): raise RuntimeError(f'missing val metrics {p}')
        r=list(csv.DictReader(open(p)))[0]; r['_key']=a; r['_label']=LAB[a]; r['_group']='DRL'; drl.append(r)
    fixed={}
    fp=hc.VAL_SEEN/'fixed_strategies_metrics.csv'
    for r in csv.DictReader(open(fp)):
        nm=r.get('strategy_label') or r.get('strategy_key'); fixed[nm]=r
    rows=[]
    for r in drl:
        rows.append({'strategy':r['_label'],'key':r['_key'],'group':'DRL','checkpoint_episode':r.get('selected_checkpoint_episode'),'checkpoint_path':r.get('checkpoint_path'),'checkpoint_sha256':r.get('checkpoint_sha256'),
                     'avg_reward':float(r['avg_reward']),'sr_pct':float(r['sr_pct']),'sr':float(r['sr']),'L_success_ms':float(r['L_success_ms']),'C_success_ms':float(r['C_success_ms']),'sle':float(r['sle']),'n_tasks':int(r['n_tasks']),'result_source':r.get('result_source')})
    for nm in ['Min-Latency','Max-Quality-SR','RAGA-SR']:
        r=fixed[nm]; rows.append({'strategy':nm,'key':nm,'group':'FIXED','checkpoint_episode':'','checkpoint_path':'','checkpoint_sha256':'','avg_reward':float(r['avg_reward']),'sr_pct':float(r['sr_pct']),'sr':float(r['sr']),
                                   'L_success_ms':float(r['L_success_ms']),'C_success_ms':float(r['C_success_ms']),'sle':float(r['sle']),'n_tasks':int(r['n_tasks']),'result_source':r.get('result_source','historical_fixed_policy_reused')})
    order_labels=['PPO','SAC','DDQN','DDPG','DQN','TD3','Min-Latency','Max-Quality-SR','RAGA-SR']; by={r['strategy']:r for r in rows}
    return [by[x] for x in order_labels],fixed,drl
def make_route_a(manifest_list):
    recs=[]; rows,fixed,drl=route_a_tables()
    cfields=['strategy','key','group','checkpoint_episode','checkpoint_path','checkpoint_sha256','n_tasks','avg_reward','sr_pct','sr','L_success_ms','C_success_ms','sle','result_source']
    c8=wcsv('fig8_val_seen_9strategies_source.csv',cfields,rows)
    fig,axes=plt.subplots(2,2,figsize=(16,12.5)); metrics=[('avg_reward','(a) Average Reward ↑',lambda v:f'{v:.4f}'),('sle','(b) SLE ↑',lambda v:f'{v:.4f}'),('sr_pct','(c) Success Rate ↑ (%)',lambda v:f'{v:.2f}%'),('L_success_ms','(d) Successful Mean Single-step Latency ↓ (ms)',lambda v:f'{v:.2f}')]
    def colr(r):
        if r['group']=='FIXED': return PAL_FIXED.get(r['strategy'],'#89A2B3')
        return {'PPO':'#1F4E79','SAC':'#2E8B57','DDQN':'#6A3D9A','DDPG':'#C2185B','DQN':'#E6B800','TD3':'#D35400'}[r['strategy']]
    for ax,(m,title,fmt) in zip(axes.flat,metrics):
        y=np.arange(len(rows))[::-1]; vals=[r[m] for r in rows]; bars=ax.barh(y,vals,color=[colr(r) for r in rows])
        for yy,v in zip(y,vals): ax.text(v,yy,fmt(v),va='center',ha='left',fontsize=8)
        labs=[f"{r['strategy']}"+(f" (Ep{r['checkpoint_episode']})" if r['group']=='DRL' and r.get('checkpoint_episode') else '') for r in rows]
        ax.set_yticks(y); ax.set_yticklabels(labs,fontsize=8); ax.set_xlim(0,max(vals)*1.22); axis_clean(ax,title,'Value',None); ax.grid(axis='y',visible=False)
        # fixed policy light background bands
        for yy,r in zip(y,rows):
            if r['group']=='FIXED': ax.axhspan(yy-0.42,yy+0.42,color='#E8EEF2',zorder=0)
    fig.suptitle('Figure 8. Route-A formal nine-strategy Val-Seen closed-loop comparison (2498 tasks each; route-A only; checkpoint labels for DRL)',y=1.02); fig.tight_layout()
    # redraw bars over spans? bands added after bars will be under due zorder0 vs bars default 1? bars default zorder1; okay.
    recs.append(save(fig,'Figure8','fig8_val_seen_9strategies',[c8],'2x2 horizontal bars; order PPO,SAC,DDQN,DDPG,DQN,TD3,Min-Latency,Max-Quality-SR,RAGA-SR; value labels 4/4/2/2; zero baseline; fixed strategies gray-blue/light band; route-A only.',manifest_list))
    # Figure9 C1 candidates
    c9rows=[]; fig,axes=plt.subplots(2,3,figsize=(18,9.5)); cand=[3500,4000,4500,5000,5500,6000]
    for ax,key in zip(axes.flat,ALGOS):
        p=hc.DEV300/f'{key}_dev300_all_candidates.csv'; rs=list(csv.DictReader(open(p)))
        vals={int(r['episode']):float(r['dev300_avg_reward'] if r.get('dev300_avg_reward') not in (None,'') else r['average_reward']) for r in rs}
        sel=hc.read_json(hc.DEV300/f'{key}_selected.json',{}) or {}; sep=int(sel.get('selected_episode'))
        xs=[e for e in cand if e in vals]; ys=[vals[e] for e in xs]
        ax.plot(xs,ys,color=COL[LAB[key]],linestyle='-',linewidth=2.2,marker='o',markersize=6,label=f'{LAB[key]} Dev-300 AvgReward')
        if sep in vals:
            ax.scatter([sep],[vals[sep]],s=170,facecolors='none',edgecolors='black',linewidths=1.6,zorder=5,label=f'Selected Ep{sep}')
            ax.annotate(f'selected Ep{sep}\n{vals[sep]:.6f}',(sep,vals[sep]),textcoords='offset points',xytext=(5,8),fontsize=8)
        for e in xs:
            v=vals[e]; c9rows.append({'algorithm':LAB[key],'algorithm_key':key,'candidate_episode':e,'dev300_avg_reward':v,'selected':int(e==sep)})
        ax_clean(ax,f'({chr(97+ALGOS.index(key))}) {LAB[key]} — Dev-300 C1 candidates','Checkpoint episode','Dev-300 AvgReward'); ax.set_xticks(cand); ax.legend(loc='best',frameon=False,fontsize=7); ax.grid(True,color='#dddddd',linewidth=0.6)
    fig.suptitle('Figure 9. Dev-300 C1 six-candidate comparison (3500,4000,4500,5000,5500,6000; selected checkpoint highlighted; selection by max unrounded Dev-300 AvgReward with documented tie rule)',y=1.01); fig.tight_layout()
    c9=wcsv('fig9_dev300_c1_candidates_source.csv',['algorithm','algorithm_key','candidate_episode','dev300_avg_reward','selected'],c9rows)
    recs.append(save(fig,'Figure9','fig9_dev300_c1_candidates',[c9],'2x3 per algorithm six Dev-300 candidate AvgRewards; selected checkpoint circled/annotated.',manifest_list))
    return recs
def make_fig10(manifest_list):
    # TD3 1000x6 vs 1500x4 concentration diagnostics
    recs=[]
    r1000,ep1,c1,d1,hp1=load_plot_hist('td3','1000x6')
    r1500,ep2,c2,d2,hp2=load_plot_hist('td3','1500x4')
    # source data rows per config
    rows=[]
    for scale,ep,curves,der in [('1000x6',ep1,c1,d1),('1500x4',ep2,c2,d2)]:
        for i,x in enumerate(ep):
            rows.append({'configuration':scale,'episode':x,'reward_raw':der[i]['reward_raw'],'reward_m200':curves[200]['reward'][i],'sr_m200':curves[200]['sr'][i],
                         'max_node_share_raw':der[i]['maxshare'],'max_node_share_roll100':None,'action_entropy_raw':der[i]['entropy'],'action_entropy_roll100':None})
    # compute roll100 for c/d
    for j,scale in enumerate(('1000x6','1500x4')):
        rows_cfg=[r for r in rows if r['configuration']==scale]
        for key,src_key in [('max_node_share_roll100','max_node_share_raw'),('action_entropy_roll100','action_entropy_raw')]:
            vals=[r[src_key] for r in rows_cfg]
            for i in range(len(vals)):
                if i<99: continue
                sub=vals[i-99:i+1]
                if all(v is not None for v in sub): rows_cfg[i][key]=float(np.mean(sub))
    fig,axes=plt.subplots(2,3,figsize=(18,10.5))
    # a Reward M200, b SR M200, c maxshare roll100, d entropy roll100
    for scale,col,ep,curves in [('1000x6',C_1000,ep1,c1),('1500x4',C_1500,ep2,c2)]:
        axes[0,0].plot([ep[i] for i,v in enumerate(curves[200]['reward']) if v is not None],[v for v in curves[200]['reward'] if v is not None],color=col,linestyle='-',linewidth=2.2,label=scale)
        axes[0,1].plot([ep[i] for i,v in enumerate(curves[200]['sr']) if v is not None],[v*100 for v in curves[200]['sr'] if v is not None],color=col,linestyle='-',linewidth=2.2,label=scale)
        rr=[r for r in rows if r['configuration']==scale]; ee=[r['episode'] for r in rr]
        axes[0,2].plot([ee[i] for i,v in enumerate([r['max_node_share_roll100'] for r in rr]) if v is not None],[v for v in [r['max_node_share_roll100'] for r in rr] if v is not None],color=col,linestyle='-',linewidth=2.2,label=scale)
        axes[1,0].plot([ee[i] for i,v in enumerate([r['action_entropy_roll100'] for r in rr]) if v is not None],[v for v in [r['action_entropy_roll100'] for r in rr] if v is not None],color=col,linestyle='-',linewidth=2.2,label=scale)
    ax_clean(axes[0,0],'(a) TD3 Reward M200','Episode','Reward'); axes[0,0].set_xlim(0,6000); axes[0,0].set_ylim(0.5,0.8); axes[0,0].legend(frameon=False)
    ax_clean(axes[0,1],'(b) TD3 SR M200 (%)','Episode','SR (%)'); axes[0,1].set_xlim(0,6000); axes[0,1].set_ylim(0,100); axes[0,1].legend(frameon=False)
    ax_clean(axes[0,2],'(c) TD3 Maximum node selection ratio (rolling100)','Episode','Max node share'); axes[0,2].set_xlim(0,6000); axes[0,2].set_ylim(0,1); axes[0,2].axhline(0.8,color='#666',lw=1); axes[0,2].legend(frameon=False)
    ax_clean(axes[1,0],'(d) TD3 Normalized action entropy (rolling100)','Episode','Normalized action entropy'); axes[1,0].set_xlim(0,6000); axes[1,0].set_ylim(0,1); axes[1,0].axhline(0.3,color='#666',lw=1); axes[1,0].legend(frameon=False)
    # heatmaps
    def heatmap(ax,rows_cfg,title):
        mat=[]
        for s in range(0,6000,500):
            sub=rows_cfg[s:s+500]; counts=np.zeros(10); n=0
            for r in sub:
                c=r.get('selected_node_counts') or {}
                if isinstance(c,dict) and c:
                    vals=[float(c.get(str(i),c.get(i,0)) or 0) for i in range(10)]; tot=sum(vals)
                    if tot>0: counts+=np.asarray(vals)/tot; n+=1
                elif r.get('maxshare') is not None: pass
            mat.append(counts/max(n,1))
        mat=np.array(mat).T if mat else np.zeros((10,1))
        im=ax.imshow(mat,aspect='auto',cmap='Blues',vmin=0,vmax=max(0.15,float(mat.max())))
        ax.set_yticks(range(10)); ax.set_yticklabels([f'n{i}' for i in range(10)],fontsize=7); ax.set_xticks(range(mat.shape[1])); ax.set_xticklabels([f'{s+1}-{s+500}' for s in range(0,6000,500)],rotation=45,ha='right',fontsize=6.5)
        ax.set_title(title); ax.set_xlabel('Episode segment'); ax.grid(False); fig.colorbar(im,ax=ax,fraction=0.046,pad=0.03,label='Node share')
    # add selected_node_counts into rows? derive from raw rows
    rr1000=[{'selected_node_counts':d1[i]['selected_node_counts']} for i in range(len(d1))]
    rr1500=[{'selected_node_counts':d2[i]['selected_node_counts']} for i in range(len(d2))]
    heatmap(axes[1,1],rr1000,'(e) TD3-T0 1000x6 MEC node selection heatmap')
    heatmap(axes[1,2],rr1500,'(f) TD3-T0 1500x4 MEC node selection heatmap')
    fig.suptitle('Figure 10. TD3-T0 policy concentration diagnostics: 1000x6 vs 1500x4 (training data; rolling100 for (c)/(d); 500-ep MEC node share heatmaps)',y=1.02); fig.tight_layout()
    fields=list(rows[0].keys()); c=wcsv('fig10_td3_concentration_source.csv',fields,rows)
    recs.append(save(fig,'Figure10','fig10_td3_concentration',[c],'2x3: Reward M200, SR M200, maxshare roll100, entropy roll100 + two 500-ep MEC node share heatmaps (TD3 1000x6 vs 1500x4).',manifest_list))
    return recs
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--route-a',action='store_true'); ap.add_argument('--all',action='store_true'); args=ap.parse_args()
    hc.ensure_dirs(); SRC.mkdir(parents=True,exist_ok=True)
    if args.route_a:
        recs=make_route_a(MAN)
        hc.write_json_atomic(hc.PLOTS/'route_a_plots_manifest.json',{'schema':'k11a_task_scale_route_a_plots_v1','time':hc.now_bjt(),'figures':recs})
        hc.write_json_atomic(hc.PLOTS/'route_a_manifest.json',{'schema':'k11a_task_scale_route_a_plots_v1','time':hc.now_bjt(),'figures':recs})
        print(json.dumps({'ok':True,'mode':'route_a','figures':len(recs)})); return 0
    if args.all or True:
        make_fig1_fig2(); make_fig3(); make_fig4_fig5(); make_fig6(); make_fig7(); make_route_a(MAN); make_fig10(MAN)
        hc.write_json_atomic(hc.PLOTS/'route_a_manifest.json',{'schema':'k11a_task_scale_route_a_plots_v1','time':hc.now_bjt(),'figures':[m for m in MAN if m['figure'] in ('Figure8','Figure9')]})
        hc.write_json_atomic(hc.PLOTS/'plots_manifest.json',{'schema':'k11a_task_scale_plots_v1','time':hc.now_bjt(),'dpi':DPI,'n_figures':len(MAN),'figures':MAN})
        L=['# Figures source manifest — K11-A Task-Scale 1500x4 + C1 6000','',f'Generated: {hc.now_bjt()}','',
           'All figures 300dpi PNG+PDF + source CSV + reproducible script in plots/source. Solid fixed-color lines, white background, light gray grid; reward curves x0–6000, y0.5–0.8; M100/M150/M200 strict backward windows; no secondary smoothing; no interpolation.','',
           '| Figure | PNG | PDF | Source CSV | Script | Notes |','|---|---|---|---|---|---|']
        for m in MAN: L.append(f"| {m['figure']} | `{Path(m['png']).name}` | `{Path(m['pdf']).name}` | {', '.join('`'+Path(x).name+'`' for x in m['source_csv'])} | `{Path(m['source_script']).name}` | {m['notes']} |")
        hc.write_text_atomic(SRC/'README.md','\n'.join(L)+'\n')
        print(json.dumps({'ok':True,'figures':len(MAN)})); return 0
if __name__=='__main__': sys.exit(main())
