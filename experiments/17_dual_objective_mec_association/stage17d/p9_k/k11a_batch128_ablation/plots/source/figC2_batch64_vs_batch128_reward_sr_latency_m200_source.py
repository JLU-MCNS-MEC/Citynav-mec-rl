#!/usr/bin/env python3
"""Figures C1-C6 for K11-A Batch Size=128 ablation.
Pure matplotlib: white background, light gray grid, uniform font, solid lines lw 2.0-2.5, 300dpi PNG+PDF+source CSV+script.
M100/M150/M200 strict backward raw windows; no secondary smoothing, no interpolation, raw data unchanged.
"""
from __future__ import annotations
import json,math,shutil,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(HERE))
import b128_common as hc
import b128_train_export as te
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
DPI=300
plt.rcParams.update({'axes.grid':True,'grid.color':'#dddddd','grid.linewidth':0.6,'font.size':9,'axes.titlesize':10,'axes.labelsize':9,'legend.fontsize':7.5,'figure.titlesize':12,'savefig.bbox':'tight','lines.linewidth':2.2,'lines.solid_capstyle':'round'})
COL={'PPO':'#1F4E79','SAC':'#2E8B57','TD3':'#D35400','DDQN':'#6A3D9A','DDPG':'#C2185B','DQN':'#E6B800'}
B64_C='#1F4E79'; B128_C='#D35400'
PAL={'ddqn':'#6A3D9A','dqn':'#E6B800','ddpg':'#C2185B'}
LAB={'ddqn':'DDQN','dqn':'DQN','ddpg':'DDPG'}
IDS={'ddqn':'ddqn_b128','dqn':'dqn_b128','ddpg':'ddpg_b128'}
LR_LAB={'ddqn':'fixed LR 1e-3','dqn':'fixed LR 1e-3','ddpg':'fixed LR 5e-5'}
B64_HIST={
 'ddqn':'/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDQN-B64-LR1e3-6000/history.jsonl',
 'dqn':'/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/runs/K11-A-DQN-B64-LR1e3-6000/history.jsonl',
 'ddpg':'/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDPG-B64-LR5e5-6000/history.jsonl'}
B128_HIST={a:str(Path(te.TASKS[IDS[a]]['run_dir'])/'history.jsonl') for a in ['ddqn','dqn','ddpg']}
REUSED_1000={
 'PPO-LR5-Decay':('/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/runs/K11-A-PPO-LR5-Decay/history.jsonl','PPO'),
 'SAC-S3':('/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/runs/K11-A-SAC-S3-Eta03-AlphaMax003-6000/history.jsonl','SAC'),
 'TD3-T0':('/data/citynav_mec/runs/p9_k/k11a_baseline_final/runs/K11-A-NetDepth-FixedLR-TD3/history.jsonl','TD3'),
}
MAN=[]; SRC=hc.SRC; SRC.mkdir(parents=True,exist_ok=True); hc.PLOTS.mkdir(parents=True,exist_ok=True)
def save(fig,fig_id,stem,csvs,notes=''):
    png=hc.PLOTS/f'{stem}.png'; pdf=hc.PLOTS/f'{stem}.pdf'; src=SRC/f'{stem}_source.py'; shutil.copyfile(__file__,src)
    fig.savefig(png,dpi=DPI); fig.savefig(pdf); plt.close(fig)
    rec={'figure':fig_id,'stem':stem,'png':str(png),'pdf':str(pdf),'source_csv':[str(x) for x in csvs],'source_script':str(src),'dpi':DPI,'time':hc.now_bjt(),'notes':notes}
    MAN.append(rec); return rec
def wcsv(name,fields,rows):
    p=SRC/name; hc.write_csv(p,rows,fieldnames=fields); return p
def ax_clean(ax,title,xlab,ylab):
    if title: ax.set_title(title)
    if xlab: ax.set_xlabel(xlab)
    if ylab: ax.set_ylabel(ylab)
    for sp in ('top','right'): ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=8)
def load_series(path):
    rows=hc.read_jsonl(path); rows=[r for r in rows if r.get('episode') is not None]; rows.sort(key=lambda r:int(r['episode']))
    dd={int(r['episode']):r for r in rows}; rows=[dd[e] for e in sorted(dd)]
    ep,curves,der=te.rolling_series(rows)
    return rows,ep,curves,der
def curve_xy(ep,vals):
    return [ep[i] for i,v in enumerate(vals) if v is not None and math.isfinite(v)],[float(v) for v in vals if v is not None and math.isfinite(v)]
def series_csv(name,records,fields):
    return wcsv(name,fields,records)

def fig_c1():
    fig,axes=plt.subplots(2,3,figsize=(18,9.5),sharex=True,sharey=True); allrows=[]
    for ci,a in enumerate(['ddqn','dqn','ddpg']):
        r64,e64,c64,d64=load_series(B64_HIST[a]); r128,e128,c128,d128=load_series(B128_HIST[a])
        for ri,W in enumerate((100,200)):
            ax=axes[ri,ci]
            for rows,ep,curves,der,batch,col in [(r64,e64,c64,d64,64,B64_C),(r128,e128,c128,d128,128,B128_C)]:
                x,y=curve_xy(ep,curves[W]['reward']); ax.plot(x,y,color=col,linestyle='-',linewidth=2.2,label=f'Batch{batch}')
                for i,epv in enumerate(ep):
                    v=curves[W]['reward'][i]
                    if i%100==0 or i==len(ep)-1:
                        allrows.append({'algorithm':LAB[a],'batch_size':batch,'window':'M100' if W==100 else 'M200','episode':epv,'reward':v})
            ax_clean(ax,f'{LAB[a]} — Reward M{W}\n{LR_LAB[a]}','Episode','Reward')
            ax.set_xlim(0,6000); ax.set_ylim(0.5,0.8); ax.set_xticks([0,1000,2000,3000,4000,5000,6000]); ax.set_yticks([0.5,0.55,0.6,0.65,0.7,0.75,0.8]); ax.legend(loc='best',frameon=False)
    fig.suptitle('Figure C1. Batch Size ablation: Batch64 (deep blue) vs Batch128 (orange), DDQN/DQN/DDPG, Reward M100–M200 (x 0–6000, y 0.5–0.8)',y=1.01); fig.tight_layout()
    c=series_csv('figC1_batch64_vs_batch128_reward_source.csv',allrows,['algorithm','batch_size','window','episode','reward'])
    return save(fig,'FigureC1','figC1_batch64_vs_batch128_reward_m100_m200',[c],'2x3; rows M100/M200; cols DDQN/DQN/DDPG; Batch64 deep blue solid vs Batch128 orange solid; fixed LR annotations; x0-6000 y0.5-0.8.')

def fig_c2():
    fig,axes=plt.subplots(3,3,figsize=(18,13.5),sharex=True); rows_src=[]; lat_all=[]
    series={}
    for a in ['ddqn','dqn','ddpg']:
        for tag,path in [('Batch64',B64_HIST[a]),('Batch128',B128_HIST[a])]:
            r,e,c,d=load_series(path); series[(a,tag)]=(r,e,c,d)
            lat_all += [v for v in c[200]['lat'] if v is not None and math.isfinite(v)]
    ylat=(max(0,min(lat_all)-5),max(lat_all)+5) if lat_all else (80,220)
    for ri,a in enumerate(['ddqn','dqn','ddpg']):
        for ci,(metric,title,scale) in enumerate([('reward','Reward M200',1.0),('sr','SR M200',100.0),('lat','Successful Single-step Latency M200',1.0)]):
            ax=axes[ri,ci]
            for tag,col in [('Batch64',B64_C),('Batch128',B128_C)]:
                r,e,c,d=series[(a,tag)]; x,y=curve_xy(e,c[200][metric]); y=[v*scale for v in y]
                ax.plot(x,y,color=col,linestyle='-',linewidth=2.1,label=tag)
                for i,epv in enumerate(e):
                    v=c[200][metric][i]
                    if (i%100==0 or i==len(e)-1) and v is not None and math.isfinite(v):
                        rows_src.append({'algorithm':LAB[a],'batch_size':int(tag.replace('Batch','')),'metric':metric,'episode':epv,'value':v*scale})
            if ci==0: ax_clean(ax,f'{LAB[a]} — {title}','Episode','Reward'); ax.set_ylim(0.5,0.8); ax.set_yticks([0.5,0.55,0.6,0.65,0.7,0.75,0.8])
            elif ci==1: ax_clean(ax,f'{LAB[a]} — {title}','Episode','SR (%)'); ax.set_ylim(0,100); ax.set_yticks([0,20,40,60,80,100])
            else: ax_clean(ax,f'{LAB[a]} — {title}','Episode','Success single-step latency (ms)'); ax.set_ylim(*ylat)
            ax.set_xlim(0,6000); ax.set_xticks([0,1000,2000,3000,4000,5000,6000]); ax.legend(loc='best',frameon=False)
    fig.suptitle('Figure C2. Batch64 (deep blue) vs Batch128 (orange): Reward M200, SR M200, Successful Single-step Latency M200',y=1.005); fig.tight_layout()
    c=series_csv('figC2_batch64_vs_batch128_reward_sr_latency_m200_source.csv',rows_src,['algorithm','batch_size','metric','episode','value'])
    return save(fig,'FigureC2','figC2_batch64_vs_batch128_reward_sr_latency_m200',[c],'3x3; rows DDQN/DQN/DDPG; cols Reward M200, SR M200, successful single-step latency M200; Batch64 deep blue vs Batch128 orange solid; shared latency range.')

def six_algo_series():
    out={}
    for name,(hp,colkey) in REUSED_1000.items():
        r,e,c,d=load_series(hp); out[name]={'label':name,'color':COL[colkey],'ep':e,'curves':c,'raw':r,'source_history':hp,'provenance':'reused_historical_1000x6'}
    for a in ['ddqn','dqn','ddpg']:
        r,e,c,d=load_series(B128_HIST[a]); name={'ddqn':'DDQN-D3-B128','dqn':'DQN-B128','ddpg':'DDPG-D2-B128'}[a]
        out[name]={'label':name,'color':COL[LAB[a]],'ep':e,'curves':c,'raw':r,'source_history':B128_HIST[a],'provenance':'new_batch128_run'}
    return out

def fig_c3():
    S=six_algo_series(); recs=[]
    for ylo,yhi,suffix,note_extra in [(0.5,0.8,'', 'y0.5-0.8'),(0.5,1.0,'_y05_10','y0.5-1.0')]:
        fig,axes=plt.subplots(1,3,figsize=(18,5.6),sharey=True); rows_src=[]
        order=['PPO-LR5-Decay','SAC-S3','TD3-T0','DDQN-D3-B128','DQN-B128','DDPG-D2-B128']
        for ax,W in zip(axes,(100,150,200)):
            for name in order:
                d=S[name]; x,y=curve_xy(d['ep'],d['curves'][W]['reward']); ax.plot(x,y,color=d['color'],linestyle='-',linewidth=2.1,label=name)
                for i,epv in enumerate(d['ep']):
                    v=d['curves'][W]['reward'][i]
                    if (i%100==0 or i==len(d['ep'])-1) and v is not None and math.isfinite(v):
                        rows_src.append({'algorithm':name,'provenance':d['provenance'],'window':f'M{W}','episode':epv,'reward':v})
            ax_clean(ax,f'Reward M{W} (six algorithms)','Episode','Reward'); ax.set_xlim(0,6000); ax.set_ylim(ylo,yhi); ax.set_xticks([0,1000,2000,3000,4000,5000,6000]); ax.legend(loc='best',frameon=False,fontsize=6.8)
        fig.suptitle(f'Figure C3. Six-algorithm training reward M100/M150/M200: PPO-LR5-Decay/SAC-S3/TD3-T0 reused 1000×6 vs DDQN-D3-B128/DQN-B128/DDPG-D2-B128 ({note_extra})',y=1.02); fig.tight_layout()
        stem='figC3_six_algo_reward_m100_m150_m200'+suffix
        c=series_csv(stem+'_source.csv',rows_src,['algorithm','provenance','window','episode','reward'])
        recs.append(save(fig,f'FigureC3{suffix}',stem,[c],f'1x3 Reward M100/M150/M200 six algorithms (three reused 1000x6 histories + three new B128), x0-6000 {note_extra}; fixed colors; solid lines.'))
    return recs

def fig_c4():
    fig,axes=plt.subplots(2,3,figsize=(18,9.5),sharex=True,sharey=True); rows_src=[]
    order=[('PPO-LR5-Decay','PPO'),('SAC-S3','SAC'),('TD3-T0','TD3')]
    names={'PPO-LR5-Decay':'PPO-LR5-Decay','SAC-S3':'SAC-S3','TD3-T0':'TD3-T0'}
    reused={}
    for name,(hp,colkey) in REUSED_1000.items():
        r,e,c,d=load_series(hp); reused[name]=(e,c)
    data64={}; data128={}
    for a in ['ddqn','dqn','ddpg']:
        r64,e64,c64,d64=load_series(B64_HIST[a]); r128,e128,c128,d128=load_series(B128_HIST[a])
        data64[LAB[a]]=(e64,c64); data128[LAB[a]]=(e128,c128)
    for ri,variant in enumerate(['formal_batch64','batch128_replacement']):
        for ci,W in enumerate((100,150,200)):
            ax=axes[ri,ci]
            for name,(hp,colkey) in REUSED_1000.items():
                e,c=reused[name]; x,y=curve_xy(e,c[W]['reward']); ax.plot(x,y,color=COL[colkey],linestyle='-',linewidth=2.1,label=name)
                for i,epv in enumerate(e):
                    v=c[W]['reward'][i]
                    if (i%100==0 or i==len(e)-1) and v is not None and math.isfinite(v):
                        rows_src.append({'row':variant,'algorithm':name,'batch_size':64 if ri==0 else 64,'window':f'M{W}','episode':epv,'reward':v})
            for a in ['ddqn','dqn','ddpg']:
                lab=LAB[a]; e,c=(data64[lab] if ri==0 else data128[lab]); batch=64 if ri==0 else 128
                legend_name=lab if ri==0 else f'{lab}-B128'
                x,y=curve_xy(e,c[W]['reward']); ax.plot(x,y,color=PAL[a],linestyle='-',linewidth=2.15,label=legend_name)
                for i,epv in enumerate(e):
                    v=c[W]['reward'][i]
                    if (i%100==0 or i==len(e)-1) and v is not None and math.isfinite(v):
                        rows_src.append({'row':variant,'algorithm':legend_name,'batch_size':batch,'window':f'M{W}','episode':epv,'reward':v})
            ax_clean(ax,f'{"Current formal 6 (B64)" if ri==0 else "Replace DDQN/DQN/DDPG with B128"} — Reward M{W}','Episode','Reward')
            ax.set_xlim(0,6000); ax.set_ylim(0.5,0.8); ax.set_yticks([0.5,0.55,0.6,0.65,0.7,0.75,0.8]); ax.set_xticks([0,1000,2000,3000,4000,5000,6000]); ax.legend(loc='best',frameon=False,fontsize=6.2)
    fig.suptitle('Figure C4. Core ablation: formal six algorithms (Batch64, top) vs DDQN/DQN/DDPG replaced by Batch128 (bottom); Reward M100/M150/M200 (x 0–6000, y 0.5–0.8)',y=1.01); fig.tight_layout()
    c=series_csv('figC4_core_ablation_source.csv',rows_src,['row','algorithm','batch_size','window','episode','reward'])
    return save(fig,'FigureC4','figC4_core_ablation_batch64_vs_batch128',[c],'2x3 core ablation; row1 current formal six (B64); row2 DDQN/DQN/DDPG replaced by B128; cols Reward M100/M150/M200; y0.5-0.8.')

def last500_stats():
    from b128_train_export import summarize_window
    out={}
    for a in ['ddqn','dqn','ddpg']:
        for tag,path in [('Batch64',B64_HIST[a]),('Batch128',B128_HIST[a])]:
            rows=hc.read_jsonl(path); m=summarize_window(rows,5501,6000)
            out[(a,tag)]=m
    return out

def fig_c5():
    stats=last500_stats(); fig,axes=plt.subplots(2,2,figsize=(13,9.5)); rows_src=[]
    metrics=[('reward','(a) Training Reward ↑ (last 500 mean)','Reward',4,False),('sr','(b) Training SR ↑ (last 500, %)','SR (%)',2,False),
             ('lat','(c) Successful Single-step Latency ↓ (ms)','Latency (ms)',2,True),('sle','(d) Training SLE ↑ (SR*(1-0.9*L/400))','Training SLE',4,False)]
    algos=['ddqn','dqn','ddpg']; xs=np.arange(len(algos)); width=0.36
    for idx,(key,title,ylab,dec,lower) in enumerate(metrics):
        ax=axes[idx//2,idx%2]; vals64=[]; vals128=[]
        for a in algos:
            m64=stats[(a,'Batch64')]; m128=stats[(a,'Batch128')]
            if key=='reward': v64=m64['reward_mean']; v128=m128['reward_mean']
            elif key=='sr': v64=m64['sr']*100; v128=m128['sr']*100
            elif key=='lat': v64=m64['successful_single_step_latency_ms']; v128=m128['successful_single_step_latency_ms']
            else: v64=m64['training_sle']; v128=m128['training_sle']
            vals64.append(v64); vals128.append(v128)
            rows_src.append({'algorithm':LAB[a],'batch_size':64,'metric':key,'value':v64,'n':m64['n'],'note':'training-stage last500 raw; not Val-Seen'})
            rows_src.append({'algorithm':LAB[a],'batch_size':128,'metric':key,'value':v128,'n':m128['n'],'note':'training-stage last500 raw; not Val-Seen'})
        b1=ax.bar(xs-width/2,vals64,width,color=B64_C,label='Batch64',edgecolor='white',linewidth=0.6)
        b2=ax.bar(xs+width/2,vals128,width,color=B128_C,label='Batch128',edgecolor='white',linewidth=0.6)
        for bars in (b1,b2):
            for b in bars:
                h=b.get_height(); ax.annotate(f'{h:.{dec}f}',xy=(b.get_x()+b.get_width()/2,h),xytext=(0,3),textcoords='offset points',ha='center',va='bottom',fontsize=8)
        ax_clean(ax,title,'Algorithm',ylab); ax.set_xticks(xs); ax.set_xticklabels([LAB[a] for a in algos]); ax.set_ylim(0,max(vals64+vals128)*1.22 if max(vals64+vals128)>0 else 1); ax.legend(loc='best',frameon=False)
    fig.suptitle('Figure C5. Last-500-episode raw training metrics: Batch64 (deep blue) vs Batch128 (orange) — TRAINING-STAGE ONLY, NOT Val-Seen closed-loop',y=1.01); fig.tight_layout()
    c=series_csv('figC5_last500_training_bars_source.csv',rows_src,['algorithm','batch_size','metric','value','n','note'])
    return save(fig,'FigureC5','figC5_last500_training_bars_batch64_vs_batch128',[c],'2x2 grouped bars last500 raw training Reward/SR/successful single-step latency/Training SLE; exact labels; explicitly training-stage not Val-Seen.')

def fig_c6():
    fig,axes=plt.subplots(3,4,figsize=(22,13.5),sharex='col'); rows_src=[]
    for ri,a in enumerate(['ddqn','dqn','ddpg']):
        data={}
        for tag,path in [('Batch64',B64_HIST[a]),('Batch128',B128_HIST[a])]:
            r,e,c,d=load_series(path); data[tag]=(r,e,c,d)
        for ci in range(4): ax=axes[ri,ci]
        # col0 reward fluctuation M100 std
        for tag,col in [('Batch64',B64_C),('Batch128',B128_C)]:
            r,e,c,d=data[tag]; x,y=curve_xy(e,c[100]['reward_std']); axes[ri,0].plot(x,y,color=col,linestyle='-',linewidth=2.0,label=tag)
            for i,epv in enumerate(e):
                v=c[100]['reward_std'][i]
                if (i%100==0 or i==len(e)-1) and v is not None and math.isfinite(v): rows_src.append({'algorithm':LAB[a],'batch_size':int(tag.replace('Batch','')),'diagnostic':'reward_fluctuation_m100_std','episode':epv,'value':v})
            # max node share M200
            x,y=curve_xy(e,c[200]['maxshare']); axes[ri,1].plot(x,y,color=col,linestyle='-',linewidth=2.0,label=tag)
            for i,epv in enumerate(e):
                v=c[200]['maxshare'][i]
                if (i%100==0 or i==len(e)-1) and v is not None and math.isfinite(v): rows_src.append({'algorithm':LAB[a],'batch_size':int(tag.replace('Batch','')),'diagnostic':'max_node_share_m200','episode':epv,'value':v})
            # action entropy M200
            x,y=curve_xy(e,c[200]['entropy']); axes[ri,2].plot(x,y,color=col,linestyle='-',linewidth=2.0,label=tag)
            for i,epv in enumerate(e):
                v=c[200]['entropy'][i]
                if (i%100==0 or i==len(e)-1) and v is not None and math.isfinite(v): rows_src.append({'algorithm':LAB[a],'batch_size':int(tag.replace('Batch','')),'diagnostic':'action_entropy_m200','episode':epv,'value':v})
            # late reward drawdown: from ep>=3000 M100 reward minus running max
            xs=[]; ys=[]; peak=None
            for i,epv in enumerate(e):
                v=c[100]['reward'][i]
                if epv<3000 or v is None or not math.isfinite(v): continue
                peak=v if peak is None else max(peak,v)
                dd=v-peak; xs.append(epv); ys.append(dd)
                if epv%100==0 or i==len(e)-1: rows_src.append({'algorithm':LAB[a],'batch_size':int(tag.replace('Batch','')),'diagnostic':'late_reward_drawdown_m100','episode':epv,'value':dd})
            axes[ri,3].plot(xs,ys,color=col,linestyle='-',linewidth=2.0,label=tag)
        titles=[f'{LAB[a]} — Reward fluctuation (M100 std)',f'{LAB[a]} — Max node share (M200 mean)',f'{LAB[a]} — Action entropy (M200 mean)',f'{LAB[a]} — Late reward drawdown (ep≥3000, M100 vs running peak)']
        ylabs=['Std of reward','Max node share','Normalized entropy','Drawdown']
        for ci in range(4):
            ax=axes[ri,ci]; ax_clean(ax,titles[ci],'Episode',ylabs[ci]); ax.legend(loc='best',frameon=False,fontsize=7)
            if ci==0: ax.set_xlim(0,6000); ax.set_xticks([0,1500,3000,4500,6000])
            elif ci<3: ax.set_xlim(0,6000); ax.set_xticks([0,1500,3000,4500,6000])
            else: ax.set_xlim(3000,6000); ax.set_xticks([3000,4000,5000,6000])
            if ci==3: ax.axhline(0,color='#999999',linewidth=0.8)
    fig.suptitle('Figure C6. Training stability & policy concentration diagnostics: Batch64 (deep blue) vs Batch128 (orange) — derived from raw training logs only, no extra closed-loop evaluation',y=1.005); fig.tight_layout()
    c=series_csv('figC6_stability_concentration_source.csv',rows_src,['algorithm','batch_size','diagnostic','episode','value'])
    return save(fig,'FigureC6','figC6_stability_and_policy_concentration',[c],'3x4: rows DDQN/DQN/DDPG; cols Reward fluctuation M100 std, max node share M200, action entropy M200, late reward drawdown ep>=3000; B64 vs B128 solid.')

def main():
    hc.ensure_dirs(); MAN.clear()
    recs=[]
    for fn in [fig_c1,fig_c2,fig_c3,fig_c4,fig_c5,fig_c6]:
        try:
            r=fn(); recs += (r if isinstance(r,list) else [r])
        except Exception as e:
            import traceback; traceback.print_exc(); print('FIG_FAIL',fn.__name__,type(e).__name__,e)
    hc.write_json_atomic(hc.PLOTS/'plots_manifest.json',{'time':hc.now_bjt(),'figures':MAN})
    L=['# Batch128 Figures Source Manifest — K11-A Batch Size=128 Ablation','',f'Generated: {hc.now_bjt()}','',
       'All figures: 300dpi PNG + vector PDF + source CSV + reproducible script (plots/source), white background, light gray grid, uniform font, solid lines linewidth 2.0–2.5, no secondary smoothing/interpolation; M100/M150/M200 strict backward full windows.', '',
       '| Figure | PNG | PDF | Source CSV | Script | Notes |','|---|---|---|---|---|---|']
    for m in MAN:
        L.append(f"| {m['figure']} | `{Path(m['png']).name}` | `{Path(m['pdf']).name}` | {', '.join('`'+Path(x).name+'`' for x in m['source_csv'])} | `{Path(m['source_script']).name}` | {m['notes']} |")
    hc.write_text_atomic(hc.REPORTS/'FIGURES_BATCH128_SOURCE_MANIFEST.md','\n'.join(L)+'\n')
    print(json.dumps({'ok':len(MAN)>=7,'n_figures':len(MAN),'figures':[m['figure'] for m in MAN]},ensure_ascii=False))
if __name__=='__main__': main()
