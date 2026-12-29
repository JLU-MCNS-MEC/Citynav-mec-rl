#!/usr/bin/env python3
"""Export route-B training raw/window/stage data and stage reports/plots."""
from __future__ import annotations
import argparse,csv,gzip,json,math,os,shutil,sys
from collections import Counter
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(HERE))
import ts_common as hc
TRAIN_IDS=['ppo_1500x4','sac_1500x4','td3_1500x4','ddqn_1500x4','ddpg_1500x4','dqn_1500x4']
TRAIN_BY={t['id']:t for t in hc.CONFIG['training_tasks']}
COL={'ppo_1500x4':'#1F4E79','sac_1500x4':'#2E8B57','td3_1500x4':'#D35400','ddqn_1500x4':'#6A3D9A','ddpg_1500x4':'#C2185B','dqn_1500x4':'#E6B800'}
LAB={'ppo_1500x4':'PPO','sac_1500x4':'SAC','td3_1500x4':'TD3','ddqn_1500x4':'DDQN','ddpg_1500x4':'DDPG','dqn_1500x4':'DQN'}
WINDOWS=[(1,500),(501,1000),(1001,1500),(1501,2000),(2001,2500),(2501,3000),(3001,3500),(3501,4000),(4001,4500),(4501,5000),(5001,5500),(5501,6000)]
STAGES=[(1,1500),(1501,3000),(3001,4500),(4501,6000)]
def fn(x,d=None):
    try:
        if x is None or str(x).strip() in ('','None','nan','NaN'): return d
        v=float(x); return v if math.isfinite(v) else d
    except Exception: return d
def derive_row(r):
    reward=fn(r.get('episode_reward',r.get('actual_episode_reward',r.get('reward'))))
    succ=bool(r.get('success'))
    T=fn(r.get('valid_mec_service_count',r.get('valid_service_steps',r.get('valid_service_count'))),0) or 0
    D=fn(r.get('cumulative_e2e_ms',r.get('cumulative_latency_ms',r.get('cumulative_e2e_latency_ms'))),0.0) or 0.0
    L_task=(D/T) if T>0 else None
    lat_succ=fn(r.get('success_single_step_latency_ms')) if succ else None
    if succ and lat_succ is None: lat_succ=L_task
    cum_succ=fn(r.get('success_cumulative_e2e_ms')) if succ else None
    if succ and cum_succ is None: cum_succ=(D if D>0 else None)
    counts=r.get('selected_mec_counts') or r.get('mec_node_selection_counts') or r.get('selected_node_counts')
    if isinstance(counts,str):
        try: counts=json.loads(counts)
        except Exception: counts=None
    if not counts and isinstance(r.get('action_distribution'),list) and r['action_distribution']:
        arr=np.asarray([max(0.0,float(x)) for x in r['action_distribution']]); s=arr.sum(); counts={str(i):float(arr[i]/s) for i in range(len(arr))} if s>0 else None
    if isinstance(counts,dict):
        tot=sum(float(v) for v in counts.values() if fn(v) is not None)
        maxshare=max([float(v) for v in counts.values() if fn(v) is not None],default=0.0)/tot if tot>0 else fn(r.get('max_node_share'),fn(r.get('action_concentration_max_node_share')))
        p=np.asarray([float(v) for v in counts.values() if fn(v) is not None and float(v)>0],float)
        if tot>0:
            p=p/p.sum(); ent=float(-(p*np.log(p)).sum()/math.log(10)) if len(counts)==10 and len(p)>0 else None
        else: ent=None
    else:
        maxshare=fn(r.get('max_node_share'),fn(r.get('action_concentration_max_node_share'))); ent=None
    if ent is None:
        ent=fn(r.get('normalized_action_entropy'),fn(r.get('action_entropy'),fn(r.get('action_distribution_entropy'))))
    if maxshare is None: maxshare=fn(r.get('max_node_share'),fn(r.get('action_concentration_max_node_share')))
    expert=r.get('selected_expert_counts') or r.get('expert_selection_counts') or r.get('expert_selection')
    return {'reward_raw':reward,'success':succ,'T':int(T),'D':float(D),'L_task':L_task,'L_success_single':lat_succ,'C_success':cum_succ,'maxshare':maxshare,'entropy':ent,
            'selected_node_counts':counts,'selected_expert_counts':expert,'episode_time_sec':fn(r.get('episode_time_sec',r.get('training_time_sec')),0.0) or 0.0,
            'termination_reason':str(r.get('termination_reason') or r.get('failure_reason') or ('success' if succ else 'unknown')),
            'navigation_steps':int(fn(r.get('navigation_steps'),0) or 0),'global_step':int(fn(r.get('global_step'),0) or 0),'updates':int(fn(r.get('updates',r.get('update_count')),0) or 0),
            'learning_rate':fn(r.get('learning_rate',r.get('lr'))),'zero_service':bool(r.get('zero_service_task',T<=0))}
def load_rows(tid):
    p=Path(TRAIN_BY[tid]['run_dir'])/'history.jsonl'
    rows=hc.read_jsonl(p); rows=[r for r in rows if r.get('episode') is not None]; rows.sort(key=lambda r:int(r['episode']))
    # dedupe exact duplicated episodes? keep raw; check duplicates
    return rows,p
def summarize_window(rows,a,b):
    sub=[r for r in rows if a<=int(r.get('episode',0))<=b]; n=len(sub)
    rw=[fn(r.get('episode_reward',r.get('actual_episode_reward',r.get('reward')))) for r in sub]; rw=[x for x in rw if x is not None]
    su=[1.0 if r.get('success') else 0.0 for r in sub]
    lats=[]; cums=[]; ms=[]; ents=[]
    for r in sub:
        d=derive_row(r)
        if d['L_success_single'] is not None: lats.append(d['L_success_single'])
        if d['C_success'] is not None: cums.append(d['C_success'])
        if d['maxshare'] is not None: ms.append(d['maxshare'])
        if d['entropy'] is not None: ents.append(d['entropy'])
    sr=float(np.mean(su)) if su else float('nan'); L=float(np.mean(lats)) if lats else float('nan'); C=float(np.mean(cums)) if cums else float('nan')
    SLE=(sr*(1-0.9*L/400.0)) if (math.isfinite(L) and math.isfinite(sr)) else float('nan')
    return {'n':n,'episode_start':a,'episode_end':b,'reward_mean':float(np.mean(rw)) if rw else float('nan'),'reward_std':float(np.std(rw,ddof=1)) if len(rw)>1 else float('nan'),
            'sr':sr,'successful_single_step_latency_ms':L,'successful_cumulative_latency_ms':C,'training_sle':SLE,'max_node_share_mean':float(np.mean(ms)) if ms else float('nan'),'action_entropy_mean':float(np.mean(ents)) if ents else float('nan'),'n_success':int(sum(su))}
def rolling_series(rows):
    n=len(rows); der=[derive_row(r) for r in rows]; ep=[int(r.get('episode')) for r in rows]
    rw=np.array([np.nan if d['reward_raw'] is None else d['reward_raw'] for d in der],float); su=np.array([1.0 if d['success'] else 0.0 for d in der])
    lat=np.array([np.nan if d['L_success_single'] is None else d['L_success_single'] for d in der],float); cum=np.array([np.nan if d['C_success'] is None else d['C_success'] for d in der],float)
    ms=np.array([np.nan if d['maxshare'] is None else d['maxshare'] for d in der],float); en=np.array([np.nan if d['entropy'] is None else d['entropy'] for d in der],float)
    out={}
    for W in (100,150,200):
        rm=[None]*n; sr=[None]*n; lm=[None]*n; cm=[None]*n; sle=[None]*n; mm=[None]*n; ee=[None]*n
        for i in range(n-1,W-2,-1):
            a=i-W+1; b=i+1
            v=rw[a:b]; v=v[np.isfinite(v)]
            if len(v)==W: rm[i]=float(v.mean())
            sr[i]=float(su[a:b].mean())
            v=lat[a:b]; v=v[np.isfinite(v)]; lm[i]=float(v.mean()) if len(v) else None
            v=cum[a:b]; v=v[np.isfinite(v)]; cm[i]=float(v.mean()) if len(v) else None
            sle[i]=sr[i]*(1-0.9*lm[i]/400.0) if lm[i] is not None else None
            v=ms[a:b]; v=v[np.isfinite(v)]; mm[i]=float(v.mean()) if len(v) else None
            v=en[a:b]; v=v[np.isfinite(v)]; ee[i]=float(v.mean()) if len(v) else None
        out[W]={'reward':rm,'sr':sr,'lat':lm,'cum':cm,'sle':sle,'maxshare':mm,'entropy':ee}
    return ep,out,der
def export_one(tid,full=False):
    rows,hp=load_rows(tid); t=TRAIN_BY[tid]; out=hc.TRAINING/tid; out.mkdir(parents=True,exist_ok=True)
    if not rows: return {'tid':tid,'rows':0}
    ep,curves,der=rolling_series(rows)
    # raw history compressed copy
    src=Path(t['run_dir'])/'history.jsonl'
    if src.exists():
        with open(src,'rb') as f, gzip.open(out/'history.jsonl.gz','wb') as g: shutil.copyfileobj(f,g)
    # normalized raw episode records csv.gz
    fields=['episode','algorithm','task_id','task_index','round','round_pos','episode_reward','success','valid_mec_service_count','valid_service_steps','navigation_steps','success_single_step_latency_ms','mean_single_step_latency_ms','cumulative_latency_ms','termination_reason','zero_service_task','selected_node_counts','selected_mec_counts','selected_expert_counts','expert_selection_counts','max_node_share','action_entropy','normalized_action_entropy','learning_rate','global_step','update_count','updates','wall_time','episode_time_sec']
    cumw=0.0
    with gzip.open(out/'raw_episode_records.csv.gz','wt',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader()
        for r,d in zip(rows,der):
            cumw+=d['episode_time_sec']
            w.writerow({'episode':r.get('episode'),'algorithm':r.get('algorithm',t['algorithm']),'task_id':r.get('task_id'),'task_index':r.get('task_index'),'round':r.get('round'),'round_pos':r.get('round_pos'),
              'episode_reward':d['reward_raw'],'success':d['success'],'valid_mec_service_count':d['T'],'valid_service_steps':d['T'],'navigation_steps':d['navigation_steps'],
              'success_single_step_latency_ms':d['L_success_single'],'mean_single_step_latency_ms':d['L_task'],'cumulative_latency_ms':d['D'],'termination_reason':d['termination_reason'],'zero_service_task':d['zero_service'],
              'selected_node_counts':json.dumps(d['selected_node_counts'],ensure_ascii=False) if isinstance(d['selected_node_counts'],(dict,list)) else d['selected_node_counts'],
              'selected_mec_counts':json.dumps(r.get('selected_mec_counts'),ensure_ascii=False) if isinstance(r.get('selected_mec_counts'),(dict,list)) else r.get('selected_mec_counts'),
              'selected_expert_counts':json.dumps(d['selected_expert_counts'],ensure_ascii=False) if isinstance(d['selected_expert_counts'],(dict,list)) else d['selected_expert_counts'],
              'expert_selection_counts':json.dumps(r.get('expert_selection_counts'),ensure_ascii=False) if isinstance(r.get('expert_selection_counts'),(dict,list)) else r.get('expert_selection_counts'),
              'max_node_share':d['maxshare'],'action_entropy':d['entropy'],'normalized_action_entropy':d['entropy'],'learning_rate':d['learning_rate'],'global_step':d['global_step'],
              'update_count':d['updates'],'updates':d['updates'],'wall_time':cumw,'episode_time_sec':d['episode_time_sec']})
    # curve source CSV
    with open(out/'training_curve_source.csv','w',newline='',encoding='utf-8') as f:
        flds=['episode','reward_raw','reward_m100','reward_m150','reward_m200','sr_m100','sr_m200','latency_success_m100','latency_success_m200','cumulative_success_m100','cumulative_success_m200','sle_train_m100','sle_train_m200','max_node_share','action_entropy']
        w=csv.DictWriter(f,fieldnames=flds); w.writeheader()
        for i,r in enumerate(rows):
            w.writerow({'episode':ep[i],'reward_raw':der[i]['reward_raw'],'reward_m100':curves[100]['reward'][i],'reward_m150':curves[150]['reward'][i],'reward_m200':curves[200]['reward'][i],
              'sr_m100':curves[100]['sr'][i],'sr_m200':curves[200]['sr'][i],'latency_success_m100':curves[100]['lat'][i],'latency_success_m200':curves[200]['lat'][i],
              'cumulative_success_m100':curves[100]['cum'][i],'cumulative_success_m200':curves[200]['cum'][i],'sle_train_m100':curves[100]['sle'][i],'sle_train_m200':curves[200]['sle'][i],
              'max_node_share':der[i]['maxshare'],'action_entropy':der[i]['entropy']})
    # windows
    wrows=[]
    for a,b in WINDOWS:
        m=summarize_window(rows,a,b); m.update({'algorithm':LAB[tid],'task_id':tid,'window':f'{a}-{b}'}); wrows.append(m)
    srows=[]
    for a,b in STAGES:
        m=summarize_window(rows,a,b); m.update({'algorithm':LAB[tid],'task_id':tid,'stage':f'{a}-{b}'}); srows.append(m)
    hc.write_csv(out/'training_window_metrics.csv',wrows,fieldnames=list(wrows[0].keys()))
    hc.write_csv(out/'training_stage1500_metrics.csv',srows,fieldnames=list(srows[0].keys()))
    # summary
    n=len(rows)
    def mval(W,key,i): return curves[W][key][i]
    def last_valid(W,key):
        for i in range(n-1,-1,-1):
            if curves[W][key][i] is not None: return ep[i],curves[W][key][i]
        return None,None
    w12=wrows[-1]; w1=wrows[0]; w45=[x for x in wrows if x['window']=='4501-5000'][0]
    # peak/drawdown for M100 reward
    vals=[(ep[i],curves[100]['reward'][i]) for i in range(n) if curves[100]['reward'][i] is not None]
    peak=max(vals,key=lambda x:x[1]) if vals else (None,None); lastv=vals[-1][1] if vals else None
    summary={'task_id':tid,'algorithm':LAB[tid],'task_name':t['task_name'],'rows':n,'episode_min':ep[0],'episode_max':ep[-1],'duplicates':len(rows)-len({int(r['episode']) for r in rows}),
             'final_training_reward_5501_6000':w12['reward_mean'] if n>=6000 else None,'window_5501_6000':w12,'first500':w1,'last500_5501_6000':w12,'window_4501_5000':w45,
             'm100_last':last_valid(100,'reward'),'m150_last':last_valid(150,'reward'),'m200_last':last_valid(200,'reward'),
             'm100_peak':peak,'m100_final':lastv,'drawdown_from_peak':(lastv-peak[1]) if (lastv is not None and peak[1] is not None) else None,
             'm100_mean_std_last500':None,'total_environment_steps':int(der[-1]['global_step']),'total_updates':int(der[-1]['updates']),
             'total_training_time_sec':float(sum(d['episode_time_sec'] for d in der)),'final_m100_std_last500':float(np.nanstd([curves[100]['reward'][i] for i in range(max(0,n-500),n) if curves[100]['reward'][i] is not None],ddof=1)) if n>=100 else None}
    hc.write_json_atomic(out/'training_summary.json',summary)
    # runtime config copies
    for fn in ['effective_config.json','run_meta.json','fresh_origin.json','training_summary.json','final_buffer_audit.json']:
        sp=Path(t['run_dir'])/fn
        if sp.exists(): shutil.copy2(sp,out/f'run_{fn}')
    # checkpoint list
    cps=[]
    for p in sorted(Path(t['run_dir']).glob('stage_*.pt')):
        try: epc=int(p.name.split('_')[1].split('.')[0])
        except Exception: epc=None
        rec={'task_id':tid,'algorithm':LAB[tid],'episode':epc,'path':str(p),'size_bytes':p.stat().st_size}
        if full: rec['sha256']=hc.sha256_file(p)
        cps.append(rec)
    hc.write_csv(out/'checkpoint_paths.csv',cps,fieldnames=['task_id','algorithm','episode','path','size_bytes']+(['sha256'] if full else []))
    return summary

def stage_export(ms):
    hc.ensure_dirs(); outdir=hc.STAGES/f'route_b_ep{ms}'; outdir.mkdir(parents=True,exist_ok=True)
    rows_out=[]; all_ok=True
    for tid in TRAIN_IDS:
        rows,_=load_rows(tid); pref=[r for r in rows if int(r.get('episode',0))<=ms]
        if len(pref)<ms: all_ok=False; continue
        # compute window stats up to ms
        wrows=[]
        for a,b in WINDOWS:
            if b>ms: continue
            m=summarize_window(pref,a,b); m.update({'algorithm':LAB[tid],'task_id':tid,'window':f'{a}-{b}'}); wrows.append(m)
        for a,b in STAGES:
            if b>ms: continue
            m=summarize_window(pref,a,b); m.update({'algorithm':LAB[tid],'task_id':tid,'stage':f'{a}-{b}'}); wrows.append(m)
        last=summarize_window(pref,ms-499,ms)
        rows_out.append({'algorithm':LAB[tid],'task_id':tid,'task_name':TRAIN_BY[tid]['task_name'],'milestone':ms,'prefix_episodes':len(pref),'last500_reward_mean':last['reward_mean'],'last500_reward_std':last['reward_std'],'last500_sr':last['sr'],'last500_latency_ms':last['successful_single_step_latency_ms'],'last500_sle':last['training_sle'],'last500_max_node_share':last['max_node_share_mean'],'last500_action_entropy':last['action_entropy_mean']})
    if not all_ok:
        print(json.dumps({'ok':False,'milestone':ms,'reason':'not all six algorithms reached prefix'})); return 1
    hc.write_csv(outdir/'training_stage_metrics.csv',rows_out,fieldnames=list(rows_out[0].keys()))
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,3,figsize=(18,5.4),sharey=True)
        for tid in TRAIN_IDS:
            rows,_=load_rows(tid); pref=[r for r in rows if int(r.get('episode',0))<=ms]; ep,curves,der=rolling_series(pref)
            for ax,W in zip(axes,(100,150,200)):
                xs=[ep[i] for i,v in enumerate(curves[W]['reward']) if v is not None]; ys=[v for v in curves[W]['reward'] if v is not None]
                ax.plot(xs,ys,color=COL[tid],linestyle='-',linewidth=2.2,label=LAB[tid])
        for ax,W in zip(axes,(100,150,200)):
            ax.set_xlim(0,6000); ax.set_ylim(0.5,0.8); ax.set_title(f'Reward M{W} (prefix Ep1–{ms})'); ax.set_xlabel('Episode'); ax.set_ylabel('Reward'); ax.grid(True,color='#dddddd',linewidth=0.6); ax.legend(loc='best',frameon=False)
        fig.suptitle(f'Route B 1500×4 training stage Ep{ms}: Reward M100/M150/M200 (x 0–6000, y 0.5–0.8; data up to Ep{ms})',y=1.02); fig.tight_layout()
        fig.savefig(outdir/f'route_b_ep{ms}_reward_curves.png',dpi=300); fig.savefig(outdir/f'route_b_ep{ms}_reward_curves.pdf'); plt.close(fig)
    except Exception as e: print('stage plot warn',e)
    L=[f'# Route B 1500×4 Stage Training Report — Ep1–{ms}','',f'- Generated: {hc.now_bjt()}','- All six algorithms reached prefix length at least '+str(ms)+'; same task mapping/orders used.',
       '- Training reward curves: M100/M150/M200 strict backward windows, raw episode_reward, x0–6000, y0.5–0.8, solid lines, fixed colors.','',
       '| Algorithm | Episode prefix | Last500 Reward mean | Last500 Reward std | Last500 SR | Last500 L_success(ms) | Last500 Training SLE | Last500 maxshare | Last500 entropy |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows_out:
        L.append(f"| {r['algorithm']} | {r['prefix_episodes']} | {r['last500_reward_mean']:.6f} | {r['last500_reward_std']:.6f} | {r['last500_sr']*100:.2f}% | {r['last500_latency_ms']:.3f} | {r['last500_sle']:.6f} | {r['last500_max_node_share']:.4f} | {r['last500_action_entropy']:.4f} |")
    L+=['','Files: `training_stage_metrics.csv`, `route_b_ep{ms}_reward_curves.png/pdf`.','']
    (outdir/'ROUTE_B_STAGE_REPORT.md').write_text('\n'.join(L),encoding='utf-8')
    hc.write_json_atomic(outdir/'STAGE_DONE.json',{'time':hc.now_bjt(),'milestone':ms,'rows':rows_out})
    print(json.dumps({'ok':True,'milestone':ms,'algorithms':len(rows_out)})); return 0
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--milestone',type=int); ap.add_argument('--task'); ap.add_argument('--all',action='store_true'); ap.add_argument('--final',action='store_true'); args=ap.parse_args()
    hc.ensure_dirs()
    if args.milestone: return stage_export(args.milestone)
    if args.task:
        r=export_one(args.task,full=args.final); print(json.dumps({'ok':True,'task':args.task,'rows':r.get('rows'),'final_reward':r.get('final_training_reward_5501_6000')},ensure_ascii=False)); return 0
    if args.all or args.final:
        done=True; rows=[]
        for tid in TRAIN_IDS:
            r=export_one(tid,full=args.final); rows.append(r)
            if r.get('rows',0)<6000 and args.final: done=False
        hc.write_json_atomic(hc.DATA/'route_b_training_export_summary.json',{'time':hc.now_bjt(),'tasks':rows,'full':bool(args.final)})
        print(json.dumps({'ok':done,'n':len(rows)})); return 0 if done else 1
    ap.print_help(); return 1
if __name__=='__main__': sys.exit(main())
