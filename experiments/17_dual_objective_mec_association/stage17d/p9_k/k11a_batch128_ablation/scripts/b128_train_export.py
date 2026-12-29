#!/usr/bin/env python3
"""Export Batch128 training full raw/window/diagnostics data, training curves and milestone/final summaries."""
from __future__ import annotations
import argparse,csv,gzip,json,math,shutil,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(HERE))
import b128_common as hc
CFG=hc.CONFIG; TASKS={t['id']:t for t in CFG['tasks']}
IDS=['ddqn_b128','dqn_b128','ddpg_b128']; LAB={'ddqn_b128':'DDQN','dqn_b128':'DQN','ddpg_b128':'DDPG'}
WINDOWS=[(1,500),(501,1000),(1001,1500),(1501,2000),(2001,2500),(2501,3000),(3001,3500),(3501,4000),(4001,4500),(4501,5000),(5001,5500),(5501,6000)]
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
    if isinstance(counts,dict):
        vals={str(i):float(counts.get(str(i),counts.get(i,0)) or 0) for i in range(10)}
        tot=sum(vals.values())
        maxshare=max(vals.values())/tot if tot>0 else None
        p=np.asarray([v for v in vals.values() if v>0],float)
        ent=float(-(p/p.sum()*np.log(p/p.sum())).sum()/math.log(10)) if tot>0 and len(p)>0 else None
    else:
        maxshare=fn(r.get('max_node_share'),fn(r.get('action_concentration_max_node_share'))); ent=None
    if ent is None: ent=fn(r.get('normalized_action_entropy'),fn(r.get('action_entropy'),fn(r.get('action_distribution_entropy'))))
    if maxshare is None: maxshare=fn(r.get('max_node_share'),fn(r.get('action_concentration_max_node_share')))
    expert=r.get('selected_expert_counts') or r.get('expert_selection_counts') or r.get('expert_selection')
    return {'reward_raw':reward,'success':succ,'T':int(T),'D':float(D),'L_task':L_task,'L_success_single':lat_succ,'C_success':cum_succ,
            'maxshare':maxshare,'entropy':ent,'selected_node_counts':counts,'selected_expert_counts':expert,
            'episode_time_sec':fn(r.get('episode_time_sec',r.get('training_time_sec')),0.0) or 0.0,
            'termination_reason':str(r.get('termination_reason') or r.get('failure_reason') or ('success' if succ else 'unknown')),
            'navigation_steps':int(fn(r.get('navigation_steps'),0) or 0),'global_step':int(fn(r.get('global_step'),0) or 0),
            'updates':int(fn(r.get('updates',r.get('update_count')),0) or 0),'learning_rate':fn(r.get('learning_rate',r.get('lr'))),
            'zero_service':bool(r.get('zero_service_task',T<=0)),'actual_batch_size':fn(r.get('actual_batch_size')),'configured_batch_size':fn(r.get('configured_batch_size',r.get('batch_size')))}
def load_rows(tid):
    p=Path(TASKS[tid]['run_dir'])/'history.jsonl'; rows=hc.read_jsonl(p); rows=[r for r in rows if r.get('episode') is not None]
    rows.sort(key=lambda r:int(r['episode']))
    return rows,p
def summarize_window(rows,a,b):
    sub=[r for r in rows if a<=int(r.get('episode',0))<=b]; n=len(sub)
    rw=[fn(r.get('episode_reward',r.get('actual_episode_reward',r.get('reward')))) for r in sub]; rw=[x for x in rw if x is not None]
    su=[1.0 if r.get('success') else 0.0 for r in sub]
    lats=[]; cums=[]; ms=[]; ents=[]; ders=[]
    for r in sub:
        d=derive_row(r); ders.append(d)
        if d['L_success_single'] is not None: lats.append(d['L_success_single'])
        if d['C_success'] is not None: cums.append(d['C_success'])
        if d['maxshare'] is not None: ms.append(d['maxshare'])
        if d['entropy'] is not None: ents.append(d['entropy'])
    sr=float(np.mean(su)) if su else float('nan'); L=float(np.mean(lats)) if lats else float('nan'); C=float(np.mean(cums)) if cums else float('nan')
    SLE=(sr*(1-0.9*L/400.0)) if (math.isfinite(L) and math.isfinite(sr)) else float('nan')
    steps=[d['global_step'] for d in ders]; upds=[d['updates'] for d in ders]
    env_steps_window=(max(steps)-min(steps)) if len(steps)>1 else 0
    upd_window=(max(upds)-min(upds)) if len(upds)>1 else (upds[0] if upds else 0)
    return {'n':n,'episode_start':a,'episode_end':b,'reward_mean':float(np.mean(rw)) if rw else float('nan'),'reward_std':float(np.std(rw,ddof=1)) if len(rw)>1 else float('nan'),
            'sr':sr,'successful_single_step_latency_ms':L,'successful_cumulative_latency_ms':C,'training_sle':SLE,
            'max_node_share_mean':float(np.mean(ms)) if ms else float('nan'),'max_node_share_max':float(np.max(ms)) if ms else float('nan'),
            'action_entropy_mean':float(np.mean(ents)) if ents else float('nan'),'n_success':int(sum(su)),
            'valid_env_steps_window':int(env_steps_window),'gradient_updates_window':int(upd_window),
            'wall_time_sec_window':float(sum(d['episode_time_sec'] for d in ders))}
def rolling_series(rows):
    n=len(rows); der=[derive_row(r) for r in rows]; ep=[int(r.get('episode')) for r in rows]
    rw=np.array([np.nan if d['reward_raw'] is None else d['reward_raw'] for d in der],float); su=np.array([1.0 if d['success'] else 0.0 for d in der])
    lat=np.array([np.nan if d['L_success_single'] is None else d['L_success_single'] for d in der],float); cum=np.array([np.nan if d['C_success'] is None else d['C_success'] for d in der],float)
    ms=np.array([np.nan if d['maxshare'] is None else d['maxshare'] for d in der],float); en=np.array([np.nan if d['entropy'] is None else d['entropy'] for d in der],float)
    out={}
    for W in (100,150,200):
        rm=[None]*n; sr=[None]*n; lm=[None]*n; cm=[None]*n; sle=[None]*n; mm=[None]*n; ee=[None]*n; rs=[None]*n
        for i in range(n-1,W-2,-1):
            a=i-W+1; b=i+1
            v=rw[a:b]; vv=v[np.isfinite(v)]
            if len(vv)==W: rm[i]=float(vv.mean()); rs[i]=float(vv.std(ddof=1)) if W>1 else 0.0
            sr[i]=float(su[a:b].mean())
            v=lat[a:b]; vv=v[np.isfinite(v)]; lm[i]=float(vv.mean()) if len(vv) else None
            v=cum[a:b]; vv=v[np.isfinite(v)]; cm[i]=float(vv.mean()) if len(vv) else None
            sle[i]=sr[i]*(1-0.9*lm[i]/400.0) if lm[i] is not None else None
            v=ms[a:b]; vv=v[np.isfinite(v)]; mm[i]=float(vv.mean()) if len(vv) else None
            v=en[a:b]; vv=v[np.isfinite(v)]; ee[i]=float(vv.mean()) if len(vv) else None
        out[W]={'reward':rm,'reward_std':rs,'sr':sr,'lat':lm,'cum':cm,'sle':sle,'maxshare':mm,'entropy':ee}
    return ep,out,der

def export_one(tid,full=False):
    rows,hp=load_rows(tid); t=TASKS[tid]; out=hc.TRAINING/tid; out.mkdir(parents=True,exist_ok=True)
    if not rows: return {'tid':tid,'rows':0}
    ep,curves,der=rolling_series(rows)
    src=Path(t['run_dir'])/'history.jsonl'
    if src.exists():
        with gzip.open(out/'history.jsonl.gz','wb') as g:
            with open(src,'rb') as f: shutil.copyfileobj(f,g)
    fields=['episode','algorithm','task_id','task_index','round','round_pos','episode_reward','success','mean_single_step_latency_ms','success_single_step_latency_ms',
            'cumulative_latency_ms','valid_service_steps','navigation_steps','termination_reason','zero_service_task','selected_node_counts','selected_mec_counts',
            'selected_expert_counts','expert_selection_counts','max_node_share','action_entropy','normalized_action_entropy','learning_rate','actor_lr','critic_lr',
            'configured_batch_size','actual_batch_size','global_step','update_count','updates','wall_time','episode_time_sec',
            'td_loss','q_loss_value','q_value','q_value_mean','q_value_max','q_value_min','target_q','target_q_value','td_error','td_error_mean_abs','epsilon',
            'gradient_norm','critic_grad_norm','actor_grad_norm','actor_loss','actor_loss_value','critic_loss','critic_loss_value','exploration_noise','exploration_rate',
            'actor_max_prob','actor_logits_std','actor_logits_range','action_concentration_max_node_share']
    cumw=0.0
    with gzip.open(out/'raw_episode_records.csv.gz','wt',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader()
        for r,d in zip(rows,der):
            cumw+=d['episode_time_sec']
            rec={'episode':r.get('episode'),'algorithm':r.get('algorithm',t['algorithm']),'task_id':r.get('task_id'),'task_index':r.get('task_index'),'round':r.get('round'),'round_pos':r.get('round_pos'),
                 'episode_reward':d['reward_raw'],'success':d['success'],'mean_single_step_latency_ms':d['L_task'],'success_single_step_latency_ms':d['L_success_single'],
                 'cumulative_latency_ms':d['D'],'valid_service_steps':d['T'],'navigation_steps':d['navigation_steps'],'termination_reason':d['termination_reason'],
                 'zero_service_task':d['zero_service'],'max_node_share':d['maxshare'],'action_entropy':d['entropy'],'normalized_action_entropy':d['entropy'],
                 'learning_rate':r.get('learning_rate',d['learning_rate']),'actor_lr':r.get('actor_lr'),'critic_lr':r.get('critic_lr'),'configured_batch_size':r.get('configured_batch_size',r.get('batch_size')),
                 'actual_batch_size':r.get('actual_batch_size'),'global_step':d['global_step'],'update_count':d['updates'],'updates':d['updates'],'wall_time':cumw,'episode_time_sec':d['episode_time_sec'],
                 'td_loss':r.get('td_loss',r.get('q_loss_value',r.get('critic_loss_value'))),'q_value':r.get('q_value'),'q_value_mean':r.get('q_value_mean'),'q_value_max':r.get('q_value_max'),'q_value_min':r.get('q_value_min'),
                 'target_q':r.get('target_q',r.get('target_q_value')),'td_error':r.get('td_error',r.get('td_error_mean_abs')),
                 'gradient_norm':r.get('gradient_norm'),'critic_grad_norm':r.get('critic_grad_norm'),'actor_grad_norm':r.get('actor_grad_norm'),
                 'actor_max_prob':r.get('actor_max_prob'),'actor_logits_std':r.get('actor_logits_std'),'action_concentration_max_node_share':r.get('action_concentration_max_node_share')}
            for k in ['selected_node_counts','selected_expert_counts','selected_mec_counts','expert_selection_counts']:
                v=r.get(k) if k in r else d.get(k)
                rec[k]=json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v
            for k in fields:
                if k not in rec: rec[k]=r.get(k)
            w.writerow(rec)
    # curves
    flds=['episode','reward_raw','reward_m100','reward_m150','reward_m200','reward_std_m100','sr_m100','sr_m150','sr_m200','successful_latency_m100','successful_latency_m200','cumulative_latency_m100','training_sle_m100','training_sle_m200','max_node_share_m200','action_entropy_m200']
    with open(out/'training_curve_source.csv','w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=flds); w.writeheader()
        for i,r in enumerate(rows):
            w.writerow({'episode':ep[i],'reward_raw':der[i]['reward_raw'],'reward_m100':curves[100]['reward'][i],'reward_m150':curves[150]['reward'][i],'reward_m200':curves[200]['reward'][i],
                        'reward_std_m100':curves[100]['reward_std'][i],'sr_m100':curves[100]['sr'][i],'sr_m150':curves[150]['sr'][i],'sr_m200':curves[200]['sr'][i],
                        'successful_latency_m100':curves[100]['lat'][i],'successful_latency_m200':curves[200]['lat'][i],'cumulative_latency_m100':curves[100]['cum'][i],
                        'training_sle_m100':curves[100]['sle'][i],'training_sle_m200':curves[200]['sle'][i],'max_node_share_m200':curves[200]['maxshare'][i],'action_entropy_m200':curves[200]['entropy'][i]})
    # windows
    wrows=[]
    for a,b in WINDOWS:
        m=summarize_window(rows,a,b); m.update({'algorithm':LAB[tid],'task_id':tid,'window':f'{a}-{b}'}); wrows.append(m)
    hc.write_csv(out/'training_window_metrics.csv',wrows,fieldnames=list(wrows[0].keys()))
    # summary: always use raw mean 5501-6000 exactly if 6000 rows
    n=len(rows); w12=summarize_window(rows,5501,6000) if n>=6000 else wrows[-1]; w1=summarize_window(rows,1,500)
    vals=[(ep[i],curves[100]['reward'][i]) for i in range(n) if curves[100]['reward'][i] is not None]
    peak=max(vals,key=lambda x:x[1]) if vals else (None,None); lastv=vals[-1][1] if vals else None
    m100_last=vals[-1] if vals else (None,None)
    # late drawdown: from ep3000 onward peak to final
    late=[(e,v) for e,v in vals if e>=3000]
    late_peak=max(late,key=lambda x:x[1]) if late else (None,None); late_final=late[-1][1] if late else None
    summary={'task_id':tid,'algorithm':LAB[tid],'task_name':t['task_name'],'n_rows':n,'episode_min':ep[0],'episode_max':ep[-1],'contiguous_1_to_n':(ep==list(range(1,n+1))),
             'first500':w1,'last500_ep5501_6000':w12,'final_training_reward_5501_6000':w12['reward_mean'] if n>=6000 else None,
             'reward_improvement_last500_minus_first500':(w12['reward_mean']-w1['reward_mean']) if n>=500 else None,
             'm100_last':m100_last,'m100_peak':peak,'m100_drawdown_from_peak':(lastv-peak[1]) if (lastv is not None and peak[1] is not None) else None,
             'late3000_peak':late_peak,'late_drawdown_from_3000_peak':(late_final-late_peak[1]) if (late_final is not None and late_peak[1] is not None) else None,
             'total_environment_steps':int(der[-1]['global_step']),'total_gradient_updates':int(der[-1]['updates']),
             'total_training_time_sec':float(sum(d['episode_time_sec'] for d in der)),
             'last500_reward_std':w12['reward_std'],'last500_sr':w12['sr'],'last500_L_success_ms':w12['successful_single_step_latency_ms'],
             'last500_C_success_ms':w12['successful_cumulative_latency_ms'],'last500_training_sle':w12['training_sle'],
             'last500_max_node_share_mean':w12['max_node_share_mean'],'last500_max_node_share_max':w12['max_node_share_max'],'last500_action_entropy_mean':w12['action_entropy_mean'],
             'overall_max_node_share_max':max([d['maxshare'] for d in der if d['maxshare'] is not None],default=None),
             'overall_action_entropy_mean':float(np.mean([d['entropy'] for d in der if d['entropy'] is not None])) if any(d['entropy'] is not None for d in der) else None,
             'windows':wrows}
    hc.write_json_atomic(out/'training_summary.json',summary)
    for fn in ['effective_config.json','run_meta.json','fresh_origin.json','training_state.json','final_buffer_audit.json','audit_ep1.json']:
        sp=Path(t['run_dir'])/fn
        if sp.exists(): shutil.copy2(sp,out/f'run_{fn}')
    # diagnostics full CSV for DDQN/DQN/DDPG specific fields
    diag_fields=['episode','reward','success','actual_batch_size','learning_rate','actor_lr','critic_lr','epsilon','q_value','q_value_mean','q_value_max','target_q','td_error','q_loss_value','critic_loss_value','actor_loss_value','actor_grad_norm','critic_grad_norm','gradient_norm','exploration_noise','actor_max_prob','actor_logits_std','max_node_share','action_entropy','selected_node_counts','selected_expert_counts']
    dpath=out/'episode_diagnostics.csv'
    hc.write_csv(dpath,[{k:(json.dumps(r.get(k),ensure_ascii=False) if isinstance(r.get(k),(dict,list)) else r.get(k)) for k in diag_fields} for r in rows],fieldnames=diag_fields)
    # checkpoints
    cps=[]
    for name in [f'stage_{e}.pt' for e in [500,1000,1500,2000,2500,3000,3500,4000,4500,5000,5500,6000]]+['last.pt']:
        p=Path(t['run_dir'])/name
        cps.append({'task_id':tid,'algorithm':LAB[tid],'checkpoint':name,'path':str(p),'exists':p.exists(),'size_bytes':p.stat().st_size if p.exists() else None,'sha256':hc.sha256_file(p) if (p.exists() and full) else None})
    hc.write_csv(out/'checkpoint_paths.csv',cps,fieldnames=list(cps[0].keys()))
    hc.write_json_atomic(out/'training_summary.json',summary)
    return {'tid':tid,'rows':n,'summary':{k:summary[k] for k in ['final_training_reward_5501_6000','last500_reward_std','last500_sr','last500_L_success_ms','last500_training_sle','last500_max_node_share_mean','last500_action_entropy_mean','total_environment_steps','total_gradient_updates']},'checkpoint_count':sum(1 for c in cps if c['exists'])}

def stage_export(ms):
    res=[]
    for tid in IDS:
        rows,_=load_rows(tid)
        if len(rows)<ms: return {'ok':False,'milestone':ms,'reason':f'{tid} rows {len(rows)}<{ms}'}
        out=hc.STAGES/f'route_c_ep{ms}'; out.mkdir(parents=True,exist_ok=True)
        sub=rows[:ms]; ep,curves,der=rolling_series(sub)
        wr=[]
        for a in range(1,ms+1,500):
            m=summarize_window(sub,a,min(a+499,ms)); m.update({'algorithm':LAB[tid],'task_id':tid,'window':f'{a}-{min(a+499,ms)}'}); wr.append(m)
        hc.write_csv(out/f'{tid}_windows_ep1_{ms}.csv',wr,fieldnames=list(wr[0].keys()))
        # curve source
        with open(out/f'{tid}_reward_m200_source.csv','w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=['episode','reward_m100','reward_m150','reward_m200']); w.writeheader()
            for i in range(len(sub)):
                w.writerow({'episode':ep[i],'reward_m100':curves[100]['reward'][i],'reward_m150':curves[150]['reward'][i],'reward_m200':curves[200]['reward'][i]})
        res.append({'task_id':tid,'milestone':ms,'n_rows':ms,'last500':summarize_window(sub,ms-499,ms),'total_env_steps':int(der[-1]['global_step']),'total_updates':int(der[-1]['updates'])})
    obj={'milestone':ms,'time':hc.now_bjt(),'results':res,'note':'training-stage partial milestone; final report must use full 6000 rows and raw mean Ep5501-6000'}
    hc.write_json_atomic(out/'stage_summary.json',obj); hc.write_json_atomic(out/'STAGE_DONE.json',obj)
    print(json.dumps({'ok':True,'milestone':ms,'stages':str(out)},ensure_ascii=False)); return obj
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--final',action='store_true'); ap.add_argument('--milestone',type=int,default=0); args=ap.parse_args()
    hc.ensure_dirs()
    if args.milestone: stage_export(args.milestone); return 0
    out=[]
    for tid in IDS: out.append(export_one(tid,full=args.final))
    hc.write_json_atomic(hc.DATA/'training_export_summary.json',{'time':hc.now_bjt(),'final':args.final,'algorithms':out})
    print(json.dumps({'ok':all(x.get('rows',0)>0 for x in out),'final':args.final,'summary':out},ensure_ascii=False,indent=2))
if __name__=='__main__': main()
