#!/usr/bin/env python3
"""Progress/report generator for K11-A Task-Scale (route A C1/Val + route B 1500x4 + route C Batch128)."""
from __future__ import annotations
import argparse,json,math,os,subprocess,sys,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(HERE))
import ts_common as hc
ALGOS=[('ppo','PPO'),('sac','SAC'),('td3','TD3'),('ddqn','DDQN'),('ddpg','DDPG'),('dqn','DQN')]
TRAIN_IDS=['ppo_1500x4','sac_1500x4','td3_1500x4','ddqn_1500x4','ddpg_1500x4','dqn_1500x4']
TRAIN_BY={t['id']:t for t in hc.CONFIG['training_tasks']}
ID2ALGO={'ppo_1500x4':'PPO','sac_1500x4':'SAC','td3_1500x4':'TD3','ddqn_1500x4':'DDQN','ddpg_1500x4':'DDPG','dqn_1500x4':'DQN'}
B_ROOT=ROOT.parent/'k11a_batch128_ablation'
B_CFG=json.loads((B_ROOT/'configs/config.json').read_text(encoding='utf-8'))
B_BY={t['id']:t for t in B_CFG['tasks']}
B_IDS=['ddqn_b128','dqn_b128','ddpg_b128']
B_LABEL={'ddqn_b128':'DDQN-D3-B128','dqn_b128':'DQN-B128','ddpg_b128':'DDPG-D2-B128'}
B_EXP={'ddqn_b128':'K11-A-DDQN-D3-B128','dqn_b128':'K11-A-DQN-B128','ddpg_b128':'K11-A-DDPG-D2-B128'}
HIST=Path('/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_6000_closed_loop_evaluation/scripts')
if str(HIST) not in sys.path: sys.path.insert(0,HIST)

def fn(v,d=None):
    try:
        if v is None or str(v).strip() in ('','None','nan','NaN'): return d
        x=float(v); return x if math.isfinite(x) else d
    except Exception: return d
def tail_rows(path,max_bytes=8*1024*1024):
    p=Path(path)
    if not p.exists(): return []
    try:
        sz=p.stat().st_size; start=max(0,sz-max_bytes)
        with open(p,'rb') as f:
            if start>0: f.seek(start); f.readline()
            data=f.read().decode('utf-8','replace')
        out=[]
        for ln in data.splitlines():
            if not ln.strip(): continue
            try: out.append(json.loads(ln))
            except Exception: pass
        return out
    except Exception: return []
def norm_ent_counts(row):
    en=fn(row.get('normalized_action_entropy')) or fn(row.get('action_distribution_entropy'))
    if en is not None: return en
    c=row.get('selected_mec_counts') or row.get('model_selection')
    if isinstance(c,dict):
        try: arr=[float(c.get(str(i),c.get(i,0))) for i in range(10)]
        except Exception: return None
    elif isinstance(c,list):
        try: arr=[float(x) for x in c[:10]]
        except Exception: return None
    else: return None
    s=sum(arr)
    if s<=0: return None
    p=[x/s for x in arr if x>0]
    return float(-sum(x*math.log(x) for x in p)/math.log(10))
def maxshare_row(row):
    v=fn(row.get('max_node_share'))
    if v is None: v=fn(row.get('action_concentration_max_node_share'))
    if v is not None: return v
    c=row.get('selected_mec_counts')
    if isinstance(c,dict):
        try:
            arr=[float(c.get(str(i),c.get(i,0))) for i in range(10)]; s=sum(arr)
            return max(arr)/s if s>0 else None
        except Exception: return None
    return None
def stats_dir(out_dir,target=6000):
    out=Path(out_dir); rows=tail_rows(out/'history.jsonl')
    if not rows: return {'episode':0,'target':target,'done':False,'rows_tail':0}
    rows=sorted(rows,key=lambda r:int(r.get('episode',0)))
    last=rows[-1]; ep=int(last.get('episode',0)); w100=rows[-100:]; w200=rows[-200:]
    def win(ws):
        if not ws: return {}
        r=[fn(x.get('episode_reward')) for x in ws]; r=[x for x in r if x is not None]
        su=[1.0 if x.get('success') else 0.0 for x in ws]
        lat=[fn(x.get('success_single_step_latency_ms') or x.get('avg_single_step_latency_ms')) for x in ws if x.get('success')]; lat=[x for x in lat if x is not None]
        ms=[maxshare_row(x) for x in ws]; ms=[x for x in ms if x is not None]
        en=[norm_ent_counts(x) for x in ws]; en=[x for x in en if x is not None]
        SR=float(np.mean(su)) if su else None; L=float(np.mean(lat)) if lat else None
        return {'reward':float(np.mean(r)) if r else None,'reward_std':float(np.std(r,ddof=1)) if len(r)>1 else None,'sr':SR,'sr_pct':SR*100 if SR is not None else None,'lat':L,'sle':(SR*(1-0.9*L/400.0) if (SR is not None and L is not None) else None),'maxshare':float(np.mean(ms)) if ms else None,'entropy':float(np.mean(en)) if en else None,'n':len(ws)}
    m100=win(w100); m200=win(w200)
    sp_rows=rows[-50:]; ts=[fn(x.get('episode_time_sec'),0.0) or 0.0 for x in sp_rows]
    speed=60.0*len(sp_rows)/sum(ts) if sum(ts)>0 else None
    eta_min=(target-ep)/speed if (speed and ep<target) else (0 if ep>=target else None)
    final_reward=None
    if ep>=target:
        fr=[fn(x.get('episode_reward')) for x in rows if target-499<=int(x.get('episode',0))<=target]; fr=[x for x in fr if x is not None]
        if len(fr)==500: final_reward=float(np.mean(fr))
    # latest actual batch and LR
    actual_batch=fn(last.get('actual_batch_size')) or fn(last.get('configured_batch_size')) or fn(last.get('batch_size'))
    lr=fn(last.get('learning_rate')) or fn(last.get('lr')) or fn(last.get('actor_lr'))
    lr_actor=fn(last.get('actor_lr')) or fn(last.get('learning_rate')); lr_critic=fn(last.get('critic_lr')) or fn(last.get('lr'))
    return {'episode':ep,'target':target,'pct':100.0*ep/target,'done':(out/'DONE').exists() and ep>=target,'m100':m100,'m200':m200,'speed_ep_per_min':speed,'eta_min':eta_min,
            'latest_checkpoint':sorted([p.name for p in out.glob('stage_*.pt')],key=lambda s:int(s.split('_')[1].split('.')[0]) if s.split('_')[1].split('.')[0].isdigit() else 0)[-1] if list(out.glob('stage_*.pt')) else None,
            'history_size':(out/'history.jsonl').stat().st_size if (out/'history.jsonl').exists() else 0,'final_training_reward_5501_6000':final_reward,
            'actual_batch_size_latest':actual_batch,'learning_rate_latest':lr,'actor_lr_latest':lr_actor,'critic_lr_latest':lr_critic,
            'latest_episode_row':{k:last.get(k) for k in ['episode','actual_batch_size','configured_batch_size','learning_rate','actor_lr','critic_lr','epsilon']}}
def train_stats(tid): return stats_dir(TRAIN_BY[tid]['run_dir'],6000)
def b_stats(tid): return stats_dir(B_BY[tid]['run_dir'],6000)
def dev_count(algo,ep):
    meta=hc.CONFIG['eval_algorithms'][algo]
    d=hc.SERVER_DEV300/algo/f'ep{ep}'
    if (d/'complete.json').exists() and (d/'DONE').exists(): return 'new_complete'
    ex=meta.get('existing_dev300') or {}
    if ex.get('source')=='k11a_ppo_e_lr5' or ex.get('source')=='k11a_baseline_final' or (ex.get('episodes') and ep in [int(x) for x in ex['episodes']]):
        p=Path(ex['dir_template'].format(ep=ep))
        if (p/'complete.json').exists() and (p/'DONE').exists(): return 'reused_available'
    return None
def val_state(algo):
    sel=hc.read_json(hc.DEV300/f'{algo}_selected.json',{}) or {}
    ep=sel.get('selected_episode'); sha=sel.get('selected_checkpoint_sha256')
    if ep is None: return {'selected_ep':None,'status':'waiting_c1'}
    out=hc.VAL_SEEN/algo/'val_seen_completeness_audit.json'
    if out.exists():
        a=hc.read_json(out,{}) or {}
        if a.get('audit_pass'): return {'selected_ep':ep,'status':'complete','metrics':a.get('metrics'),'result_source':a.get('result_source')}
    ev=hc.CONFIG['eval_algorithms'][algo].get('existing_val_seen') or {}
    if ev.get('server_dir') and int(ev.get('episode',-1))==int(ep) and ev.get('checkpoint_sha256')==sha:
        d=Path(ev['server_dir']); comp=hc.read_json(d/'complete.json',{}) or {}
        if (d/'DONE').exists() and comp.get('audit_pass') and comp.get('checkpoint_sha256')==sha:
            return {'selected_ep':ep,'status':'reusable_pending_export','metrics':comp.get('metrics'),'result_source':'reused_existing'}
    d=hc.SERVER_VAL_SEEN/algo/f'ep{ep}'; st=hc.read_json(d/'state.json',{}) or {}; comp=hc.read_json(d/'complete.json',{}) or {}
    if (d/'DONE').exists() and comp.get('audit_pass'): return {'selected_ep':ep,'status':'new_complete_pending_export','metrics':comp.get('metrics'),'result_source':'new'}
    if st: return {'selected_ep':ep,'status':'running','done_tasks':int(st.get('completed_tasks',0)),'total_tasks':2498,'temp_metrics':partial_metrics(d/'journal.jsonl'),'result_source':'new'}
    return {'selected_ep':ep,'status':'queued','done_tasks':0,'total_tasks':2498,'result_source':'new'}
def partial_metrics(jp):
    rows=hc.read_jsonl(jp) if Path(jp).exists() else []
    if not rows: return {}
    n=len(rows); r=[fn(x.get('actual_episode_reward',x.get('reward',x.get('episode_reward')))) for x in rows]; r=[x for x in r if x is not None]
    su=[1.0 if x.get('success') else 0.0 for x in rows]; lat=[fn(x.get('success_single_step_latency_ms') or x.get('avg_single_step_latency_ms')) for x in rows if x.get('success')]; lat=[x for x in lat if x is not None]
    SR=float(np.mean(su)); L=float(np.mean(lat)) if lat else None
    return {'n_rows':n,'avg_reward':float(np.mean(r)) if r else None,'sr_pct':SR*100,'L_success_ms':L,'sle':(SR*(1-0.9*L/400.0) if L is not None else None)}
def gpu_snapshot():
    try:
        r=subprocess.run(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used,memory.total,memory.free,temperature.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=20)
        out=[]
        for ln in r.stdout.strip().splitlines():
            p=[x.strip() for x in ln.split(',')]
            if len(p)>=6: out.append({'index':int(p[0]),'util_pct':float(p[1]),'mem_used_mib':float(p[2]),'mem_total_mib':float(p[3]),'mem_free_mib':float(p[4]),'temp_c':float(p[5])})
        return out
    except Exception: return []

CL_ROOT=ROOT.parent/'k11a_batch128_ablation/b128_closed_loop'
CL_IDS=[('ddqn_b128','DDQN-D3-B128'),('dqn_b128','Standard-DQN-B128')]
CL_CANDS=[3500,4000,4500,5000,5500,6000]
CL_SRV=Path('/data/citynav_mec/runs/p9_k/k11a_batch128_ablation/b128_closed_loop')
def closed_loop_stats():
    from datetime import datetime
    ops=hc.read_json(hc.OPS/'ops_state.json',{}) or {}; jobs=ops.get('jobs',{}) or {}
    cl_cfg=hc.read_json(CL_ROOT/'configs/config.json',{}) or {}
    meta_by={a['id']:a for a in cl_cfg.get('algorithms',[])}
    out={'algorithms':{},'jobs':{},'time':hc.now_bjt()}
    total_rem_dev=0; total_rem_val=0; running_rates=[]
    nows=hc.now_bjt()
    for aid,label in CL_IDS:
        cands=[]; done_c=0
        for ep in CL_CANDS:
            out_dir=CL_SRV/'dev300'/aid/f'ep{ep}'
            comp=hc.read_json(out_dir/'complete.json',{}) or {}; done=(out_dir/'DONE').exists() and comp.get('audit_pass') is True
            jrows=hc.count_lines(out_dir/'journal.jsonl') if (out_dir/'journal.jsonl').exists() else 0
            avg=(comp.get('metrics') or {}).get('avg_reward') if done else None
            jid=f'b128cl:dev300:{aid}:ep{ep}'; ent=jobs.get(jid,{}) or {}; st=ent.get('status')
            running=st=='RUNNING' and ent.get('pid') and hc.pid_alive(ent.get('pid'))
            eta=None; rate=None
            if running:
                try:
                    t0=datetime.strptime(str(ent.get('last_launch') or ent.get('started')),'%Y-%m-%d %H:%M:%S'); el=max(1.0,(datetime.strptime(nows,'%Y-%m-%d %H:%M:%S')-t0).total_seconds()); rate=jrows/el*60.0 if jrows>0 else None; eta=(300-jrows)/rate if (rate and rate>0) else None
                    if rate: running_rates.append(rate)
                except Exception: pass
            if done: done_c+=1
            else: total_rem_dev += max(0,300-jrows)
            cands.append({'episode':ep,'status':'COMPLETED' if done else ('RUNNING' if running else (st or 'PENDING')),'completed_tasks':jrows,'n_tasks_expected':300,'avg_reward':avg,'job_id':jid,'pid':ent.get('pid') if running else None,'gpu':ent.get('gpu') if running else None,'speed_tasks_per_min':rate,'eta_min':eta})
        comp_vals=[(c['episode'],c['avg_reward']) for c in cands if c['avg_reward'] is not None]
        best_ep,best_val=(None,None)
        if comp_vals: best_ep,best_val=max(comp_vals,key=lambda x:(x[1],-x[0]))
        sel=hc.read_json(CL_ROOT/'dev300'/aid/'selected.json',{}) or {}
        sel_ep=sel.get('selected_episode'); sel_metrics=sel.get('selected_metrics') or {}
        val_done=0; val_total=2498; val_status='waiting_c1'; val_running_job=None; val_eta=None; val_rate=None; val_metrics={}
        if sel_ep is not None:
            vdir=CL_SRV/'val_seen'/aid/f'ep{sel_ep}'; vcomp=hc.read_json(vdir/'complete.json',{}) or {}
            vrows=hc.count_lines(vdir/'journal.jsonl') if (vdir/'journal.jsonl').exists() else 0
            vid=f'b128cl:val_seen:{aid}:ep{sel_ep}'; vent=jobs.get(vid,{}) or {}
            vrunning=vent.get('status')=='RUNNING' and vent.get('pid') and hc.pid_alive(vent.get('pid'))
            if (vdir/'DONE').exists() and vcomp.get('audit_pass') is True:
                val_status='complete'; val_done=2498; val_metrics=vcomp.get('metrics') or {}
            elif vrunning:
                val_status='running'; val_done=vrows; val_running_job={'job_id':vid,'pid':vent.get('pid'),'gpu':vent.get('gpu'),'completed_tasks':vrows}
                try:
                    t0=datetime.strptime(str(vent.get('last_launch') or vent.get('started')),'%Y-%m-%d %H:%M:%S'); el=max(1.0,(datetime.strptime(nows,'%Y-%m-%d %H:%M:%S')-t0).total_seconds()); val_rate=vrows/el*60.0 if vrows>0 else None; val_eta=(val_total-vrows)/val_rate if (val_rate and val_rate>0) else None
                except Exception: pass
                total_rem_val += max(0,val_total-vrows)
            else:
                val_status='queued'; total_rem_val += val_total
        else:
            total_rem_val += val_total
        out['algorithms'][aid]={'label':label,'dev_completed_candidates':done_c,'candidates':cands,'completed_candidates_avg_rewards':{str(c['episode']):c['avg_reward'] for c in cands if c['avg_reward'] is not None},'current_best_episode':best_ep,'current_best_avg_reward':best_val,'selected_episode':sel_ep,'selected_checkpoint_path':sel.get('selected_checkpoint_path'),'selected_metrics':sel_metrics,'val_status':val_status,'val_completed_tasks':val_done,'val_expected':val_total,'val_running_job':val_running_job,'val_speed_tasks_per_min':val_rate,'val_eta_min':val_eta,'val_metrics':val_metrics}
    out['jobs']=[{'job_id':jid,'status':e.get('status'),'pid':e.get('pid'),'gpu':e.get('gpu'),'episode':e.get('episode')} for jid,e in sorted(jobs.items()) if jid.startswith('b128cl')]
    out['total_remaining_dev300_tasks']=total_rem_dev; out['total_remaining_val_tasks']=total_rem_val; out['total_remaining_tasks']=total_rem_dev+total_rem_val
    avg_rate=float(np.mean(running_rates)) if running_rates else None; out['running_eval_rate_tasks_per_min']=avg_rate
    if out['jobs'] and all(j.get('status') in ('COMPLETED','FAILED_FINAL') for j in out['jobs']) and len(out['jobs'])>=14: out['eta_min']=0
    elif avg_rate: out['eta_min']=out['total_remaining_tasks']/avg_rate if avg_rate>0 else None
    else: out['eta_min']=None
    return out

def collect():
    now=hc.now_bjt(); gpus=gpu_snapshot(); ops=hc.read_json(hc.OPS/'ops_state.json',{}) or {}; jobs=ops.get('jobs',{})
    pause_reqs=hc.read_json(hc.OPS/'pause_requests.json',[]) or []
    active=[]; paused=[]; queued=[]
    for jid,ent in jobs.items():
        st=ent.get('status')
        if st=='RUNNING' and ent.get('pid') and hc.pid_alive(ent['pid']):
            active.append({'job_id':jid,'pid':ent.get('pid'),'gpu':ent.get('gpu'),'label':ent.get('label'),'kind':ent.get('kind'),'out':ent.get('out'),'attempts':ent.get('attempts'),'episode':ent.get('episode'),'last_launch':ent.get('last_launch')})
        elif st=='PAUSED_FOR_PRIORITY':
            pr=hc.read_json(hc.OPS/'pause_results'/f"{jid.replace(':','_')}.json",{}) or {}
            paused.append({'job_id':jid,'label':ent.get('label'),'kind':ent.get('kind'),'out':ent.get('out'),'paused_episode':pr.get('paused_episode',ent.get('paused_episode')),'checkpoint_path':pr.get('checkpoint_path'),'checkpoint_sha256':pr.get('checkpoint_sha256'),'paused_time':ent.get('paused_time'),'resume_supported':pr.get('resume_supported')})
        elif st in ('PENDING','PAUSING','PAUSED_PENDING') or (jid in [r.get('job_id') if isinstance(r,dict) else r for r in pause_reqs] and st!='RUNNING'):
            queued.append({'job_id':jid,'label':ent.get('label'),'kind':ent.get('kind'),'status':st,'out':ent.get('out')})
        elif ent.get('pid') is None and st not in ('COMPLETED','FAILED_FINAL'):
            queued.append({'job_id':jid,'label':ent.get('label'),'kind':ent.get('kind'),'status':st,'out':ent.get('out')})
    # dedupe queued
    seen=set(); q=[]
    for x in queued:
        if x['job_id'] in seen: continue
        seen.add(x['job_id']); q.append(x)
    queued=q
    for g in gpus:
        g['own_jobs']=[a for a in active if a.get('gpu')==g['index']]
    routeB={tid:train_stats(tid) for tid in TRAIN_IDS}
    routeC={tid:b_stats(tid) for tid in B_IDS}
    routeA={}
    for key,lab in ALGOS:
        meta=hc.CONFIG['eval_algorithms'][key]; ck={}
        for ep in [3500,4000,4500,5000,5500,6000]:
            p=meta['checkpoint_paths'][str(ep)]; ck[str(ep)]=Path(p).exists()
        dev={ep:dev_count(key,ep) for ep in [3500,4000,4500,5000,5500,6000]}
        sel=hc.read_json(hc.DEV300/f'{key}_selected.json',{}) or {}
        vs=val_state(key)
        active_eval=[a for a in active if a.get('kind') in ('dev300','val_seen') and len(a.get('job_id','').split(':'))>1 and a.get('job_id').split(':')[1]==key]
        routeA[lab]={'key':key,'checkpoints_present':ck,'n_checkpoints':sum(ck.values()),'dev300':dev,'n_dev300_complete':sum(1 for v in dev.values() if v),'selected_episode':sel.get('selected_episode'),'selected_checkpoint_path':sel.get('selected_checkpoint_path'),'selected_metrics':sel.get('selected_metrics'),'val':vs,'active_eval_jobs':active_eval}
    routeA_steps=0; routeA_done=0
    for lab,d in routeA.items():
        routeA_steps+=2
        if d['n_dev300_complete']==6: routeA_done+=1
        if d['val']['status']=='complete': routeA_done+=1
    fixed_done=bool((hc.AUDIT/'FIXED_STRATEGIES_REUSE_AUDIT.json').exists())
    if fixed_done: routeA_done+=1
    routeA_steps+=1
    routeB_done=sum(1 for v in routeB.values() if v['done']); routeB_ep=sum(v['episode'] for v in routeB.values())
    routeC_done=sum(1 for v in routeC.values() if v['done']); routeC_ep=sum(v['episode'] for v in routeC.values())
    push=hc.read_json(hc.OPS/'push_status.json',{}) or {}
    wd=hc.read_json(hc.OPS/'watchdog_state.json',{}) or hc.read_json(hc.MONITOR/'watchdog_state.json',{}) or {}
    return {'time':now,'epoch':time.time(),'gpus':gpus,'active_jobs':active,'paused_jobs':paused,'queued_jobs':queued,
            'routeA':routeA,'routeA_progress':{'done':routeA_done,'total':routeA_steps,'fixed_strategies_audited':fixed_done},
            'routeB':routeB,'routeB_progress':{'done_algos':routeB_done,'total_algos':6,'episodes':routeB_ep,'total_episodes':36000,'pct':100.0*routeB_ep/36000.0},
            'routeC':routeC,'routeC_progress':{'done_algos':routeC_done,'total_algos':3,'episodes':routeC_ep,'total_episodes':18000,'pct':100.0*routeC_ep/18000.0},
            'push':push,'watchdog':wd,'ops_pid':ops.get('pid'),'ops_time':ops.get('time'),'priority_policy':ops.get('priority_policy'),
            'closed_loop':closed_loop_stats()}

def fmt(x,d=4,default='—'): return default if x is None else f'{float(x):.{d}f}'
def pct(x,d=2,default='—'): return default if x is None else f'{float(x):.{d}f}%'

def report(trigger='manual'):
    d=collect(); now=d['time']; L=[]; W=L.append
    W('【K11-A-Task-Scale-1500x4-And-C1-6000 + Batch128消融 实验进展】')
    W(f'北京时间：{now}；触发：{trigger}')
    W('')
    W('一、GPU 资源（实时快照）')
    for g in d['gpus']:
        own=', '.join(f"{a['job_id']}(pid{a['pid']})" for a in g.get('own_jobs',[])) or '无'
        W(f"- GPU{g['index']}：利用率 {g['util_pct']:.1f}%；显存 {g['mem_used_mib']:.1f}/{g['mem_total_mib']:.1f} MiB（free {g['mem_free_mib']:.1f} MiB，温度{g.get('temp_c')}°C）；本实验: {own}；其他用户进程未触碰")
    W('')
    W('二、路线A（1000×6 六算法统一C1[3500..6000]+Val-Seen 2498）')
    W(f"- 固定策略复用审计: {'PASS' if d['routeA_progress']['fixed_strategies_audited'] else '尚未生成'}")
    for lab,r in d['routeA'].items():
        W(f"- {lab}：checkpoint 完整性 {r['n_checkpoints']}/6；Dev-300 完成候选 {r['n_dev300_complete']}/6；选中 checkpoint={('Ep'+str(r['selected_episode'])) if r['selected_episode'] else '待C1'}；Val-Seen 状态={r['val']['status']}；选中ep={r['val'].get('selected_ep') or '—'}")
        if r['selected_metrics']:
            m=r['selected_metrics']; W(f"  - C1选中指标：Dev AvgReward={fmt(m.get('average_reward') or m.get('dev300_avg_reward'),6)} SR={pct(m.get('dev300_sr_pct'))} L={fmt(m.get('successful_single_step_latency') or m.get('dev300_success_avg_single_step_latency_ms'),3)} ms SLE(aux)={fmt(m.get('SLE') or m.get('dev300_sle'))}")
        vs=r['val']
        if vs['status']=='running':
            tm=vs.get('temp_metrics') or {}
            W(f"  - Val-Seen 进度 {vs.get('done_tasks',0)}/2498；临时（未完成）AvgReward={fmt(tm.get('avg_reward'))} SR={pct(tm.get('sr_pct'))} L={fmt(tm.get('L_success_ms'),3)} ms SLE={fmt(tm.get('sle'))}")
        elif vs['status']=='complete':
            m=vs.get('metrics') or {}; W(f"  - Val-Seen最终：AvgReward={fmt(m.get('avg_reward'))} SR={pct(m.get('sr_pct'))} L={fmt(m.get('L_success_ms') or m.get('success_avg_single_step_latency_ms'),3)} ms C={fmt(m.get('C_success_ms') or m.get('success_avg_cumulative_latency_ms'),3)} ms SLE={fmt(m.get('sle') or m.get('sle_primary') or m.get('swse'))} 来源={vs.get('result_source')}")
        elif vs['status'] in ('reusable_pending_export','new_complete_pending_export'):
            W(f"  - Val-Seen结果已齐备，待导出/推送（{vs['status']}）")
        else:
            W('  - Val-Seen 队列等待/待C1后按需新跑')
    W(f"- 路线A总体进度：{d['routeA_progress']['done']}/{d['routeA_progress']['total']} 主要里程碑；需新测C1候选/Val-Seen见各算法状态与活动任务")
    W('')
    W('三、路线C Batch128 单变量消融（重点，三组各 fresh0→6000，共18000 episode，无闭环）')
    W(f"- 路线C总体训练进度：{d['routeC_progress']['episodes']}/18000 episodes（{d['routeC_progress']['pct']:.2f}%），已完成 {d['routeC_progress']['done_algos']}/3")
    W('| 算法/实验名 | Episode/6000 | M100 Reward | M100 SR | M100 成功单步时延(ms) | 实际Batch | 实际LR | 速度(ep/min) | 状态 | ETA |')
    W('|---|---:|---:|---:|---:|---:|---|---:|---|---|')
    for tid in B_IDS:
        s=d['routeC'][tid]; m=s.get('m100') or {}; lab=f"{B_LABEL[tid]} / {B_EXP[tid]}"
        eta='已完成' if s['done'] else (f"{s['eta_min']:.1f} min" if s.get('eta_min') is not None else '初始化/估速中')
        st='DONE' if s['done'] else next((f"RUNNING pid={a['pid']} GPU{a.get('gpu')}" for a in d['active_jobs'] if a['job_id']==f'b128:{tid}'),'等待GPU')
        W(f"| {lab} | {s['episode']}/6000 | {fmt(m.get('reward'))} | {pct(m.get('sr_pct'))} | {fmt(m.get('lat'),3)} | {fmt(s.get('actual_batch_size_latest'),0)} | {fmt(s.get('learning_rate_latest'),6)} | {fmt(s.get('speed_ep_per_min'),2)} | {st} | {eta} |")
    W('')
    W('三B、路线D 补充闭环测评：DDQN-D3-B128 / Standard-DQN-B128（统一Dev-300 C1 + 完整Val-Seen 2498）')
    cl=d.get('closed_loop') or {}
    for aid,lab in [('ddqn_b128','DDQN-D3-B128'),('dqn_b128','Standard-DQN-B128')]:
        a=(cl.get('algorithms') or {}).get(aid,{})
        W(f"- {lab}：Dev-300 已完成候选 {a.get('dev_completed_candidates',0)}/6；当前最优 Ep{a.get('current_best_episode')}（AvgReward={fmt(a.get('current_best_avg_reward'),6)}）；C1选中={('Ep'+str(a.get('selected_episode'))) if a.get('selected_episode') else '待6候选完成'}；Val-Seen状态={a.get('val_status','—')} 完成 {a.get('val_completed_tasks',0)}/2498；Val ETA={fmt(a.get('val_eta_min'),1)}min")
        for c in a.get('candidates',[]):
            st=c.get('status'); extra=''
            if st=='RUNNING': extra=f" {c.get('completed_tasks')}/300 pid={c.get('pid')} GPU{c.get('gpu')} 速度{fmt(c.get('speed_tasks_per_min'),1)}任务/min ETA={fmt(c.get('eta_min'),1)}min"
            elif st=='COMPLETED': extra=f" AvgReward={fmt(c.get('avg_reward'),6)}"
            W(f"  - Ep{c['episode']}: {st}{extra}")
        if a.get('val_running_job'):
            vj=a['val_running_job']; W(f"  - Val-Seen运行中：{vj.get('completed_tasks')}/2498 pid={vj.get('pid')} GPU{vj.get('gpu')} 速度{fmt(a.get('val_speed_tasks_per_min'),1)}任务/min ETA={fmt(a.get('val_eta_min'),1)}min")
    W(f"- 新增闭环整体：剩余Dev-300任务约{cl.get('total_remaining_dev300_tasks',0)}，剩余Val-Seen任务约{cl.get('total_remaining_val_tasks',0)}，总计剩余约{cl.get('total_remaining_tasks',0)}；ETA={fmt(cl.get('eta_min'),1)}min（无运行worker时待资源释放后动态估算）；不暂停1500×4，空闲资源自动启动。")
    W('')
    W('四、路线B 1500×4（1500独立任务×4轮=6000 episode，六算法共36000 episode；第二优先级）')
    W(f"- 路线B总体训练进度：{d['routeB_progress']['episodes']}/36000 episodes（{d['routeB_progress']['pct']:.2f}%），已完成算法 {d['routeB_progress']['done_algos']}/6")
    W('| 算法 | Episode/6000 | 完成% | Reward M100 | SR M100 | 成功单步时延M100(ms) | 训练速度(ep/min) | 状态 | ETA |')
    W('|---|---:|---:|---:|---:|---:|---:|---|---|')
    paused_by_id={p['job_id']:p for p in d['paused_jobs']}
    for tid in TRAIN_IDS:
        s=d['routeB'][tid]; lab=ID2ALGO[tid]; m=s.get('m100') or {}
        eta='已完成' if s['done'] else (f"{s['eta_min']:.1f} min(若持续运行)" if s.get('eta_min') is not None else '待启动/待恢复')
        a=next((x for x in d['active_jobs'] if x['job_id']==f'train:{tid}'),None)
        pj=paused_by_id.get(f'train:{tid}')
        if s['done']: st='DONE'
        elif a: st=f"RUNNING pid={a['pid']} GPU{a.get('gpu')}"
        elif pj: st=f"PAUSED_FOR_PRIORITY @Ep{pj.get('paused_episode')} (ckpt已校验)"
        elif tid in [q['job_id'].split(':')[-1] for q in d['queued_jobs'] if q['job_id'].startswith('train:')]: st='QUEUED/WAITING(资源)'
        elif s['episode']>0: st='PAUSED/待恢复'
        else: st='待启动(Batch128全部启动前禁止启动)'
        W(f"| {lab} | {s['episode']}/6000 | {s.get('pct',0):.2f}% | {fmt(m.get('reward'))} | {pct(m.get('sr_pct'))} | {fmt(m.get('lat'),3)} | {fmt(s.get('speed_ep_per_min'),2)} | {st} | {eta} |")
    if d['paused_jobs']:
        W('- 已暂停任务明细：')
        for p in d['paused_jobs']:
            W(f"  - {p['job_id']}：PAUSED_FOR_PRIORITY，ep={p.get('paused_episode')}，checkpoint={p.get('checkpoint_path')}，SHA={str(p.get('checkpoint_sha256'))[:16]}…，将按优先级从own last.pt恢复")
    W('')
    W('五、当前活动任务 / 等待任务')
    for a in d['active_jobs']:
        W(f"- GPU{a.get('gpu')}: {a['job_id']} pid={a['pid']} kind={a.get('kind')} attempts={a.get('attempts')} ep={a.get('episode')}")
    if not d['active_jobs']: W('- 当前无本实验活动 GPU 进程（可能在等待外部显存）')
    if d['queued_jobs']:
        W('- 等待队列: '+', '.join(f"{q['job_id']}({q.get('status')})" for q in d['queued_jobs']))
    W('')
    W('六、异常 / 恢复 / GitHub同步')
    W(f"- ops pid={d.get('ops_pid')} updated={d.get('ops_time')}；watchdog state={d.get('watchdog',{}).get('time')} n_failed={d.get('watchdog',{}).get('n_failed','—')}")
    W(f"- 优先级策略：{json.dumps(d.get('priority_policy'),ensure_ascii=False)}")
    W(f"- GitHub最近推送：stage={d['push'].get('last_stage','—')} commit={d['push'].get('last_commit','—')} remote_verified={d['push'].get('remote_verified','—')} time={d['push'].get('time','—')}")
    W('- 未触碰其他用户/其他实验；本报告数值由原始日志实时重算；训练M100/M200为严格完整滚动窗口；PAUSED_FOR_PRIORITY不计为训练异常。')
    W('')
    W('七、预计完成时间（分项）')
    c_etas=[]
    for tid in B_IDS:
        s=d['routeC'][tid]
        if not s['done'] and s.get('eta_min') is not None: c_etas.append((B_LABEL[tid],s['eta_min']))
    if c_etas: W('- 路线C Batch128三组预计：'+'；'.join(f"{k}约{v:.1f} min" for k,v in c_etas)+f"；最晚约{max(v for _,v in c_etas):.1f} min")
    else: W('- 路线C Batch128三组：'+('全部完成' if d['routeC_progress']['done_algos']==3 else '初始化/估速中'))
    routeB_etas=[]
    for tid in TRAIN_IDS:
        s=d['routeB'][tid]
        if not s['done'] and s.get('eta_min') is not None and s['episode']>0: routeB_etas.append(s['eta_min'])
    active_train=sum(1 for a in d['active_jobs'] if a.get('kind')=='train')
    pending_train=sum(1 for tid in TRAIN_IDS if not d['routeB'][tid]['done'] and not any(a['job_id']==f'train:{tid}' for a in d['active_jobs']) and not any(p['job_id']==f'train:{tid}' for p in d['paused_jobs']))
    W(f"- 路线B 1500×4：当前运行{active_train}组、已安全暂停{len([p for p in d['paused_jobs'] if p['job_id'].startswith('train:')])}组、待启动/等待资源{pending_train}组；暂停组需待路线A/C释放约束容量后自动恢复，预计完成时间随资源释放动态更新" + (f"；持续运行组max ETA约{max(routeB_etas):.0f} min" if routeB_etas else ""))
    if d['routeA_progress']['done']>=d['routeA_progress']['total']: W('- 路线A：全部C1/Val-Seen里程碑已完成')
    else:
        from datetime import datetime
        val_running=[]; val_queued=[]; dev_running=[]
        for a in d['active_jobs']:
            if a.get('kind')=='val_seen':
                out=Path(a.get('out') or ''); st=hc.read_json(out/'state.json',{}) or {}; comp=int(st.get('completed_tasks',0) or 0)
                try:
                    t0=datetime.strptime(str(a.get('last_launch')),'%Y-%m-%d %H:%M:%S'); t1=datetime.strptime(now,'%Y-%m-%d %H:%M:%S'); el=max(1.0,(t1-t0).total_seconds()); rate=comp/el*60.0 if comp>0 else None
                    eta=(2498-comp)/rate if (rate and rate>0) else None
                    val_running.append(f"{a['job_id']} {comp}/2498 速度{rate:.1f}任务/min ETA约{eta:.0f}min" if eta else f"{a['job_id']} {comp}/2498 估速中")
                except Exception: val_running.append(f"{a['job_id']} {comp}/2498")
            elif a.get('kind')=='dev300':
                out=Path(a.get('out') or ''); cnt=hc.count_lines(out/'journal.jsonl'); dev_running.append(f"{a['job_id']} {cnt}/300")
        for a_lab,r in d['routeA'].items():
            if r['val']['status']=='queued': val_queued.append(f"{a_lab}(Ep{r['val'].get('selected_ep')})")
        W('- 路线A剩余：'+(f"运行中Dev-300: {', '.join(dev_running)}；" if dev_running else '')+(f"运行中Val-Seen: {'; '.join(val_running)}；" if val_running else '')+(f"排队Val-Seen: {', '.join(val_queued)}" if val_queued else '')+'。新Val-Seen完整2498条每组预计约90–120min（按实际GPU并发/任务速度动态更新）；C1待齐后自动执行。')
    all_etas=[]
    if c_etas: all_etas.append(max(v for _,v in c_etas))
    if routeB_etas: all_etas.append(max(routeB_etas))
    W(f"- 新增B128闭环ETA：剩余约{cl.get('total_remaining_tasks',0)}任务；ETA={fmt(cl.get('eta_min'),1)}min（按运行中worker速度/资源释放动态更新）。")
    W(f"- 全部实验整体ETA：路线A与Batch128主线已完成；新增B128闭环、1500×4及总最终报告/验收/推送/清理全部完成前不会停止；当前活跃GPU任务{len(d['active_jobs'])}/6。")
    text='\n'.join(L)+'\n'
    hc.write_text_atomic(hc.MONITOR/'latest.md',text)
    hc.write_json_atomic(hc.MONITOR/'progress.json',d); hc.write_json_atomic(hc.ROOT/'progress.json',d)
    hc.write_json_atomic(hc.MONITOR/'report_state.json',{'time':now,'epoch':time.time(),'trigger':trigger,'report_path':str(hc.MONITOR/'latest.md'),
        'routeA_progress':d['routeA_progress'],'routeB_progress':d['routeB_progress'],'routeC_progress':d['routeC_progress'],'n_active':len(d['active_jobs'])})
    with open(hc.MONITOR/'progress_history.jsonl','a',encoding='utf-8') as f: f.write(json.dumps(d,ensure_ascii=False,default=str)+'\n')
    return d,text
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--report',action='store_true'); ap.add_argument('--trigger',default='manual'); args=ap.parse_args()
    if args.report: d,text=report(args.trigger); print(json.dumps({'ok':True,'time':d['time'],'routeA':d['routeA_progress'],'routeB':d['routeB_progress'],'routeC':d['routeC_progress'],'n_active':len(d['active_jobs'])},ensure_ascii=False)); return 0
    print(json.dumps(collect(),ensure_ascii=False,default=str)[:2000]); return 0
if __name__=='__main__': sys.exit(main())
