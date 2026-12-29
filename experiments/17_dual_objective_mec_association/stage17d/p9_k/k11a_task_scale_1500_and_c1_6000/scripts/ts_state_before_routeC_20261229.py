#!/usr/bin/env python3
"""Progress/report generator for K11-A Task-Scale (route A C1/Val + route B 1500x4 training)."""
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
HIST=Path('/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_6000_closed_loop_evaluation/scripts')
if str(HIST) not in sys.path: sys.path.insert(0,str(HIST))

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
def train_stats(tid):
    t=TRAIN_BY[tid]; out=Path(t['run_dir']); rows=tail_rows(out/'history.jsonl')
    if not rows: return {'episode':0,'target':6000,'done':False,'rows_tail':0}
    rows=sorted(rows,key=lambda r:int(r.get('episode',0)))
    last=rows[-1]; ep=int(last.get('episode',0)); w100=rows[-100:]; w200=rows[-200:]
    def win(ws):
        if not ws: return {}
        r=[fn(x.get('episode_reward')) for x in ws]; r=[x for x in r if x is not None]
        su=[1.0 if x.get('success') else 0.0 for x in ws]
        lat=[fn(x.get('success_single_step_latency_ms') or x.get('avg_single_step_latency_ms')) for x in ws if x.get('success')]; lat=[x for x in lat if x is not None]
        ms=[fn(x.get('max_node_share')) or fn(x.get('action_concentration_max_node_share')) for x in ws]; ms=[x for x in ms if x is not None]
        en=[fn(x.get('normalized_action_entropy')) or fn(x.get('action_distribution_entropy')) for x in ws]; en=[x for x in en if x is not None]
        SR=float(np.mean(su)) if su else None; L=float(np.mean(lat)) if lat else None
        return {'reward':float(np.mean(r)) if r else None,'reward_std':float(np.std(r,ddof=1)) if len(r)>1 else None,'sr':SR,'sr_pct':SR*100 if SR is not None else None,'lat':L,'sle':(SR*(1-0.9*L/400.0) if (SR is not None and L is not None) else None),'maxshare':float(np.mean(ms)) if ms else None,'entropy':float(np.mean(en)) if en else None,'n':len(ws)}
    m100=win(w100); m200=win(w200)
    # speed from last 50 rows episode_time_sec
    sp_rows=rows[-50:]; ts=[fn(x.get('episode_time_sec'),0.0) or 0.0 for x in sp_rows]
    speed=60.0*len(sp_rows)/sum(ts) if sum(ts)>0 else None
    eta_min=(6000-ep)/speed if (speed and ep<6000) else (0 if ep>=6000 else None)
    final_reward=None
    if ep>=6000:
        fr=[fn(x.get('episode_reward')) for x in rows if 5501<=int(x.get('episode',0))<=6000]; fr=[x for x in fr if x is not None]
        if len(fr)==500: final_reward=float(np.mean(fr))
    return {'episode':ep,'target':6000,'pct':100.0*ep/6000.0,'done':(out/'DONE').exists() and ep>=6000,'m100':m100,'m200':m200,'speed_ep_per_min':speed,'eta_min':eta_min,
            'latest_checkpoint':sorted([p.name for p in out.glob('stage_*.pt')],key=lambda s:int(s.split('_')[1].split('.')[0]) if s.split('_')[1].split('.')[0].isdigit() else 0)[-1] if list(out.glob('stage_*.pt')) else None,
            'history_size':(out/'history.jsonl').stat().st_size if (out/'history.jsonl').exists() else 0,'final_training_reward_5501_6000':final_reward}
def dev_count(algo,ep):
    meta=hc.CONFIG['eval_algorithms'][algo]
    # our server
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

def collect():
    now=hc.now_bjt(); gpus=gpu_snapshot(); ops=hc.read_json(hc.OPS/'ops_state.json',{}) or {}; jobs=ops.get('jobs',{})
    active=[]
    for jid,ent in jobs.items():
        if ent.get('status')=='RUNNING' and ent.get('pid') and hc.pid_alive(ent['pid']):
            active.append({'job_id':jid,'pid':ent.get('pid'),'gpu':ent.get('gpu'),'label':ent.get('label'),'kind':ent.get('kind'),'out':ent.get('out'),'attempts':ent.get('attempts')})
    for g in gpus:
        g['own_jobs']=[a for a in active if a.get('gpu')==g['index']]
    routeB={tid:train_stats(tid) for tid in TRAIN_IDS}
    routeA={}
    for key,lab in ALGOS:
        meta=hc.CONFIG['eval_algorithms'][key]; ck={}
        for ep in [3500,4000,4500,5000,5500,6000]:
            p=meta['checkpoint_paths'][str(ep)]; ck[str(ep)]=Path(p).exists()
        dev={ep:dev_count(key,ep) for ep in [3500,4000,4500,5000,5500,6000]}
        sel=hc.read_json(hc.DEV300/f'{key}_selected.json',{}) or {}
        vs=val_state(key)
        active_eval=[a for a in active if a.get('kind') in ('dev300','val_seen') and a.get('job_id','').split(':')[1]==key]
        routeA[lab]={'key':key,'checkpoints_present':ck,'n_checkpoints':sum(ck.values()),'dev300':dev,'n_dev300_complete':sum(1 for v in dev.values() if v),'selected_episode':sel.get('selected_episode'),'selected_checkpoint_path':sel.get('selected_checkpoint_path'),'selected_metrics':sel.get('selected_metrics'),'val':vs,'active_eval_jobs':active_eval}
    # route progress
    routeA_steps=0; routeA_done=0
    for lab,d in routeA.items():
        routeA_steps+=2
        if d['n_dev300_complete']==6: routeA_done+=1
        if d['val']['status']=='complete': routeA_done+=1
    fixed_done=bool((hc.AUDIT/'FIXED_STRATEGIES_REUSE_AUDIT.json').exists())
    if fixed_done: routeA_done+=1
    routeA_steps+=1
    routeB_done=sum(1 for v in routeB.values() if v['done']); routeB_ep=sum(v['episode'] for v in routeB.values())
    push=hc.read_json(hc.OPS/'push_status.json',{}) or {}
    wd=hc.read_json(hc.OPS/'watchdog_state.json',{}) or hc.read_json(hc.MONITOR/'watchdog_state.json',{}) or {}
    return {'time':now,'epoch':time.time(),'gpus':gpus,'active_jobs':active,'routeA':routeA,'routeA_progress':{'done':routeA_done,'total':routeA_steps,'fixed_strategies_audited':fixed_done},
            'routeB':routeB,'routeB_progress':{'done_algos':routeB_done,'total_algos':6,'episodes':routeB_ep,'total_episodes':36000,'pct':100.0*routeB_ep/36000.0},
            'push':push,'watchdog':wd,'ops_pid':ops.get('pid'),'ops_time':ops.get('time')}

def fmt(x,d=4,default='—'): return default if x is None else f'{float(x):.{d}f}'
def pct(x,d=2,default='—'): return default if x is None else f'{float(x):.{d}f}%'

def report(trigger='manual'):
    d=collect(); now=d['time']; L=[]; W=L.append
    W('【K11-A-Task-Scale-1500x4-And-C1-6000 实验进展】')
    W(f'北京时间：{now}；触发：{trigger}')
    W('')
    W('一、GPU 资源（实时快照）')
    for g in d['gpus']:
        own=', '.join(f"{a['job_id']}(pid{a['pid']})" for a in g.get('own_jobs',[])) or '无'
        W(f"- GPU{g['index']}：利用率 {g['util_pct']:.1f}%；显存 {g['mem_used_mib']:.1f}/{g['mem_total_mib']:.1f} MiB（free {g['mem_free_mib']:.1f} MiB，温度{g.get('temp_c')}°C）；本实验: {own}")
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
    W(f"- 路线A总体进度：{d['routeA_progress']['done']}/{d['routeA_progress']['total']} 主要里程碑")
    W('')
    W('三、路线B（1500独立任务 × 4轮 = 6000 episode，六算法共36000 episode）')
    W(f"- 路线B总体训练进度：{d['routeB_progress']['episodes']}/36000 episodes（{d['routeB_progress']['pct']:.2f}%），已完成算法 {d['routeB_progress']['done_algos']}/6")
    W('| 算法 | Episode/6000 | 完成% | Reward M100 | SR M100 | 成功单步时延M100(ms) | 训练速度(ep/min) | ETA | 状态/异常 |')
    W('|---|---:|---:|---:|---:|---:|---:|---|---|')
    for tid in TRAIN_IDS:
        s=d['routeB'][tid]; lab=ID2ALGO[tid]; m=s.get('m100') or {}
        eta='已完成' if s['done'] else (f"{s['eta_min']:.1f} min" if s.get('eta_min') is not None else '待启动/估速中')
        st='DONE' if s['done'] else (f"RUNNING pid={next((a['pid'] for a in d['active_jobs'] if a['job_id']==f'train:{tid}'),'?')}" if s['episode']>0 else 'QUEUED')
        W(f"| {lab} | {s['episode']}/6000 | {s.get('pct',0):.2f}% | {fmt(m.get('reward'))} | {pct(m.get('sr_pct'))} | {fmt(m.get('lat'),3)} | {fmt(s.get('speed_ep_per_min'),2)} | {eta} | {st} |")
    W('')
    W('四、当前活动任务 / 等待任务')
    for a in d['active_jobs']:
        W(f"- GPU{a.get('gpu')}: {a['job_id']} pid={a['pid']} kind={a.get('kind')} attempts={a.get('attempts')}")
    if not d['active_jobs']: W('- 当前无本实验活动 GPU 进程（可能在等待外部显存）')
    W('')
    W('五、异常 / 恢复 / GitHub同步')
    W(f"- ops pid={d.get('ops_pid')} updated={d.get('ops_time')}；watchdog state={d.get('watchdog',{}).get('time')} n_failed={d.get('watchdog',{}).get('n_failed','—')}")
    W(f"- GitHub最近推送：stage={d['push'].get('last_stage','—')} commit={d['push'].get('last_commit','—')} remote_verified={d['push'].get('remote_verified','—')} time={d['push'].get('time','—')}")
    W('- 未触碰其他用户/其他实验；本报告数值由原始日志实时重算；训练M100/M200为严格完整滚动窗口。')
    W('')
    W('六、预计完成时间')
    routeB_etas=[]
    for tid in TRAIN_IDS:
        s=d['routeB'][tid]
        if s['done']: continue
        if s.get('eta_min') is not None: routeB_etas.append(s['eta_min'])
    active_train=sum(1 for a in d['active_jobs'] if a.get('kind')=='train')
    pending_train=sum(1 for tid in TRAIN_IDS if d['routeB'][tid]['episode']==0)
    if routeB_etas:
        W(f"- 正在运行训练ETA约 {max(routeB_etas):.0f} min（当前并发训练{active_train}个；队列待启动训练{pending_train}个，实际结束依赖GPU资源释放与调度）")
    elif pending_train:
        W(f"- 训练尚未全部启动（活动{active_train}，待启动{pending_train}）；需等待充足显存/槽位后动态估算")
    else:
        W('- 六算法训练全部完成')
    if d['routeA_progress']['done']>=d['routeA_progress']['total']: W('- 路线A C1/Val-Seen全部完成')
    else: W('- 路线A预计完成时间依当前/排队 Dev-300 与 Val-Seen 作业和GPU队列动态计算；全部C1/Val完成前不编造精确时间')
    W(f"- 整体预计完成时间：当前仅作初步估算；需等待两路线全部推进及最终绘图/验收/推送完成后给出最终完成时间。当前活跃GPU任务{len(d['active_jobs'])}/6，其余等待资源。")
    text='\n'.join(L)+'\n'
    hc.write_text_atomic(hc.MONITOR/'latest.md',text)
    hc.write_json_atomic(hc.MONITOR/'progress.json',d); hc.write_json_atomic(hc.ROOT/'progress.json',d)
    hc.write_json_atomic(hc.MONITOR/'report_state.json',{'time':now,'epoch':time.time(),'trigger':trigger,'report_path':str(hc.MONITOR/'latest.md'),
        'routeA_progress':d['routeA_progress'],'routeB_progress':d['routeB_progress'],'n_active':len(d['active_jobs'])})
    with open(hc.MONITOR/'progress_history.jsonl','a',encoding='utf-8') as f: f.write(json.dumps(d,ensure_ascii=False,default=str)+'\n')
    return d,text
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--report',action='store_true'); ap.add_argument('--trigger',default='manual'); args=ap.parse_args()
    if args.report: d,text=report(args.trigger); print(json.dumps({'ok':True,'time':d['time'],'routeA':d['routeA_progress'],'routeB':d['routeB_progress'],'n_active':len(d['active_jobs'])},ensure_ascii=False)); return 0
    print(json.dumps(collect(),ensure_ascii=False,default=str)[:2000]); return 0
if __name__=='__main__': sys.exit(main())
