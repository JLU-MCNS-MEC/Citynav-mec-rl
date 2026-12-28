#!/usr/bin/env python3
"""Progress/30-min report generator for K11-A-Baseline-Completion-TD3-Width (read-only except own monitor files)."""
from __future__ import annotations
import argparse, json, math, os, time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; sys=__import__('sys'); sys.path.insert(0,str(HERE))
import bc_common as hc
import bc_metrics as bm

TRAIN_TASKS=hc.CONFIG['training_tasks']; TASK_BY_ID=hc.TASK_BY_ID
EVAL_ALGOS=['ppo','ddqn','ddpg','dqn','sac']
CANDIDATES=[int(x) for x in hc.CONFIG['eval_protocol']['candidate_episodes']]
LABEL={'ppo':'PPO','ddqn':'DDQN','ddpg':'DDPG','dqn':'DQN','sac':'SAC'}
COL_TASKS={'sac_s3_resume':'#D55E00','dqn':'#0072B2','td3_t3':'#009E73','td3_t4':'#CC79A7'}

def fnum(x,d=None):
    try:
        if x is None: return d
        v=float(x); return v if math.isfinite(v) else d
    except Exception: return d

def tail_rows(path,max_rows=1000,bytes_cap=20_000_000):
    p=Path(path)
    if not p.exists(): return []
    try:
        sz=p.stat().st_size
        with open(p,'rb') as f:
            if sz>bytes_cap:
                f.seek(sz-bytes_cap); data=f.read(); lines=data.split(b'\n')
                if len(lines)>1: lines=lines[1:]
            else:
                data=f.read(); lines=data.split(b'\n')
        out=[]
        for ln in lines[-max_rows:]:
            if ln.strip():
                try: out.append(json.loads(ln))
                except Exception: pass
        return out
    except Exception: return []

def win_metrics(rows,W):
    if len(rows)<W: return None
    sub=rows[-W:]; n=len(sub)
    rew=[fnum(r.get('episode_reward',r.get('reward',r.get('actual_episode_reward')))) for r in sub]
    rew=[x for x in rew if x is not None]
    succ=[r for r in sub if r.get('success')]
    L=[fnum(r.get('success_single_step_latency_ms',r.get('avg_single_step_latency_ms'))) for r in succ]
    L=[x for x in L if x is not None]
    C=[fnum(r.get('success_cumulative_e2e_ms',r.get('cumulative_e2e_ms',r.get('cumulative_latency_ms')))) for r in succ]
    C=[x for x in C if x is not None]
    def avg(key):
        vv=[fnum(r.get(key)) for r in sub]; vv=[x for x in vv if x is not None]
        return float(np.mean(vv)) if vv else None
    sr=len(succ)/n if n else None
    Lm=float(np.mean(L)) if L else None; Cm=float(np.mean(C)) if C else None
    ent=avg('normalized_action_entropy')
    if ent is None: ent=avg('action_distribution_entropy')
    alpha=avg('sac_alpha'); 
    if alpha is None: alpha=avg('actual_alpha')
    return {'n':n,'avg_reward':float(np.mean(rew)) if rew else None,
            'raw_reward_std':float(np.std(rew,ddof=1)) if len(rew)>1 else None,
            'sr':sr,'sr_pct':(sr*100 if sr is not None else None),
            'L_success_ms':Lm,'C_success_ms':Cm,
            'SLE_train':(sr*(1.0-0.9*Lm/400.0) if (sr is not None and Lm is not None) else None),
            'max_node_share':avg('max_node_share'),'normalized_action_entropy':ent,
            'alpha':alpha,'target_entropy':avg('target_entropy') if avg('target_entropy') is not None else avg('sac_target_entropy'),
            'policy_entropy':avg('actual_policy_entropy_mean_updates'),
            'alpha_upper_hit_ratio':avg('alpha_clamp_high_ratio') if avg('alpha_clamp_high_ratio') is not None else avg('alpha_bound_hit_ratio'),
            'deterministic_max_prob':avg('deterministic_max_prob_mean'),
            'q_value':avg('q_value') if avg('q_value') is not None else avg('mean_q'),
            'Q_max':avg('q_value_max') if avg('q_value_max') is not None else avg('Q_max'),
            'TD_error':avg('td_error') if avg('td_error') is not None else avg('TD_error'),
            'critic_loss':avg('critic_loss'),'actor_loss':avg('actor_loss')}

def parse_time(s):
    try:
        import datetime
        return datetime.datetime.strptime(s,'%Y-%m-%d %H:%M:%S').timestamp()
    except Exception: return None

def training_status(t):
    tid=t['id']; rd=Path(t['run_dir']); hp=rd/'history.jsonl'
    rows_total=hc.count_lines(hp) if hp.exists() else 0
    rows=tail_rows(hp,1000)
    last=rows[-1] if rows else {}
    target=int(t['episodes']); done=bool((rd/'DONE').exists() and rows_total>=target)
    m100=win_metrics(rows,100); m200=win_metrics(rows,200)
    # speed from recent rows: prefer new rows beyond start_episode
    start_ep=int(t.get('start_episode',0))
    ets=[]
    for r in rows[-100:]:
        if int(r.get('episode',0))<=start_ep and start_ep>0: continue
        v=fnum(r.get('episode_time_sec')); 
        if v and v>0: ets.append(v)
    speed=60.0/float(np.mean(ets)) if ets else None
    eta='已完成' if done else '正在估计'
    if not done and speed and speed>0:
        rem=max(0,target-rows_total); eta=time.strftime('%Y-%m-%d %H:%M:%S',time.localtime(time.time()+rem/speed*60))
    lastrow={k:last.get(k) for k in ('episode','learning_rate','actor_lr','critic_lr','batch_size','actual_batch_size','sac_alpha','actual_alpha','alpha_max','alpha_min','target_entropy','actual_policy_entropy_mean_updates','alpha_clamp_high_ratio','normalized_action_entropy','max_node_share','max_node_share','deterministic_max_prob_mean','exploration_noise','q_value','mean_q','q_value_max','td_error','critic_loss','actor_loss','gradient_norm','episode_time_sec') if last.get(k) is not None}
    return {'task_id':tid,'task_name':t['task_name'],'label':t.get('label'),'algorithm':t['algorithm'],'episodes_target':target,
            'rows':rows_total,'episode_last':int(last.get('episode',rows_total)),'percent':rows_total/target*100.0,'done':done,
            'm100':m100,'m200':m200,'last_row':lastrow,'speed_ep_per_min':speed,'eta':eta}

def journal_rows(p):
    return hc.read_jsonl(p) if Path(p).exists() else []

def partial_metrics(rows):
    if not rows: return None
    try:
        m=bm.compute_metrics(rows)
        return {'n':m.get('n'),'avg_reward':m.get('avg_reward'),'sr':m.get('sr'),'sr_pct':m.get('sr_pct'),
                'L_success_ms':m.get('L_success_ms'),'C_success_ms':m.get('C_success_ms'),
                'SLE':m.get('sle_primary'),'sle':m.get('sle_primary')}
    except Exception: return None

def eval_progress():
    ops=hc.read_json(hc.OPS/'state.json',{}) or {}
    jobs=ops.get('jobs',{}) or {}
    out={}
    for algo in EVAL_ALGOS:
        meta=hc.CONFIG['eval_algorithms'][algo]; lab=LABEL[algo]
        # checkpoint integrity for four candidates
        ck_integrity=[]
        for ep in CANDIDATES:
            cp=Path(meta['checkpoint_paths'][str(ep)])
            ck_integrity.append({'episode':ep,'path':str(cp),'exists':cp.exists(),'sha256':hc.sha256_file(cp) if cp.exists() else None})
        # ppo verified files
        if algo=='ppo':
            selp=hc.DEV300/'ppo_dev300_selection.json'
            sel=hc.read_json(selp,{}) if selp.exists() else {}
            allp=hc.DEV300/'ppo_dev300_all_candidates.csv'
            done_eps=[]
            if allp.exists():
                try:
                    import csv
                    rr=list(csv.DictReader(open(allp)))
                    done_eps=[int(r['episode']) for r in rr if str(r.get('audit_pass')).lower() in ('true','1') and int(r.get('n_tasks',0))==300]
                except Exception: pass
            row={'algorithm':algo,'label':lab,'source':'historical_PPO_LR5_Decay_reused','candidates_done':len(done_eps),'candidates_total':len(CANDIDATES),
                 'completed_episodes':done_eps,'checkpoint_integrity':ck_integrity,'selected_episode':sel.get('selected_episode'),
                 'selected_checkpoint':sel.get('selected_checkpoint_path'),'selected_metrics':sel.get('selected_metrics'),
                 'status':'verified' if sel else 'pending_verification','candidate_metrics':[]}
            if sel:
                # val_seen progress from independent server dir
                vep=int(sel.get('selected_episode')); vout=hc.SERVER_VAL_SEEN/algo/f'ep{vep}'
                comp=hc.read_json(vout/'complete.json',{}) if (vout/'complete.json').exists() else {}
                jp=vout/'journal.jsonl'; jpz=vout/'journal.jsonl.gz'
                vrows=[]
                if jp.exists(): vrows=hc.read_jsonl(jp)
                elif jpz.exists():
                    import gzip
                    with gzip.open(jpz,'rt') as f:
                        vrows=[json.loads(l) for l in f if l.strip()]
                complete=bool((vout/'DONE').exists() and comp.get('audit_pass'))
                vjob=next((j for j in jobs.values() if j.get('kind')=='val_seen' and j.get('algo')==algo and j.get('status')=='running'),None)
                temp=None if complete else partial_metrics(vrows)
                eta='已完成' if complete else '正在估计'
                if not complete and len(vrows)>=5:
                    ts=[fnum(r.get('timestamp')) for r in vrows[-20:]]; ts=[x for x in ts if x]
                    if len(ts)>=2 and ts[-1]>ts[0]:
                        dt=(ts[-1]-ts[0])/(len(ts)-1); rem=2498-len(vrows); eta=time.strftime('%Y-%m-%d %H:%M:%S',time.localtime(time.time()+rem*dt))
                elif not complete and vjob:
                    # pe worker rows may lack timestamp? inspect state.json for completed_tasks
                    stt=hc.read_json(vout/'state.json',{}) or {}
                    if stt.get('completed_tasks') and not vrows: vrows=[{}]*int(stt['completed_tasks'])
                row['val_seen']={'status':'complete' if complete else ('running' if (vjob or vrows) else 'pending'),'selected_episode':vep,
                                 'running':bool(vjob),'tasks_done':len(vrows) if vrows else (2498 if complete else 0),'tasks_total':2498,
                                 'metrics_temp_or_final':temp or comp.get('metrics') or partial_metrics(vrows),'is_temporary':not complete,'eta':eta}
            else:
                row['val_seen']={'status':'pending','selected_episode':None,'tasks_done':0,'tasks_total':2498,'eta':'等待C1筛选'}
            out[algo]=row; continue
        # dev300 candidates
        dev_root=hc.SERVER_DEV300/algo
        done_cands=[]; cand_metrics=[]; running_partial=None; current_ck=None; current_journal=None
        for ep in CANDIDATES:
            cdir=dev_root/f'ep{ep}'; comp=hc.read_json(cdir/'complete.json',{}) if (cdir/'complete.json').exists() else {}
            if (cdir/'DONE').exists() and comp.get('audit_pass'):
                done_cands.append(ep); m=comp.get('metrics') or {}
                cand_metrics.append({'episode':ep,'avg_reward':m.get('avg_reward'),'sr':m.get('sr'),'L_success_ms':m.get('success_avg_single_step_latency_ms'),'SLE':m.get('sle_primary'),'sle':m.get('sle_primary')})
        # running dev job from ops state
        for jid,j in jobs.items():
            if j.get('kind')=='dev300' and j.get('algo')==algo and j.get('status')=='running':
                current_ck=int(j.get('episode')); current_journal=Path(j.get('out',''))/'journal.jsonl'
                break
        if current_journal is None:
            # find latest incomplete with journal
            for ep in CANDIDATES:
                cdir=dev_root/f'ep{ep}'; jp=cdir/'journal.jsonl'
                if jp.exists() and not ((cdir/'DONE').exists() and hc.read_json(cdir/'complete.json',{}).get('audit_pass')):
                    current_ck=ep; current_journal=jp; break
        if current_journal is not None:
            jrows=journal_rows(current_journal)
            running_partial={'episode':current_ck,'tasks_done':len(jrows),'tasks_total':300,
                             'metrics_temp':partial_metrics(jrows)}
        sel=hc.read_json(dev_root/'selected.json',{}) if (dev_root/'selected.json').exists() else {}
        best=None
        if cand_metrics:
            mm=max(cand_metrics,key=lambda r:(r.get('avg_reward') if r.get('avg_reward') is not None else -1e9))
            best=mm
        row={'algorithm':algo,'label':lab,'candidates_done':len(done_cands),'candidates_total':len(CANDIDATES),'checkpoint_integrity':ck_integrity,
             'completed_episodes':done_cands,'candidate_metrics':cand_metrics,'current':running_partial,
             'current_checkpoint':current_ck,'best_completed':best,
             'selected_episode':sel.get('selected_episode') if sel else None,
             'selected_checkpoint':sel.get('selected_checkpoint_path') if sel else None,
             'selected_metrics':sel.get('selected_metrics') if sel else None,'status':'selected' if sel else ('screening' if done_cands or running_partial else 'pending')}
        # val_seen progress
        sel_dir=dev_root/'selected.json'; se=hc.read_json(sel_dir,{}) if sel_dir.exists() else {}
        if se:
            vep=int(se.get('selected_episode'))
            vout=hc.SERVER_VAL_SEEN/algo/f'ep{vep}'
            comp=hc.read_json(vout/'complete.json',{}) if (vout/'complete.json').exists() else {}
            vj=vout/'journal.jsonl'; vrows=journal_rows(vj) if vj.exists() else []
            vjob=next((j for j in jobs.values() if j.get('kind')=='val_seen' and j.get('algo')==algo and j.get('status')=='running'),None)
            temp=partial_metrics(vrows) if vrows and not vout.exists() else None
            # ETA estimate from row timestamps
            eta='正在估计'
            speed=None
            if (vout/'DONE').exists() and comp.get('audit_pass'):
                eta='已完成'; speed=None
            elif len(vrows)>=5:
                ts=[fnum(r.get('timestamp')) for r in vrows[-20:]]; ts=[x for x in ts if x]
                if len(ts)>=2 and ts[-1]>ts[0]:
                    dt=(ts[-1]-ts[0])/(len(ts)-1); rem=2498-len(vrows)
                    speed=60.0/dt if dt>0 else None
                    eta=time.strftime('%Y-%m-%d %H:%M:%S',time.localtime(time.time()+rem*dt))
            row['val_seen']={'status':'complete' if ((vout/'DONE').exists() and comp.get('audit_pass')) else ('running' if vjob or vrows else 'pending'),
                             'selected_episode':vep,'running':bool(vjob),'tasks_done':len(vrows) if vrows else (2498 if comp.get('audit_pass') else 0),
                             'tasks_total':2498,'metrics_temp_or_final':temp or comp.get('metrics') or partial_metrics(vrows),
                             'is_temporary':not ((vout/'DONE').exists() and comp.get('audit_pass')),
                             'speed_tasks_per_min':speed,'eta':eta}
        else:
            row['val_seen']={'status':'pending','tasks_done':0,'tasks_total':2498,'eta':'等待C1筛选'}
        out[algo]=row
    return out

def build_report(trigger='manual'):
    hc.ensure_dirs(); snap=hc.gpu_snapshot()
    ops=hc.read_json(hc.OPS/'state.json',{}) or {}; wd=hc.read_json(hc.OPS/'watchdog_state.json',{}) or {}
    push=hc.read_json(hc.OPS/'push_status.json',{}) or hc.read_json(hc.MONITOR/'git_push_status.json',{}) or {}
    jobs=ops.get('jobs',{}) or {}
    tasks=[training_status(t) for t in TRAIN_TASKS]; tmap={x['task_id']:x for x in tasks}
    ev=eval_progress()
    L=[]; L.append(f"【{hc.EXP} 实验进展】"); L.append(f"北京时间：{hc.now_bjt()}；触发：{trigger}"); L.append("")
    # GPU
    L.append(f"一、GPU 资源（快照 {snap.get('time')}）")
    for g in snap.get('gpus',[]):
        gi=g['index']; own=[]
        for pid,a in [(a.get('pid'),a) for a in snap.get('apps',[]) if a.get('gpu_index')==gi]:
            # match active jobs
            for jid,j in jobs.items():
                if j.get('pid')==pid and j.get('status')=='running': own.append((jid,pid,a.get('used_memory_mib')))
        oth=[a for a in snap.get('apps',[]) if a.get('gpu_index')==gi and a.get('uid')!=os.getuid()]
        L.append(f"- GPU{gi}：利用率 {g.get('util_pct')}%；显存 {g.get('mem_used_mib')}/{g.get('mem_total_mib')} MiB（free {g.get('mem_free_mib')} MiB，温度{g.get('temp_c')}°C）；本实验: {own or '无'}；其他用户进程{len(oth)}个({round(sum(a.get('used_memory_mib') or 0 for a in oth))}MiB，未触碰)")
    L.append("\n二、四组训练进度")
    for t in tasks:
        tid=t['task_id']; m100=t.get('m100'); m200=t.get('m200'); lr=t.get('last_row') or {}
        def f(x,nd=4):
            if x is None: return '—'
            return f"{float(x):.{nd}f}".rstrip('0').rstrip('.') if nd else str(x)
        j=jobs.get(tid,{}) or {}
        L.append(f"{tid}（{t['task_name']} / {t['algorithm'].upper()}）：Episode {t['rows']}/{t['episodes_target']}（{t['percent']:.2f}%）；状态={j.get('status','running' if not t['done'] else 'done')}；pid={j.get('pid')}；GPU={j.get('gpu')}")
        L.append(f"- 实际LR={lr.get('actor_lr',lr.get('learning_rate','—'))}（actor={lr.get('actor_lr','—')}, critic={lr.get('critic_lr','—')}）；实际Batch={lr.get('actual_batch_size',lr.get('batch_size','—'))}")
        if m100:
            L.append(f"- Reward M100={f(m100.get('avg_reward'))}；M200={f(m200.get('avg_reward')) if m200 else '—'}；SR M100={f(m100.get('sr_pct'),2)}%；成功单步时延M100={f(m100.get('L_success_ms'),3)} ms；SLE_train M100={f(m100.get('SLE_train'))}；最大节点选择比例M100={f(m100.get('max_node_share'))}；归一化动作熵M100={f(m100.get('normalized_action_entropy'))}")
        else: L.append("- 窗口未满/尚在初始化；无完整M100/M200统计。")
        if t['algorithm']=='sac' and lr:
            L.append(f"- SAC温度：当前alpha={lr.get('sac_alpha',lr.get('actual_alpha'))}；alpha_max={lr.get('alpha_max')}；策略熵(last)={lr.get('actual_policy_entropy_mean_updates')}；目标熵(last)={lr.get('target_entropy')}；alpha上限触碰比例(last)={lr.get('alpha_clamp_high_ratio',lr.get('alpha_bound_hit_ratio'))}")
        if t['algorithm']=='td3' and m100:
            conc=(m100.get('max_node_share') is not None and m100['max_node_share']>=0.8) or (m100.get('normalized_action_entropy') is not None and m100['normalized_action_entropy']<=0.3)
            L.append(f"- TD3动作集中检查：M100 max_node_share={f(m100.get('max_node_share'))}，动作熵={f(m100.get('normalized_action_entropy'))}，风险提示={'是' if conc else '否'}（阈值≥0.8或≤0.3）；确定性max_prob均值={f(m100.get('deterministic_max_prob'))}")
        L.append(f"- 当前速度={f(t.get('speed_ep_per_min'),2) if t.get('speed_ep_per_min') else '正在估计'} ep/min；ETA={t.get('eta')}")
    L.append("\n三、C1 Dev-300 筛选进度")
    for a in EVAL_ALGOS:
        e=ev[a]; ci=e.get('checkpoint_integrity',[]); ci_txt=', '.join(f"Ep{x['episode']}:{'OK' if x['exists'] else 'MISSING'}" for x in ci)
        L.append(f"- {e['label']}({a})：已完成候选 {e.get('candidates_done',0)}/{len(CANDIDATES)}；指定checkpoint完整性[{ci_txt}]；状态={e.get('status')}；复用/来源={e.get('source','new')}")
        if e.get('current'):
            c=e['current']; mt=c.get('metrics_temp') or {}
            L.append(f"  - 当前checkpoint=Ep{c['episode']}；Dev任务 {c['tasks_done']}/300；临时指标 AvgReward={mt.get('avg_reward')} SR={mt.get('sr_pct')} L={mt.get('L_success_ms')} SLE={mt.get('SLE')}（临时未完成）")
        if e.get('best_completed'):
            b=e['best_completed']; L.append(f"  - 已完成候选当前最佳：Ep{b['episode']} AvgReward={b['avg_reward']} SR={b['sr']} L={b['L_success_ms']}")
        if e.get('selected_episode'):
            L.append(f"  - C1选中：Ep{e['selected_episode']}；checkpoint={e.get('selected_checkpoint')}")
    L.append("\n四、Val-Seen 完整2498闭环测试进度")
    for a in EVAL_ALGOS:
        e=ev[a]; v=e.get('val_seen',{})
        if v.get('status')=='complete':
            mt=v.get('metrics_temp_or_final') or {}
            lm=mt.get('L_success_ms',mt.get('success_avg_single_step_latency_ms')); cm=mt.get('C_success_ms',mt.get('success_avg_cumulative_latency_ms'))
            L.append(f"- {e['label']}：已完成 Ep{v.get('selected_episode')}；任务 {v.get('tasks_done')}/2498；最终 AvgReward={mt.get('avg_reward')} SR={mt.get('sr_pct')} L={lm} C={cm} SLE={mt.get('SLE',mt.get('sle',mt.get('swse',mt.get('sle_primary'))))}")
        elif v.get('status')=='running':
            mt=v.get('metrics_temp_or_final') or {}
            lm=mt.get('L_success_ms',mt.get('success_avg_single_step_latency_ms')); sm=mt.get('SLE',mt.get('sle',mt.get('sle_primary')))
            L.append(f"- {e['label']}：运行中 Ep{v.get('selected_episode')}；任务 {v.get('tasks_done')}/2498；临时指标（未完成）AvgReward={mt.get('avg_reward')} SR={mt.get('sr_pct')} L={lm} SLE={sm}；ETA={v.get('eta')}")
        else:
            L.append(f"- {e['label']}：等待C1/待开始；任务 0/2498；ETA={v.get('eta')}")
    L.append("\n五、异常 / 稳定性 / 恢复")
    errs=[]
    for t in tasks:
        logp=hc.SERVER_LOG/f"{t['task_id']}.log"
        if logp.exists():
            txt=logp.read_text(errors='replace')[-20000:]
            for pat in ('Traceback (most recent call last)','CUDA out of memory','non-finite update','NUMERIC_FAILURE','ValueError:','RuntimeError:'):
                if pat in txt: errs.append(f"{t['task_id']} log contains {pat}")
    L.append("- "+("；".join(errs) if errs else "未发现训练Traceback/OOM/NaN；策略坍塌/低奖励作为研究结果记录，不自动调参或重启。"))
    L.append(f"- ops: status={ops.get('status')} pid={ops.get('pid')} updated={ops.get('updated_at')}；watchdog: {wd.get('time')} n_failed={wd.get('n_failed')}；active={' ,'.join((ops.get('active') or {}).keys()) or '无'}")
    L.append(f"- 最近一次GitHub推送：{push.get('last_stage')} commit={push.get('last_commit')} remote_verified={push.get('remote_verified')} time={push.get('time')}" if push else "- 尚无GitHub推送记录")
    # overall ETA
    train_etas=[]
    for t in tasks:
        if not t['done'] and t.get('eta','').startswith('20'):
            ts=parse_time(t['eta'])
            if ts: train_etas.append(ts)
    overall='全部训练已完成' if all(t['done'] for t in tasks) else (time.strftime('%Y-%m-%d %H:%M:%S',time.localtime(max(train_etas))) if train_etas else '正在估计')
    L.append("\n六、预计完成时间")
    for t in tasks: L.append(f"- {t['task_id']}：{t['rows']}/{t['episodes_target']}；速度={t.get('speed_ep_per_min') or '正在估计'}；ETA={t['eta']}")
    L.append(f"- 四组训练全部完成预计：{overall}")
    L.append("- 说明：M100/M200为严格完整窗口（原始reward均值，无二次平滑）；SLE_train为训练代理指标非闭环SLE；未完成C1/Val-Seen临时结果已标注。")
    txt="\n".join(L)+"\n"
    hc.write_text_atomic(hc.MONITOR/'latest.md',txt)
    prog={'time':hc.now_bjt(),'epoch':time.time(),'trigger':trigger,'experiment':hc.EXP,'gpu':snap,'ops':{'status':ops.get('status'),'pid':ops.get('pid'),'updated':ops.get('updated_at'),'active':ops.get('active')},'training':tmap,'c1':ev,'push':push,'overall_train_eta':overall}
    hc.write_json_atomic(hc.MONITOR/'progress.json',prog)
    hc.write_json_atomic(hc.ROOT/'progress.json',prog)
    with open(hc.MONITOR/'progress_history.jsonl','a') as f: f.write(json.dumps({'time':prog['time'],'trigger':trigger,'training':{k:{'rows':v['rows'],'done':v['done'],'eta':v['eta']} for k,v in tmap.items()},'c1':{a:{'done':ev[a].get('candidates_done'),'status':ev[a].get('status'),'sel':ev[a].get('selected_episode')} for a in EVAL_ALGOS}},ensure_ascii=False)+'\n')
    hc.write_json_atomic(hc.MONITOR/'report_state.json',{'time':hc.now_bjt(),'epoch':time.time(),'trigger':trigger,'report_path':str(hc.MONITOR/'latest.md'),'overall_train_eta':overall,'training':{k:{'rows':v['rows'],'done':v['done'],'eta':v['eta']} for k,v in tmap.items()}})
    return txt

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--report',action='store_true'); ap.add_argument('--trigger',default='manual'); args=ap.parse_args()
    txt=build_report(args.trigger); print(txt)
    return 0
if __name__=='__main__': main()
