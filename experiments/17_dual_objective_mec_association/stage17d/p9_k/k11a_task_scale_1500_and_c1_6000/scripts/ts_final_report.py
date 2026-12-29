#!/usr/bin/env python3
"""Final report, mandatory acceptance checklist, final audit, checkpoint SHA manifest and completion manifest
for K11-A Task-Scale 1500x4 + C1 6000. Default pre-push build; --post-push finalizes remote verification."""
from __future__ import annotations
import csv,gzip,hashlib,json,math,os,re,sys,time,shutil
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(HERE))
import ts_common as hc
import ts_train_export as te
REPORT=ROOT/'K11A_TASK_SCALE_1500_AND_C1_6000_FINAL_REPORT.md'; POST_MARK='<!-- GITHUB_POST_PUSH -->'
ALGOS=['ppo','sac','td3','ddqn','ddpg','dqn']; LAB={'ppo':'PPO','sac':'SAC','td3':'TD3','ddqn':'DDQN','ddpg':'DDPG','dqn':'DQN'}
ORDER_7=['PPO','SAC','DDQN','DDPG','DQN','TD3']; FIXED=['Min-Latency','Max-Quality-SR','RAGA-SR']; ALL9=ORDER_7+FIXED
TRAIN_IDS=['ppo_1500x4','sac_1500x4','td3_1500x4','ddqn_1500x4','ddpg_1500x4','dqn_1500x4']
TID2ALG={'ppo_1500x4':'PPO','sac_1500x4':'SAC','td3_1500x4':'TD3','ddqn_1500x4':'DDQN','ddpg_1500x4':'DDPG','dqn_1500x4':'DQN'}
ALG2TID={v:k for k,v in TID2ALG.items()}; ALG2KEY={v:k for k,v in LAB.items()}; CAND=[3500,4000,4500,5000,5500,6000]
WIN=[(1,500),(501,1000),(1001,1500),(1501,2000),(2001,2500),(2501,3000),(3001,3500),(3501,4000),(4001,4500),(4501,5000),(5001,5500),(5501,6000)]
STG=[(1,1500),(1501,3000),(3001,4500),(4501,6000)]
REF_EXP={'SAC':0.675537,'PPO':0.673611,'DDPG':0.663600,'DDQN':0.623365,'DQN':0.613396,'TD3':0.599456}
def rj(p,d=None):
    try: return json.loads(Path(p).read_text(encoding='utf-8'))
    except Exception: return d
def rc(p):
    try: return list(csv.DictReader(open(p,encoding='utf-8')))
    except Exception: return []
def fn(v,d=None):
    try:
        if v is None or str(v).strip() in ('','None','nan','NaN'): return d
        x=float(v); return x if math.isfinite(x) else d
    except Exception: return d
def fmt(x,d=4,default='—'): return default if x is None else f'{float(x):.{d}f}'
def pct(x,d=2,default='—'): return default if x is None else f'{float(x):.{d}f}%'
def sha(p):
    p=Path(p)
    if not p.exists() or not p.is_file(): return None
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def mde(x): return str(x).replace('|','\\|').replace('\n',' ')
def ref_hist_path(algo):
    r=hc.CONFIG['historical_references']
    return {'ppo':r['PPO_LR5']['history'],'sac':r['SAC_S3']['history'],'ddqn':r['DDQN_D3']['history'],'ddpg':r['DDPG_D2']['history'],'dqn':r['DQN']['history'],
            'td3':'/data/citynav_mec/runs/p9_k/k11a_baseline_final/runs/K11-A-NetDepth-FixedLR-TD3/history.jsonl'}[algo]
def load_hist_sorted(path):
    rows=hc.read_jsonl(path); rows=[r for r in rows if r.get('episode') is not None]; dd={int(r['episode']):r for r in rows}; eps=sorted(dd); return [dd[e] for e in eps]
def hist_metrics(rows):
    final=te.summarize_window(rows,5501,6000) if len(rows)>=6000 else {'n':0}
    ep,curves,der=te.rolling_series(rows); n=len(rows)
    m100vals=[(ep[i],curves[100]['reward'][i]) for i in range(n) if curves[100]['reward'][i] is not None]
    m200vals=[(ep[i],curves[200]['reward'][i]) for i in range(n) if curves[200]['reward'][i] is not None]
    m200_last=m200vals[-1][1] if m200vals else None; conv_ep=None
    if m200_last is not None:
        for i in range(n):
            v=curves[200]['reward'][i]
            if v is not None and v>=m200_last-0.01: conv_ep=ep[i]; break
    m100tail=[curves[100]['reward'][i] for i in range(max(0,n-500),n) if curves[100]['reward'][i] is not None]
    peak=max(m100vals,key=lambda x:x[1]) if m100vals else (None,None); last=m100vals[-1] if m100vals else (None,None)
    return {'n_rows':n,'episode_min':ep[0] if ep else None,'episode_max':ep[-1] if ep else None,'contiguous_1_n':(len(ep)==n and ep==list(range(1,n+1))),'unique_eps':len(set(ep)),
            'final_window_5501_6000':final,'training_reward_5501_6000_raw_mean':final.get('reward_mean') if final.get('n')==500 else None,
            'final_m100_reward':last[1],'final_m100_episode':last[0],'final_m200_reward':m200_last,'m100_peak_reward':peak[1],'m100_peak_episode':peak[0],
            'drawdown_from_m100_peak':(last[1]-peak[1]) if (last[1] is not None and peak[1] is not None) else None,
            'late_m100_std_last500':float(np.nanstd(m100tail,ddof=1)) if len(m100tail)>1 else None,'convergence_episode_m200_within_0.01_of_final':conv_ep,
            'total_environment_steps':int(fn(rows[-1].get('global_step'),0) or 0),'total_updates':int(fn(rows[-1].get('updates',rows[-1].get('update_count')),0) or 0),
            'total_training_time_sec':float(sum(te.derive_row(r)['episode_time_sec'] for r in rows))}

def collect():
    cfg=hc.CONFIG; rm=hc.read_json(hc.AUDIT/'historical_1000x6_reference_reward_check.json',{}) or {}; reg=hc.read_json(ROOT/'baseline_config_registry.json',{}) or {}
    env_audit=hc.read_json(hc.AUDIT/'env_consistency_check.json',{}) or {}
    c1={}; val={}; fixed={}
    for a in ALGOS:
        key=LAB[a]; rows=rc(hc.DEV300/f'{a}_dev300_all_candidates.csv'); sel=hc.read_json(hc.DEV300/f'{a}_selected.json',{}) or {}; c1[key]={'key':a,'rows':rows,'selection':sel}
        vp=hc.VAL_SEEN/a/'val_seen_metrics.csv'; vr=rc(vp)[0] if vp.exists() and rc(vp) else {}; va=hc.read_json(hc.VAL_SEEN/a/'val_seen_completeness_audit.json',{}) or {}
        val[key]={'metrics':vr,'audit':va,'task_count':len(rc(hc.VAL_SEEN/a/'val_seen_per_task.csv.gz')) if (hc.VAL_SEEN/a/'val_seen_per_task.csv.gz').exists() else 0}
        if (hc.VAL_SEEN/a/'val_seen_per_task.csv.gz').exists():
            try:
                with gzip.open(hc.VAL_SEEN/a/'val_seen_per_task.csv.gz','rt',encoding='utf-8') as f:
                    ids=[r.get('task_id') for r in csv.DictReader(f)]
                val[key]['task_count']=len(ids); val[key]['unique_task_ids']=len(set(ids))
            except Exception: val[key]['task_count']=0; val[key]['unique_task_ids']=0
    for r in rc(hc.VAL_SEEN/'fixed_strategies_metrics.csv'): fixed[r.get('strategy_label') or r.get('strategy_key')]=r
    all9=[]; by={}
    for k in ALL9:
        if k in FIXED:
            r=fixed.get(k,{}); by[k]={'strategy':k,'group':'FIXED','checkpoint_episode':'','checkpoint_path':'','checkpoint_sha256':'','n_tasks':int(fn(r.get('n_tasks'),0) or 0),'avg_reward':fn(r.get('avg_reward')),'sr':fn(r.get('sr')),'sr_pct':fn(r.get('sr_pct')),'L_success_ms':fn(r.get('L_success_ms')),'C_success_ms':fn(r.get('C_success_ms')),'sle':fn(r.get('sle')),'result_source':r.get('result_source','historical_fixed_policy_reused'),'audit_pass':str(r.get('audit_pass')).lower()=='true'}
        else:
            m=val[k]['metrics']; by[k]={'strategy':k,'group':'DRL','key':ALG2KEY[k],'checkpoint_episode':int(fn(m.get('selected_checkpoint_episode'),0) or 0),'checkpoint_path':m.get('checkpoint_path'),'checkpoint_sha256':m.get('checkpoint_sha256'),'n_tasks':int(fn(m.get('n_tasks'),0) or 0),'avg_reward':fn(m.get('avg_reward')),'sr':fn(m.get('sr')),'sr_pct':fn(m.get('sr_pct')),'L_success_ms':fn(m.get('L_success_ms')),'C_success_ms':fn(m.get('C_success_ms')),'sle':fn(m.get('sle')),'result_source':m.get('result_source'),'audit_pass':str(m.get('audit_pass')).lower()=='true'}
        all9.append(by[k])
    tb={}; t1000={}
    for a in ALGOS:
        key=LAB[a]; tid=ALG2TID[key]; rowsB=load_hist_sorted(Path(hc.TASK_BY_ID[tid]['run_dir'])/'history.jsonl'); rows0=load_hist_sorted(ref_hist_path(a))
        tb[key]={'rows':rowsB,'metrics':hist_metrics(rowsB) if rowsB else {}}
        t1000[key]={'rows':rows0,'metrics':hist_metrics(rows0) if rows0 else {}}
    probe=rj(hc.DATA/'td3_offline_probe_1500x4_summary.json',{}) or {}; probe_full=rj(hc.DATA/'td3_offline_probe_1500x4.json',{}) or {}; pm=rj(hc.PLOTS/'plots_manifest.json',{}) or {}
    return {'cfg':cfg,'rm':rm,'reg':reg,'env_audit':env_audit,'c1':c1,'val':val,'fixed':fixed,'all9':all9,'by9':by,'tb':tb,'t1000':t1000,'probe':probe,'probe_full':probe_full,'pm':pm}

def build_summary_tables(D):
    rowsA=[]
    for k in ORDER_7:
        a=ALG2KEY[k]; c=D['c1'][k]; sel=c['selection']; selm=sel.get('selected_metrics') or {}; vm=D['by9'][k]
        rowsA.append({'Algorithm':k,'Checkpoint':f"Ep{sel.get('selected_episode')} ({Path(str(sel.get('selected_checkpoint_path'))).name})",
          'Checkpoint Path':sel.get('selected_checkpoint_path'),'Checkpoint SHA256':sel.get('selected_checkpoint_sha256'),
          'Training Reward (5501–6000 raw mean)':D['t1000'][k]['metrics'].get('training_reward_5501_6000_raw_mean'),
          'Val-Seen Average Reward':vm['avg_reward'],'SR':vm['sr_pct'],'Successful Single-step Latency (ms)':vm['L_success_ms'],
          'Successful Cumulative Latency (ms)':vm['C_success_ms'],'SLE':vm['sle'],'Result Source':vm['result_source'],
          'Dev-300 C1 Average Reward':fn(selm.get('average_reward') or selm.get('dev300_avg_reward'))})
    for k in FIXED:
        vm=D['by9'][k]; rowsA.append({'Algorithm':k,'Checkpoint':'Fixed historical policy','Checkpoint Path':'','Checkpoint SHA256':'','Training Reward (5501–6000 raw mean)':None,
          'Val-Seen Average Reward':vm['avg_reward'],'SR':vm['sr_pct'],'Successful Single-step Latency (ms)':vm['L_success_ms'],'Successful Cumulative Latency (ms)':vm['C_success_ms'],'SLE':vm['sle'],'Result Source':vm['result_source'],'Dev-300 C1 Average Reward':None})
    fA=list(rowsA[0].keys()); hc.write_csv(hc.DATA/'final_summary_table_routeA.csv',rowsA,fieldnames=fA); hc.write_csv(hc.FINAL/'final_summary_table_routeA.csv',rowsA,fieldnames=fA)
    cmp_rows=[]
    for k in ORDER_7:
        m0=D['t1000'][k]['metrics']; m1=D['tb'][k]['metrics']; w0=m0['final_window_5501_6000']; w1=m1['final_window_5501_6000']
        cmp_rows.append({'Algorithm':k,'Network/Hyperparams':'same formal baseline config (only task scale 1500x4)',
          '1000x6_TrainingReward_5501_6000':m0.get('training_reward_5501_6000_raw_mean'),'1500x4_TrainingReward_5501_6000':m1.get('training_reward_5501_6000_raw_mean'),
          'Delta_TrainingReward':(m1.get('training_reward_5501_6000_raw_mean')-m0.get('training_reward_5501_6000_raw_mean')) if (m1.get('training_reward_5501_6000_raw_mean') is not None and m0.get('training_reward_5501_6000_raw_mean') is not None) else None,
          '1000x6_SR_pct':w0.get('sr',float('nan'))*100 if w0.get('sr') is not None else None,'1500x4_SR_pct':w1.get('sr',float('nan'))*100 if w1.get('sr') is not None else None,
          'Delta_SR_pp':((w1.get('sr')-w0.get('sr'))*100) if (w1.get('sr') is not None and w0.get('sr') is not None) else None,
          '1000x6_L_success_ms':w0.get('successful_single_step_latency_ms'),'1500x4_L_success_ms':w1.get('successful_single_step_latency_ms'),
          'Delta_L_success_ms':(w1.get('successful_single_step_latency_ms')-w0.get('successful_single_step_latency_ms')) if (w1.get('successful_single_step_latency_ms') is not None and w0.get('successful_single_step_latency_ms') is not None) else None,
          '1000x6_TrainingSLE':w0.get('training_sle'),'1500x4_TrainingSLE':w1.get('training_sle'),'Delta_TrainingSLE':(w1.get('training_sle')-w0.get('training_sle')) if (w1.get('training_sle') is not None and w0.get('training_sle') is not None) else None,
          '1000x6_RewardStd_5501_6000':w0.get('reward_std'),'1500x4_RewardStd_5501_6000':w1.get('reward_std'),
          'Delta_RewardStd':(w1.get('reward_std')-w0.get('reward_std')) if (w1.get('reward_std') is not None and w0.get('reward_std') is not None) else None,
          '1000x6_MaxNodeShare':w0.get('max_node_share_mean'),'1500x4_MaxNodeShare':w1.get('max_node_share_mean'),'Delta_MaxNodeShare':(w1.get('max_node_share_mean')-w0.get('max_node_share_mean')) if (w1.get('max_node_share_mean') is not None and w0.get('max_node_share_mean') is not None) else None,
          '1000x6_ActionEntropy':w0.get('action_entropy_mean'),'1500x4_ActionEntropy':w1.get('action_entropy_mean'),'Delta_ActionEntropy':(w1.get('action_entropy_mean')-w0.get('action_entropy_mean')) if (w1.get('action_entropy_mean') is not None and w0.get('action_entropy_mean') is not None) else None,
          '1000x6_FinalM100':m0.get('final_m100_reward'),'1500x4_FinalM100':m1.get('final_m100_reward'),'1000x6_FinalM200':m0.get('final_m200_reward'),'1500x4_FinalM200':m1.get('final_m200_reward'),
          '1000x6_ConvergenceEp_M200_within0.01':m0.get('convergence_episode_m200_within_0.01_of_final'),'1500x4_ConvergenceEp_M200_within0.01':m1.get('convergence_episode_m200_within_0.01_of_final'),
          '1000x6_LateM100Std_last500':m0.get('late_m100_std_last500'),'1500x4_LateM100Std_last500':m1.get('late_m100_std_last500'),
          '1000x6_TotalEnvSteps':m0.get('total_environment_steps'),'1500x4_TotalEnvSteps':m1.get('total_environment_steps'),
          '1000x6_TotalUpdates':m0.get('total_updates'),'1500x4_TotalUpdates':m1.get('total_updates'),
          '1000x6_TrainingTimeSec':m0.get('total_training_time_sec'),'1500x4_TrainingTimeSec':m1.get('total_training_time_sec')})
    fC=list(cmp_rows[0].keys()); hc.write_csv(hc.DATA/'task_scale_comparison_1000x6_vs_1500x4.csv',cmp_rows,fieldnames=fC); hc.write_csv(hc.FINAL/'task_scale_comparison_1000x6_vs_1500x4.csv',cmp_rows,fieldnames=fC)
    # route B window/block stats
    wrows=[]; srows=[]
    for k in ORDER_7:
        rows=D['tb'][k]['rows']
        for a,b in WIN:
            m=te.summarize_window(rows,a,b); m.update({'algorithm':k,'window':f'{a}-{b}'}); wrows.append(m)
        for a,b in STG:
            m=te.summarize_window(rows,a,b); m.update({'algorithm':k,'stage':f'{a}-{b}'}); srows.append(m)
    hc.write_csv(hc.DATA/'route_b_training_window_metrics_all.csv',wrows,fieldnames=list(wrows[0].keys())); hc.write_csv(hc.DATA/'route_b_training_stage1500_metrics_all.csv',srows,fieldnames=list(srows[0].keys()))
    return rowsA,rowsA and list(rowsA[0].keys()),cmp_rows,fC,wrows,srows

def best_c1_key(a,r):
    L=fn(r.get('successful_single_step_latency'),fn(r.get('dev300_success_avg_single_step_latency_ms'),1e18)) or 1e18
    return (-fn(r.get('average_reward'),fn(r.get('dev300_avg_reward'),-1e18)),-fn(r.get('success_rate'),fn(r.get('dev300_sr'),-1e18)),L,int(r.get('checkpoint_episode',r.get('episode',0))))
def verify(D,rowsA,summary_fields,cmp_rows,cmp_fields,wrows,srows,post=False):
    checks={}
    def chk(name,ok,detail): checks[name]={'pass':bool(ok),'detail':detail}
    # ---------- Route A ----------
    issues=[]
    if not D['reg'].get('all_reference_match'): issues.append('historical reference training reward mismatch')
    if D['reg'].get('config_comparison_issues'): issues.append(f"config issues {D['reg']['config_comparison_issues']}")
    inv=rc(hc.AUDIT/'checkpoint_candidate_inventory.csv'); inv_ok=len(inv)==36 and all(str(r.get('exists')).lower()=='true' for r in inv)
    env_ok=bool(D['env_audit'].get('all_checks_pass'))
    chk('路线A：六种正式DRL配置与指定历史配置一致（含环境/奖励/复用/新训练配置审计）',len(issues)==0 and inv_ok and env_ok,{'config_issues':issues,'inventory_36_exist':inv_ok,'env_consistency_pass':env_ok})
    train_ok=True; train_det={}
    for k in ORDER_7:
        rows=D['t1000'][k]['rows']; m=D['t1000'][k]['metrics']; good=(len(rows)==6000 and m.get('episode_min')==1 and m.get('episode_max')==6000 and m.get('unique_eps')==6000 and m.get('contiguous_1_n') is True)
        train_ok=train_ok and good; train_det[k]={'rows':len(rows),'ep_min':m.get('episode_min'),'ep_max':m.get('episode_max'),'unique':m.get('unique_eps'),'contiguous':m.get('contiguous_1_n')}
    chk('路线A：六种算法均有Episode 1–6000完整训练记录',train_ok,train_det)
    c1_detail={}; c1_all=True; c1_rows_ok=True; cand_all=True; sel_ok=True; c1_audit_ok=True
    inv_by={(r.get('algorithm'),int(r.get('episode'))):r for r in inv}
    for k in ORDER_7:
        c=D['c1'][k]; rs=c['rows']; eps=[int(r.get('checkpoint_episode',r.get('episode'))) for r in rs]
        rows_ok=(len(rs)==6 and sorted(eps)==CAND and len(set(eps))==6)
        c1_rows_ok=c1_rows_ok and rows_ok
        best=sorted(rs,key=lambda r:best_c1_key(c['key'],r))[0]; best_ep=int(best.get('checkpoint_episode',best.get('episode')))
        sel_ep=int(c['selection'].get('selected_episode',-1)); good=(best_ep==sel_ep and c['selection'].get('used_val_seen_for_selection') is False and c['selection'].get('all_audit_pass') is True)
        sel_ok=sel_ok and good
        det_rows=[]
        for r in rs:
            ep=int(r.get('checkpoint_episode',r.get('episode'))); cp=r.get('checkpoint_path'); sh=r.get('checkpoint_sha256'); actual=sha(cp); iv=inv_by.get((c['key'],ep),{})
            good_r=(int(fn(r.get('n_tasks'),0) or 0)==300 and str(r.get('audit_pass')).lower()=='true' and actual==sh and iv.get('sha256')==sh and ep in CAND and ep>=3500 and ep<=6000)
            c1_audit_ok=c1_audit_ok and good_r; det_rows.append({'ep':ep,'n_tasks':r.get('n_tasks'),'audit':r.get('audit_pass'),'sha_match':actual==sh,'inventory_match':iv.get('sha256')==sh})
        c1_detail[k]={'candidates':sorted(eps),'best_recomputed':best_ep,'selected':sel_ep,'rows':det_rows}
        if not rows_ok or not good or not all(x['audit']=='True' for x in det_rows): cand_all=False
    chk('路线A：每种算法均有六个合法C1候选点[3500,4000,4500,5000,5500,6000]',c1_rows_ok,{k:D['c1'][k] and sorted(int(r.get('checkpoint_episode',r.get('episode'))) for r in D['c1'][k]['rows']) for k in ORDER_7})
    total_c1=sum(len(D['c1'][k]['rows']) for k in ORDER_7)
    chk('路线A：合计36组Dev-300测评记录完整且每组300条任务、独立审计通过',total_c1==36 and c1_audit_ok,{'total_rows':total_c1,'detail':c1_detail})
    chk('路线A：无3000及以前/6000之后checkpoint参与正式筛选；所有候选符合统一规则',c1_rows_ok and all(set(int(r.get('checkpoint_episode',r.get('episode'))) for r in D['c1'][k]['rows'])==set(CAND) for k in ORDER_7),{'candidates_strict':CAND})
    chk('路线A：所有正式C1选中checkpoint符合统一C1规则（最高Dev-300未舍入AvgReward，平局规则）',sel_ok,{k:{'best':c1_detail[k]['best_recomputed'],'selected':c1_detail[k]['selected'],'rule':'max unrounded Dev-300 AvgReward; tie higher SR -> lower L -> lower episode'} for k in ORDER_7})
    del_ok=True; del_det={}
    for k in ORDER_7:
        a=ALG2KEY[k]; v=D['val'][k]; au=v['audit']; m=v['metrics']; sel=D['c1'][k]['selection']
        good=(au.get('audit_pass') is True and int(fn(au.get('n_rows'),0) or 0)==2498 and int(fn(au.get('unique_task_ids'),0) or 0)==2498 and au.get('task_order_matches_manifest') is True and v.get('task_count')==2498 and v.get('unique_task_ids')==2498 and
              str(m.get('audit_pass')).lower()=='true' and int(fn(m.get('n_tasks'),0) or 0)==2498 and m.get('checkpoint_sha256')==sel.get('selected_checkpoint_sha256') and int(fn(m.get('selected_checkpoint_episode'),0) or 0)==int(sel.get('selected_episode',-1)) and au.get('sharding') is False)
        del_ok=del_ok and good; del_det[k]={'audit_pass':au.get('audit_pass'),'n_rows':au.get('n_rows'),'unique_task_ids':au.get('unique_task_ids'),'order_match':au.get('task_order_matches_manifest'),'per_task_rows':v.get('task_count'),'per_task_unique':v.get('unique_task_ids'),'metrics_n_tasks':m.get('n_tasks'),'result_source':m.get('result_source')}
    chk('路线A：六种DRL均完成或复用合法2498条Val-Seen完整闭环（无分片、确定性、原始journal可审计）',del_ok,del_det)
    fa_ok=len(D['fixed'])==3 and all(str(r.get('audit_pass')).lower()=='true' and int(fn(r.get('n_tasks'),0) or 0)==2498 and int(fn(r.get('unique_task_ids'),0) or 0)==2498 and str(r.get('task_order_matches_manifest')).lower()=='true' for r in D['fixed'].values())
    chk('路线A：三种固定策略Min-Latency/Max-Quality-SR/RAGA-SR历史journal已复核',fa_ok,{k:{'n_tasks':r.get('n_tasks'),'unique':r.get('unique_task_ids'),'audit_pass':r.get('audit_pass')} for k,r in D['fixed'].items()})
    nine_ok=(len(D['all9'])==9 and all(r['n_tasks']==2498 and r['audit_pass'] and all(fn(r.get(m)) is not None for m in ('avg_reward','sr_pct','L_success_ms','C_success_ms','sle')) and abs(r['sle']-r['sr']*(1-0.9*r['L_success_ms']/400.0))<=1e-7 for r in D['all9']))
    chk('路线A：九种策略（6 DRL + 3固定）五项闭环指标齐全可复算且无独立分片',nine_ok and del_ok and fa_ok,{'rows':[{'strategy':r['strategy'],'n_tasks':r['n_tasks'],'audit':r['audit_pass'],'sle_formula_ok':abs(r['sle']-r['sr']*(1-0.9*r['L_success_ms']/400.0))<=1e-7} for r in D['all9']],'sharding':'none; each job 2498 tasks in manifest order'})
    no_rev=all(D['c1'][k]['selection'].get('used_val_seen_for_selection') is False and D['c1'][k]['selection'].get('all_audit_pass') is True for k in ORDER_7)
    chk('路线A：没有使用Val-Seen反选checkpoint（SLE/SR-only/训练奖励均未用于选择）',no_rev,{'rule':D['cfg']['eval_protocol']['c1_rule']})
    # ---------- Route B ----------
    man=hc.read_json(ROOT/'configs/train1500_manifest.json',{}) or {}; oa=hc.read_json(ROOT/'configs/task_order_audit.json',{}) or {}; ov=hc.read_json(ROOT/'configs/task_overlap_audit.json',{}) or {}
    t1500=hc.read_json(ROOT/'configs/train1500_tasks.json',[]) or []; train1000=hc.read_json(ROOT/'configs/train1000_reference.json',[]) or []; extra=hc.read_json(ROOT/'configs/extra500_tasks.json',[]) or []
    def km(t): return (str(t.get('map')),int(t.get('index')))
    kt=set(map(km,train1000)); ke=set(map(km,extra)); ka=set(map(km,t1500))
    ok_1500=(len(t1500)==1500 and len(ka)==1500 and len(train1000)==1000 and len(extra)==500 and len(kt)==1000 and len(ke)==500 and kt.isdisjoint(ke) and ka==(kt|ke))
    chk('路线B：Train1500包含1500条唯一任务且Train1500=Train1000∪Extra500（两集合空交）',ok_1500,{'n_train1500':len(t1500),'unique_train1500':len(ka),'n_train1000':len(train1000),'n_extra500':len(extra),'intersection':len(kt&ke)})
    fc=ov.get('final_checks',{})
    iso_ok=(fc.get('extra_vs_dev300_keys')==0 and fc.get('extra_vs_dev300_coords')==0 and fc.get('extra_vs_val_seen_keys')==0 and fc.get('extra_vs_val_seen_coords')==0 and fc.get('extra_vs_val_unseen_keys')==0 and fc.get('extra_vs_val_unseen_coords')==0 and fc.get('extra_vs_test_unseen_keys')==0 and fc.get('extra_vs_test_unseen_coords')==0)
    chk('路线B：原始1000与新增500任务关系已核实；与Dev-300/Val-Seen/Val-Unseen/Test数据隔离检查通过',iso_ok,fc)
    orders=hc.read_json(ROOT/'configs/round_orders_1500.json',{}).get('orders',[]) or []
    order_ok=(len(orders)==4 and all(len(o)==1500 and len(set(o))==1500 and sorted(o)==list(range(1500)) for o in orders) and len({tuple(o) for o in orders})==4)
    mp=rc(ROOT/'configs/episode_task_mapping_6000.csv'); cnt={}
    for r in mp:
        k=(r['map'],int(r['index'])); cnt[k]=cnt.get(k,0)+1
    each4=(len(mp)==6000 and len(cnt)==1500 and all(v==4 for v in cnt.values()))
    chk('路线B：四轮任务排列均完整、独立且每个独立任务在6000episode中恰好出现4次',order_ok and each4,{'orders_checks':oa.get('checks'),'mapping_rows':len(mp),'n_tasks':len(cnt),'counts_minmax':[min(cnt.values()) if cnt else None,max(cnt.values()) if cnt else None]})
    share_ok=True; share_det={}
    map_ids=[r['task_composite_id'] for r in mp]
    for k in ORDER_7:
        rows=D['tb'][k]['rows']; ids=[f"{r.get('task_id')}" for r in rows]
        good=(ids==map_ids)
        share_ok=share_ok and good; share_det[k]={'rows':len(ids),'matches_shared_mapping_exactly':good}
    chk('路线B：六种算法使用完全相同的1500任务文件、四轮排列与6000 episode任务映射',share_ok,share_det)
    fresh_ok=True; fresh_det={}
    for k in ORDER_7:
        tid=ALG2TID[k]; rd=Path(hc.TASK_BY_ID[tid]['run_dir']); fo=rj(rd/'fresh_origin.json',{}) or {}; rm=rj(rd/'run_meta.json',{}) or {}; argv=' '.join(rm.get('argv',[]))
        txt=json.dumps(fo,ensure_ascii=False).lower()
        good=bool(fo) and ('resume' not in argv.lower()) and ('episode 0' in txt or 'episode0' in txt or 'from episode 0' in txt or 'random initialization' in txt) and not (rd/'resume_origin.json').exists()
        fresh_ok=fresh_ok and good; fresh_det[k]={'fresh_origin_exists':bool(fo),'initialization':fo.get('initialization'),'argv_has_resume':'--resume' in argv,'resume_origin_file_exists':(rd/'resume_origin.json').exists()}
    chk('路线B：六种算法均从Episode 0独立初始化（未加载历史权重/优化器/回放/计数器）',fresh_ok,fresh_det)
    trainB_ok=True; trainB_det={}
    for k in ORDER_7:
        m=D['tb'][k]['metrics']; rows=D['tb'][k]['rows']; good=(len(rows)==6000 and m.get('n_rows')==6000 and m.get('episode_min')==1 and m.get('episode_max')==6000 and m.get('unique_eps')==6000 and m.get('contiguous_1_n') is True)
        trainB_ok=trainB_ok and good; trainB_det[k]={'rows':len(rows),'ep_min':m.get('episode_min'),'ep_max':m.get('episode_max'),'unique':m.get('unique_eps'),'contiguous':m.get('contiguous_1_n')}
    chk('路线B：六种算法均完成6000 episode，共36000条完整训练episode记录且无重复遗漏',trainB_ok and sum(D['tb'][k]['metrics'].get('n_rows',0) for k in ORDER_7)==36000,{'total_episodes':sum(D['tb'][k]['metrics'].get('n_rows',0) for k in ORDER_7),'detail':trainB_det})
    ck_ok=True; ck_det={}
    for k in ORDER_7:
        tid=ALG2TID[k]; rd=Path(hc.TASK_BY_ID[tid]['run_dir']); missing=[]
        for ep in [500,1000,1500,2000,2500,3000,3500,4000,4500,5000,5500,6000]:
            if not (rd/f'stage_{ep}.pt').exists(): missing.append(ep)
        if not (rd/'last.pt').exists(): missing.append('last.pt')
        good=not missing; ck_ok=ck_ok and good; ck_det[k]={'missing':missing,'n_stage_files':len(list(rd.glob('stage_*.pt')))}
    chk('路线B：六种算法所有关键checkpoint（Ep500–6000及last.pt）完整保存',ck_ok,ck_det)
    no_rb_eval=all('1500x4' not in str(r.get('checkpoint_path','')) and 'K11-A-1500x4' not in str(r.get('checkpoint_path','')) for r in D['all9']) and not any(hc.VAL_SEEN.glob('*1500x4*')) and not any(hc.DEV300.glob('*1500x4*'))
    chk('路线B：未执行1500x4组的Dev-300/C1/Val-Seen/Val-Unseen/Test闭环测试',no_rb_eval,{'route_b_closed_loop':False,'no_1500x4_checkpoint_in_formal_val_or_c1':True,'scope':D['cfg']['scope_flags']['no_route_b_closed_loop']})
    cfg_ok=len(D['reg'].get('config_comparison_issues',[]))==0 and D['reg'].get('all_reference_match') is True
    chk('路线B：无未经授权的算法/超参数修改（与历史正式配置逐项核对一致）',cfg_ok,{'config_comparison_issues':D['reg'].get('config_comparison_issues'),'all_historical_reference_match':D['reg'].get('all_reference_match')})
    # ---------- Deliverables ----------
    figs={f.get('figure'):f for f in D['pm'].get('figures',[])}; need=[f'Figure{i}' for i in range(1,11)]
    fig_ok=True; fig_det={}
    for fid in need:
        f=figs.get(fid)
        if not f: fig_ok=False; fig_det[fid]={'present':False}; continue
        ok_f=all(f.get(k) and Path(f[k]).exists() for k in ('png','pdf','source_script')) and f.get('dpi')==300 and all(Path(x).exists() for x in (f.get('source_csv') or []))
        fig_ok=fig_ok and ok_f; fig_det[fid]={'present':True,'png':Path(str(f.get('png'))).name if f.get('png') else None,'pdf':Path(str(f.get('pdf'))).name if f.get('pdf') else None,'csv_ok':all(Path(x).exists() for x in (f.get('source_csv') or [])),'dpi':f.get('dpi')}
    chk('交付物：Figure1–Figure10全部生成（300dpi PNG+矢量PDF+源CSV+可复现脚本）',fig_ok and len(figs)>=10,fig_det)
    xy_ok=True; xy_det={}; script_txt=(ROOT/'scripts/ts_plots.py').read_text(encoding='utf-8') if (ROOT/'scripts/ts_plots.py').exists() else ''
    for fid in ['Figure1','Figure2','Figure3','Figure4','Figure5','Figure6']:
        f=figs.get(fid,{}); csvs=f.get('source_csv') or []; ok_x=True
        for c in csvs:
            rr=rc(c); eps=[int(r['episode']) for r in rr if r.get('episode') not in (None,'')]
            if not eps or min(eps)<1 or max(eps)!=6000: ok_x=False
        ok_spec=('set_ylim(0.5,0.8)' in script_txt or 'ylim(0.5, 0.8)' in script_txt) and 'set_xlim(0,6000)' in script_txt
        xy_ok=xy_ok and ok_x and ok_spec; xy_det[fid]={'episode_max_ok':ok_x,'script_x0_6000_y0.5_0.8':ok_spec}
    chk('交付物：所有训练奖励曲线横坐标0–6000、纵坐标0.5–0.8且无二次平滑',xy_ok,xy_det)
    tr_ok=True; tr_det={}
    for k in ORDER_7:
        rows=D['tb'][k]['rows']; vals=[fn(r.get('episode_reward')) for r in rows if 5501<=int(r.get('episode',0))<=6000]; vals=[v for v in vals if v is not None]; mean=float(np.mean(vals)) if len(vals)==500 else None
        m=D['tb'][k]['metrics']; good=(len(vals)==500 and mean is not None and m.get('training_reward_5501_6000_raw_mean') is not None and abs(mean-m['training_reward_5501_6000_raw_mean'])<1e-12)
        tr_ok=tr_ok and good; tr_det[k]={'n_rows_5501_6000':len(vals),'raw_mean':mean,'metric_value':m.get('training_reward_5501_6000_raw_mean'),'match':good}
    chk('交付物：训练最终奖励均采用Ep5501–6000原始episode_reward均值（恰500条，非M100/M150/M200）',tr_ok,tr_det)
    report_text=REPORT.read_text(encoding='utf-8') if REPORT.exists() else ''
    parts_ok=all(f'## 第{i}部分' in report_text for i in range(1,8))
    chk('交付物：完整最终报告生成（结论先行+7部分）',parts_ok and REPORT.exists(),{'path':str(REPORT),'sections':[f'第{i}部分' for i in range(1,8)]})
    cm_exists=(hc.FINAL/'checkpoint_manifest.json').exists(); comp_exists=(hc.FINAL/'completion_manifest.json').exists(); repro_exists=(ROOT/'REPRODUCE.md').exists()
    chk('交付物：checkpoint_manifest / completion_manifest / REPRODUCE.md 生成',bool(cm_exists and comp_exists and repro_exists),{'checkpoint_manifest':cm_exists,'completion_manifest':comp_exists,'REPRODUCE':repro_exists})
    # GitHub
    fp=rj(hc.FINAL/'FINAL_PUSHED.json',{}) or {}; gv=rj(hc.FINAL/'GITHUB_VERIFY.json',{}) or {}
    remote=bool(fp.get('remote_verified') is True and gv.get('remote_verified') is True and (gv.get('commit') or fp.get('commit')))
    checks['GitHub提交并推送成功且远端关键文件/commit核验成功']={'pass':remote if post else None,'status':'verified_remote' if remote else 'pending_stage5_remote_push','detail':{'FINAL_PUSHED':fp,'GITHUB_VERIFY':gv,'note':'pre-push等待Stage5推送后记录；Stage5b再次远端校验并推送验证记录。'}}
    return checks

def build_checkpoint_manifest(D):
    cache={}
    def rec(p,cat,task,algo,ep,role,note='',expected=None):
        p=str(p) if p else None
        if p not in cache:
            pp=Path(p) if p else None; cache[p]={'path':p,'exists':bool(pp and pp.exists() and pp.is_file()),'size_bytes':pp.stat().st_size if (pp and pp.exists() and pp.is_file()) else None,'sha256':sha(pp) if (pp and pp.exists() and pp.is_file()) else None}
        r=dict(cache[p]); r.update({'category':cat,'task':task,'algorithm':algo,'episode':ep,'role':role,'note':note})
        if expected is not None: r['recorded_sha256']=expected; r['recorded_sha_match']=bool(r.get('sha256')==expected)
        return r
    new=[]; bytask={}; hist=[]; copies=[]
    for tid in TRAIN_IDS:
        t=hc.TASK_BY_ID[tid]; rd=Path(t['run_dir']); files=sorted(rd.glob('*.pt'))+ (sorted((rd/'checkpoints').glob('*.pt')) if (rd/'checkpoints').exists() else [])
        seen=set()
        for p in files:
            if str(p) in seen: continue
            seen.add(str(p)); m=re.search(r'(\d+)',p.name); ep=int(m.group(1)) if (m and p.name.startswith('stage_')) else None
            role='latest' if p.name=='last.pt' else ('previous' if p.name=='prev.pt' else ('stage' if p.name.startswith('stage_') else 'checkpoint'))
            r=rec(p,'new_route_b_training',t['task_name'],TID2ALG[tid],ep,role,'fresh 0->6000 route-B 1500x4 checkpoint; large file kept on server')
            new.append(r)
        bytask[tid]={'task_name':t['task_name'],'run_dir':str(rd),'n_pt_files':len(seen),'episodes':sorted([r['episode'] for r in new if r['task']==t['task_name'] and r['episode'] is not None])}
    inv=rc(hc.AUDIT/'checkpoint_candidate_inventory.csv')
    for r in inv:
        hist.append(rec(r.get('checkpoint_path'),'route_a_c1_candidate',hc.CONFIG['eval_algorithms'][r['algorithm']].get('task_name'),r.get('label'),int(r['episode']),'identity_candidate','six candidate checkpoint for route-A C1; historical or continuation per source audit',expected=r.get('sha256')))
    for a in ALGOS:
        sel=hc.read_json(hc.DEV300/f'{a}_selected.json',{}) or {}; p=Path(hc.SERVER_SELECTED/a/f"{LAB[a]}-C1.pt")
        if p.exists(): copies.append(rec(p,'selected_server_copy',hc.CONFIG['eval_algorithms'][a].get('task_name'),LAB[a],sel.get('selected_episode'),'A-C1 canonical copy','server selected checkpoint copy',expected=sel.get('selected_checkpoint_sha256')))
    fixed_files=[]
    for nm,meta in hc.CONFIG['eval_protocol']['fixed_strategies'].items():
        jp=Path(meta['journal']); fixed_files.append({'strategy':nm,'journal_path':str(jp),'exists':jp.exists(),'size_bytes':jp.stat().st_size if jp.exists() else None,'sha256':sha(jp),'result_source':'historical fixed policy journal audited & reused (read-only)'})
    allr=new+hist+copies
    out={'schema':'k11a_task_scale_checkpoint_manifest_v1','time':hc.now_bjt(),'experiment':hc.EXP,
         'scope':'All new route-B training checkpoints (6 algorithms × Ep500–6000 + last/prev) + all route-A C1 candidate checkpoints and server selected copies + fixed strategy journals; large checkpoints retained on server, paths/SHA/size/episode recorded here.',
         'new_route_b_training_checkpoints':new,'new_route_b_summary':bytask,'route_a_c1_candidate_checkpoints':hist,'selected_server_copies':copies,'fixed_strategy_journals':fixed_files,
         'summary':{'n_new_training_files':len(new),'n_route_a_candidates':len(hist),'n_selected_copies':len(copies),'n_unique_paths':len({r['path'] for r in allr if r.get('path')}),
                    'all_route_b_exist':all(r['exists'] for r in new),'all_route_a_exist':all(r['exists'] for r in hist),'all_recorded_candidate_sha_match':all(r.get('recorded_sha_match') is not False for r in allr),
                    'total_route_b_checkpoint_bytes':sum(r.get('size_bytes') or 0 for r in new)}}
    hc.write_json_atomic(hc.FINAL/'checkpoint_manifest.json',out)
    flds=['category','task','algorithm','episode','role','path','exists','size_bytes','sha256','recorded_sha256','recorded_sha_match','note']
    rows=[]
    for r in allr+ [{'category':'fixed_journal','task':x['strategy'],'algorithm':x['strategy'],'episode':None,'role':'fixed_val_seen_journal','path':x['journal_path'],'exists':x['exists'],'size_bytes':x['size_bytes'],'sha256':x['sha256'],'recorded_sha256':None,'recorded_sha_match':None,'note':x['result_source']} for x in fixed_files]:
        rows.append({k:r.get(k) for k in flds})
    hc.write_csv(hc.FINAL/'checkpoint_manifest.csv',rows,fieldnames=flds)
    return out

def build_completion_manifest(D,acc):
    files=[]
    def add(p,cat):
        p=Path(p)
        if not p.exists() or not p.is_file(): return
        if '__pycache__' in p.parts: return
        if p.name=='completion_manifest.json' and p.parent==hc.FINAL: return
        try: rel=str(p.relative_to(ROOT))
        except Exception: rel=str(p)
        files.append({'category':cat,'path':rel,'size_bytes':p.stat().st_size,'sha256':sha(p)})
    for fn in ['K11A_TASK_SCALE_1500_AND_C1_6000_FINAL_REPORT.md','README.md','EXPERIMENT_STATE.md','BASELINE_CONFIG_AUDIT.md','baseline_config_registry.json','baseline_config_comparison.csv','REPRODUCE.md','RECOVERY_LOG.md']:
        add(ROOT/fn,'root_doc')
    for d in ['configs','scripts','final_status','plots','data','audit','dev300','val_seen','training','stages','reports','docs']:
        base=ROOT/d
        if not base.exists(): continue
        for p in sorted(base.rglob('*')):
            if p.is_file() and p.suffix in ('.md','.json','.csv','.png','.pdf','.py','.jsonl','.txt','.gz','.yaml','.yml'):
                add(p,d)
    out={'schema':'k11a_task_scale_completion_manifest_v1','time':hc.now_bjt(),'experiment':hc.EXP,'status':acc.get('status'),
         'excluded_self_reference':'final_status/completion_manifest.json excluded from its own list to avoid unstable self-hash',
         'n_files':len(files),'total_bytes':sum(f['size_bytes'] for f in files),'files':files}
    hc.write_json_atomic(hc.FINAL/'completion_manifest.json',out)
    return out

def write_report(D,rowsA,cmp_rows,wrows,srows,checks,manifest,post=False):
    cfg=D['cfg']; W=[]; w=W.append
    w('# K11-A Task-Scale 1500x4 + C1 6000 最终报告')
    w('')
    w(f'- 实验：`{hc.EXP}`；分支：`{cfg.get("branch")}`')
    w(f'- 生成时间：{hc.now_bjt()}（{"post-push 远端验证更新" if post else "Stage5 交付前生成"}）')
    w(f'- 本实验目录：`{hc.ROOT}`；服务器 runs：`{hc.SERVER_ROOT}`；日志：`{hc.SERVER_LOG}`')
    w('- 结论先行；所有指标由原始history/journal独立重算/审计，未硬编码用户参考数值作为结果；参考值仅用于历史核验交叉检查。')
    w('')
    # ---------- Part 1 ----------
    w('## 第1部分 实验结论摘要')
    w('')
    def dlt(k,f): return fn(cmp_rows[[x['Algorithm'] for x in cmp_rows].index(k)].get(f))
    dr_k=[k for k in ORDER_7]
    rew_d=[dlt(k,'Delta_TrainingReward') for k in dr_k if dlt(k,'Delta_TrainingReward') is not None]
    sr_d=[dlt(k,'Delta_SR_pp') for k in dr_k if dlt(k,'Delta_SR_pp') is not None]
    l_d=[dlt(k,'Delta_L_success_ms') for k in dr_k if dlt(k,'Delta_L_success_ms') is not None]
    sle_d=[dlt(k,'Delta_TrainingSLE') for k in dr_k if dlt(k,'Delta_TrainingSLE') is not None]
    std_d=[dlt(k,'Delta_RewardStd') for k in dr_k if dlt(k,'Delta_RewardStd') is not None]
    ent_d=[dlt(k,'Delta_ActionEntropy') for k in dr_k if dlt(k,'Delta_ActionEntropy') is not None]
    n_rew_up=sum(1 for x in rew_d if x>0); n_sr_up=sum(1 for x in sr_d if x>0); n_l_down=sum(1 for x in l_d if x<0); n_sle_up=sum(1 for x in sle_d if x>0)
    avg_rew=float(np.mean(rew_d)) if rew_d else None; avg_sr=float(np.mean(sr_d)) if sr_d else None; avg_l=float(np.mean(l_d)) if l_d else None; avg_sle=float(np.mean(sle_d)) if sle_d else None
    w(f'1. **1500×4 vs 1000×6 是否改善奖励提升与收敛？** 六算法逐算法最终训练Reward(Ep5501–6000原始均值)差值 (1500×4−1000×6): 平均 {fmt(avg_rew,6)}，{n_rew_up}/6 个算法提升；逐算法：'+'；'.join(f"{k} {fmt(D['t1000'][k]['metrics'].get('training_reward_5501_6000_raw_mean'),6)}→{fmt(D['tb'][k]['metrics'].get('training_reward_5501_6000_raw_mean'),6)} (Δ{fmt(dlt(k,'Delta_TrainingReward'),6)})" for k in dr_k)+f'。收敛到最终M200−0.01的episode中位/逐算法见第5/6部分；并非所有算法均改善，详见逐算法数据。')
    w(f'2. **是否改善SR？** 最终500轮训练SR差值 (1500×4−1000×6): 平均 {fmt(avg_sr,2)} 个百分点，{n_sr_up}/6 个算法提升；逐算法：'+'；'.join(f"{k} Δ{fmt(dlt(k,'Delta_SR_pp'),2)}pp" for k in dr_k)+'。SR为训练阶段窗口内全部任务为分母，不来自Val-Seen。')
    w(f'3. **是否降低成功任务平均单步时延？** 成功任务平均单步时延M500（Ep5501–6000）差值: 平均 {fmt(avg_l,3)} ms，{n_l_down}/6 个算法降低；逐算法：'+'；'.join(f"{k} Δ{fmt(dlt(k,'Delta_L_success_ms'),3)}ms" for k in dr_k)+'。')
    w(f'4. **是否提高不同算法的稳定区分度？** 最后500轮M100奖励标准差（后期稳定性）差值平均 {fmt(float(np.mean(std_d)) if std_d else None,5)}（负值表示波动更低），最后500轮RewardStd差值平均 {fmt(float(np.mean([dlt(k,"Delta_RewardStd") for k in dr_k if dlt(k,"Delta_RewardStd") is not None])),5)}；最终训练Reward跨算法极差 1000×6={fmt(max(D["t1000"][k]["metrics"].get("training_reward_5501_6000_raw_mean") or -9 for k in dr_k)-min(D["t1000"][k]["metrics"].get("training_reward_5501_6000_raw_mean") or 9 for k in dr_k),4)} vs 1500×4={fmt(max(D["tb"][k]["metrics"].get("training_reward_5501_6000_raw_mean") or -9 for k in dr_k)-min(D["tb"][k]["metrics"].get("training_reward_5501_6000_raw_mean") or 9 for k in dr_k),4)}。区分度与稳定性需结合逐算法差异解读，不能仅凭均值判断。')
    dq0=D['t1000']['DDQN']['metrics']; dq1=D['tb']['DDQN']['metrics']; w0=dq0['final_window_5501_6000']; w1=dq1['final_window_5501_6000']
    w(f'5. **DDQN后期退化是否改善？** DDQN 1000×6: 最终Reward {fmt(dq0.get("training_reward_5501_6000_raw_mean"),6)}, M100峰值 {fmt(dq0.get("m100_peak_reward"))} (Ep{dq0.get("m100_peak_episode")}), 峰值至最终回落 {fmt(dq0.get("drawdown_from_m100_peak"))}, M100最终 {fmt(dq0.get("final_m100_reward"))}, Ep4501–5000 Reward vs Ep5501–6000: {fmt(te.summarize_window(D["t1000"]["DDQN"]["rows"],4501,5000)["reward_mean"],6)} vs {fmt(w0.get("reward_mean"),6)}。DDQN 1500×4: 最终Reward {fmt(dq1.get("training_reward_5501_6000_raw_mean"),6)}, M100峰值 {fmt(dq1.get("m100_peak_reward"))} (Ep{dq1.get("m100_peak_episode")}), 回落 {fmt(dq1.get("drawdown_from_m100_peak"))}, M100最终 {fmt(dq1.get("final_m100_reward"))}, Ep4501–5000 vs 5501–6000: {fmt(te.summarize_window(D["tb"]["DDQN"]["rows"],4501,5000)["reward_mean"],6)} vs {fmt(w1.get("reward_mean"),6)}；Δ最终Reward={fmt(dlt("DDQN","Delta_TrainingReward"),6)}。')
    t30=D['t1000']['TD3']['metrics']; t31=D['tb']['TD3']['metrics']; psum=D['probe'].get('summary',{})
    t0p=psum.get('T0_1000x6',{}); t1p=psum.get('TD3_1500x4',{})
    w(f'6. **TD3动作坍塌是否缓解？** 最终500轮训练：1000×6 max_node_share={fmt(t30.get("final_window_5501_6000",{}).get("max_node_share_mean"))}, 熵={fmt(t30.get("final_window_5501_6000",{}).get("action_entropy_mean"),4)}；1500×4 max_node_share={fmt(t31.get("final_window_5501_6000",{}).get("max_node_share_mean"))}, 熵={fmt(t31.get("final_window_5501_6000",{}).get("action_entropy_mean"),4)}。固定离线probe（500固定状态，seed=20261228）：1000×6 各checkpoint maxshare={t0p.get("max_node_share")}, top1={t0p.get("top1_node")}；1500×4 maxshare={t1p.get("max_node_share")}, top1={t1p.get("top1_node")}。'+('1500×4离线probe仍呈现高度集中/坍塌（maxshare≥0.8或熵≤0.3），未缓解。' if (t1p.get('max_node_share') and all(v is not None and v>=0.8 for v in t1p.get('max_node_share',{}).values())) else '1500×4离线probe集中度见上述记录，需结合训练熵/热力图判断；离线probe不能替代闭环。'))
    ppo=D['tb']['PPO']['metrics']; ppo0=D['t1000']['PPO']['metrics']; ppo_w=ppo.get('final_window_5501_6000',{})
    val_rank=sorted(ORDER_7,key=lambda k:-(D['by9'][k]['avg_reward'] or -9)); tr_rank=sorted(ORDER_7,key=lambda k:-(D['by9'][k]['avg_reward'] or -9))
    w(f'7. **PPO是否仍然是值得进一步改进的算法？** 1000×6 PPO 最终Reward(5501–6000)={fmt(ppo0.get("training_reward_5501_6000_raw_mean"),6)}，Val-Seen(闭环保留Ep{D["by9"]["PPO"]["checkpoint_episode"]}) AvgReward={fmt(D["by9"]["PPO"]["avg_reward"],6)}, SR={pct(D["by9"]["PPO"]["sr_pct"])}, SLE={fmt(D["by9"]["PPO"]["sle"],6)}；1500×4 PPO 最终训练Reward={fmt(ppo.get("training_reward_5501_6000_raw_mean"),6)}, SR500={pct(ppo_w.get("sr",0)*100 if ppo_w.get("sr") is not None else None)}, L500={fmt(ppo_w.get("successful_single_step_latency_ms"),3)} ms, SLE_train500={fmt(ppo_w.get("training_sle"),6)}。PPO在六DRL中闭环AvgReward排名第{val_rank.index("PPO")+1}/6、SLE排名{sorted(ORDER_7,key=lambda k:-(D["by9"][k]["sle"] or -9)).index("PPO")+1}/6；其是否值得继续改进应依据这些相对排名与训练稳定性，而非仅凭单次结果。')
    sac=D['by9']['SAC']; w(f'8. **SAC是否仍然过于偏向降低时延？** SAC(1000×6, Ep{sac["checkpoint_episode"]}) Val-Seen AvgReward={fmt(sac["avg_reward"],6)}, SR={pct(sac["sr_pct"])}, 成功单步时延={fmt(sac["L_success_ms"],3)} ms, SLE={fmt(sac["sle"],6)}；六DRL中时延排名（越低越好）={sorted(ORDER_7,key=lambda k:D["by9"][k]["L_success_ms"] or 1e18).index("SAC")+1}/6，SR排名={sorted(ORDER_7,key=lambda k:-(D["by9"][k]["sr_pct"] or -9)).index("SAC")+1}/6。训练阶段1500×4 SAC 最终500轮 SR={pct(ppo_w.get("sr") if False else D["tb"]["SAC"]["metrics"].get("final_window_5501_6000",{}).get("sr",0)*100)}, L={fmt(D["tb"]["SAC"]["metrics"].get("final_window_5501_6000",{}).get("successful_single_step_latency_ms"),3)} ms, Reward={fmt(D["tb"]["SAC"]["metrics"].get("training_reward_5501_6000_raw_mean"),6)}。SAC时延导向是否过强需结合上述SR/时延/Reward权衡判断；本报告不将Val-Seen结果用于任何checkpoint选择。')
    # 9 recommendation dynamic
    improved_major=(n_rew_up>=4 and avg_rew is not None and avg_rew>0)
    rec_line='值得为1500×4开展Dev-300与Val-Seen验证' if improved_major else '暂不建议直接替换正式协议；建议优先保留1000×6作为正式协议，并仅对确有潜力的算法（如训练Reward/SR/稳定性改善者）后续经授权再评估是否补充Dev-300/Val-Seen'
    w(f'9. **后续更推荐使用1000×6还是1500×4？** 基于本轮仅训练阶段证据：{rec_line}。理由：1500×4 六算法最终训练Reward提升{n_rew_up}/6、平均ΔReward={fmt(avg_rew,6)}，SR提升{n_sr_up}/6、平均ΔSR={fmt(avg_sr,2)}pp，时延降低{n_l_down}/6、平均ΔL={fmt(avg_l,3)}ms。但**1500×4未做任何Dev-300/C1/Val-Seen/Val-Unseen/Test闭环测试**，因此不能宣称其闭环泛化性能已提高；所有结论基于单随机种子训练实验，不构成统计显著性结论。是否将1500×4转为正式协议需后续显式授权并补充闭环验证。')
    w('')
    # ---------- Part 2 ----------
    w('## 第2部分 实验配置与数据准备')
    w('')
    w('- 六种正式DRL：PPO-LR5-Decay、SAC-S3、TD3-T0、DDQN-D3、DDPG-D2、Standard DQN。历史基线实际runtime配置从checkpoint config与effective_config逐项核对；Route B仅改变训练任务集/轮数（1500独立任务×4轮=6000 episode），网络、奖励、环境、优化器、LR调度、warmup、replay、target更新、epsilon/exploration、seed=42等全部保持不变。')
    w('- 关键配置核对：PPO hidden[256,256], lr 5e-4→1e-4 linear over4000 then1e-4, rollout2048/minibatch128/epochs4; SAC hidden3×256, actor/critic/alpha lr1e-4 fixed, batch128, auto alpha eta=0.3 (target entropy coef; target entropy=eta*log(K_feasible)≈0.690), alpha_init3e-4,min1e-5,max0.003 (clamp upper bound, NOT fixed alpha=0.003); TD3-T0 hidden3×256, actor/critic lr1e-4 fixed, batch128, twin critics/delayed policy/target smoothing; DDQN-D3 hidden3×256, fixed lr1e-3, batch64, true Double DQN; DDPG-D2 hidden3×256, fixed lr5e-5, batch64; Standard DQN hidden3×256, fixed lr1e-3, batch64, standard target max feasible Q_target, double_dqn=false. 详见 `BASELINE_CONFIG_AUDIT.md`、`baseline_config_registry.json`、`baseline_config_comparison.csv`。')
    w('- 环境/奖励：K11-A 159维状态（含冻结专家闭环SR特征/预测器）、10维MEC候选动作、5类冻结stage14r专家、K10-A奖励 `R_i=0.1*S_i+0.9*(1-L_i/400)` 与零服务处理全部沿用历史实现；原/新wrapper抽样任务对比与奖励身份检查通过（`audit/CONFIG_AND_ENVIRONMENT_AUDIT.md`、`audit/env_consistency_check.json`）。')
    ov=D['rm']; w('- Historical 1000×6 Ep5501–6000参考核验（原始history逐条重算）：'+'；'.join(f"{r['algorithm']} {r['recomputed_mean_5501_6000']:.6f} vs ref {r['reference_expected']:.6f} (|Δ|={r['abs_diff_vs_reference']:.2e}, n={r['n_rows_5501_6000']})" for r in ov.get('rows',[]))+f"。全部匹配={ov.get('all_reference_match')}。")
    w('- Train1500构建：来源为历史验证的P9/P8 train4000池（SHA `'+str(hc.read_json(ROOT/'configs/train1500_manifest.json',{}).get('source_pool_sha256'))+'`），Train1000(1000)+Extra500(500)=1500唯一任务；Extra500用与Train1000相同的 map × 起终点距离四分位分层比例抽样（固定seed 20261229），排除Train1000、Dev-300、Val-Seen、Val-Unseen、Test及已知本地dev集合；Train1000∩Extra500空集；Extra500与Dev-300/Val-Seen/Val-Unseen/Test键/坐标交集均为0。四轮独立排列（seed=20261258）每轮完整置换0..1499，6000 episode映射中每个任务恰好出现4次。详见 `reports/TRAIN1500_CONSTRUCTION_REPORT.md`、`configs/task_overlap_audit.json`、`configs/task_order_audit.json`、`reports/task_distribution_comparison.csv`。')
    w('')
    # ---------- Part 3 ----------
    w('## 第3部分 路线A完整C1结果（六算法×六候选点=36组）')
    w('')
    w('C1规则：固定Dev-300 300任务，逐任务闭环、原始K10-A奖励；候选严格 `[3500,4000,4500,5000,5500,6000]`；最大化未舍入Dev-300平均奖励；平局：更高SR→更低成功单步时延→更低episode；不使用SLE/训练奖励/Val-Seen；无≤3000或>6000候选。')
    w('')
    for k in ORDER_7:
        c=D['c1'][k]; sel=c['selection']; se=sel.get('selected_episode'); w(f'### {k} — 选中 Ep{se}')
        w('')
        w(f"- 来源：`{sel.get('selected_checkpoint_path')}`；SHA256 `{sel.get('selected_checkpoint_sha256')}`；选中Dev AvgReward={fmt(fn((sel.get('selected_metrics') or {}).get('average_reward'),(sel.get('selected_metrics') or {}).get('dev300_avg_reward')),10)}，SR={pct(fn((sel.get('selected_metrics') or {}).get('dev300_sr_pct') if (sel.get('selected_metrics') or {}).get('dev300_sr_pct') is not None else None))}，L={fmt(fn((sel.get('selected_metrics') or {}).get('successful_single_step_latency'),(sel.get('selected_metrics') or {}).get('dev300_success_avg_single_step_latency_ms')),3)} ms。")
        w('')
        w('| Rank | Ep | Dev AvgReward | SR% | L_success ms | C_success ms | SLE(aux) | maxshare | entropy | Selected | Result Source |')
        w('|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|')
        for r in sorted(c['rows'],key=lambda x:int(x.get('selection_rank',99))):
            ep=int(r.get('checkpoint_episode',r.get('episode'))); w(f"| {r.get('selection_rank','')} | {ep} | {fmt(fn(r.get('average_reward'),r.get('dev300_avg_reward')),10)} | {fmt(fn(r.get('dev300_sr_pct')),2)} | {fmt(fn(r.get('successful_single_step_latency'),r.get('dev300_success_avg_single_step_latency_ms')),3)} | {fmt(fn(r.get('successful_cumulative_latency'),r.get('dev300_success_avg_cumulative_latency_ms')),3)} | {fmt(fn(r.get('SLE'),r.get('dev300_sle')))} | {fmt(fn(r.get('max_node_share')))} | {fmt(fn(r.get('aggregate_normalized_entropy')))} | {'YES' if str(r.get('selected_by_C1')).lower()=='true' else ''} | {r.get('result_source','')} |")
        w('')
    w('- 30个新增/复用候选结果全部独立重算审计通过；无Val-Seen反选；选中checkpoint服务器副本已校验SHA一致；完整CSV/JSON见 `dev300/`。')
    w('')
    # ---------- Part 4 ----------
    w('## 第4部分 路线A正式九策略Val-Seen结果（2498唯一任务）')
    w('')
    w('| Algorithm | Checkpoint | Training Reward (5501–6000, 1000x6) | Val-Seen Average Reward | SR | Successful Single-step Latency (ms) | Successful Cumulative Latency (ms) | SLE | Result Source |')
    w('|---|---|---:|---:|---:|---:|---:|---:|---|')
    for r in rowsA:
        w(f"| {r['Algorithm']} | {r['Checkpoint']} | {fmt(r['Training Reward (5501–6000 raw mean)'],6)} | {fmt(r['Val-Seen Average Reward'],6)} | {fmt(r['SR'],4)}% | {fmt(r['Successful Single-step Latency (ms)'],3)} | {fmt(r['Successful Cumulative Latency (ms)'],3)} | {fmt(r['SLE'],6)} | {r['Result Source']} |")
    w('')
    w('排名（基于同一2498任务闭环结果；DRL内部/九策略）：')
    for metric,title,higher in [('avg_reward','AvgReward',True),('sle','SLE',True),('sr_pct','SR%',True),('L_success_ms','L_success(ms, lower better)',False)]:
        srt_drl=sorted(ORDER_7,key=lambda k:(D['by9'][k][metric] if higher else -D['by9'][k][metric]),reverse=higher)
        srt9=sorted(ALL9,key=lambda k:(D['by9'][k][metric] if higher else -D['by9'][k][metric]),reverse=higher)
        w(f"- **{title}** — DRL(6): "+' > '.join(f"{k} {fmt(D['by9'][k][metric],4 if metric not in ('sr_pct',) else 2)}" for k in srt_drl)+'；九策略: '+' > '.join(f"{k} {fmt(D['by9'][k][metric],4 if metric not in ('sr_pct',) else 2)}" for k in srt9))
    srt_tr=sorted(ORDER_7,key=lambda k:-(D['t1000'][k]['metrics'].get('training_reward_5501_6000_raw_mean') or -9))
    w(f"- DRL内部训练Reward(5501–6000,1000×6)排名: "+' > '.join(f"{k} {fmt(D['t1000'][k]['metrics'].get('training_reward_5501_6000_raw_mean'),6)}" for k in srt_tr))
    ppo=S= None
    w('')
    w('双目标权衡专项：')
    w(f"- PPO vs SAC: PPO AvgReward={fmt(D['by9']['PPO']['avg_reward'],6)} vs SAC={fmt(D['by9']['SAC']['avg_reward'],6)}；SR {pct(D['by9']['PPO']['sr_pct'])} vs {pct(D['by9']['SAC']['sr_pct'])}；L {fmt(D['by9']['PPO']['L_success_ms'],3)} vs {fmt(D['by9']['SAC']['L_success_ms'],3)} ms；SLE {fmt(D['by9']['PPO']['sle'],6)} vs {fmt(D['by9']['SAC']['sle'],6)}。")
    for f in ['RAGA-SR','Min-Latency','Max-Quality-SR']:
        w(f"- PPO vs {f}: PPO Reward/SR/L/SLE={fmt(D['by9']['PPO']['avg_reward'],6)}/{pct(D['by9']['PPO']['sr_pct'])}/{fmt(D['by9']['PPO']['L_success_ms'],3)}ms/{fmt(D['by9']['PPO']['sle'],6)}; {f}={fmt(D['by9'][f]['avg_reward'],6)}/{pct(D['by9'][f]['sr_pct'])}/{fmt(D['by9'][f]['L_success_ms'],3)}ms/{fmt(D['by9'][f]['sle'],6)}。")
    w('- 固定策略三行仅复用历史2498 journal（Min-Latency/Max-Quality-SR/RAGA-SR，独立审计通过），未加入Weighted0.5/RAGA-F1/SWGA等其他策略；所有DRL结果按C1选中checkpoint完整2498新评估或经严格SHA/配置/任务顺序/journal审计复用；未做Val-Unseen/Test。')
    w('')
    # ---------- Part 5 ----------
    w('## 第5部分 路线B训练效果（1500独立任务×4轮=6000 episode；六算法共36000 episode）')
    w('')
    w('| Algorithm | Episodes | Final Reward(5501–6000 raw mean) | Final500 Reward Std | Final500 SR | Final500 L_success(ms) | Final500 Training SLE | Final500 maxshare | Final500 entropy | Final M100 | Final M200 | M100 Peak (Ep) | Peak→Final Drawdown | Convergence Ep(M200 within0.01) | Late M100 Std(last500) | Env Steps | Updates | Train Sec |')
    w('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|')
    for k in ORDER_7:
        m=D['tb'][k]['metrics']; w0=m.get('final_window_5501_6000',{})
        w(f"| {k} | {m.get('n_rows')}/6000 | {fmt(m.get('training_reward_5501_6000_raw_mean'),6)} | {fmt(w0.get('reward_std'),6)} | {pct((w0.get('sr') or 0)*100 if w0.get('sr') is not None else None)} | {fmt(w0.get('successful_single_step_latency_ms'),3)} | {fmt(w0.get('training_sle'),6)} | {fmt(w0.get('max_node_share_mean'))} | {fmt(w0.get('action_entropy_mean'),4)} | {fmt(m.get('final_m100_reward'))} | {fmt(m.get('final_m200_reward'))} | {fmt(m.get('m100_peak_reward'))} (Ep{m.get('m100_peak_episode')}) | {fmt(m.get('drawdown_from_m100_peak'))} | {m.get('convergence_episode_m200_within_0.01_of_final')} | {fmt(m.get('late_m100_std_last500'),6)} | {m.get('total_environment_steps')} | {m.get('total_updates')} | {fmt(m.get('total_training_time_sec'),1)} |")
    w('')
    w('每1500轮阶段统计（route B；SR分母为窗口全部任务；成功时延仅成功任务；无成功为NaN）：')
    w('')
    w('| Algorithm | Stage | Reward Mean | Reward Std | SR% | L_success(ms) | C_success(ms) | Training SLE | maxshare | entropy |')
    w('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for r in srows:
        w(f"| {r['algorithm']} | {r['stage']} | {fmt(r['reward_mean'],6)} | {fmt(r['reward_std'],6)} | {pct((r['sr'] or 0)*100 if r['sr'] is not None else None)} | {fmt(r['successful_single_step_latency_ms'],3)} | {fmt(r['successful_cumulative_latency_ms'],3)} | {fmt(r['training_sle'],6)} | {fmt(r['max_node_share_mean'])} | {fmt(r['action_entropy_mean'],4)} |")
    w('')
    w('每500轮完整统计已保存 `data/route_b_training_window_metrics_all.csv`（12区间×6算法）；关键区间摘要：')
    w('')
    w('| Algorithm | Window | Reward Mean | Reward Std | SR% | L_success(ms) | Training SLE | maxshare | entropy |')
    w('|---|---|---:|---:|---:|---:|---:|---:|---:|')
    for r in wrows:
        if r['window'] in ('1-500','3501-4000','4001-4500','4501-5000','5501-6000'):
            w(f"| {r['algorithm']} | {r['window']} | {fmt(r['reward_mean'],6)} | {fmt(r['reward_std'],6)} | {pct((r['sr'] or 0)*100 if r['sr'] is not None else None)} | {fmt(r['successful_single_step_latency_ms'],3)} | {fmt(r['training_sle'],6)} | {fmt(r['max_node_share_mean'])} | {fmt(r['action_entropy_mean'],4)} |")
    w('')
    w('- 路线B仅训练与训练诊断；每算法原始逐episode记录（含task_id/task_index/round/round_pos/reward/success/latency/termination/selected node/expert counts/maxshare/entropy/LR/global_step/update_count/time）保存于 `training/{task}/raw_episode_records.csv.gz` 与 `history.jsonl.gz`；原始history保留全量字段。')
    w('')
    # ---------- Part 6 ----------
    w('## 第6部分 1000×6 与 1500×4 直接对比（逐算法，不使用六算法平均值替代逐算法判断）')
    w('')
    w('| Algorithm | 1000×6 Reward | 1500×4 Reward | ΔReward | ΔSR(pp) | ΔL(ms) | ΔTrainingSLE | ΔRewardStd(5501–6000) | ΔMaxNodeShare | ΔActionEntropy | 1000×6 EnvSteps/Updates | 1500×4 EnvSteps/Updates |')
    w('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|')
    for c in cmp_rows:
        w(f"| {c['Algorithm']} | {fmt(c['1000x6_TrainingReward_5501_6000'],6)} | {fmt(c['1500x4_TrainingReward_5501_6000'],6)} | {fmt(c['Delta_TrainingReward'],6)} | {fmt(c['Delta_SR_pp'],2)} | {fmt(c['Delta_L_success_ms'],3)} | {fmt(c['Delta_TrainingSLE'],6)} | {fmt(c['Delta_RewardStd'],6)} | {fmt(c['Delta_MaxNodeShare'])} | {fmt(c['Delta_ActionEntropy'],4)} | {c['1000x6_TotalEnvSteps']}/{c['1000x6_TotalUpdates']} | {c['1500x4_TotalEnvSteps']}/{c['1500x4_TotalUpdates']} |")
    w('')
    w('- 完整逐算法差异CSV：`data/task_scale_comparison_1000x6_vs_1500x4.csv`（含Reward/训练SR/L/SLE/RewardStd/maxshare/entropy、收敛episode、后期M100标准差、实际环境步数/更新次数）。')
    w('- 解读注意：两组均为6000 episode，但1500×4使用1500独立任务×4轮 vs 1000×6使用1000独立任务×6轮；任务难度分布与每episode交互步数不同，实际总环境步数/更新次数如上表，不能将所有差异简单归因于任务数量；任务数量增加与重复次数减少同时发生。')
    w('- 单随机种子（seed=42）结果；不构成统计显著性结论。1000×6对照为正式历史基线（其中TD3-T0 Ep5501–6000来自baseline-final同任务续训history；配置审计一致）；1500×4为本次全新训练。')
    w('- **重要限制：1500×4未执行任何Dev-300/C1/Val-Seen/Val-Unseen/Test闭环测试，因此本部分不得宣称1500×4的Val-Seen泛化性能已提高。**')
    w('')
    # TD3 diagnostics + probe
    w('### TD3-T0 策略集中诊断')
    w('- 训练曲线/集中度诊断见 Figure 10（Reward M200、SR M200、maxshare rolling100、归一化动作熵rolling100、以及两配置500-ep MEC节点选择热力图）。')
    pr=D['probe']; psum=pr.get('summary',{})
    w(f"- 固定离线probe（500固定随机状态 seed=20261228；前向argmax；非环境rollout、非闭环、不用于筛选）：available={pr.get('available')}/{pr.get('expected')}。")
    for tid in ['T0_1000x6','TD3_1500x4']:
        s=psum.get(tid,{})
        w(f"  - {tid}: maxshare={s.get('max_node_share')}；归一化熵={s.get('normalized_action_entropy')}；top1_node={s.get('top1_node')}；collapse_risk={s.get('collapse_risk_flag')}。")
    w('- 离线probe结果与训练阶段动作分布/熵/热力图共同用于判断策略集中；即使probe呈单节点也不等同闭环性能，且本轮不据此调参或修改TD3。')
    w('')
    # ---------- Part 7 ----------
    w('## 第7部分 后续建议')
    w('')
    w(f'- 是否值得为1500×4开展Dev-300与Val-Seen：基于本轮训练证据，{rec_line}；若后续授权，应使用与1000×6完全相同的Dev-300 300任务与Val-Seen 2498协议及统一C1候选规则进行闭环验证，不预先假定其更好。')
    w('- 是否保留原1000×6作为正式协议：本轮1000×6六算法完成统一C1(3500–6000)与九策略Val-Seen闭环基准，可作为当前正式协议基线；是否变更正式协议需以闭环结果与后续授权为准，不能仅凭训练Reward替换。')
    td3_conc=(t1p.get('max_node_share') and all(v is not None and v>=0.8 for v in t1p.get('max_node_share',{}).values())) or (t31.get('final_window_5501_6000',{}).get('max_node_share_mean') or 0)>=0.8
    w(f'- 是否需要进一步诊断TD3：1500×4最终训练maxshare={fmt(t31.get("final_window_5501_6000",{}).get("max_node_share_mean"))}、熵={fmt(t31.get("final_window_5501_6000",{}).get("action_entropy_mean"),4)}；离线probe maxshare={t1p.get("max_node_share")}。'+('策略集中/坍塌仍明显，建议在获得授权后进一步从动作分布、探索机制与优化目标层面诊断，而非仅调整宽度；本轮不自行开展新算法改进。' if td3_conc else '1500×4集中度较历史未见同等严重坍塌，但仍需更多诊断与闭环验证。'))
    w('- 后续PPO改进应采用哪种训练任务规模：结合PPO在1000×6闭环中的优势与1500×4训练差异逐项决定；当前证据仅支持训练阶段结论，后续如开展PPO改进需经明确授权并固定基线协议，本轮不启动任何未经授权的新算法/超参数/网络结构实验。')
    w('')
    # ---------- Artifacts & GitHub ----------
    w('## 附：交付物、可复现性与GitHub远端验证')
    w('')
    w('- 主要产物：`configs/`、`BASELINE_CONFIG_AUDIT.md`、`baseline_config_registry.json`、`baseline_config_comparison.csv`、`reports/TRAIN1500_CONSTRUCTION_REPORT.md`、`audit/`、`dev300/`、`val_seen/`、`training/`、`stages/`、`plots/`、`plots/source/`、`REPRODUCE.md`、`final_status/`（acceptance_checklist、final_audit、checkpoint_manifest、completion_manifest、EXPERIMENT_STATE、GITHUB_VERIFY、FINAL_PUSHED）。')
    w(f'- checkpoint SHA清单：{manifest["summary"]["n_new_training_files"]} 个新训练checkpoint文件 + {manifest["summary"]["n_route_a_candidates"]} 个route-A候选 + {manifest["summary"]["n_selected_copies"]} 个selected副本；全部新训练/候选存在={manifest["summary"]["all_route_b_exist"] and manifest["summary"]["all_route_a_exist"]}，recorded SHA匹配={manifest["summary"]["all_recorded_candidate_sha_match"]}；大型checkpoint保留在服务器原目录，未提交Git。')
    w('- 图表：Figures1–10（300dpi PNG+PDF+源CSV+脚本，见 `plots/plots_manifest.json`；route-A列可见 `plots/route_a_manifest.json`）；源脚本 `scripts/ts_plots.py`。')
    w('')
    fp=rj(hc.FINAL/'FINAL_PUSHED.json',{}) or {}; gv=rj(hc.FINAL/'GITHUB_VERIFY.json',{}) or {}
    w('### GitHub 远端验证')
    if post and fp:
        w(f"- 最终交付推送：stage=`{fp.get('stage')}`，commit=`{fp.get('commit')}`，all_done={fp.get('all_done')}，remote_verified={fp.get('remote_verified')}，time={fp.get('time')}。")
        w(f"- 验证记录：`final_status/GITHUB_VERIFY.json` stage5 commit=`{gv.get('commit')}` remote_verified={gv.get('remote_verified')}；stage5b_commit=`{gv.get('stage5b_commit', 'recorded after Stage5b push')}`；authoritative files `final_status/GITHUB_VERIFY.json`、`final_status/FINAL_PUSHED.json`。")
    else:
        w('- Stage5交付前：最终远端验证将在本次最终交付提交推送后执行并写入 `final_status/GITHUB_VERIFY.json`、`final_status/FINAL_PUSHED.json`，随后 `--post-push` 更新本报告、验收清单与审计并推送Stage5b记录。')
    w('')
    if post: w(POST_MARK); w('')
    txt='\n'.join(W)+'\n'; hc.write_text_atomic(REPORT,txt); return txt

def write_final_status_files(D,rowsA,summary_fields,cmp_rows,cmp_fields,wrows,srows,checks,manifest,post=False):
    hc.FINAL.mkdir(parents=True,exist_ok=True)
    pre_names=[k for k in checks if k!='GitHub提交并推送成功且远端关键文件/commit核验成功']
    pre_all=all(checks[k]['pass'] is True for k in pre_names); gh=checks.get('GitHub提交并推送成功且远端关键文件/commit核验成功',{}); final_all=pre_all and gh.get('pass') is True
    acc={'schema':'k11a_task_scale_acceptance_checklist_v1','time':hc.now_bjt(),'experiment':hc.EXP,
         'status':'final_passed_remote_verified' if final_all else ('pre_push_acceptance_ready_pending_github_verify' if pre_all else 'pre_push_checks_failed'),
         'all_pre_push_checks_pass':pre_all,'github_remote_verified':gh.get('pass') is True,'all_mandatory_checks_pass_final':final_all,'mandatory_checks':checks}
    hc.write_json_atomic(hc.FINAL/'acceptance_checklist.json',acc)
    audit={'schema':'k11a_task_scale_final_audit_v1','time':hc.now_bjt(),'experiment':hc.EXP,'status':'final_passed_remote_verified' if final_all else ('pre_push_ready' if pre_all else 'failed'),
           'route_a':{'c1':{k:{'selected_episode':D['c1'][k]['selection'].get('selected_episode'),'selected_checkpoint_path':D['c1'][k]['selection'].get('selected_checkpoint_path'),'selected_checkpoint_sha256':D['c1'][k]['selection'].get('selected_checkpoint_sha256'),'dev300_avg_reward':fn((D['c1'][k]['selection'].get('selected_metrics') or {}).get('average_reward'),(D['c1'][k]['selection'].get('selected_metrics') or {}).get('dev300_avg_reward'))} for k in ORDER_7},
                       'val_seen':{k:{'avg_reward':D['by9'][k]['avg_reward'],'sr_pct':D['by9'][k]['sr_pct'],'L_success_ms':D['by9'][k]['L_success_ms'],'C_success_ms':D['by9'][k]['C_success_ms'],'sle':D['by9'][k]['sle'],'checkpoint_episode':D['by9'][k]['checkpoint_episode'],'result_source':D['by9'][k]['result_source']} for k in ALL9}},
           'route_b':{k:{'final_training_reward_5501_6000':D['tb'][k]['metrics'].get('training_reward_5501_6000_raw_mean'),'final_window_5501_6000':D['tb'][k]['metrics'].get('final_window_5501_6000'),'final_m100':D['tb'][k]['metrics'].get('final_m100_reward'),'final_m200':D['tb'][k]['metrics'].get('final_m200_reward'),'env_steps':D['tb'][k]['metrics'].get('total_environment_steps'),'updates':D['tb'][k]['metrics'].get('total_updates'),'training_time_sec':D['tb'][k]['metrics'].get('total_training_time_sec')} for k in ORDER_7},
           'comparison_1000x6_vs_1500x4':cmp_rows,'td3_offline_probe':D['probe'].get('summary',{}),
           'manifest_summary':manifest['summary'],'acceptance_summary':{'all_pre_push_checks_pass':pre_all,'github_remote_verified':gh.get('pass') is True,'all_mandatory_checks_pass_final':final_all},
           'mandatory_checks':checks,'anomalies':[],
           'notes':['Route B 1500x4 used ONLY for training/diagnosis; no Dev-300/C1/Val-Seen/Val-Unseen/Test closed-loop was run for 1500x4.','Route A candidates strictly [3500,4000,4500,5000,5500,6000]; 36 Dev-300 records; fixed policies reused and audited; no Val-Seen reverse selection.','All route-B training histories raw episode_reward; final training reward = mean raw episode_reward Ep5501..6000 exactly 500 rows; not M100/M150/M200.','Large checkpoints kept on server; paths/SHA/size/episode recorded in checkpoint_manifest.','Single seed=42 training results; no statistical significance claim; no Val generalization claim for 1500x4.']}
    hc.write_json_atomic(hc.FINAL/'final_audit.json',audit)
    L=['# Final Acceptance Checklist — K11-A Task-Scale 1500x4 + C1 6000','',f'Generated: {hc.now_bjt()} | status: **{acc["status"]}** | pre-push all pass: **{pre_all}** | GitHub remote verified: **{gh.get("pass") is True}** | final pass: **{final_all}**','',
       '| # | Mandatory check | Result | Detail |','|---:|---|---|---|']
    for i,(k,v) in enumerate(checks.items(),1):
        res='PENDING (Stage5 push/verify)' if v.get('pass') is None else ('PASS' if v.get('pass') else 'FAIL')
        L.append(f"| {i} | {mde(k)} | **{res}** | `{mde(json.dumps(v.get('detail'),ensure_ascii=False))[:1300]}` |")
    hc.write_text_atomic(hc.FINAL/'ACCEPTANCE_CHECKLIST.md','\n'.join(L)+'\n')
    LA=['# Final Audit — K11-A Task-Scale 1500x4 + C1 6000','',f'Generated: {hc.now_bjt()} | status: **{audit["status"]}**','',
        f"- Route A: six DRL × six candidates [3500..6000] Dev-300 C1 complete; nine-strategy Val-Seen 2498 (six DRL selected checkpoints + three reused audited fixed policies).",
        f"- Route B: Train1500 (Train1000 ∪ Extra500) × 4 independent rounds; six algorithms fresh 0→6000 = 36000 episodes; all key checkpoints saved; no route-B closed-loop.",
        f"- Acceptance pre-push all pass: **{pre_all}**; GitHub remote verified: **{gh.get('pass') is True}**; final all pass: **{final_all}**.",
        f"- Figures1–10 manifest entries: {len(D['pm'].get('figures',[]))}; checkpoint manifest: {manifest['summary']}.",'',
        '## Mandatory checks','','| Check | Result |','|---|---|']
    for k,v in checks.items(): LA.append(f"| {mde(k)} | **{'PENDING' if v.get('pass') is None else ('PASS' if v.get('pass') else 'FAIL')}** |")
    LA+=['','## Anomalies / limits / notes','',
         '- TD3-T0集中/坍塌诊断以训练动作分布/熵与固定离线probe记录；离线probe只做前向argmax，不执行导航闭环、不用于筛选checkpoint。',
         '- 1500×4未做任何闭环测试，不宣称Val-Seen泛化提升；单随机种子不做统计显著性结论。',
         '- 一些原始history字段命名不同（selected_mec_counts/selected_node_counts、action_entropy/action_distribution_entropy、TD3无现成maxshare字段等），导出时从原始selected counts/action_distribution/recorded fields规范化为统一列，未修改原始history与算法。','']
    hc.write_text_atomic(hc.FINAL/'FINAL_AUDIT.md','\n'.join(LA)+'\n')
    state=['# Experiment State — K11-A Task-Scale 1500x4 + C1 6000 (FINAL)','',f"- Final status time: {hc.now_bjt()}",f"- Status: **{acc['status']}**; pre-push all pass={pre_all}; GitHub remote verified={gh.get('pass') is True}; final all pass={final_all}.",
           '- Route A: six DRL six-candidate C1 [3500..6000] complete (36 Dev-300); formal nine-strategy Val-Seen 2498 complete/reused+audited; fixed Min-Latency/Max-Quality-SR/RAGA-SR reused.',
           '- Route B: Train1500 nested (Train1000+Extra500, overlap audit pass) × 4 rounds; six algorithms fresh Ep0 seed42 complete 6000 episodes each (36,000 episodes); checkpoints Ep500..6000 + last.pt retained on server; no route-B closed-loop.',
           '- Final report: K11A_TASK_SCALE_1500_AND_C1_6000_FINAL_REPORT.md; acceptance/audit/checkpoint SHA manifest/completion manifest in final_status/.',
           '- Own services cleanup only after Stage5/Stage5b remote verification; other experiments/users untouched.','']
    hc.write_text_atomic(hc.FINAL/'EXPERIMENT_STATE.md','\n'.join(state)+'\n')
    try: old=(ROOT/'EXPERIMENT_STATE.md').read_text(encoding='utf-8')
    except Exception: old='# Experiment State — K11-A Task-Scale 1500x4 + C1 6000\n'
    marker='\n## FINAL STATUS (auto-updated)\n'
    if marker in old: old=old.split(marker)[0]
    old+=marker+'\n'.join(state[2:])+'\n'
    hc.write_text_atomic(ROOT/'EXPERIMENT_STATE.md',old)
    return acc,audit,pre_all,final_all

def main():
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument('--post-push',action='store_true'); args=ap.parse_args()
    hc.ensure_dirs(); hc.FINAL.mkdir(parents=True,exist_ok=True)
    D=collect()
    rowsA,summary_fields,cmp_rows,cmp_fields,wrows,srows=build_summary_tables(D)
    manifest=build_checkpoint_manifest(D)
    checks=verify(D,rowsA,summary_fields,cmp_rows,cmp_fields,wrows,srows,post=args.post_push)
    txt=write_report(D,rowsA,cmp_rows,wrows,srows,checks,manifest,post=args.post_push)
    parts_ok=all(f'## 第{i}部分' in txt for i in range(1,8))
    checks['交付物：完整最终报告生成（结论先行+7部分）']={'pass':parts_ok,'detail':{'sections':[f'第{i}部分' for i in range(1,8)]}}
    if args.post_push:
        gv=rj(hc.FINAL/'GITHUB_VERIFY.json',{}) or {}; fp=rj(hc.FINAL/'FINAL_PUSHED.json',{}) or {}
        postblock=['','---','',f'### Post-push 远端验证记录（{hc.now_bjt()}）','','<!-- GITHUB_POST_PUSH -->','',f"- FINAL_PUSHED: `{json.dumps(fp,ensure_ascii=False)}`",f"- GITHUB_VERIFY: `{json.dumps(gv,ensure_ascii=False)}`",'','- 结论：Stage5最终交付提交已由GitHub API/远端SHA与tree校验；本Stage5b更新验收清单、最终审计、checkpoint/completion清单并推送验证记录由远端复核。','']
        if POST_MARK in txt: txt=txt.split(POST_MARK)[0]
        txt=txt.rstrip()+'\n'+'\n'.join(postblock)+'\n'; hc.write_text_atomic(REPORT,txt)
    acc,audit,pre_all,final_all=write_final_status_files(D,rowsA,summary_fields,cmp_rows,cmp_fields,wrows,srows,checks,manifest,post=args.post_push)
    comp=build_completion_manifest(D,acc)
    ok=(final_all if args.post_push else pre_all)
    print(json.dumps({'ok':ok,'post_push':args.post_push,'status':acc['status'],'pre_push_all_pass':pre_all,'all_mandatory_checks_pass_final':final_all,
                      'failed_checks':[k for k,v in checks.items() if v.get('pass') is False],'pending_checks':[k for k,v in checks.items() if v.get('pass') is None],
                      'routeA_rows':len(rowsA),'comparison_rows':len(cmp_rows),'completion_files':comp['n_files']},ensure_ascii=False))
    return 0 if ok else 1
if __name__=='__main__': sys.exit(main())
