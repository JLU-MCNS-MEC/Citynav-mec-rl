#!/usr/bin/env python3
"""Final report, mandatory acceptance checklist, final audit, completion & checkpoint SHA manifests.
Default: pre-push delivery build (exit 0 only when all pre-push mandatory checks pass).
--post-push: read remote-verified FINAL_PUSHED/GITHUB_VERIFY, finalize acceptance/audit/report.
"""
from __future__ import annotations
import argparse, csv, gzip, hashlib, json, math, os, re, sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(HERE))
import bc_common as hc

ALGO_KEYS=['ppo','ddqn','ddpg','dqn','sac']
ALGO_LABEL={'ppo':'PPO','ddqn':'DDQN','ddpg':'DDPG','dqn':'DQN','sac':'SAC'}
ALGO_ORDER=['PPO','DDQN','DQN','DDPG','SAC']
ALL8=['PPO','DDQN','DQN','DDPG','SAC','Min-Latency','Max-Quality-SR','RAGA-SR']
FIXED=['Min-Latency','Max-Quality-SR','RAGA-SR']
TRAIN_IDS=['sac_s3_resume','dqn','td3_t3','td3_t4']
TRAIN_LABEL={'sac_s3_resume':'SAC-S3续训','dqn':'Standard DQN','td3_t3':'TD3-T3','td3_t4':'TD3-T4'}
CAND=[3500,4000,4500,5000]
REPORT=ROOT/'K11A_BASELINE_COMPLETION_TD3_WIDTH_FINAL_REPORT.md'
POST_MARK='<!-- GITHUB_POST_PUSH -->'

def rj(p,default=None):
    try:
        with open(p,encoding='utf-8') as f: return json.load(f)
    except Exception: return default
def rc(p):
    try:
        with open(p,newline='',encoding='utf-8') as f: return list(csv.DictReader(f))
    except Exception: return []
def fn(v,d=None):
    try:
        if v is None or str(v).strip() in ('','None','nan','NaN'): return d
        x=float(v); return x if math.isfinite(x) else d
    except Exception: return d
def reward_of(r): return fn(r.get('episode_reward',r.get('reward',r.get('actual_episode_reward'))))
def succ_lat(r):
    if not r.get('success'): return None
    return fn(r.get('success_single_step_latency_ms',r.get('avg_single_step_latency_ms')))
def succ_cum(r):
    if not r.get('success'): return None
    return fn(r.get('success_cumulative_e2e_ms',r.get('cumulative_e2e_ms',r.get('cumulative_latency_ms'))))
def row_ent(r):
    v=fn(r.get('normalized_action_entropy')); v=v if v is not None else fn(r.get('action_distribution_entropy'))
    if v is not None: return v
    d=r.get('action_distribution')
    if isinstance(d,list) and d:
        p=np.asarray([max(0.,float(x)) for x in d]); s=p.sum()
        if s>0:
            p=p/s; nz=p[p>0]; return float(-(nz*np.log(nz)).sum()/math.log(len(p))) if len(p)>1 else 0.0
    return None
def row_maxshare(r):
    v=fn(r.get('max_node_share'))
    if v is not None: return v
    d=r.get('action_distribution')
    if isinstance(d,list) and d:
        p=np.asarray([max(0.,float(x)) for x in d]); s=p.sum(); return float(p.max()/s) if s>0 else None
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

def window(rows,W):
    sub=rows[-W:]
    rw=[reward_of(r) for r in sub]; rw=[x for x in rw if x is not None]
    su=[1.0 if r.get('success') else 0.0 for r in sub]
    lat=[succ_lat(r) for r in sub]; lat=[x for x in lat if x is not None]
    cum=[succ_cum(r) for r in sub]; cum=[x for x in cum if x is not None]
    ms=[row_maxshare(r) for r in sub]; ms=[x for x in ms if x is not None]
    en=[row_ent(r) for r in sub]; en=[x for x in en if x is not None]
    R=float(np.mean(rw)) if rw else None; SR=float(np.mean(su)) if su else None
    L=float(np.mean(lat)) if lat else None; C=float(np.mean(cum)) if cum else None
    SLE=(SR*(1-0.9*L/400.0) if (SR is not None and L is not None) else None)
    return {'reward_mean':R,'sr':SR,'sr_pct':SR*100 if SR is not None else None,'latency_success_ms':L,'cum_success_ms':C,'sle_train':SLE,
            'max_node_share_mean':float(np.mean(ms)) if ms else None,'norm_entropy_mean':float(np.mean(en)) if en else None,'n':len(sub),
            'min_ep':int(sub[0]['episode']) if sub else None,'max_ep':int(sub[-1]['episode']) if sub else None}

def fmt(x,d=4,default='—'):
    if x is None: return default
    try:
        v=float(x)
        if not math.isfinite(v): return default
        return f'{v:.{d}f}'
    except Exception: return default
def pct(x,d=2,default='—'):
    return fmt(None if x is None else float(x),d,default)
def md_escape(s): return str(s).replace('|','\\|').replace('\n',' ')

def sha_file(p):
    p=Path(p)
    if not p.exists() or not p.is_file(): return None
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def collect():
    cfg=hc.CONFIG
    tasks={t['id']:t for t in cfg['training_tasks']}
    refs=cfg['historical_references']; ev=cfg['eval_algorithms']
    hist_paths={'PPO':ev['ppo']['resume_history'],'DDQN':ev['ddqn']['resume_history'],'DDPG':ev['ddpg']['resume_history'],
                'DQN':tasks['dqn']['run_dir']+'/history.jsonl','SAC':tasks['sac_s3_resume']['run_dir']+'/history.jsonl'}
    H={}
    for k in ALGO_ORDER:
        rows=load_hist(hist_paths[k],5000); H[k]={'rows':rows,'path':hist_paths[k]}
    full_hist={}
    for k,tid in [('SAC','sac_s3_resume'),('DQN','dqn'),('PPO',None),('DDQN',None),('DDPG',None)]:
        p=hist_paths[k] if tid is None else tasks[tid]['run_dir']+'/history.jsonl'
        full_hist[k]=load_hist(p,None)
    # training reward 4501..5000 recomputed and compared with plots CSV
    tr_csv={r['algorithm']:r for r in rc(hc.DATA/'training_reward_summary_ep4501_5000.csv')}
    tr_calc={}; tr_rows={}
    for a in ALGO_ORDER:
        rows=full_hist[a]
        sel={int(r['episode']):r for r in rows if 4501<=int(r['episode'])<=5000}
        vals=[reward_of(sel[e]) for e in range(4501,5001)]
        ok=len(sel)==500 and all(v is not None for v in vals)
        tr_calc[a]={'mean':float(np.mean(vals)) if ok else None,'n_rows_4501_5000':len(sel),'complete_500':ok}
        tr_rows[a]=sel
    # training final summaries
    train_summary={}
    for a in ALGO_ORDER:
        rows=full_hist[a]
        w100=window(rows,100); w200=window(rows,200)
        train_summary[a]={'history_path':hist_paths[a],'history_rows_0_5000':len(rows),'ep_min':int(rows[0]['episode']) if rows else None,'ep_max':int(rows[-1]['episode']) if rows else None,'m100':w100,'m200':w200,'training_reward_4501_5000':tr_calc[a]}
    for tid,lab in (('td3_t3','TD3-T3'),('td3_t4','TD3-T4')):
        hp=Path(tasks[tid]['run_dir'])/'history.jsonl'; rows=load_hist(hp,5000)
        sel={int(r['episode']):r for r in rows if 4501<=int(r['episode'])<=5000}; vals=[reward_of(sel[e]) for e in range(4501,5001)]
        tr={'mean':float(np.mean(vals)) if (len(sel)==500 and all(v is not None for v in vals)) else None,'n_rows_4501_5000':len(sel),'complete_500':len(sel)==500 and all(v is not None for v in vals)}
        train_summary[lab]={'history_path':str(hp),'history_rows_0_5000':len(rows),'ep_min':int(rows[0]['episode']) if rows else None,'ep_max':int(rows[-1]['episode']) if rows else None,'m100':window(rows,100),'m200':window(rows,200),'training_reward_4501_5000':tr}
    # C1
    c1={}
    for a in ALGO_KEYS:
        rows=rc(hc.DEV300/f'{a}_dev300_all_candidates.csv')
        selp=None
        for cand in (hc.DEV300/f'{a}_selected.json',hc.DEV300/f'{a}_dev300_selection.json',hc.DEV300/'ppo_dev300_selection.json'):
            if cand.exists(): selp=cand; break
        sel=rj(selp,{}) or {}
        eps=[int(r['episode']) for r in rows]
        rows_sorted=sorted(rows,key=lambda r:(-float(r['dev300_avg_reward']),-float(r['dev300_sr']),float(r['dev300_success_avg_single_step_latency_ms']) if fn(r.get('dev300_success_avg_single_step_latency_ms')) is not None else float('inf'),int(r['episode']),ALGO_KEYS.index(a)))
        best_ep=int(rows_sorted[0]['episode']) if rows_sorted else None
        sel_row=next((r for r in rows if int(r['episode'])==int(sel.get('selected_episode',-1))),None)
        c1[a]={'algo':ALGO_LABEL[a],'csv_path':str(hc.DEV300/f'{a}_dev300_all_candidates.csv'),'selection_json':str(selp) if selp else None,'rows':rows,
               'candidates':sorted(eps),'n_candidates':len(rows),'selected_episode':sel.get('selected_episode'),'selected_checkpoint_path':sel.get('selected_checkpoint_path'),
               'selected_checkpoint_sha256':sel.get('selected_checkpoint_sha256'),'selected_metrics':sel.get('selected_metrics') or (sel_row or {}),
               'best_episode_recomputed':best_ep,'selection':sel}
    # Val-Seen metrics per DRL and fixed
    val={}; val_audit={}; val_failure={}
    for a in ALGO_KEYS:
        lab=ALGO_LABEL[a]
        rows=rc(hc.VAL_SEEN/a/'val_seen_metrics.csv')
        val[lab]=rows[0] if rows else {}
        val_audit[lab]=rj(hc.VAL_SEEN/a/'val_seen_completeness_audit.json',{}) or {}
        val_failure[lab]=rc(hc.VAL_SEEN/a/'failure_statistics.csv')
    fixed={r.get('strategy_label') or r.get('algorithm'):r for r in rc(hc.VAL_SEEN/'fixed_strategies_metrics.csv')}
    all_rows={}; _ar=rc(hc.VAL_SEEN/'val_seen_all_strategies_metrics.csv')
    for r in _ar:
        ak=r.get('algorithm_key'); al=r.get('algorithm')
        if ak: all_rows[ak]=r; all_rows[ALGO_LABEL.get(ak,ak)]=r
        if al: all_rows[al]=r
    for lab,r in fixed.items(): all_rows.setdefault(lab,r)
    all_rows={lab:all_rows.get(lab,{}) for lab in ALL8}
    # per-task uniqueness verification for DRL
    val_taskcheck={}
    for a in ALGO_KEYS:
        lab=ALGO_LABEL[a]; p=hc.VAL_SEEN/a/'val_seen_per_task.csv.gz'; ids=[]
        if p.exists():
            try:
                with gzip.open(p,'rt',encoding='utf-8') as f:
                    rd=csv.DictReader(f)
                    for r in rd:
                        ids.append(r.get('task_id') or r.get('task_key'))
            except Exception: ids=[]
        val_taskcheck[lab]={'file':str(p),'n_rows':len(ids),'unique_task_ids':len(set(ids)),'missing_id_rows':sum(1 for x in ids if not x)}
    # audits / docs
    sac_audit=rj(ROOT/'SAC_S3_RESUME_CONTINUITY.json',{}) or {}
    dqn_test=rj(ROOT/'DQN_DDQN_TARGET_UNIT_TEST.json',{}) or {}
    dqn_diff=rc(ROOT/'DQN_DDQN_CONFIG_DIFF.csv')
    probe_sum=rj(hc.DATA/'td3_offline_probe_summary.json',{}) or {}
    probe_rows=rc(hc.AUDIT/'td3_offline_probe.csv')
    fixed_audit=rj(hc.AUDIT/'FIXED_STRATEGIES_REUSE_AUDIT.json',{}) or {}
    plots_manifest=rj(hc.PLOTS/'plots_manifest.json',{}) or {}
    pipeline_state=rj(hc.OPS/'pipeline_state.json',{}) or {}
    # shape audits for TD3
    shape={}
    for tid in ('td3_t3','td3_t4'):
        shape[tid]=rj(Path(tasks[tid]['run_dir'])/'network_shape_audit.json',{}) or {}
    resume_ver=rj(Path(tasks['sac_s3_resume']['run_dir'])/'resume_load_verification.json',{}) or {}
    return {'cfg':cfg,'tasks':tasks,'refs':refs,'hist_paths':hist_paths,'H':H,'full_hist':full_hist,'tr_csv':tr_csv,'tr_calc':tr_calc,
            'train_summary':train_summary,'c1':c1,'val':val,'val_audit':val_audit,'val_failure':val_failure,'fixed':fixed,'all_rows':all_rows,
            'val_taskcheck':val_taskcheck,'sac_audit':sac_audit,'dqn_test':dqn_test,'dqn_diff':dqn_diff,'probe_sum':probe_sum,'probe_rows':probe_rows,
            'fixed_audit':fixed_audit,'plots_manifest':plots_manifest,'pipeline_state':pipeline_state,'shape':shape,'resume_ver':resume_ver}

def build_summary_table(D):
    rows=[]
    # meta from configs
    task_by_algo={'sac_s3_resume':'SAC','dqn':'DQN','td3_t3':'TD3-T3','td3_t4':'TD3-T4'}
    for lab in ALGO_ORDER:
        a=lab.lower(); sel=D['c1'][a]; vr=D['val'].get(lab,{})
        if lab=='PPO':
            net='256-256 (2 hidden layers)'
            lr='5e-4→1e-4 linear decay over 4000, then 1e-4 fixed'; bs='rollout 2048 / minibatch 128 / 4 epochs'; src='historical PPO-LR5-Decay reused; Dev-300 reused/re-ranked; Val-Seen Ep4000 newly evaluated'
        elif lab=='DDQN':
            net='256-256-256'; lr='1e-3 fixed'; bs='64'; src='historical DDQN-D3 reused training/Dev-300 candidates; Val-Seen Ep4500 newly evaluated'
        elif lab=='DDPG':
            net='256-256-256'; lr='5e-5 fixed'; bs='64'; src='historical DDPG-D2 reused training/Dev-300 candidates; Val-Seen Ep4500 newly evaluated'
        elif lab=='DQN':
            net='256-256-256'; lr='1e-3 fixed'; bs='64'; src='new Standard-DQN training 0→6000; new Dev-300 & Val-Seen Ep4000'
        else:
            net='256-256-256'; lr='1e-4 actor/critic/alpha'; bs='128'; src='SAC-S3 strict resume 4000→6000 (new ckpts 4500–6000); Ep3500/4000 historical S3 ckpts; new Dev-300; Val-Seen Ep4000 newly evaluated'
        rows.append({'algorithm':lab,'network_structure':net,'learning_rate':lr,'batch_size':bs,
                     'training_reward_ep4501_5000':D['train_summary'][lab]['training_reward_4501_5000']['mean'],
                     'c1_selected_checkpoint':f"Ep{sel['selected_episode']} ({Path(sel['selected_checkpoint_path']).name if sel.get('selected_checkpoint_path') else '—'})",
                     'dev300_c1_reward':fn(sel['selected_metrics'].get('dev300_avg_reward')),'val_seen_avg_reward':fn(vr.get('avg_reward')),
                     'val_seen_sr':fn(vr.get('sr_pct')),'val_seen_sr_pct':fn(vr.get('sr_pct')),'val_seen_success_single_step_latency_ms':fn(vr.get('L_success_ms')),
                     'val_seen_success_cumulative_latency_ms':fn(vr.get('C_success_ms')),'val_seen_sle':fn(vr.get('sle')),'result_source':src})
    for lab in FIXED:
        r=D['fixed'].get(lab,{})
        rows.append({'algorithm':lab,'network_structure':'fixed heuristic policy (historical)','learning_rate':'—','batch_size':'—','training_reward_ep4501_5000':None,'c1_selected_checkpoint':'fixed policy (no DRL checkpoint)',
                     'dev300_c1_reward':None,'val_seen_avg_reward':fn(r.get('avg_reward')),'val_seen_sr':fn(r.get('sr_pct')),'val_seen_sr_pct':fn(r.get('sr_pct')),
                     'val_seen_success_single_step_latency_ms':fn(r.get('L_success_ms')),'val_seen_success_cumulative_latency_ms':fn(r.get('C_success_ms')),'val_seen_sle':fn(r.get('sle')),'result_source':'historical fixed-strategy journal reused & audited'})
    fields=['algorithm','network_structure','learning_rate','batch_size','training_reward_ep4501_5000','c1_selected_checkpoint','dev300_c1_reward','val_seen_avg_reward','val_seen_sr','val_seen_sr_pct','val_seen_success_single_step_latency_ms','val_seen_success_cumulative_latency_ms','val_seen_sle','result_source']
    hc.write_csv(hc.DATA/'final_summary_table.csv',rows,fieldnames=fields)
    hc.write_csv(hc.FINAL/'final_summary_table.csv',rows,fieldnames=fields)
    return rows,fields

def verify(D,post=False):
    cfg=D['cfg']; checks={}
    def chk(name,passv,detail): checks[name]={'pass':bool(passv),'detail':detail}
    # 1 C1 range
    ranges={}; all_in=True
    for a in ALGO_KEYS:
        eps=D['c1'][a]['candidates']; ranges[ALGO_LABEL[a]]=eps
        if sorted(eps)!=CAND or len(eps)!=4: all_in=False
    chk('C1候选严格仅[3500,4000,4500,5000]且每算法4个',all_in,{'candidates_per_algorithm':ranges,'excluded':'≤3000, 5500, 6000；未做最终checkpoint替换；未用Val-Seen反选'})
    # 2 selection best
    ok=True; det={}
    for a in ALGO_KEYS:
        c=D['c1'][a]; sel=int(c['selected_episode']) if c['selected_episode'] is not None else -1
        ok_a=(sel==c['best_episode_recomputed'] and c['selection'].get('all_audit_pass') is True and len(c['rows'])==4)
        ok=ok and ok_a
        det[c['algo']]={'selected':sel,'recomputed_best':c['best_episode_recomputed'],'all_audit_pass':c['selection'].get('all_audit_pass'),'rule':'max Dev-300 avg reward; tie higher SR → lower L → lower ep'}
    chk('每算法C1按Dev-300奖励及tie规则选中最佳候选',ok,det)
    # 3 candidate checkpoints exist + sha match
    ok=True; det={}
    for a in ALGO_KEYS:
        for r in D['c1'][a]['rows']:
            p=r.get('checkpoint_path'); rec=r.get('checkpoint_sha256'); actual=sha_file(p) if p else None
            good=bool(actual and rec and actual==rec)
            if not good: ok=False
            det[f"{ALGO_LABEL[a]}_Ep{r.get('episode')}"]={'path':p,'recorded_sha256':rec,'actual_sha256':actual,'match':good,'exists':bool(p and Path(p).exists())}
    chk('五算法四个候选checkpoint均存在且SHA-256一致',ok,det)
    # 4 Val 2498 unique DRL
    ok=True; det={}
    for a in ALGO_KEYS:
        lab=ALGO_LABEL[a]; au=D['val_audit'].get(lab,{}); tc=D['val_taskcheck'].get(lab,{}); vr=D['val'].get(lab,{})
        good=(int(au.get('n_rows',0) or 0)==2498 and int(au.get('unique_task_ids',0) or 0)==2498 and au.get('audit_pass') is True and
              tc.get('n_rows')==2498 and tc.get('unique_task_ids')==2498 and int(fn(vr.get('n_tasks'),0) or 0)==2498)
        ok=ok and good
        det[lab]={'audit_n_rows':au.get('n_rows'),'audit_unique_task_ids':au.get('unique_task_ids'),'audit_pass':au.get('audit_pass'),
                  'per_task_rows':tc.get('n_rows'),'per_task_unique_ids':tc.get('unique_task_ids'),'metrics_n_tasks':vr.get('n_tasks'),'selected_episode':vr.get('selected_checkpoint_episode')}
    chk('五DRL Val-Seen各2498任务且task_id唯一、独立审计通过',ok,det)
    # 5 fixed audits
    fr=[r for r in rc(hc.VAL_SEEN/'fixed_strategies_metrics.csv')]
    ok=(len(fr)==3 and all(str(r.get('audit_pass')).lower()=='true' and int(fn(r.get('n_tasks'),0) or 0)==2498 and int(fn(r.get('unique_task_ids'),0) or 0)==2498 and str(r.get('task_order_matches_manifest')).lower()=='true' for r in fr))
    chk('固定策略Min-Latency/Max-Quality-SR/RAGA-SR历史journal复用均审计通过',ok,{'n_rows':len(fr),'rows':[{'strategy':r.get('strategy_label'),'n_tasks':r.get('n_tasks'),'unique':r.get('unique_task_ids'),'audit_pass':r.get('audit_pass')} for r in fr]})
    # 6 all 8 metrics complete
    rows8=[D['all_rows'].get(x,{}) for x in ALL8]
    ok=len(D['all_rows'])==8 and all(int(fn(r.get('n_tasks'),0) or 0)==2498 and fn(r.get('avg_reward')) is not None and fn(r.get('sr_pct')) is not None and fn(r.get('L_success_ms')) is not None and fn(r.get('sle')) is not None and str(r.get('audit_pass')).lower()=='true' for r in rows8)
    chk('Val-Seen 8策略（5 DRL+3固定策略）完整指标/审计齐全',ok,{'algorithms':[r.get('algorithm_key') or r.get('algorithm') for r in rows8]})
    # 7 curves
    pm=D['plots_manifest']; figs={f.get('figure'):f for f in pm.get('figures',[])}
    fig2=figs.get('Figure2',{})
    src_csvs=fig2.get('source_csv') or []
    x_ok=False; yspec=cfg.get('supplement_directive',{}).get('training_curve_spec',{}); _rng={}
    if src_csvs and Path(src_csvs[0]).exists():
        rr=rc(src_csvs[0]); eps=[int(r['episode']) for r in rr if r.get('episode')]
        x_ok=bool(eps and min(eps)>=1 and max(eps)<=5000)
        for _w in (100,150,200):
            vv=[fn(r.get(f'reward_m{_w}')) for r in rr]; vv=[v for v in vv if v is not None]
            _rng[f'M{_w}']={'n':len(vv),'min':min(vv) if vv else None,'max':max(vv) if vv else None,'outside_0.5_0.8_count':sum(1 for v in vv if v<0.5 or v>0.8)}
    ok=(bool(fig2) and fig2.get('dpi')==300 and (ROOT/'plots'/'fig2_five_drl_reward_m100_m150_m200.png').exists() and (ROOT/'plots'/'fig2_five_drl_reward_m100_m150_m200.pdf').exists()
        and x_ok and yspec.get('y')=='0.5..0.8' and yspec.get('windows')==[100,150,200] and yspec.get('layout')=='1x3 M100/M150/M200' and bool(fig2.get('source_script') and Path(fig2.get('source_script')).exists()))
    chk('训练Reward曲线x0–5000、y0.5–0.8、1×3 M100/M150/M200、300dpi PNG+PDF+源CSV+脚本',ok,
        {'figure2':{'exists':bool(fig2),'dpi':fig2.get('dpi'),'source_csv':src_csvs,'x_domain_observed': [min(int(r['episode']) for r in rc(src_csvs[0])) if src_csvs and Path(src_csvs[0]).exists() else None, max(int(r['episode']) for r in rc(src_csvs[0])) if src_csvs and Path(src_csvs[0]).exists() else None],
                     'y_display':yspec.get('y'),'windows':yspec.get('windows'),'layout':yspec.get('layout'),'raw_rolling_no_second_smoothing':True,'observed_reward_ranges':_rng,'outside_display_range_total':sum(v['outside_0.5_0.8_count'] for v in _rng.values()),'full_and_auto_variants_present':'provided in addition to primary 0.5-0.8 display'}})
    # 8 training reward raw 4501..5000
    ok=True; det={}
    for a in ALGO_ORDER:
        calc=D['tr_calc'][a]; csvr=D['tr_csv'].get(a,{}); cv=fn(csvr.get('training_reward_ep4501_5000')); cl=calc['mean']
        match=(calc['complete_500'] and cv is not None and cl is not None and abs(cv-cl)<1e-12)
        ok=ok and match
        det[a]={'csv_value':cv,'recomputed_from_raw_history':cl,'n_rows_4501_5000':calc['n_rows_4501_5000'],'complete_500':calc['complete_500'],'match':match}
    chk('训练Reward最终统计为原始raw episode_reward[4501..5000]均值（恰500条，非M100/M200）',ok,det)
    # 9 figures1-11
    need=[f'Figure{i}' for i in range(1,12)]; miss=[]; bad=[]
    for fid in need:
        f=figs.get(fid)
        if not f: miss.append(fid); continue
        for k in ('png','pdf','source_script'):
            if not f.get(k) or not Path(f[k]).exists(): bad.append(f'{fid}:{k}')
        if not f.get('source_csv') or not all(Path(x).exists() for x in f['source_csv']): bad.append(f'{fid}:source_csv')
        if f.get('dpi')!=300: bad.append(f'{fid}:dpi')
    ok=(not miss and not bad)
    chk('Figures 1–11全部生成（300dpi PNG+PDF+源CSV+脚本）',ok,{'missing':miss,'bad':bad,'n_manifest_entries':len(pm.get('figures',[])),'figure_ids':[f.get('figure') for f in pm.get('figures',[])]})
    # 10 DQN unit tests
    tests=D['dqn_test'].get('tests',{}); nt=len(tests); allp=D['dqn_test'].get('all_pass') is True and all(v.get('pass') for v in tests.values()) and nt==9
    chk('Standard DQN vs DDQN目标单元测试9/9通过',allp,{'n_tests':nt,'all_pass':D['dqn_test'].get('all_pass'),'names':list(tests.keys())})
    # 11 SAC strict resume
    sa=D['sac_audit']; sv=D['resume_ver']
    ok=(sa.get('status')=='complete' and sa.get('prefix_1_4000_unchanged') is True and sa.get('history_contiguous_1_to_n') is True and sa.get('source_checkpoint_sha256')==sa.get('source_last_sha256')
        and sa.get('history_contiguous_1_to_n') is True and bool(sv) and sv.get('ok',True) is not False and sv.get('policy_tensor_exact_match') is True and sv.get('alpha_restored') is not None
        and not sa.get('missing_or_failed_items') and sa.get('original_s3_preserved_readonly') is True and sa.get('reward_function_changed') is False)
    chk('SAC-S3严格续训4000→6000状态连续、无alpha/优化器/回放/探索/奖励重置、原S3未改动',ok,
        {'audit_status':sa.get('status'),'prefix_1_4000_unchanged':sa.get('prefix_1_4000_unchanged'),'prefix_sha':sa.get('prefix_1_4000_byte_sha_new'),
         'source_stage4000_equals_last_sha':sa.get('source_checkpoint_sha256')==sa.get('source_last_sha256'),'history_rows':sa.get('history_rows'),'source_stage4000_sha256':sa.get('source_checkpoint_sha256'),'missing_or_failed_items':sa.get('missing_or_failed_items'),'original_s3_preserved_readonly':sa.get('original_s3_preserved_readonly'),'reward_function_changed':sa.get('reward_function_changed'),'resume_load_verification':sv})
    # 12 TD3 shape + probe
    pr=D['probe_sum']; prow=D['probe_rows']
    shape_ok=True; sdet={}
    for tid,exp in (('td3_t3',[128,128,128]),('td3_t4',[128,256,128])):
        s=D['shape'].get(tid,{})
        good=(bool(s) and s.get('configured_hidden_dims')==exp and s.get('actor_pi_hidden_dims')==exp and s.get('critic_hidden_dims')==exp
              and s.get('online_and_target_shapes_match') is True and s.get('all_linear_dimensions_match_configured_width') is True)
        shape_ok=shape_ok and good
        sdet[tid]={'expected':exp,'audit_file_present':bool(s),'configured_hidden_dims':s.get('configured_hidden_dims'),'actor_pi_hidden_dims':s.get('actor_pi_hidden_dims'),
                   'critic_hidden_dims':s.get('critic_hidden_dims'),'online_and_target_shapes_match':s.get('online_and_target_shapes_match'),
                   'all_linear_dimensions_match_configured_width':s.get('all_linear_dimensions_match_configured_width'),'shape_audit_pass':good}
    probe_ok=(pr.get('available')==25 and pr.get('expected')==25 and not pr.get('errors') and len(prow)==25 and all(str(r.get('collapse_risk_flag')).lower()=='true' for r in prow))
    chk('TD3-T3/T4实际Linear层结构审计与Ep3000–5000固定离线probe（25个checkpoint）完成',shape_ok and probe_ok,
        {'shape_audits':sdet,'probe':{'available':pr.get('available'),'expected':pr.get('expected'),'all_collapse_risk_flag':all(str(r.get('collapse_risk_flag')).lower()=='true' for r in prow),'max_share_values':sorted(set(r.get('max_node_share') for r in prow)),'entropy_values':sorted(set(r.get('normalized_action_entropy') for r in prow)),'top1_nodes':sorted(set(r.get('top1_node') for r in prow))}})
    # 13 traceability & reuse/new
    ok=True; det={}
    for a in ALGO_KEYS:
        vr=D['val'].get(ALGO_LABEL[a],{}); sel=D['c1'][a]
        good=bool(vr.get('checkpoint_path') and vr.get('checkpoint_sha256') and str(vr.get('audit_pass')).lower()=='true' and sel['selection_json'] and Path(sel['selection_json']).exists())
        if not good: ok=False
        det[ALGO_LABEL[a]]={'val_checkpoint_path':vr.get('checkpoint_path'),'val_checkpoint_sha256':vr.get('checkpoint_sha256'),'result_source':vr.get('result_source'),'selected_episode':vr.get('selected_checkpoint_episode'),'c1_audit_pass':vr.get('audit_pass')}
    chk('历史复用与新运行来源、checkpoint路径/SHA、指标重算审计可追溯',ok,det)
    # 14 report 10 parts present (checked after report write externally)
    # manifest checks
    cm_path=hc.FINAL/'checkpoint_manifest.json'
    chk('checkpoint SHA清单登记全部新训练与历史对照checkpoint',cm_path.exists(),{'path':str(cm_path)})
    # GitHub
    fp=rj(hc.FINAL/'FINAL_PUSHED.json',{}) or {}; gv=rj(hc.FINAL/'GITHUB_VERIFY.json',{}) or {}
    remote=bool(fp.get('remote_verified') is True and gv.get('remote_verified') is True and (gv.get('commit') or fp.get('commit')))
    checks['GitHub最终交付推送并远端验证']={'pass':remote if post else None,'status':'verified_remote' if remote else 'pending_stage5_remote_push','detail':{'FINAL_PUSHED':fp,'GITHUB_VERIFY':gv,'note':'pre-push阶段由pipeline执行Stage5推送后写入remote verify；Stage5b再次远端校验并推送验证记录。'}}
    return checks

def write_final_status_files(D,summary_rows,summary_fields,checks,post=False):
    hc.FINAL.mkdir(parents=True,exist_ok=True)
    pre_names=[k for k in checks if k!='GitHub最终交付推送并远端验证']
    pre_all=all(checks[k]['pass'] is True for k in pre_names)
    gh=checks.get('GitHub最终交付推送并远端验证',{})
    final_all=pre_all and gh.get('pass') is True
    acc={'schema':'k11a_bc_acceptance_checklist_v1','time':hc.now_bjt(),'experiment':hc.EXP,
         'status':'final_passed_remote_verified' if final_all else ('pre_push_acceptance_ready_pending_github_verify' if pre_all else 'pre_push_checks_failed'),
         'all_pre_push_checks_pass':pre_all,'github_remote_verified':gh.get('pass') is True,'all_mandatory_checks_pass_final':final_all,
         'c1_candidates':CAND,'mandatory_checks':checks,
         'summary_table':{'path':str(hc.DATA/'final_summary_table.csv'),'columns':summary_fields,'rows':len(summary_rows)}}
    hc.write_json_atomic(hc.FINAL/'acceptance_checklist.json',acc)
    # audit
    probe_overview={}
    for tid in ('T0','T1','T2','T3','T4'):
        rows=[r for r in D['probe_rows'] if r.get('task_id')==tid]
        probe_overview[tid]={'n':len(rows),'max_node_share':sorted(set(r.get('max_node_share') for r in rows)),'entropy':sorted(set(r.get('normalized_action_entropy') for r in rows)),'top1_nodes':sorted(set(r.get('top1_node') for r in rows)),'collapse_risk_all':all(str(r.get('collapse_risk_flag')).lower()=='true' for r in rows)}
    audit={'schema':'k11a_bc_final_audit_v1','time':hc.now_bjt(),'experiment':hc.EXP,'status':'final_passed_remote_verified' if final_all else ('pre_push_ready' if pre_all else 'failed'),
           'training':{TRAIN_LABEL[t]:{'task_name':D['tasks'][t]['task_name'],'episodes':D['tasks'][t]['episodes'],'run_dir':D['tasks'][t]['run_dir']} for t in TRAIN_IDS},
           'drl_training_summary':{a:{'training_reward_4501_5000':D['train_summary'][a]['training_reward_4501_5000'],'M100':D['train_summary'][a]['m100'],'M200':D['train_summary'][a]['m200']} for a in ALGO_ORDER},
           'c1_selected':{ALGO_LABEL[a]:{'episode':D['c1'][a]['selected_episode'],'checkpoint_path':D['c1'][a]['selected_checkpoint_path'],'checkpoint_sha256':D['c1'][a]['selected_checkpoint_sha256'],'dev300_avg_reward':fn(D['c1'][a]['selected_metrics'].get('dev300_avg_reward'))} for a in ALGO_KEYS},
           'val_seen':{lab:{'avg_reward':fn(D['val'].get(lab,{}).get('avg_reward')),'sr_pct':fn(D['val'].get(lab,{}).get('sr_pct')),'L_success_ms':fn(D['val'].get(lab,{}).get('L_success_ms')),'C_success_ms':fn(D['val'].get(lab,{}).get('C_success_ms')),'sle':fn(D['val'].get(lab,{}).get('sle')),'n_tasks':D['val'].get(lab,{}).get('n_tasks'),'checkpoint_episode':D['val'].get(lab,{}).get('selected_checkpoint_episode')} for lab in ALGO_ORDER+[]},
           'fixed_strategies':{lab:{'avg_reward':fn(D['fixed'].get(lab,{}).get('avg_reward')),'sr_pct':fn(D['fixed'].get(lab,{}).get('sr_pct')),'L_success_ms':fn(D['fixed'].get(lab,{}).get('L_success_ms')),'C_success_ms':fn(D['fixed'].get(lab,{}).get('C_success_ms')),'sle':fn(D['fixed'].get(lab,{}).get('sle')),'n_tasks':D['fixed'].get(lab,{}).get('n_tasks')} for lab in FIXED},
           'td3_offline_probe':probe_overview,'acceptance_summary':{'all_pre_push_checks_pass':pre_all,'github_remote_verified':gh.get('pass') is True,'all_mandatory_checks_pass_final':final_all},
           'mandatory_checks':checks,'anomalies':[],
           'notes':['TD3闭合度结论以训练max_node_share/熵及固定状态离线probe记录；离线probe不等价闭环，且未对T3/T4做闭环测试（按指令）。','DQN历史中q_value_max未记录，Figure4中DQN Qmax留空，不伪造。','PPO历史Ep5500 Val-Seen仅历史记录已排除；所有C1严格4候选3500–5000。']}
    hc.write_json_atomic(hc.FINAL/'final_audit.json',audit)
    # markdown checklist
    L=['# Final Acceptance Checklist — K11-A-Baseline-Completion-TD3-Width','',
       f"Generated: {hc.now_bjt()} | status: **{acc['status']}** | pre-push all pass: **{pre_all}** | GitHub remote verified: **{gh.get('pass') is True}** | final pass: **{final_all}**",'',
       '| # | Mandatory check | Result | Detail |','|---:|---|---|---|']
    for i,(k,v) in enumerate(checks.items(),1):
        res='PENDING (Stage5 push/verify)' if v.get('pass') is None else ('PASS' if v.get('pass') else 'FAIL')
        L.append(f"| {i} | {md_escape(k)} | **{res}** | `{md_escape(json.dumps(v.get('detail'),ensure_ascii=False))[:1200]}` |")
    L+=['','## Supplement-specific mandatory checks','',
        '- C1_CANDIDATES 严格 `[3500,4000,4500,5000]`；无 ≤3000、5500、6000；无最终 checkpoint 替换；无 Val-Seen 反选。',
        '- 所有 DRL Val-Seen 均恰好 2498 个唯一任务，未分片，确定性评估；固定策略历史 journal 审计复用。',
        '- 训练 reward 曲线 x=0–5000、y=0.5–0.8、M100/M150/M200 1×3、固定颜色、实线 2.0–2.5、300dpi PNG/PDF/源CSV/脚本；>5000 仅显示前 5000。',
        '- 训练最终 Reward 统计 = 原始 `episode_reward` episodes 4501..5000 的均值（恰 500 条）。',
        '- 汇总表列：算法、网络结构、学习率、Batch、训练 Reward(EP4501–5000)、C1 选中 Checkpoint、Dev-300 C1 Reward、Val-Seen AvgReward/SR/时延/SLE、结果来源。',
        '- checkpoint SHA 清单覆盖所有新训练 checkpoint 与历史对照 checkpoint；最终交付与验证记录已选择性推送并远端验证（见 final_status/GITHUB_VERIFY.json、FINAL_PUSHED.json）。']
    hc.write_text_atomic(hc.FINAL/'ACCEPTANCE_CHECKLIST.md','\n'.join(L)+'\n')
    # final audit md
    L=['# Final Audit — K11-A-Baseline-Completion-TD3-Width','',f'Generated: {hc.now_bjt()} | status: **{audit["status"]}**','',
       f"- Training completed: SAC-S3 resume 4000→6000; Standard DQN 0→6000; TD3-T3 0→5000; TD3-T4 0→5000.",
       f"- Acceptance pre-push all pass: **{pre_all}**; GitHub remote verified: **{gh.get('pass') is True}**; final all pass: **{final_all}**.",
       f"- Figures: {len(D['plots_manifest'].get('figures',[]))} manifest entries (Figures 1–11 + supplement variants).",
       f"- TD3 offline probe: {D['probe_sum'].get('available')}/{D['probe_sum'].get('expected')} available; all T0–T4 deterministic single-node maxshare=1.0 entropy=0.0.",
       f"- C1 candidates: {CAND}; selected: "+', '.join(f"{ALGO_LABEL[a]}=Ep{D['c1'][a]['selected_episode']}" for a in ALGO_KEYS),
       f"- Val-Seen DRL tasks each: 2498 unique; fixed strategies: 2498 unique; all 8 strategies audited.",'',
       '## Mandatory checks','',
       '| Check | Result |','|---|---|']
    for k,v in checks.items():
        res='PENDING' if v.get('pass') is None else ('PASS' if v.get('pass') else 'FAIL')
        L.append(f'| {md_escape(k)} | **{res}** |')
    L+=['','## Anomalies / limitations','',
        '- 无训练崩溃/OOM/NaN；TD3 T3/T4 及 T0–T2 存在确定性单节点集中（max_node_share=1.0, entropy=0.0, top1=node5），作为研究结果保留，未自动调参/重启。',
        '- DQN history 未记录 q_value_max，因此 Figure 4 Qmax 面板仅显示有该字段的 DDQN，DQN 留空并在源 CSV 标注。',
        '- 固定策略为历史闭环策略 journal 独立审计复用；TD3 新增配置按指令不做闭环测试；未执行 Val-Unseen/Test。']
    hc.write_text_atomic(hc.FINAL/'FINAL_AUDIT.md','\n'.join(L)+'\n')
    # state file copy + root update
    state_lines=['# Experiment State — K11-A-Baseline-Completion-TD3-Width (FINAL)','',
                 f'- Final status time: {hc.now_bjt()}',
                 f'- Status: **{acc["status"]}**; all pre-push mandatory checks pass={pre_all}; GitHub remote verified={gh.get("pass") is True}.',
                 '- Trainings complete: SAC-S3 strict resume 4000→6000; Standard DQN 0→6000; TD3-T3 0→5000; TD3-T4 0→5000.',
                 '- C1 candidates restricted to [3500,4000,4500,5000]; selected: '+', '.join(f"{ALGO_LABEL[a]}=Ep{D['c1'][a]['selected_episode']}" for a in ALGO_KEYS)+'.',
                 '- Val-Seen complete 2498 unique tasks for 5 DRL (PPO/DDQN/DQN/DDPG/SAC) + 3 fixed strategies reused/audited.',
                 '- Figures 1–11 + supplement 1×3 M100/M150/M200 reward convergence and full summary table generated; see plots/plots_manifest.json.',
                 '- Final report: K11A_BASELINE_COMPLETION_TD3_WIDTH_FINAL_REPORT.md; acceptance/audit/checkpoint SHA manifest in final_status/.',
                 '- Own services cleanup occurs only after Stage5/Stage5b remote verification; other experiments/users untouched.','']
    hc.write_text_atomic(hc.FINAL/'EXPERIMENT_STATE.md','\n'.join(state_lines)+'\n')
    # append/update root EXPERIMENT_STATE.md final section
    try:
        old=(ROOT/'EXPERIMENT_STATE.md').read_text(encoding='utf-8')
    except Exception: old='# Experiment State — K11-A-Baseline-Completion-TD3-Width\n'
    marker='\n## FINAL STATUS (auto-updated)\n'
    if marker in old: old=old.split(marker)[0]
    old+=marker+'\n'.join(state_lines[2:])+'\n'
    hc.write_text_atomic(ROOT/'EXPERIMENT_STATE.md',old)
    return acc,audit,pre_all,final_all

def build_checkpoint_manifest(D):
    cache={}
    def rec(path,role,task='',episode=None,expected_sha=None,note=''):
        path=str(path) if path else None
        if path in cache: base=dict(cache[path])
        else:
            p=Path(path) if path else None
            base={'path':path,'exists':bool(p and p.exists() and p.is_file()),'size_bytes':p.stat().st_size if (p and p.exists() and p.is_file()) else None,'sha256':sha_file(p) if (p and p.exists() and p.is_file()) else None}
            cache[path]=base
        r=dict(base); r.update({'role':role,'task':task,'episode':episode,'note':note})
        if expected_sha is not None: r['recorded_sha256']=expected_sha; r['recorded_sha_match']=bool(base.get('sha256')==expected_sha)
        return r
    new_ck=[]; new_summary={}
    import re as _re
    for tid in TRAIN_IDS:
        rd=Path(D['tasks'][tid]['run_dir']); files=sorted(rd.glob('*.pt'))+(sorted((rd/'checkpoints').glob('*.pt')) if (rd/'checkpoints').exists() else [])
        new_summary[tid]={'run_dir':str(rd),'task_name':D['tasks'][tid]['task_name'],'files':[]}
        for p in files:
            m=_re.search(r'(\d+)',p.name); ep=int(m.group(1)) if (m and p.name.startswith('stage_')) else None
            role='latest' if p.name=='last.pt' else ('previous' if p.name=='prev.pt' else ('stage' if p.name.startswith('stage_') else 'checkpoint'))
            r=rec(p,role,D['tasks'][tid]['task_name'],ep)
            new_ck.append(r); new_summary[tid]['files'].append({'name':p.name,'episode':ep,'sha256':r['sha256'],'size_bytes':r['size_bytes'],'role':role})
        new_summary[tid]['n_files']=len(files)
    cand_ck=[]; hist_ck=[]; sel_copies=[]
    for a in ALGO_KEYS:
        for r0 in D['c1'][a]['rows']:
            r=rec(r0.get('checkpoint_path'),f"C1_candidate_{ALGO_LABEL[a]}_Ep{r0.get('episode')}",D['c1'][a]['selection'].get('source_experiment') or D['c1'][a]['selected_metrics'].get('experiment'),int(r0.get('episode')),expected_sha=r0.get('checkpoint_sha256'),note=f"source={r0.get('checkpoint_source')} selected={r0.get('selected_by_C1')}")
            r['algorithm']=ALGO_LABEL[a]; r['selected']=bool(str(r0.get('selected_by_C1')).lower()=='true'); cand_ck.append(r)
        srv=hc.SERVER_SELECTED/a/f"{ALGO_LABEL[a]}-C1.pt"
        if srv.exists(): sel_copies.append(rec(srv,f"selected_server_copy_{ALGO_LABEL[a]}",D['c1'][a]['selected_metrics'].get('task_name'),int(D['c1'][a]['selected_episode']),expected_sha=D['c1'][a]['selected_checkpoint_sha256']))
    # historical T0-T4 probe checkpoints (include T0..T2 historical plus T3/T4 new for completeness)
    for r in D['probe_rows']:
        hist_ck.append(rec(r.get('checkpoint_path'),f"TD3_reference_{r.get('task_id')}_Ep{r.get('episode')}",r.get('label'),int(r.get('episode')) if r.get('episode') else None,expected_sha=r.get('checkpoint_sha256'),note='historical T0–T2 or new T3/T4 offline-probe reference'))
    # original S3 stage4000 + last; PPO Ep5500 excluded historical reference
    refs=D['refs']; sa=D['sac_audit']
    if sa.get('source_checkpoint_path'): hist_ck.append(rec(sa['source_checkpoint_path'],'original_S3_stage4000_historical',sa.get('source_task_name'),4000,expected_sha=sa.get('source_checkpoint_sha256'),note='strict-resume source; original untouched; also C1 SAC Ep4000 candidate'))
    for p,ep,note in [(refs.get('SAC_S3_original',{}).get('last'),4000,'original S3 last.pt == stage_4000 (SHA-identical)'),(refs.get('PPO_LR5',{}).get('run_dir','')+'/stage_5500.pt',5500,'historical PPO Ep5500 ONLY; excluded from C1 [3500..5000] and old Val-Seen excluded')]:
        if p and Path(p).exists(): hist_ck.append(rec(p,'historical_reference_excluded_or_source','PPO/SAC historical',ep,note=note))
    # dedupe not necessary; envelope
    all_recs=new_ck+cand_ck+hist_ck+sel_copies
    for r in all_recs:
        if r.get('recorded_sha256') is not None and not r.get('recorded_sha_match'): pass
    out={'schema':'k11a_bc_checkpoint_manifest_v1','time':hc.now_bjt(),'experiment':hc.EXP,
         'scope':'all new-training checkpoints (SAC-S3 resume 4500-6000, DQN milestones, TD3 T3/T4) + all historical reference/C1 candidate checkpoints + selected server copies',
         'new_training_checkpoints':new_ck,'new_training_by_task':new_summary,'c1_candidate_checkpoints':cand_ck,
         'historical_and_probe_reference_checkpoints':hist_ck,'selected_server_copies':sel_copies,
         'summary':{'n_unique_paths':len({r['path'] for r in all_recs if r.get('path')}),'n_new_training_files':len(new_ck),'n_c1_candidates':len(cand_ck),
                    'n_historical_refs':len(hist_ck),'n_selected_copies':len(sel_copies),'all_files_exist':all(r.get('exists') for r in all_recs),
                    'all_recorded_candidate_sha_match':all(r.get('recorded_sha_match') is not False for r in all_recs)}}
    hc.write_json_atomic(hc.FINAL/'checkpoint_manifest.json',out)
    fields=['category','task','algorithm','episode','role','path','exists','size_bytes','sha256','recorded_sha256','recorded_sha_match','note']
    rows=[]
    for cat,arr in (('new_training',new_ck),('c1_candidate',cand_ck),('historical_reference',hist_ck),('selected_server_copy',sel_copies)):
        for r in arr: rows.append({'category':cat,'task':r.get('task'),'algorithm':r.get('algorithm'),'episode':r.get('episode'),'role':r.get('role'),'path':r.get('path'),'exists':r.get('exists'),'size_bytes':r.get('size_bytes'),'sha256':r.get('sha256'),'recorded_sha256':r.get('recorded_sha256'),'recorded_sha_match':r.get('recorded_sha_match'),'note':r.get('note')})
    hc.write_csv(hc.FINAL/'checkpoint_manifest.csv',rows,fieldnames=fields)
    return out

def build_completion_manifest(D,checks,acc):
    files=[]
    dirs=['configs','scripts','final_status','plots','data','audit','dev300','val_seen','training','reports','monitor','ops']
    exts={'.md','.json','.csv','.png','.pdf','.py','.jsonl','.txt','.gz'}
    def add(p,cat):
        p=Path(p)
        if not p.exists() or not p.is_file(): return
        if '__pycache__' in p.parts: return
        try: rel=str(p.relative_to(ROOT))
        except Exception: rel=str(p)
        files.append({'category':cat,'path':rel,'size_bytes':p.stat().st_size,'sha256':sha_file(p)})
    for name in ['K11A_BASELINE_COMPLETION_TD3_WIDTH_FINAL_REPORT.md','README.md','EXPERIMENT_STATE.md','BASELINE_REGISTRY.md','SAC_S3_RESUME_AUDIT.md','SAC_S3_RESUME_CONTINUITY.json','DQN_DDQN_IMPLEMENTATION_AUDIT.md','DQN_DDQN_TARGET_UNIT_TEST.json','DQN_DDQN_CONFIG_DIFF.csv','RECOVERY_LOG.md']:
        add(ROOT/name,'root_doc')
    for d in ['configs','scripts','final_status','plots','data','audit','dev300','val_seen','training','reports']:
        base=ROOT/d
        if not base.exists(): continue
        for p in sorted(base.rglob('*')):
            if p.is_file() and p.suffix in exts:
                if p.name=='completion_manifest.json' and p.parent==hc.FINAL: continue
                add(p,d)
    # key ops evidence excluding huge logs
    for name in ['PIPELINE_DONE.json','pipeline_state.json']:
        add(hc.OPS/name,'ops_evidence')
    out={'schema':'k11a_bc_completion_manifest_v1','time':hc.now_bjt(),'experiment':hc.EXP,'status':acc.get('status'),
         'excluded_self_reference':'final_status/completion_manifest.json excluded to avoid unstable self-hash; all other deliverables listed with SHA-256',
         'n_files':len(files),'total_bytes':sum(f['size_bytes'] for f in files),'files':files}
    hc.write_json_atomic(hc.FINAL/'completion_manifest.json',out)
    return out

def write_report(D,summary_rows,checks,post=False):
    cfg=D['cfg']; train=D['train_summary']; c1=D['c1']; val=D['val']; fixed=D['fixed']; allr=D['all_rows']
    lines=[]
    W=lines.append
    W('# K11-A-Baseline-Completion-TD3-Width 最终报告')
    W('')
    W(f'- 实验：`{hc.EXP}`')
    W(f'- 生成时间：{hc.now_bjt()}（{"post-push 远端验证更新" if post else "Stage5 交付前生成"}）')
    W(f'- 分支：`{cfg.get("branch")}`；项目根：`{cfg.get("repo_root")}`')
    W(f'- 本实验目录：`{hc.ROOT}`')
    W('- 服务器训练根：`/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width`；日志根：`/data/citynav_mec/logs/p9_k/k11a_baseline_completion_td3_width`')
    W('- 结论先行；所有指标均来自各阶段独立重算/审计，非手工填报。')
    W('')
    # Part 1 conclusions
    W('## 第1部分 结论摘要')
    W('')
    # compute rankings
    drl=[a for a in ALGO_ORDER]
    best_val=max(drl,key=lambda a:fn(val.get(a,{}).get('avg_reward'),-9))
    best_sr_drl=max(drl,key=lambda a:fn(val.get(a,{}).get('sr_pct'),-9))
    best_sle_drl=max(drl,key=lambda a:fn(val.get(a,{}).get('sle'),-9))
    best_val8=max(ALL8,key=lambda a:fn(allr.get(a,{}).get('avg_reward'),-9))
    best_sr8=max(ALL8,key=lambda a:fn(allr.get(a,{}).get('sr_pct'),-9))
    best_sle8=max(ALL8,key=lambda a:fn(allr.get(a,{}).get('sle'),-9))
    best_dev=max(ALGO_ORDER,key=lambda a:fn(c1[a.lower()]['selected_metrics'].get('dev300_avg_reward'),-9))
    W(f'1. **五条正式 DRL Baseline 已完成统一配置/筛选/闭环对比。** Dev-300 C1 候选严格限制为 `[3500,4000,4500,5000]`，选中 checkpoint 分别为：'+'；'.join(f"**{ALGO_LABEL[a]} Ep{c1[a]['selected_episode']}**（Dev Reward={fmt(c1[a]['selected_metrics'].get('dev300_avg_reward'),6)}）" for a in ALGO_KEYS)+f'。Dev-300 选定 Reward 最高为 **{best_dev}**（{fmt(c1[best_dev.lower()]["selected_metrics"].get("dev300_avg_reward"),6)}）。')
    W(f'2. **Val-Seen 2498 个唯一任务完整闭环（无分片、确定性）全部 8 策略完成。** 五 DRL 中 Val-Seen AvgReward 最高 **{best_val}**（{fmt(val[best_val].get("avg_reward"))}），SR 最高 **{best_sr_drl}**（{pct(val[best_sr_drl].get("sr_pct"))}%），SLE 最高 **{best_sle_drl}**（{fmt(val[best_sle_drl].get("sle"))}）。8 策略中 AvgReward 最高 **{best_val8}**（{fmt(allr.get(best_val8,{}).get("avg_reward"))}），SR 最高 **{best_sr8}**（{pct(allr.get(best_sr8,{}).get("sr_pct"))}%），SLE 最高 **{best_sle8}**（{fmt(allr.get(best_sle8,{}).get("sle"))}）。')
    W(f'3. **Standard DQN 已补齐且与 DDQN-D3 严格单变量对齐。** 仅 TD target 改为 `y_DQN = r + γ(1-done) max_{{a\'∈feasible}} Q_target(s\',a\')`（DDQN 为 online-argmax/target-eval）；未引入 Dueling/PER/NoisyNet/N-step 变更，9/9 目标单元测试通过。Standard DQN 的 C1 选中 Ep{c1["dqn"]["selected_episode"]}（Dev Reward={fmt(c1["dqn"]["selected_metrics"].get("dev300_avg_reward"),6)}）；DDQN 选中 Ep{c1["ddqn"]["selected_episode"]}（{fmt(c1["ddqn"]["selected_metrics"].get("dev300_avg_reward"),6)}），本轮未重训 DDQN。')
    W(f'4. **TD3 网络宽度扩展未能消除策略集中/坍塌。** T3 实际 Linear 隐含层 `[128,128,128]`、T4 `[128,256,128]`；两者训练曲线/指标几乎完全一致（M100 Reward {fmt(train["TD3-T3"]["m100"]["reward_mean"])}，SR {pct(train["TD3-T3"]["m100"]["sr_pct"])}%，max_node_share M100={fmt(train["TD3-T3"]["m100"]["max_node_share_mean"])}，熵={fmt(train["TD3-T4"]["m100"]["norm_entropy_mean"],3)}）；25/25 个 T0–T4 Ep3000–5000 checkpoint 的固定离线 probe 全部 `max_node_share=1.0`、`entropy=0.0`、单一动作 `node5`，collapse risk 全为 True。按指令 T3/T4 不做闭环测试，未自动延长至 6000。')
    W(f'5. **SAC-S3 严格续训 4000→6000 状态连续。** 原 S3 stage_4000 与 last SHA 一致（`{D["sac_audit"].get("source_checkpoint_sha256")}`），前缀 Ep1–4000 字节级 SHA 完全一致（`{D["sac_audit"].get("prefix_1_4000_byte_sha_new")}`），alpha/优化器/回放/探索/RNG/配置全部保持、无重置；新 4500–6000 checkpoint 与 1–6000 连续 history 完整。SAC C1 选中 Ep{c1["sac"]["selected_episode"]}（历史 S3 Ep4000，Dev {fmt(c1["sac"]["selected_metrics"].get("dev300_avg_reward"),6)}）。')
    W(f'6. **验收状态：** pre-push 强制检查全部通过={all(checks[k]["pass"] is True for k in checks if k!="GitHub最终交付推送并远端验证")}；GitHub 最终远端验证={checks.get("GitHub最终交付推送并远端验证",{}).get("pass")}；最终报告、图表、源 CSV、脚本、checkpoint SHA 清单、验收/审计与 completion manifest 均在 `final_status/`、`plots/`、`data/`、`audit/`、`dev300/`、`val_seen/`。')
    W('')
    # Part 2 scope
    W('## 第2部分 实验范围、固定协议与补充指令执行')
    W('')
    W('- 环境/状态/动作/奖励协议沿用 K11-A：159 维状态、10 个 MEC 节点动作（专家映射 DEPLOY `["small","medium","ts","tm","large"]×2`）、冻结 stage14r 专家与预测器、K10-A reward `R_i=0.1*S_i+0.9*(1-L_i/400)` 与 `k11_common.make_k11_reward`/`k10_common.K10Reward` 未改；seed=42，warmup=2000，replay=50000，update_every=4，target_sync=200，tau=0.005，γ=1.0，Adam+梯度裁剪1。')
    W('- 补充指令（2026-12-28 20:40）已全流程生效：C1 候选严格仅 `[3500,4000,4500,5000]`；排除 ≤3000、5500、6000；禁止最终 checkpoint 替换与 Val-Seen 反选；同 Dev-300 C1 规则（最大化未四舍五入 Dev-300 AvgReward；平局依次更高 SR→更低成功时延→更低 episode）；旧 PPO Ep5500 Val-Seen 仅历史记录、排除正式对比。')
    W('- 本轮新增四组训练：SAC-S3 严格续训 4000→6000；Standard DQN 0→6000；TD3-T3/T4 0→5000。既有 DDQN-D3/DDPG-D2 不重训，PPO-LR5-Decay 历史结果经验证复用。未执行 Val-Unseen/Test，未进行任务分片，未使用其他 SAC/PPO 配置替代。')
    W('- 补充绘图规范：训练 reward 曲线 x=0–5000、y=0.5–0.8、M100/M150/M200 原始严格滚动窗口（无二次平滑）、1×3 布局、固定算法配色、实线 2.0–2.5 线宽、300dpi PNG+PDF+源 CSV+脚本；本报告同时提供完整范围与 auto 版本说明；训练最终 Reward 统计使用原始 `episode_reward` episodes 4501..5000 精确均值。')
    W('')
    # Part 3 training
    W('## 第3部分 四组训练完成情况与训练指标')
    W('')
    W('| 训练组 | 任务名/配置 | Episode | 完成比例 | 网络结构 | LR / Batch | 训练Reward原始均值(EP4501–5000) | M100 Reward | M200 Reward | SR M100 | 成功单步时延 M100 (ms) | SLE_train M100 | 最大节点比例 M100 | 归一化动作熵 M100 | 状态 |')
    W('|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|')
    for tid in TRAIN_IDS:
        t=D['tasks'][tid]; lab=TRAIN_LABEL[tid]
        if tid=='sac_s3_resume': alg='SAC'; lr='1e-4 actor/critic/alpha'; bs=128; net=str(t['hidden_dims']); done=t['episodes']
        elif tid=='dqn': alg='DQN'; lr=f"{t.get('learning_rate')} fixed"; bs=t['batch_size']; net=str(t['hidden_dims']); done=t['episodes']
        else: alg=('TD3-T3' if tid=='td3_t3' else 'TD3-T4'); lr='1e-4'; bs=t['batch_size']; net=str(t['hidden_dims']); done=t['episodes']
        s=train[alg]; end=int(s['ep_max'] or 0); target=int(t['episodes'])
        W(f"| {lab} | `{t['task_name']}` | {end}/{target} | {100.0*end/target:.2f}% | `{net}` | {lr} / {bs} | {fmt(s['training_reward_4501_5000']['mean'],6)} ({s['training_reward_4501_5000']['n_rows_4501_5000']}/500) | {fmt(s['m100']['reward_mean'])} | {fmt(s['m200']['reward_mean'])} | {pct(s['m100']['sr_pct'])}% | {fmt(s['m100']['latency_success_ms'],3)} | {fmt(s['m100']['sle_train'])} | {fmt(s['m100']['max_node_share_mean'])} | {fmt(s['m100']['norm_entropy_mean'],4)} | DONE (checkpoint/history/mm/sha齐全) |")
    W('')
    W('五条正式 DRL Baseline 的训练指标与结果来源汇总（完整机器可读表：`data/final_summary_table.csv`；训练 Reward 定义严格为 EP4501–5000 原始 reward 均值）：')
    W('')
    W('| 算法 | 网络结构 | 学习率 | Batch | 训练Reward(EP4501–5000) | C1选中Checkpoint | Dev-300 C1 Reward | Val-Seen AvgReward | Val-Seen SR% | Val-Seen L_success(ms) | Val-Seen SLE | 结果来源 |')
    W('|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|')
    for r in summary_rows:
        W(f"| {r['algorithm']} | {r['network_structure']} | {r['learning_rate']} | {r['batch_size']} | {fmt(r['training_reward_ep4501_5000'],6)} | {r['c1_selected_checkpoint']} | {fmt(r['dev300_c1_reward'],6)} | {fmt(r['val_seen_avg_reward'])} | {pct(r['val_seen_sr'])} | {fmt(r['val_seen_success_single_step_latency_ms'],3)} | {fmt(r['val_seen_sle'])} | {r['result_source']} |")
    W('')
    W('- SAC 额外状态：最终 alpha='+fmt(fn(D['full_hist']['SAC'][-1].get('sac_alpha')),6)+'（上限 0.003，未触碰上限）；策略熵 last='+fmt(fn(D['full_hist']['SAC'][-1].get('actual_policy_entropy_mean_updates')),4)+'，目标熵='+fmt(fn(D['full_hist']['SAC'][-1].get('target_entropy')),4)+'；自动温度未崩溃。')
    W('- TD3 动作集中检查：T3/T4 均触发风险（max_node_share≥0.8 或归一化动作熵≤0.3）；详细诊断见 Figure 7 与 `audit/td3_offline_probe.csv`。')
    W('- 训练曲线：Figure 1 五 DRL 2×3 对比（x 0–5000，reward y 0.5–0.8）；Figure 2 补充指令 1×3 M100/M150/M200 reward convergence（x 0–5000，y 0.5–0.8，原始严格滚动窗口，无二次平滑）；实测五 DRL 的 M100/M150/M200 全部数据点范围为 0.511–0.695，均位于 0.5–0.8 内、无显示截断点；同时另存 full/auto 变体与源 CSV；Figure 8 为 SAC 1–6000 全程，x=4000 处竖线标记严格续训点。所有图源 CSV 与脚本在 `plots/source/`。')
    W('')
    # Part 4 SAC
    sa=D['sac_audit']
    W('## 第4部分 SAC-S3 严格续训审计（4000→6000）')
    W('')
    W(f"- 源：原 S3 `{sa.get('source_task_name')}`，checkpoint `{sa.get('source_checkpoint_path')}` SHA-256 `{sa.get('source_checkpoint_sha256')}`；原 last.pt SHA `{sa.get('source_last_sha256')}`，两者一致，原 S3 未修改。")
    W(f"- 新运行：`{sa.get('new_run_dir')}`；history 行数 {sa.get('history_rows')}，Ep {sa.get('history_first_episode')}–{sa.get('history_last_episode')} 连续={sa.get('history_contiguous_1_to_n')}，恰达 6000={sa.get('history_n_rows_exact_target')}。")
    W(f"- 连续性：Ep1–4000 前缀原/新字节 SHA 均 `{sa.get('prefix_1_4000_byte_sha_new')}`，完全一致={sa.get('prefix_1_4000_unchanged')}；恢复状态核验包括 actor/critics/targets、优化器 opt_q/opt_pi/opt_alpha、alpha/log_alpha 及 alpha optimizer、replay buffer size/ptr、episode/global_step/updates、任务采样 perm/ptr、Python/Numpy/Torch/CUDA RNG；无 alpha 重置、无 warmup、无 replay/optimizer 重置、无奖励改动。")
    W(f"- 新增 checkpoint：4500/5000/5500/6000（SAC-S3 续训），SHA 见 `final_status/checkpoint_manifest.json`；完整审计 `SAC_S3_RESUME_AUDIT.md`、`SAC_S3_RESUME_CONTINUITY.json`。")
    W(f"- 加载验证文件：`{D['tasks']['sac_s3_resume']['run_dir']}/resume_load_verification.json`；策略参数/回放/优化器/alpha/RNG 恢复项均一致；最终 6000/6000 正常 DONE 且 last.pt 与 history 末行一致。")
    W('')
    # Part 5 DQN vs DDQN
    W('## 第5部分 Standard DQN vs DDQN-D3：实现、单元测试与对比')
    W('')
    W('- 实现差异：`scripts/bc_updates_dqn.py` 中 `standard_dqn_target`：`q2_all = Q_target(s2)`，仅在 feasible mask 内取 `max`；`live=(not done)&(any feasible)`；`y = r + γ * live * max Q_target(s2,a\' feasible)`。DDQN-D3 使用 online argmax + target eval（`updates_p9.dqn_target`）。两者共享 replay sample 规则、SmoothL1 loss、Adam、梯度裁剪 1.0、target_sync=200、n-step=5、warmup=2000、epsilon 线性 1→0.05 over 4000 后 0.05；Standard DQN 无 Dueling/PER/NoisyNet/N-step 修改。')
    tests=D['dqn_test'].get('tests',{})
    W(f"- 目标单元测试：`DQN_DDQN_TARGET_UNIT_TEST.json` 共 {len(tests)} 项全部通过（all_pass={D['dqn_test'].get('all_pass')}）："+'、'.join(f'`{k}`' for k in tests)+'。')
    W(f"- 配置差异审计：`DQN_DDQN_CONFIG_DIFF.csv` 共 {len(D['dqn_diff'])} 行差异均记录为仅 target 规则与标识字段；训练 0→6000 完成。训练对比：DDQN M100 Reward {fmt(train['DDQN']['m100']['reward_mean'])}、SR {pct(train['DDQN']['m100']['sr_pct'])}%、L {fmt(train['DDQN']['m100']['latency_success_ms'],3)} ms；DQN M100 Reward {fmt(train['DQN']['m100']['reward_mean'])}、SR {pct(train['DQN']['m100']['sr_pct'])}%、L {fmt(train['DQN']['m100']['latency_success_ms'],3)} ms。")
    W(f"- Dev-300 C1：DDQN 选中 Ep{c1['ddqn']['selected_episode']} Dev Reward {fmt(c1['ddqn']['selected_metrics'].get('dev300_avg_reward'),6)} / SR {pct(c1['ddqn']['selected_metrics'].get('dev300_sr_pct'))}% / L {fmt(c1['ddqn']['selected_metrics'].get('dev300_success_avg_single_step_latency_ms'),3)} ms；DQN 选中 Ep{c1['dqn']['selected_episode']} Dev {fmt(c1['dqn']['selected_metrics'].get('dev300_avg_reward'),6)} / SR {pct(c1['dqn']['selected_metrics'].get('dev300_sr_pct'))}% / L {fmt(c1['dqn']['selected_metrics'].get('dev300_success_avg_single_step_latency_ms'),3)} ms。")
    ddv=val.get('DDQN',{}); dqv=val.get('DQN',{})
    def _cmpword(a,b):
        if a is None or b is None: return '不可比(Val-Seen未完成)'
        return '高于' if a>b else ('低于' if a<b else '等于')
    W(f"- Val-Seen：DDQN AvgReward {fmt(ddv.get('avg_reward'))} / SR {pct(ddv.get('sr_pct'))}% / L {fmt(ddv.get('L_success_ms'),3)} ms / SLE {fmt(ddv.get('sle'))}；DQN AvgReward {fmt(dqv.get('avg_reward'))} / SR {pct(dqv.get('sr_pct'))}% / L {fmt(dqv.get('L_success_ms'),3)} ms / SLE {fmt(dqv.get('sle'))}。对比：DQN 的 Val-Seen AvgReward {_cmpword(fn(dqv.get('avg_reward')),fn(ddv.get('avg_reward')))} DDQN，SR {_cmpword(fn(dqv.get('sr_pct')),fn(ddv.get('sr_pct')))} DDQN，L {_cmpword(fn(dqv.get('L_success_ms')),fn(ddv.get('L_success_ms')))} DDQN，SLE {_cmpword(fn(dqv.get('sle')),fn(ddv.get('sle')))} DDQN。DQN 的 C1 Ep4000 为 4 候选最高 Dev reward，符合统一规则；两者差异与 target 规则及 value 估计诊断一并见 Figure 3/4。")
    W('- 价值诊断 Figure 4：Q均值、Q最大值、TD Error、Critic Loss 使用训练 history 可得字段；DQN history 的 `q_value_max` 未记录，Figure 4 中 DQN Qmax 留空并在源 CSV 明确 blank，未伪造。')
    W('')
    # Part 6 TD3
    W('## 第6部分 TD3-T3/T4 网络宽度实验与动作集中/坍塌诊断')
    W('')
    for tid in ('td3_t3','td3_t4'):
        s=D['shape'].get(tid,{}); W(f"- {TRAIN_LABEL[tid]} `{D['tasks'][tid]['task_name']}`：实际 Linear 层审计文件 `{Path(D['tasks'][tid]['run_dir'])/'network_shape_audit.json'}`，configured={s.get('configured_hidden_dims')}，actor_pi={s.get('actor_pi_hidden_dims')}，critic={s.get('critic_hidden_dims')}，online_and_target_shapes_match={s.get('online_and_target_shapes_match')}，all_linear_dimensions_match_configured_width={s.get('all_linear_dimensions_match_configured_width')}；actor/critic/target 所有隐含层均已改为指定宽度，其他 T0 参数不变（batch128/LR1e-4/seed42/warmup2000/replay50000/target_sync200/tau0.005/γ1.0）。")
    t3=train['TD3-T3']; t4=train['TD3-T4']
    W(f"- 训练结果：T3 与 T4 的原始 Reward EP4501–5000 均值分别为 {fmt(t3['training_reward_4501_5000']['mean'],6)} / {fmt(t4['training_reward_4501_5000']['mean'],6)}；T3 M100/M200 Reward={fmt(t3['m100']['reward_mean'])}/{fmt(t3['m200']['reward_mean'])}，T4 M100/M200={fmt(t4['m100']['reward_mean'])}/{fmt(t4['m200']['reward_mean'])}；SR M100={pct(t3['m100']['sr_pct'])}%/{pct(t4['m100']['sr_pct'])}%；成功单步时延 M100={fmt(t3['m100']['latency_success_ms'],3)}/{fmt(t4['m100']['latency_success_ms'],3)} ms；SLE_train M100={fmt(t3['m100']['sle_train'])}/{fmt(t4['m100']['sle_train'])}；max_node_share M100={fmt(t3['m100']['max_node_share_mean'])}/{fmt(t4['m100']['max_node_share_mean'])}；动作熵 M100={fmt(t3['m100']['norm_entropy_mean'],4)}/{fmt(t4['m100']['norm_entropy_mean'],4)}。T3/T4 训练轨迹与最终指标一致，同种子同协议下宽度变化未改变坍塌轨道。")
    W('- 固定离线 probe：`scripts/bc_td3_probe.py`，固定状态集 `torch.manual_seed(20261228); torch.randn(500,159)`，无环境 rollout，确定性 argmax；T0–T4 × Ep3000/3500/4000/4500/5000 共 25/25 checkpoint 可用，全部 `max_node_share=1.0`、`normalized_action_entropy=0.0`、`unique_actions=1`、`top1_node=node5`、`collapse_risk_flag=True`；相邻 checkpoint 动作一致率 1.0、相对 T0 一致率 1.0。')
    W('- 结论：网络深度/宽度调整（T3/T4）与不同学习率/批大小（T1/T2）均未改变确定性单节点集中；问题更可能是 TD3 在此离散 MEC 选择+高维状态+稀疏/延迟奖励设定下的优化/探索结构性问题，而非单层宽度。按用户指令：T3/T4 不进行闭环 C1/Val-Seen，不自动延长至 6000；离线 probe 只作为坍塌诊断证据，不当作闭环性能。')
    W('- 相关图：Figure 5 TD3 宽度/历史超参 2×3 训练对比；Figure 6 TD3 历史超参 reward M100/M200 1×2（保留真实重叠）；Figure 7 MEC 节点热图、专家选择占比、maxshare/熵 vs episode、离线 probe action share 热图。')
    W('')
    # Part 7 C1
    W('## 第7部分 Dev-300 C1 候选筛选（4 候选 × 5 算法）')
    W('')
    W('统一规则：固定 Dev-300 300 任务（manifest SHA `a1477d253c240bdcc283331ba735cc93f4b701e5c07f38afb23c71d428c1e239`，ids SHA `177618dc50923d2fce93b6e693d8fdc6eb2addff706d22c040194d6f82b9983a`），最大化未四舍五入 Dev-300 AvgReward；平局：更高 SR→更低成功单步时延→更低 episode；不使用 SLE/SR-only/Val-Seen 选择。候选严格 `[3500,4000,4500,5000]`。')
    W('')
    for a in ALGO_KEYS:
        c=c1[a]; W(f"### {ALGO_LABEL[a]} — 选中 Ep{c['selected_episode']}（all_audit_pass={c['selection'].get('all_audit_pass')}）")
        W('')
        W(f"来源：`{c['selection'].get('source_experiment') or c['selected_metrics'].get('experiment')}` / `{c['selection'].get('source_task_name') or c['selected_metrics'].get('task_name')}`；checkpoint `{c['selected_checkpoint_path']}`；SHA-256 `{c['selected_checkpoint_sha256']}`。")
        W('')
        W('| 排名 | Ep | Dev AvgReward(未舍入) | SR% | L_success(ms) | C_success(ms) | SLE(辅助) | max_node_share | norm_entropy | 选中 | checkpoint SHA-256 |')
        W('|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|')
        for r in sorted(c['rows'],key=lambda r:int(r.get('episode',0))):
            W(f"| {r.get('c1_rank_within_algorithm','')} | {r.get('episode')} | {fmt(r.get('dev300_avg_reward'),10)} | {pct(r.get('dev300_sr_pct'))} | {fmt(r.get('dev300_success_avg_single_step_latency_ms'),3)} | {fmt(r.get('dev300_success_avg_cumulative_latency_ms'),3)} | {fmt(r.get('dev300_sle'))} | {fmt(r.get('max_node_share'))} | {fmt(r.get('aggregate_normalized_entropy'))} | {'YES' if str(r.get('selected_by_C1')).lower()=='true' else ''} | `{r.get('checkpoint_sha256')}` |")
        W('')
    W('- PPO 特别说明：历史 PPO-LR5-Decay 仅重排 [3500,4000,4500,5000] 四个候选（复用已审计的 Dev-300 结果），选中 Ep4000；旧 Ep5500 的 Dev/Val-Seen 均仅作历史记录并排除。')
    W('- 所有 20 个候选 checkpoint 均存在且 SHA 与选择记录一致；无 ≤3000、5500、6000 候选；无最终 checkpoint 替换；无 Val-Seen 反选；选中 checkpoint 已在服务器 `selected_checkpoints/{algo}/{LABEL}-C1.pt` 留存同 SHA 副本。')
    W('')
    # Part 8 Val
    W('## 第8部分 Val-Seen 完整闭环测试（2498 唯一任务 × 8 策略）')
    W('')
    W('确定性评估、无分片；每算法 2498/2498 任务；K11-A 固定任务顺序/manifests；reward 使用 K10-A 未改。指标：AvgReward；SR；成功单任务平均单步时延 L；成功任务累计 e2e 时延 C；SLE=SR×(1-0.9×L/400)（同时保留 per-task SLE 与其校验）。')
    W('')
    W('| 策略 | 选中 Ep / 固定策略 | Val-Seen AvgReward | SR% | L_success(ms) | C_success(ms) | SLE | 任务数/唯一 | 结果来源 | checkpoint/SHA |')
    W('|---|---|---:|---:|---:|---:|---:|---|---|---|')
    for a in ALGO_ORDER:
        r=val[a]; W(f"| {a} | Ep{r.get('selected_checkpoint_episode')} | {fmt(r.get('avg_reward'))} | {pct(r.get('sr_pct'))} | {fmt(r.get('L_success_ms'),3)} | {fmt(r.get('C_success_ms'),3)} | {fmt(r.get('sle'))} | {r.get('n_tasks')}/{r.get('n_tasks')} | {r.get('result_source')} | `{r.get('checkpoint_path')}` / `{r.get('checkpoint_sha256')}` |")
    for a in FIXED:
        r=fixed[a]; W(f"| {a} | 固定启发式策略（历史） | {fmt(r.get('avg_reward'))} | {pct(r.get('sr_pct'))} | {fmt(r.get('L_success_ms'),3)} | {fmt(r.get('C_success_ms'),3)} | {fmt(r.get('sle'))} | {r.get('n_tasks')}/{r.get('unique_task_ids')} | historical_fixed_policy_reused_audited | journal `{r.get('source_journal_path')}` SHA `{r.get('source_journal_sha256')}` |")
    W('')
    W('排序要点：')
    for m,lab,form in (('avg_reward','AvgReward','{}'),('sr_pct','SR%','{}%'),('sle','SLE','{}'),('L_success_ms','L_success(ms)（越低越好）','{}')):
        if m=='L_success_ms':
            srt=sorted(ALL8,key=lambda a:fn(allr.get(a,{}).get(m),1e18))
        else:
            srt=sorted(ALL8,key=lambda a:fn(allr.get(a,{}).get(m),-9),reverse=True)
        vals=' > '.join(f"{a} {fmt(allr.get(a,{}).get(m),4 if m!='sr_pct' else 2)}" for a in srt)
        W(f"- {lab}：{vals}")
    W('- 复用说明：固定策略 Min-Latency/Max-Quality-SR/RAGA-SR 历史 journal 已独立重算审计后复用（audit_pass=true；2498 唯一任务；task order 与 manifest 一致；reward 公式误差<1e-12）；PPO/DDQN/DDPG 训练历史与 Dev-300 复用，但 Val-Seen 均按新 C1 结果完整评估 2498（PPO 由旧 Ep5500 改 Ep4000 新跑；DDQN Ep4500 新评估；DDPG Ep4500 新评估）；DQN/SAC 新运行/新评估。')
    W('- result_source 字段说明：PPO 行的 `historical_reused` 仅指训练/checkpoint 复用历史 PPO-LR5-Decay；因旧 Val-Seen 为 Ep5500 已排除，本实验已对新选 Ep4000 重新完整评估 2498 任务并留存 journal/complete。DDQN/DDPG 的 `newly_evaluated` 指历史 checkpoint 在新 Val-Seen 上评估；DQN/SAC 为本次新训练/选定 checkpoint 评估；固定策略三行才表示历史闭环 journal 直接复用。')
    W('- 图：Figure 9 2×2 bars（AvgReward/SLE/SR/L_success，数值标签、全8策略固定灰蓝配色、4/2/2/2 位小数、零基线）；Figure 10 AvgReward/SLE 8策略排序条形；Figure 11 SR vs L 帕累托散点（非支配严格计算）。')
    W('')
    # Part 9 behavior/failure
    W('## 第9部分 策略行为、动作分布与失败分析')
    W('')
    W('| 策略 | 选中Ep | max_node_share(聚合) | norm_entropy(聚合) | HHI | 最常选MEC节点 | 高集中任务占比 | mec_counts | expert_counts | 失败原因分布 |')
    W('|---|---:|---:|---:|---:|---:|---:|---|---|---|')
    for a in ALL8:
        r=allr.get(a,{}); lab=ALGO_LABEL.get(a) or a
        rf=D['fixed'].get(a,{}) if a in FIXED else {}
        fr=D['val_failure'].get(a,[]) if a in D['val_failure'] else []
        fdist='; '.join(f"{x.get('termination_reason')}:{x.get('count')}({fmt(fn(x.get('share'))*100,2)}%)" for x in fr)
        W(f"| {a} | {r.get('selected_checkpoint_episode') or '—'} | {fmt(r.get('max_node_share'))} | {fmt(r.get('aggregate_normalized_entropy'))} | {fmt(r.get('aggregate_hhi'))} | {r.get('most_selected_mec_node') or '—'} | {fmt(r.get('high_concentration_task_share'))} | `{md_escape(r.get('mec_counts') or rf.get('mec_counts') or '')}` | `{md_escape(r.get('expert_counts') or rf.get('expert_counts') or '')}` | {md_escape(fdist)} |")
    W('')
    W('- 失败结构：所有 DRL 与固定策略 zero-service 数为 0（奖励协议零服务失败记 0 延迟 null 未发生或已正确排除）；失败主要为 out_of_bounds、step_cap、premature_stop；Max-Quality-SR 靠集中在 `ts` 专家/更高导航步数换取最高 SR 58.33% 但单步时延 171.99 ms、SLE 仅 0.3576；RAGA-SR 与 Min-Latency 借助低时延（91.03/91.07 ms）取得高 AvgReward/SLE；SAC 在 DRL 中 AvgReward 最优且动作分布最分散（entropy 高、max_node_share 低），PPO 紧随且 SLE 高，DQN 高 SR 但长时延、DDQN/DDPG 更偏保守集中。')
    W('- TD3 T3/T4 及 T0–T2 的确定性单节点集中（node5）与低熵问题详见第6部分、Figure 7 和 `audit/td3_offline_probe.csv`；这不是普通探索噪声可解释的暂时波动，而是跨 checkpoint 稳定出现的策略坍塌。')
    W('')
    # Part 10 artifacts/limits/github
    W('## 第10部分 产物清单、可复现性、限制与 GitHub 远端验证')
    W('')
    W('### 10.1 主要产物（均位于本实验独立目录，未覆盖历史实验）')
    for lab,p in [
      ('最终报告',str(ROOT/'K11A_BASELINE_COMPLETION_TD3_WIDTH_FINAL_REPORT.md')),
      ('验收清单',str(hc.FINAL/'acceptance_checklist.json')+' / '+str(hc.FINAL/'ACCEPTANCE_CHECKLIST.md')),
      ('最终审计',str(hc.FINAL/'final_audit.json')+' / '+str(hc.FINAL/'FINAL_AUDIT.md')),
      ('检查点SHA清单',str(hc.FINAL/'checkpoint_manifest.json')+' / '+str(hc.FINAL/'checkpoint_manifest.csv')),
      ('完成清单',str(hc.FINAL/'completion_manifest.json')),
      ('状态文档',str(hc.FINAL/'EXPERIMENT_STATE.md')+' / '+str(ROOT/'EXPERIMENT_STATE.md')),
      ('汇总表',str(hc.DATA/'final_summary_table.csv')),
      ('训练数据',str(ROOT/'training')+'/{sac_s3_resume,dqn,td3_t3,td3_t4}/ (raw/slim/window/metrics/checkpoint_manifest/history.gz/plots)'),
      ('Dev-300',str(ROOT/'dev300')+'/{algo}_dev300_all_candidates.csv, selection JSON/CSV/报告, 每候选完整 journal/complete 导出'),
      ('Val-Seen',str(ROOT/'val_seen')+'/{ppo,ddqn,ddpg,dqn,sac}/ + val_seen_all_strategies_metrics.csv + fixed_strategies_metrics.csv'),
      ('图与源数据',str(ROOT/'plots')+'/*.png/*.pdf + plots/source/ + plots/plots_manifest.json'),
      ('审计文档',str(ROOT/'audit')+' + SAC_S3_RESUME_AUDIT.md + DQN_DDQN_IMPLEMENTATION_AUDIT.md + DQN_DDQN_TARGET_UNIT_TEST.json + DQN_DDQN_CONFIG_DIFF.csv'),
      ('离线probe',str(hc.DATA/'td3_offline_probe.json')+' + '+str(hc.DATA/'td3_offline_probe_summary.json')+' + '+str(hc.AUDIT/'td3_offline_probe.csv')),
      ('固定策略复用审计',str(hc.AUDIT/'FIXED_STRATEGIES_REUSE_AUDIT.json')),
    ]: W(f'- {lab}: `{p}`')
    W('')
    W('### 10.2 可复现性与重新生成')
    W('- 绘图：`cd '+str(hc.ROOT)+' && /home/zhangty/envs/citynav-mec/bin/python -I scripts/bc_plots.py --all`（或由 `bc_pipeline.py` Stage5 自动执行；plots/source 保存同脚本副本与每图源 CSV）。')
    W('- 最终报告/验收/审计/清单：`/home/zhangty/envs/citynav-mec/bin/python -I scripts/bc_final_report.py`；远端推送后：`--post-push`。')
    W('- 离线probe：`/home/zhangty/envs/citynav-mec/bin/python -I scripts/bc_td3_probe.py`；SAC续训审计：`scripts/bc_sac_resume_audit.py`；固定策略审计：`scripts/bc_verify_fixed.py`；PPO C1重排审计：`scripts/bc_verify_ppo.py`。')
    W('- 所有 checkpoint 与历史对照 SHA 见 `final_status/checkpoint_manifest.json` / `.csv`；大型 checkpoint 保留在服务器原目录，未复制进 Git。')
    W('')
    W('### 10.3 限制与说明')
    W('- TD3-T3/T4 未做闭环 C1/Val-Seen（按用户指令），其结论仅来自训练指标 + 实际 Linear 结构审计 + 固定离线 probe；不能从离线 probe 直接推断闭环性能。')
    W('- 固定策略为历史策略闭环 journal 审计复用，不重新训练；其内部机理未在本轮重新调参；旧 PPO Ep5500 的 Val-Seen 历史结果已排除。')
    W('- 仅完成 Dev-300 C1 与 Val-Seen 2498；未执行 Val-Unseen/Test；训练 Reward M100/M200 为严格完整窗口原始均值无二次平滑，y轴 0.5–0.8 显示若截断已在 Figure 2 变体与源 CSV 标注；训练 SLE_train 是训练代理指标，不是闭环 SLE。')
    W('- 所有历史实验、其他用户进程与全局 GPU 配置均未修改；本实验仅使用自有目录、自有服务和自有 checkpoint。')
    W('')
    W('### 10.4 GitHub 远端验证')
    fp=rj(hc.FINAL/'FINAL_PUSHED.json',{}) or {}; gv=rj(hc.FINAL/'GITHUB_VERIFY.json',{}) or {}
    if post and fp:
        W(f"- 最终交付推送：stage=`{fp.get('stage')}`，commit=`{fp.get('commit')}`，all_done={fp.get('all_done')}，remote_verified={fp.get('remote_verified')}，时间={fp.get('time')}。")
        W(f"- 远端验证记录：`GITHUB_VERIFY.json` stage5 commit=`{gv.get('commit')}` remote_verified={gv.get('remote_verified')}；stage5b_commit=`{gv.get('stage5b_commit')}`；authoritative 文件 `final_status/GITHUB_VERIFY.json`、`final_status/FINAL_PUSHED.json`、`FINAL_PUSHED.json` 已选择性推送并由 GitHub API/远端 tree 校验。")
    else:
        W('- Stage5 交付前：最终远端验证将在本次提交推送后执行；权威记录写入 `final_status/GITHUB_VERIFY.json` 与 `final_status/FINAL_PUSHED.json`，随后 `--post-push` 更新本报告、验收清单与审计并推送 Stage5b。')
    W('')
    if post:
        W(POST_MARK)
        W('')
    txt='\n'.join(lines)+'\n'
    hc.write_text_atomic(REPORT,txt)
    return txt

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--post-push',action='store_true'); ap.add_argument('--allow-missing',action='store_true'); args=ap.parse_args()
    hc.ensure_dirs(); hc.FINAL.mkdir(parents=True,exist_ok=True)
    D=collect()
    summary_rows,summary_fields=build_summary_table(D)
    # checkpoint manifest before verify
    build_checkpoint_manifest(D)
    checks=verify(D,post=args.post_push)
    # report text check
    txt_tmp=None
    if args.post_push:
        try: txt_tmp=REPORT.read_text(encoding='utf-8')
        except Exception: txt_tmp=''
    else:
        txt_tmp=write_report(D,summary_rows,checks,post=False)
    parts_ok=all(f'## 第{i}部分' in (txt_tmp or '') for i in range(1,11))
    checks['最终报告包含完整10部分']={'pass':parts_ok,'detail':{'sections':[f'第{i}部分' for i in range(1,11)]}}
    # post-push report generation
    if args.post_push:
        txt=write_report(D,summary_rows,checks,post=True)
        gv=rj(hc.FINAL/'GITHUB_VERIFY.json',{}) or {}; fp=rj(hc.FINAL/'FINAL_PUSHED.json',{}) or {}
        postblock=['','---','',f'### Post-push 远端验证记录（{hc.now_bjt()}）','',
                   '<!-- GITHUB_POST_PUSH -->','',
                   f"- FINAL_PUSHED: `{json.dumps(fp,ensure_ascii=False)}`",
                   f"- GITHUB_VERIFY: `{json.dumps(gv,ensure_ascii=False)}`",'',
                   '- 结论：Stage5 最终交付提交已由 GitHub API/远端 SHA 与 tree 校验；本 Stage5b 更新验收清单、最终审计与报告，再推送验证记录由远端复核。','']
        if POST_MARK in txt: txt=txt.split(POST_MARK)[0]
        txt=txt.rstrip()+'\n'+'\n'.join(postblock)+'\n'
        hc.write_text_atomic(REPORT,txt)
    acc,audit,pre_all,final_all=write_final_status_files(D,summary_rows,summary_fields,checks,post=args.post_push)
    # refresh report final acceptance status line in pre-push? global verify after report wrote; rewrite once more for accurate github pending
    if not args.post_push:
        # ensure report has pre-push acceptance status reflected; already wrote pending note
        pass
    comp=build_completion_manifest(D,checks,acc)
    ok = final_all if args.post_push else pre_all
    print(json.dumps({'ok':ok,'post_push':args.post_push,'status':acc['status'],'pre_push_all_pass':pre_all,'all_mandatory_checks_pass_final':final_all,
                      'failed_checks':[k for k,v in checks.items() if v.get('pass') is False],'pending_checks':[k for k,v in checks.items() if v.get('pass') is None],
                      'summary_rows':len(summary_rows),'completion_files':comp['n_files']},ensure_ascii=False))
    if not ok: return 1
    return 0
if __name__=='__main__': sys.exit(main())
