#!/usr/bin/env python3
"""Per-task training stage/final export, C1 export and Val-Seen export for
K11-A-Baseline-Completion-TD3-Width. Strict raw rolling windows; supplement
curve/reward rules; no fabricated fields; no modification of server runs."""
from __future__ import annotations
import argparse, csv, gzip, hashlib, json, math, os, shutil, sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import bc_common as hc
import bc_metrics as bm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TRAIN_BY_ID={t['id']:t for t in hc.CONFIG['training_tasks']}
COL={'sac_s3_resume':'#D55E00','dqn':'#0072B2','td3_t3':'#009E73','td3_t4':'#CC79A7'}
DPI=300

def fnum(x,d=None):
    try:
        if x is None or str(x).strip() in ('','None','nan','NaN'): return d
        v=float(x); return v if math.isfinite(v) else d
    except Exception: return d

def load_history_prefix(path,max_ep=None):
    p=Path(path); out=[]
    if not p.exists(): return out
    with open(p,encoding='utf-8',errors='replace') as f:
        for ln in f:
            ln=ln.strip()
            if not ln: continue
            try: r=json.loads(ln)
            except Exception: continue
            if max_ep is not None and int(r.get('episode',0))>int(max_ep): continue
            out.append(r)
    out.sort(key=lambda r:int(r.get('episode',0)))
    # dedupe keeping first (should be none)
    seen=set(); rows=[]
    for r in out:
        ep=int(r.get('episode',0))
        if ep in seen: continue
        seen.add(ep); rows.append(r)
    return rows

def raw_reward(r): return fnum(r.get('episode_reward',r.get('reward',r.get('actual_episode_reward'))))
def success(r): return bool(r.get('success'))
def succ_lat(r):
    if not success(r): return None
    return fnum(r.get('success_single_step_latency_ms',r.get('avg_single_step_latency_ms')))
def succ_cum(r):
    if not success(r): return None
    return fnum(r.get('success_cumulative_e2e_ms',r.get('cumulative_e2e_ms',r.get('cumulative_latency_ms'))))
def row_ent(r):
    v=fnum(r.get('normalized_action_entropy'))
    if v is None: v=fnum(r.get('action_distribution_entropy'))
    if v is not None: return v
    d=r.get('action_distribution')
    if isinstance(d,list) and d:
        try:
            p=np.asarray([max(0.0,float(x)) for x in d]); s=p.sum()
            if s>0:
                p=p/s; nz=p[p>0]; return float(-(nz*np.log(nz)).sum()/math.log(len(p))) if len(p)>1 else 0.0
        except Exception: pass
    return None
def row_maxshare(r):
    v=fnum(r.get('max_node_share'))
    if v is not None: return v
    d=r.get('action_distribution')
    if isinstance(d,list) and d:
        try:
            p=np.asarray([max(0.0,float(x)) for x in d]); s=p.sum(); return float(p.max()/s) if s>0 else None
        except Exception: pass
    return None

def rolling(rows):
    n=len(rows); rw=np.array([np.nan if raw_reward(r) is None else raw_reward(r) for r in rows],float)
    su=np.array([1.0 if success(r) else 0.0 for r in rows]); lat=np.array([np.nan if succ_lat(r) is None else succ_lat(r) for r in rows]); cum=np.array([np.nan if succ_cum(r) is None else succ_cum(r) for r in rows])
    out={}
    for W in (100,150,200):
        rm=[None]*n; sr=[None]*n; lm=[None]*n; cm=[None]*n
        for i in range(n):
            if i+1<W: continue
            a=i+1-W; b=i+1
            v=rw[a:b]; v=v[np.isfinite(v)]; rm[i]=float(v.mean()) if len(v)==W else None
            sr[i]=float(su[a:b].mean())
            v=lat[a:b]; v=v[np.isfinite(v)]; lm[i]=float(v.mean()) if len(v) else None
            v=cum[a:b]; v=v[np.isfinite(v)]; cm[i]=float(v.mean()) if len(v) else None
        out[W]={'reward':rm,'sr':sr,'lat':lm,'cum':cm,'sle':[(sr[i]*(1.0-0.9*lm[i]/400.0) if (sr[i] is not None and lm[i] is not None) else None) for i in range(n)]}
    return out

def window_metrics(rows):
    n=len(rows); rw=[raw_reward(r) for r in rows]; rw=[x for x in rw if x is not None]
    succ=[r for r in rows if success(r)]
    L=[succ_lat(r) for r in succ]; L=[x for x in L if x is not None]
    C=[succ_cum(r) for r in succ]; C=[x for x in C if x is not None]
    sr=(len(succ)/n if n else None); Lm=float(np.mean(L)) if L else None; Cm=float(np.mean(C)) if C else None
    m100=[row_maxshare(r) for r in rows]; m100=[x for x in m100 if x is not None]
    ent=[row_ent(r) for r in rows]; ent=[x for x in ent if x is not None]
    return {'n':n,'avg_reward':float(np.mean(rw)) if rw else None,'raw_reward_std':float(np.std(rw,ddof=1)) if len(rw)>1 else None,
            'n_success':len(succ),'sr':sr,'sr_pct':(sr*100 if sr is not None else None),'L_success_ms':Lm,'C_success_ms':Cm,
            'sle_primary':(sr*(1.0-0.9*Lm/400.0) if (sr is not None and Lm is not None) else (0.0 if sr==0 else None)),
            'max_node_share_mean':float(np.mean(m100)) if m100 else None,'normalized_action_entropy_mean':float(np.mean(ent)) if ent else None}

def window_stats(rows,curves):
    n=len(rows); out={}
    wins={'first500':(0,min(500,n)),'last100':(max(0,n-100),n),'last200':(max(0,n-200),n),'last500':(max(0,n-500),n),'last1000':(max(0,n-1000),n)}
    for k,(a,b) in wins.items():
        sub=rows[a:b]; m=window_metrics(sub)
        # M100/M200 std over window values if available complete
        v1=[curves[100]['reward'][i] for i in range(a,b) if curves[100]['reward'][i] is not None]
        v2=[curves[200]['reward'][i] for i in range(a,b) if curves[200]['reward'][i] is not None]
        m['m100_mean']=float(np.mean(v1)) if v1 else None; m['m100_std']=float(np.std(v1,ddof=1)) if len(v1)>1 else None
        m['m200_mean']=float(np.mean(v2)) if v2 else None; m['m200_std']=float(np.std(v2,ddof=1)) if len(v2)>1 else None
        out[k]=m
    for i,a in enumerate(range(0,n,500),1):
        b=min(a+500,n); m=window_metrics(rows[a:b])
        v1=[curves[100]['reward'][j] for j in range(a,b) if curves[100]['reward'][j] is not None]
        v2=[curves[200]['reward'][j] for j in range(a,b) if curves[200]['reward'][j] is not None]
        m['m100_mean']=float(np.mean(v1)) if v1 else None; m['m100_std']=float(np.std(v1,ddof=1)) if len(v1)>1 else None
        m['m200_mean']=float(np.mean(v2)) if v2 else None; m['m200_std']=float(np.std(v2,ddof=1)) if len(v2)>1 else None
        out[f'block_{i}_{a+1}_{b}']=m
    return out

def train_reward_4501_5000(rows):
    vals=[raw_reward(r) for r in rows if 4501<=int(r.get('episode',0))<=5000]
    vals=[x for x in vals if x is not None]
    return {'n':len(vals),'mean':float(np.mean(vals)) if len(vals)>=500 else None,'complete_500':len(vals)==500}

def checkpoint_manifest(rd):
    rd=Path(rd); out=[]
    files=sorted(rd.glob('*.pt'))+sorted((rd/'checkpoints').glob('*.pt')) if (rd/'checkpoints').exists() else sorted(rd.glob('*.pt'))
    seen=set()
    for p in files:
        rp=str(p.resolve())
        if rp in seen: continue
        seen.add(rp)
        import re
        m=re.search(r'(\d+)',p.name); ep=int(m.group(1)) if m else None
        if p.name=='last.pt': ep=None; role='latest'
        elif p.name=='prev.pt': ep=None; role='previous'
        elif p.name.startswith('stage_'): role='stage'
        elif p.name.startswith('milestone_'): role='milestone'
        else: role='checkpoint'
        out.append({'name':p.name,'path':str(p),'role':role,'episode':ep,'size_bytes':p.stat().st_size,'sha256':hc.sha256_file(p)})
    return out

def plot_stage(tid,rows,curves,milestone):
    t=TRAIN_BY_ID[tid]; n=len(rows)
    fig,axes=plt.subplots(1,3,figsize=(18,5.4))
    ep=[int(r['episode']) for r in rows]
    for ax,W in zip(axes,(100,150,200)):
        xs=[ep[i] for i,v in enumerate(curves[W]['reward']) if v is not None]
        ys=[v for v in curves[W]['reward'] if v is not None]
        ax.plot(xs,ys,color=COL.get(tid,'#0072B2'),linestyle='-',linewidth=2.4,label=f"{t['label']} M{W}")
        ax.set_xlim(0,5000); ax.set_ylim(0.5,0.8)
        ax.set_title(f"Reward M{W} (raw strict rolling; x 0-5000, y 0.5-0.8)")
        ax.set_xlabel('Episode'); ax.set_ylabel('Reward')
        ax.grid(True,color='#dddddd',linewidth=0.6,alpha=0.8); ax.legend(loc='best',frameon=False,fontsize=9)
    fig.suptitle(f"{t['task_name']} — stage Ep{milestone} (prefix rows={n})",fontsize=12)
    fig.tight_layout()
    stem=f"{tid}_ep{milestone}_stage_curves"
    pdir=hc.PLOTS/'stages'; pdir.mkdir(parents=True,exist_ok=True)
    png=pdir/f"{stem}.png"; pdf=pdir/f"{stem}.pdf"
    fig.savefig(png,dpi=DPI); fig.savefig(pdf); plt.close(fig)
    return png,pdf

def export_training(tid,milestone,final=False):
    t=TRAIN_BY_ID[tid]; rd=Path(t['run_dir']); n_target=int(t['episodes']); ms=int(milestone) if milestone else n_target
    hp=rd/'history.jsonl'
    rows=load_history_prefix(hp,max_ep=ms)
    n=len(rows); curves=rolling(rows)
    outdir=hc.TRAINING/tid; outdir.mkdir(parents=True,exist_ok=True)
    exp=t['task_name']; algo=t['algorithm']
    # simplified/raw training_reward_raw.csv with required fields
    raw_fields=['experiment','episode','task_id','reward_raw','success','termination_reason','episode_steps','valid_service_steps',
        'success_single_step_latency_ms','success_cumulative_latency_ms','actor_lr','critic_lr','actual_batch_size','critic_loss','actor_loss',
        'Q_mean','Q_max','target_Q','TD_error','gradient_norm','action_entropy','max_node_share','mec_selection_counts','expert_selection_counts',
        'alpha','log_alpha','target_entropy','policy_entropy','alpha_bound_hit_ratio',
        'reward_m100','reward_m150','reward_m200','sr_m100','sr_m150','sr_m200','success_latency_m100_ms','success_latency_m150_ms','success_latency_m200_ms']
    rawrows=[]; curve_rows=[]; action_rows=[]
    for i,r in enumerate(rows):
        ep=int(r['episode'])
        def c(W,k): return curves[W][k][i]
        mec=r.get('selected_mec_counts',r.get('mec_selection_counts'))
        ex=r.get('expert_selection_counts',r.get('selected_expert_counts'))
        qmean=fnum(r.get('Q_mean',r.get('q_value',r.get('mean_q'))))
        qmax=fnum(r.get('Q_max',r.get('q_value_max')))
        tq=fnum(r.get('target_Q',r.get('Target_Q_mean',r.get('target_q',r.get('mean_target_q')))))
        tde=fnum(r.get('TD_error',r.get('td_error')))
        base={'experiment':exp,'episode':ep,'task_id':r.get('task_id'),'reward_raw':raw_reward(r),'success':int(success(r)),
              'termination_reason':r.get('termination_reason'),'episode_steps':r.get('navigation_steps',r.get('episode_steps',r.get('steps'))),
              'valid_service_steps':r.get('valid_mec_service_count',r.get('valid_service_steps',r.get('T_i'))),
              'success_single_step_latency_ms':fnum(r.get('success_single_step_latency_ms')),
              'success_cumulative_latency_ms':fnum(r.get('success_cumulative_e2e_ms')),
              'actor_lr':fnum(r.get('actor_lr')),'critic_lr':fnum(r.get('critic_lr')),
              'actual_batch_size':r.get('actual_batch_size',r.get('batch_size')),
              'critic_loss':fnum(r.get('critic_loss')),'actor_loss':fnum(r.get('actor_loss')),
              'Q_mean':qmean,'Q_max':qmax,'target_Q':tq,'TD_error':tde,'gradient_norm':fnum(r.get('gradient_norm')),
              'action_entropy':row_ent(r),'max_node_share':row_maxshare(r),
              'mec_selection_counts':json.dumps(mec,ensure_ascii=False) if mec is not None else None,
              'expert_selection_counts':json.dumps(ex,ensure_ascii=False) if ex is not None else None,
              'alpha':(fnum(r.get('sac_alpha')) if fnum(r.get('sac_alpha')) is not None else fnum(r.get('actual_alpha'))) if algo=='sac' else None,
              'log_alpha':fnum(r.get('log_alpha')) if algo=='sac' else None,
              'target_entropy':fnum(r.get('target_entropy',r.get('sac_target_entropy'))) if algo=='sac' else None,
              'policy_entropy':fnum(r.get('actual_policy_entropy_mean_updates',r.get('policy_entropy_mean_updates'))) if algo=='sac' else None,
              'alpha_bound_hit_ratio':fnum(r.get('alpha_clamp_high_ratio',r.get('alpha_bound_hit_ratio'))) if algo=='sac' else None,
              'reward_m100':c(100,'reward'),'reward_m150':c(150,'reward'),'reward_m200':c(200,'reward'),
              'sr_m100':c(100,'sr'),'sr_m150':c(150,'sr'),'sr_m200':c(200,'sr'),
              'success_latency_m100_ms':c(100,'lat'),'success_latency_m150_ms':c(150,'lat'),'success_latency_m200_ms':c(200,'lat')}
        rawrows.append(base)
        curve_rows.append({'experiment':exp,'episode':ep,'reward_raw':raw_reward(r),'success':int(success(r)),
            'reward_m100':c(100,'reward'),'reward_m150':c(150,'reward'),'reward_m200':c(200,'reward'),
            'sr_m100':c(100,'sr'),'sr_m150':c(150,'sr'),'sr_m200':c(200,'sr'),
            'success_latency_m100_ms':c(100,'lat'),'success_latency_m150_ms':c(150,'lat'),'success_latency_m200_ms':c(200,'lat'),
            'sle_train_m100':c(100,'sle'),'sle_train_m150':c(150,'sle'),'sle_train_m200':c(200,'sle'),
            'max_node_share':row_maxshare(r),'action_entropy':row_ent(r),
            'alpha':base['alpha'],'target_entropy':base['target_entropy'],'policy_entropy':base['policy_entropy']})
        action_rows.append({'experiment':exp,'episode':ep,'max_node_share':row_maxshare(r),'action_entropy':row_ent(r),
                            'mec_selection_counts':base['mec_selection_counts'],'expert_selection_counts':base['expert_selection_counts'],
                            'valid_service_steps':base['valid_service_steps']})
    req_raw=['experiment','episode','reward_raw','success','success_single_step_latency_ms',
             'reward_m100','reward_m150','reward_m200','sr_m100','sr_m200','success_latency_m100_ms','success_latency_m200_ms']
    hc.write_csv(outdir/'training_reward_raw.csv',rawrows,fieldnames=raw_fields)
    # slim directly-readable CSV (required compact columns + key fields)
    slim_fields=['experiment','episode','reward_raw','success','success_single_step_latency_ms','reward_m100','reward_m150','reward_m200','sr_m100','sr_m200','success_latency_m100_ms','success_latency_m200_ms']
    hc.write_csv(outdir/'training_reward_raw_slim.csv',rawrows,fieldnames=slim_fields)
    hc.write_csv(outdir/'training_curves_source.csv',curve_rows,fieldnames=list(curve_rows[0].keys()) if curve_rows else [])
    hc.write_csv(outdir/'action_distribution.csv',action_rows,fieldnames=list(action_rows[0].keys()) if action_rows else [])
    ws=window_stats(rows,curves)
    win_rows=[]
    for k,m in ws.items():
        rr={'experiment':exp,'task_id':tid,'window':k}; rr.update(m); win_rows.append(rr)
    hc.write_csv(outdir/'training_window_metrics.csv',win_rows,fieldnames=list(win_rows[0].keys()) if win_rows else [])
    tr=train_reward_4501_5000(rows)
    # history gzip prefix
    with gzip.open(outdir/'history.jsonl.gz','wt',encoding='utf-8') as f:
        for r in rows: f.write(json.dumps(r,ensure_ascii=False)+'\n')
    # runtime / config audit
    eff=hc.read_json(rd/'effective_config.json',{}) or {}
    runmeta=hc.read_json(rd/'run_meta.json',{}) or {}
    cfgdump={'task':t,'effective_config':eff,'run_meta':runmeta,'runtime_config':{k:runmeta.get(k) for k in ('task_name','algorithm','hidden_dims','batch_size','fixed_lr','seed','episodes','status','started_at','finished_at') if k in runmeta},
             'checkpoint_files_count':len(list(rd.glob('stage_*.pt'))),'history_rows_prefix':n}
    hc.write_json_atomic(outdir/'runtime_config.json',cfgdump)
    config_audit={'schema':'k11a_bc_task_config_audit_v1','time':hc.now_bjt(),'task_id':tid,'task_name':exp,'algorithm':algo,
                  'planned':t,'actual_effective_config_present':bool(eff),'actual_fixed_lr_values':{'actor':eff.get('config',{}).get('lr_actor',eff.get('fixed_lr',{}).get('actor_lr')),'critic':eff.get('config',{}).get('lr_critic',eff.get('fixed_lr',{}).get('critic_lr')),'dqn':eff.get('config',{}).get('lr_dqn',eff.get('fixed_lr',{}).get('ddqn_q_lr'))},
                  'reward_family':eff.get('reward_family') or eff.get('config',{}).get('reward_family'),'state_dim':eff.get('state_dim',eff.get('config',{}).get('state_dim')),'hidden_dims':eff.get('hidden_dims',eff.get('config',{}).get('hidden_dims'))}
    hc.write_json_atomic(outdir/'config_audit.json',config_audit)
    ck=checkpoint_manifest(rd)
    hc.write_csv(outdir/'checkpoint_manifest.csv',ck,fieldnames=['name','role','episode','path','size_bytes','sha256'] if ck else ['name','role','episode','path','size_bytes','sha256'])
    # stage/final report
    last=rows[-1] if rows else {}
    r500=ws.get('last500') or {}
    L=[f"# {exp} — {'FINAL' if final else 'STAGE'} training export (prefix Ep{ms})","",
       f"- Generated: {hc.now_bjt()} (BJT); algorithm={algo}; rows in prefix={n}; target episodes={n_target}; training target completed={bool((rd/'DONE').exists() and hc.count_lines(hp)>=n_target)}",
       f"- Actual config: actor_lr/critic_lr={config_audit['actual_fixed_lr_values']['actor']}/{config_audit['actual_fixed_lr_values']['critic']}; batch={eff.get('config',{}).get('batch',eff.get('fixed_lr',{}).get('batch_size'))}; hidden_dims={config_audit['hidden_dims']}; reward_family={config_audit['reward_family']}",
       f"- Supplement training reward mean(raw episode 4501–5000): **{tr['mean']}** (n={tr['n']}, complete_500={tr['complete_500']})",
       f"- Last500 (strict complete window) avg_reward={r500.get('avg_reward')}, raw_reward_std={r500.get('raw_reward_std')}, SR={r500.get('sr_pct')}%, L_success={r500.get('L_success_ms')} ms, C_success={r500.get('C_success_ms')} ms, SLE_train={r500.get('sle_primary')}, M100_std={r500.get('m100_std')}, M200_std={r500.get('m200_std')}",
       f"- All rolling windows M100 start Ep100, M150 start Ep150, M200 start Ep200; raw episode reward only, no secondary smoothing, no fabricated fields.",
       f"- Latest row: episode={last.get('episode')}, task_id={last.get('task_id')}, success={last.get('success')}, reward_raw={raw_reward(last)}",
       f"- Checkpoints: {len(ck)} files listed in `checkpoint_manifest.csv`; large weights remain server-side.",
       f"- Files: `training_reward_raw.csv`, `training_reward_raw_slim.csv`, `training_curves_source.csv`, `training_window_metrics.csv`, `history.jsonl.gz`, `runtime_config.json`, `config_audit.json`, `action_distribution.csv`, `checkpoint_manifest.csv`, stage plot.",""]
    if final:
        L += ["## Final task status","",f"- Rows prefix: {n}/{n_target}; DONE marker: {(rd/'DONE').exists()}; no automatic extension beyond planned target.","",f"- Server run dir: `{rd}`; large weights/replay remain on server with SHA in `checkpoint_manifest.csv`.",""]
    md="\n".join(L)+"\n"
    hc.write_text_atomic(outdir/('final_report.md' if final else 'stage_report.md'),md)
    png,pdf=plot_stage(tid,rows,curves,ms)
    return {'task_id':tid,'milestone':ms,'final':bool(final),'rows':n,'outdir':str(outdir),'training_reward_4501_5000_mean':tr['mean'],'checkpoint_count':len(ck),'stage_png':str(png),'stage_pdf':str(pdf)}

def export_c1(algo):
    meta=hc.CONFIG['eval_algorithms'][algo]; lab=hc.CONFIG['eval_algorithms'][algo]['label']
    srv=hc.SERVER_DEV300/algo
    sel=hc.read_json(srv/'selected.json',{}) or hc.read_json(hc.DEV300/f'{algo}_selected.json',{}) or {}
    if not sel: raise RuntimeError(f'C1 selection missing for {algo}')
    outdir=hc.DEV300/algo; outdir.mkdir(parents=True,exist_ok=True)
    rows=sel.get('all_candidates') or []
    if not rows:
        import csv
        p=hc.DEV300/f'{algo}_dev300_all_candidates.csv'
        if p.exists(): rows=list(csv.DictReader(open(p)))
    selrow=sel.get('selected') or sel.get('selected_metrics') or {}
    # write per candidate complete/journal summaries gz
    copied=[]
    for r in rows:
        ep=int(r['episode']); srcdir=hc.SERVER_DEV300/algo/f'ep{ep}'
        if algo=='ppo': srcdir=Path('/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/dev300/ppo_lr5_decay')/f'ep{ep}'
        dst=outdir/f'ep{ep}'; dst.mkdir(parents=True,exist_ok=True)
        for fn,fn_out in (('complete.json','complete.json'),('journal.jsonl','journal.jsonl.gz')):
            sp=srcdir/fn
            if sp.exists():
                dp=dst/fn_out
                if sp.suffix=='.jsonl':
                    with open(sp,'rb') as fi, gzip.open(dp,'wb') as fo: shutil.copyfileobj(fi,fo)
                else:
                    shutil.copy2(sp,dp)
                copied.append(str(dp))
    # copy selection/audit files if missing
    for src_name,dst_name in ((f'{algo}_dev300_all_candidates.csv','dev300_all_candidates.csv'),(f'{algo}_dev300_selection.csv','dev300_selection.csv'),(f'{algo}_DEV300_C1_SELECTION_REPORT.md','DEV300_C1_SELECTION_REPORT.md')):
        sp=hc.DEV300/src_name
        if sp.exists() and not (outdir/dst_name).exists(): shutil.copy2(sp,outdir/dst_name)
    # combined summary CSV for all algorithms present
    hc.write_json_atomic(outdir/'c1_export_audit.json',{'time':hc.now_bjt(),'algorithm':algo,'selected_episode':sel.get('selected_episode'),'selected_checkpoint':sel.get('selected_checkpoint_path'),'selected_sha256':sel.get('selected_checkpoint_sha256'),'candidates':hc.CANDIDATES,'rows':len(rows),'copied_files':copied,'selection_rule':hc.CONFIG['eval_protocol']['c1_rule']})
    return {'algorithm':algo,'outdir':str(outdir),'selected_episode':sel.get('selected_episode'),'copied':len(copied)}

def export_val(algo):
    meta=hc.CONFIG['eval_algorithms'][algo]; lab=meta['label']
    sel=hc.read_json(hc.SERVER_DEV300/algo/'selected.json',{}) or hc.read_json(hc.DEV300/f'{algo}_selected.json',{}) or {}
    if algo=='ppo':
        selp=hc.DEV300/'ppo_dev300_selection.json'
        if selp.exists():
            sj=hc.read_json(selp,{}); sel=sel or dict(sj)
            if sel.get('selected_episode') is None: sel['selected_episode']=sj.get('selected_episode')
            if sel.get('selected_checkpoint_path') is None: sel['selected_checkpoint_path']=sj.get('selected_checkpoint_path')
    ep=int(sel.get('selected_episode'))
    srv=hc.SERVER_VAL_SEEN/algo/f'ep{ep}'
    comp=hc.read_json(srv/'complete.json',{}) if (srv/'complete.json').exists() else {}
    if not ((srv/'DONE').exists() and comp.get('audit_pass')): raise RuntimeError(f'Val-Seen not complete for {algo} ep{ep}: {srv}')
    jp=srv/'journal.jsonl'; rows=hc.read_jsonl(jp) if jp.exists() else []
    if not rows and (srv/'journal.jsonl.gz').exists():
        with gzip.open(srv/'journal.jsonl.gz','rt') as f: rows=[json.loads(l) for l in f if l.strip()]
    if not rows and (srv/'task_rows.csv.gz').exists():
        with gzip.open(srv/'task_rows.csv.gz','rt') as f: rows=list(csv.DictReader(f))
    # load val tasks
    HIST=Path('/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_6000_closed_loop_evaluation/scripts')
    if str(HIST) not in sys.path: sys.path.insert(0,str(HIST))
    import co_common as cc
    tasks,mpath,msha,ids=cc.load_tasks('val_seen')
    if len(rows)!=2498: raise RuntimeError(f'{algo} val rows {len(rows)} != 2498')
    ck_sha=sel.get('selected_checkpoint_sha256') or comp.get('checkpoint_sha256') or hc.sha256_file(sel.get('selected_checkpoint_path'))
    aud=bm.audit_rows(rows,tasks,'val_seen',checkpoint_episode=ep,checkpoint_sha256=ck_sha,algorithm=algo,require_deterministic=True)
    m=aud['metrics']
    # compare stored complete metrics
    cm=comp.get('metrics') or {}
    diffs={}
    for a,b in (('avg_reward','avg_reward'),('sr','sr'),('success_avg_single_step_latency_ms','L_success_ms'),('success_avg_cumulative_latency_ms','C_success_ms'),('swse','sle_primary')):
        if cm.get(a) is not None and m.get(b) is not None: diffs[a]=abs(float(cm[a])-float(m[b]))
    outdir=hc.VAL_SEEN/algo; outdir.mkdir(parents=True,exist_ok=True)
    # per task csv.gz with key fields from raw rows (all scalar fields retained)
    with gzip.open(outdir/'val_seen_per_task.csv.gz','wt',newline='',encoding='utf-8') as f:
        if rows:
            keys=[]
            for r in rows[:1]:
                for k,v in r.items():
                    if not isinstance(v,(dict,list)): keys.append(k)
            w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore'); w.writeheader()
            for r in rows: w.writerow({k:r.get(k) for k in keys})
    metric_row={'algorithm_key':algo,'algorithm':lab,'selected_checkpoint_episode':ep,'checkpoint_path':sel.get('selected_checkpoint_path') or comp.get('checkpoint_path'),
                'checkpoint_sha256':ck_sha,'C1_candidates':'3500,4000,4500,5000','result_source':'historical_reused' if algo=='ppo' else 'newly_evaluated',
                'n_tasks':m['n'],'n_success':m['n_success'],'n_failure':m['n_failure'],'n_zero_service':m['n_zero_service'],
                'avg_reward':m['avg_reward'],'sr':m['sr'],'sr_pct':m['sr_pct'],'L_success_ms':m['L_success_ms'],'C_success_ms':m['C_success_ms'],
                'sle':m['sle_primary'],'SLE':m['sle_primary'],'sle_per_task':m['sle_per_task'],'sle_formula_abs_diff':m['sle_formula_abs_diff'],
                'max_node_share':m.get('max_node_share'),'aggregate_normalized_entropy':m.get('aggregate_normalized_entropy'),
                'aggregate_hhi':m.get('hhi'),'most_selected_mec_node':m.get('most_selected_mec_node'),
                'high_concentration_task_share':m.get('single_node_high_concentration_task_share'),
                'mec_counts':json.dumps(m.get('mec_counts',{}),ensure_ascii=False),'expert_counts':json.dumps(m.get('expert_counts',{}),ensure_ascii=False),
                'reward_formula_max_abs_error':m.get('reward_formula_max_abs_error'),
                'recompute_vs_complete_max_abs_diff':max(diffs.values()) if diffs else None,
                'audit_pass':bool(aud['audit_pass'] and (not diffs or max(diffs.values())<=1e-7))}
    hc.write_csv(outdir/'val_seen_metrics.csv',[metric_row],fieldnames=list(metric_row.keys()))
    # action distribution csv per task
    act=[]
    for r in rows:
        act.append({'task_id':r.get('task_id'),'order_idx':r.get('order_idx'),'success':r.get('success'),
                    'selected_mec_counts':json.dumps(r.get('selected_mec_counts'),ensure_ascii=False) if isinstance(r.get('selected_mec_counts'),(dict,list)) else r.get('selected_mec_counts'),
                    'expert_selection_counts':json.dumps(r.get('expert_selection_counts'),ensure_ascii=False) if isinstance(r.get('expert_selection_counts'),(dict,list)) else r.get('expert_selection_counts')})
    hc.write_csv(outdir/'action_distribution.csv',act,fieldnames=['task_id','order_idx','success','selected_mec_counts','expert_selection_counts'])
    # failure stats
    from collections import Counter
    terms=Counter(str(r.get('termination_reason') or r.get('failure_reason') or r.get('terminal_reason') or ('success' if r.get('success') else 'unknown')) for r in rows)
    fs=[{'algorithm_key':algo,'termination_reason':k,'count':v,'share':v/len(rows)} for k,v in sorted(terms.items(),key=lambda kv:-kv[1])]
    hc.write_csv(outdir/'failure_statistics.csv',fs,fieldnames=['algorithm_key','termination_reason','count','share'])
    audit={'schema':'k11a_bc_val_seen_export_audit_v1','time':hc.now_bjt(),'algorithm':algo,'selected_episode':ep,
           'checkpoint_path':metric_row['checkpoint_path'],'checkpoint_sha256':ck_sha,'n_rows':len(rows),'n_tasks_expected':2498,
           'unique_task_ids':len({str(r.get('task_id')) for r in rows}),'audit_pass':aud['audit_pass'],'errors':aud['errors'],
           'metrics':m,'recompute_vs_complete_diffs':diffs,'C1_candidates_used_for_selection':hc.CANDIDATES,'val_seen_used_for_selection':False}
    hc.write_json_atomic(outdir/'val_seen_completeness_audit.json',audit)
    rep=[f"# {lab} — Val-Seen Complete 2498-task Closed-Loop Report","",f"- Generated: {hc.now_bjt()}",
         f"- Selected C1 checkpoint: Episode {ep} (C1 candidates only {hc.CANDIDATES})",
         f"- Checkpoint: `{metric_row['checkpoint_path']}` SHA256 `{ck_sha}`",
         f"- Result source: **{metric_row['result_source']}**; tasks={m['n']} (expected2498), unique={audit['unique_task_ids']}, audit_pass={audit['audit_pass']}",
         f"- **AvgReward={m['avg_reward']:.6f}; SR={m['sr_pct']:.4f}% ({m['n_success']}/{m['n']}); L_success={m['L_success_ms']:.4f} ms; C_success={m['C_success_ms']:.4f} ms; SLE={m['sle_primary']:.6f}**",
         f"- Action concentration: most_selected_node={m.get('most_selected_mec_node')}, max_node_share={m.get('max_node_share')}, normalized_entropy={m.get('aggregate_normalized_entropy')}, HHI={m.get('hhi')}",
         f"- Failure statistics: {fs}",""]
    hc.write_text_atomic(outdir/'val_seen_report.md',"\n".join(rep)+"\n")
    hc.write_json_atomic(hc.VAL_SEEN/f'{algo}_val_seen_metrics.json',metric_row)
    # all-algo summary CSV (include fixed policies if present)
    summ=[]
    for fpath in sorted(hc.VAL_SEEN.glob('*/val_seen_metrics.csv')):
        try:
            rr=list(csv.DictReader(open(fpath)))
            if rr: summ.append(rr[0])
        except Exception: pass
    fp=hc.VAL_SEEN/'fixed_strategies_metrics.csv'
    if fp.exists():
        for r in csv.DictReader(open(fp)):
            summ.append({'algorithm_key':r.get('strategy_key'),'algorithm':r.get('strategy_label'),'selected_checkpoint_episode':'','checkpoint_path':'','checkpoint_sha256':'','result_source':'historical_fixed_policy_reused','n_tasks':r.get('n_tasks'),'n_success':r.get('n_success'),'n_failure':r.get('n_failure'),'n_zero_service':r.get('n_zero_service'),'avg_reward':r.get('avg_reward'),'sr':r.get('sr'),'sr_pct':r.get('sr_pct'),'L_success_ms':r.get('L_success_ms'),'C_success_ms':r.get('C_success_ms'),'sle':r.get('sle'),'SLE':r.get('SLE'),'max_node_share':r.get('max_node_share'),'aggregate_normalized_entropy':r.get('aggregate_normalized_entropy'),'audit_pass':r.get('audit_pass')})
    if summ:
        fields=[]
        for r in summ:
            for k in r:
                if k not in fields: fields.append(k)
        hc.write_csv(hc.VAL_SEEN/'val_seen_all_strategies_metrics.csv',summ,fieldnames=fields)
        hc.write_csv(hc.DATA/'val_seen_all_strategies_metrics.csv',summ,fieldnames=fields)
    return {'algorithm':algo,'selected_episode':ep,'metrics':metric_row,'audit_pass':aud['audit_pass'],'outdir':str(outdir)}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--task'); ap.add_argument('--milestone',type=int); ap.add_argument('--final',action='store_true')
    ap.add_argument('--c1'); ap.add_argument('--val'); args=ap.parse_args()
    hc.ensure_dirs()
    if args.task:
        r=export_training(args.task,args.milestone or TRAIN_BY_ID[args.task]['episodes'],args.final); print(json.dumps({'ok':True,**{k:v for k,v in r.items() if k not in ('stage_png','stage_pdf')}},ensure_ascii=False)); return 0
    if args.c1:
        r=export_c1(args.c1); print(json.dumps({'ok':True,**r},ensure_ascii=False)); return 0
    if args.val:
        r=export_val(args.val); print(json.dumps({'ok':True,'algorithm':r['algorithm'],'selected_episode':r['selected_episode'],'audit_pass':r['audit_pass'],'metrics':{k:r['metrics'].get(k) for k in ('n_tasks','avg_reward','sr_pct','L_success_ms','C_success_ms','sle')}},ensure_ascii=False)); return 0
    ap.print_help(); return 1
if __name__=='__main__': sys.exit(main())
