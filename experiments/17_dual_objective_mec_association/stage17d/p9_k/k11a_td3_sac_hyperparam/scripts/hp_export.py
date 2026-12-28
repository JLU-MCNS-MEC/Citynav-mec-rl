#!/usr/bin/env python3
"""Per-task real-data export, stage report, final task report and stage curve plot for K11-A-TD3-SAC-Hyperparam."""
from __future__ import annotations
import argparse, csv, gzip, json, math, shutil, sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import hp_common as hc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TASKS=hc.TASK_BY_ID; DPI=300
COL={"T1":"#0072B2","T2":"#D55E00","S3":"#009E73","S4":"#CC79A7"}

def load_jsonl_prefix(path,max_ep=None):
    out=[]
    p=Path(path)
    if not p.exists(): return out
    with open(p,encoding="utf-8",errors="replace") as f:
        for ln in f:
            ln=ln.strip()
            if not ln: continue
            try: r=json.loads(ln)
            except Exception: continue
            if max_ep is not None and int(r.get("episode",0))>int(max_ep): continue
            out.append(r)
    out.sort(key=lambda r:int(r.get("episode",0)))
    return out

def fnum(x):
    try:
        if x is None: return None
        v=float(x); return v if math.isfinite(v) else None
    except Exception: return None

def rolling_curves(rows):
    n=len(rows)
    rew=np.array([fnum(r.get("episode_reward",r.get("actual_episode_reward",r.get("reward")))) or np.nan for r in rows],dtype=float)
    succ=np.array([1.0 if r.get("success") else 0.0 for r in rows],dtype=float)
    lat=np.array([fnum(r.get("success_single_step_latency_ms",r.get("avg_single_step_latency_ms"))) if r.get("success") else np.nan for r in rows],dtype=float)
    cum=np.array([fnum(r.get("success_cumulative_e2e_ms",r.get("cumulative_e2e_ms",r.get("cumulative_latency_ms")))) if r.get("success") else np.nan for r in rows],dtype=float)
    out={}
    for W in (100,150,200):
        rm=[None]*n; sr=[None]*n; lm=[None]*n; cm=[None]*n
        for i in range(n):
            if i+1<W: continue
            a=i+1-W; b=i+1
            rv=rew[a:b]; rv=rv[np.isfinite(rv)]
            rm[i]=float(rv.mean()) if len(rv)==W else None
            sr[i]=float(succ[a:b].mean())
            lv=lat[a:b]; lv=lv[np.isfinite(lv)]
            lm[i]=float(lv.mean()) if len(lv)>0 else None
            cv=cum[a:b]; cv=cv[np.isfinite(cv)]
            cm[i]=float(cv.mean()) if len(cv)>0 else None
        out[W]={"reward":rm,"sr":sr,"lat":lm,"cum":cm,
                "sle":[(sr[i]*(1.0-0.9*lm[i]/400.0) if (sr[i] is not None and lm[i] is not None) else None) for i in range(n)]}
    return out

def row_action_entropy(r):
    v=fnum(r.get("normalized_action_entropy"))
    if v is not None: return v
    v=fnum(r.get("action_distribution_entropy"))
    if v is not None: return v
    d=r.get("action_distribution")
    if isinstance(d,list) and d:
        try:
            p=np.asarray([max(0.0,float(x)) for x in d],dtype=float); s=p.sum()
            if s>0:
                p=p/s; nz=p[p>0]
                return float(-(nz*np.log(nz)).sum()/np.log(len(p))) if len(p)>1 else 0.0
        except Exception: pass
    return None

def row_max_share(r):
    v=fnum(r.get("max_node_share"))
    if v is not None: return v
    d=r.get("action_distribution")
    if isinstance(d,list) and d:
        try:
            p=np.asarray([max(0.0,float(x)) for x in d],dtype=float); s=p.sum()
            return float(p.max()/s) if s>0 else None
        except Exception: pass
    return None

def select_cols(rows,curves,algo):
    raw=[]; metrics=[]
    for i,r in enumerate(rows):
        ep=int(r["episode"])
        def c(W,k): return curves[W][k][i]
        base={"experiment":TASKS[TID]["task_name"],"episode":ep,
              "reward_raw":fnum(r.get("episode_reward",r.get("actual_episode_reward",r.get("reward")))),
              "success":bool(r.get("success")),
              "success_single_step_latency_ms":fnum(r.get("success_single_step_latency_ms")) if r.get("success") else None,
              "success_cumulative_latency_ms":fnum(r.get("success_cumulative_e2e_ms",r.get("cumulative_e2e_ms",r.get("cumulative_latency_ms")))) if r.get("success") else None,
              "reward_m100":c(100,"reward"),"reward_m150":c(150,"reward"),"reward_m200":c(200,"reward"),
              "sr_m100":c(100,"sr"),"sr_m200":c(200,"sr"),
              "success_latency_m100":c(100,"lat"),"success_latency_m200":c(200,"lat"),
              "max_node_share":row_max_share(r),
              "normalized_action_entropy":row_action_entropy(r),
              "alpha":(fnum(r.get("sac_alpha")) if fnum(r.get("sac_alpha")) is not None else fnum(r.get("actual_alpha"))) if algo=="sac" else None,
              "target_entropy":(fnum(r.get("target_entropy",r.get("sac_target_entropy"))) if algo=="sac" else None),
              "actual_policy_entropy":(fnum(r.get("actual_policy_entropy_mean_updates")) if algo=="sac" else None)}
        raw.append(base)
        m={"experiment":TASKS[TID]["task_name"],"task_id":TID,"episode":ep,"task_id_env":r.get("task_id"),"seed":r.get("seed"),
           "success":bool(r.get("success")),"termination_reason":r.get("termination_reason"),
           "episode_reward":fnum(r.get("episode_reward",r.get("actual_episode_reward",r.get("reward")))),
           "reward_success_component":fnum(r.get("success_reward_component",r.get("reward_success_component"))),
           "reward_latency_component":fnum(r.get("latency_reward_component",r.get("reward_latency_component"))),
           "episode_steps":int(r.get("navigation_steps",r.get("episode_steps",0)) or 0),
           "valid_service_steps":int(r.get("valid_mec_service_count",r.get("valid_service_steps",r.get("T_i",0))) or 0),
           "avg_single_step_latency_ms":fnum(r.get("avg_single_step_latency_ms")),
           "success_single_step_latency_ms":fnum(r.get("success_single_step_latency_ms")) if r.get("success") else None,
           "success_cumulative_latency_ms":fnum(r.get("success_cumulative_e2e_ms",r.get("cumulative_e2e_ms",r.get("cumulative_latency_ms")))) if r.get("success") else None,
           "cumulative_latency_ms":fnum(r.get("cumulative_e2e_ms",r.get("cumulative_latency_ms"))),
           "actor_lr":fnum(r.get("actor_lr",r.get("learning_rate"))),"critic_lr":fnum(r.get("critic_lr",r.get("learning_rate"))),
           "actual_batch_size":fnum(r.get("actual_batch_size")),"actor_loss":fnum(r.get("actor_loss_value",r.get("actor_loss"))),
           "critic_loss":fnum(r.get("critic_loss_value",r.get("critic_loss"))),
           "Q_mean":fnum(r.get("Q_mean",r.get("q_value"))),"Q_max":fnum(r.get("Q_max")),
           "Target_Q_mean":fnum(r.get("Target_Q_mean",r.get("target_q"))),"TD_error":fnum(r.get("TD_error",r.get("td_error"))),
           "gradient_norm":fnum(r.get("gradient_norm")),
           "selected_mec_counts":json.dumps(r.get("selected_mec_counts"),ensure_ascii=False) if r.get("selected_mec_counts") is not None else None,
           "selected_expert_counts":json.dumps(r.get("selected_expert_counts",r.get("expert_selection_counts")),ensure_ascii=False) if r.get("selected_expert_counts",r.get("expert_selection_counts")) is not None else None,
           "max_node_share":row_max_share(r),"action_entropy":row_action_entropy(r),
           "feasible_action_count":fnum(r.get("feasible_action_count_mean",r.get("feasible_mean"))),
           "alpha":(fnum(r.get("sac_alpha")) if fnum(r.get("sac_alpha")) is not None else fnum(r.get("actual_alpha"))) if algo=="sac" else None,
           "target_entropy":fnum(r.get("target_entropy",r.get("sac_target_entropy"))) if algo=="sac" else None,
           "actual_policy_entropy":fnum(r.get("actual_policy_entropy_mean_updates")) if algo=="sac" else None}
        if algo=="td3":
            m.update({"Q1":fnum(r.get("Q1_mean",r.get("q1_mean"))),"Q2":fnum(r.get("Q2_mean",r.get("q2_mean"))),
                      "Q1_Q2_abs_diff":fnum(r.get("Q1_Q2_abs_diff",r.get("q1_q2_abs_diff_mean"))),
                      "actor_updates_count":fnum(r.get("episode_actor_updates",r.get("actor_updates"))),
                      "critic_updates_count":fnum(r.get("episode_critic_updates",r.get("critic_updates"))),
                      "policy_delay":r.get("policy_delay"),"exploration_noise":fnum(r.get("exploration_noise")),
                      "actor_output_distribution_mean":json.dumps(r.get("actor_output_distribution_mean")),
                      "executed_actions":json.dumps(r.get("executed_actions")),"deterministic_actions":json.dumps(r.get("deterministic_actions")),
                      "deterministic_max_prob_mean":fnum(r.get("deterministic_max_prob_mean")),
                      "action_agreement_rate":fnum(r.get("action_agreement_rate")),"exploration_step_count":fnum(r.get("exploration_step_count"))})
        else:
            m.update({"sac_eta":fnum(r.get("sac_eta")),"log_alpha":fnum(r.get("log_alpha")),"alpha_min":fnum(r.get("sac_alpha_min")),
                      "alpha_max":fnum(r.get("sac_alpha_max")),"actual_alpha_lr":fnum(r.get("actual_alpha_lr",r.get("alpha_lr"))),
                      "entropy_gap":fnum(r.get("entropy_gap_mean_updates")),"alpha_loss":fnum(r.get("alpha_loss_mean_updates")),
                      "alpha_clamp_low":r.get("alpha_clamp_low_any",r.get("alpha_clamp_low")),"alpha_clamp_high":r.get("alpha_clamp_high_any",r.get("alpha_clamp_high")),
                      "alpha_clamp_low_ratio":fnum(r.get("alpha_clamp_low_ratio")),"alpha_clamp_high_ratio":fnum(r.get("alpha_clamp_high_ratio")),
                      "actor_max_probability":fnum(r.get("actor_max_probability",r.get("actor_max_prob_mean_updates"))),
                      "Q_action_range":fnum(r.get("Q_action_range",r.get("q_action_range"))),
                      "entropy_regularization_term":fnum(r.get("entropy_regularization_term_mean_updates",r.get("entropy_regularization_term")))})
        metrics.append(m)
    return raw,metrics

def window(rows,a,b):
    sub=[r for r in rows if a<=int(r.get("episode",0))<=b]; n=len(sub)
    if n==0: return None
    rv=[fnum(r.get("episode_reward",r.get("actual_episode_reward",r.get("reward")))) for r in sub]; rv=[x for x in rv if x is not None]
    succ=[r for r in sub if r.get("success")]; sr=len(succ)/n
    Ls=[fnum(r.get("success_single_step_latency_ms",r.get("avg_single_step_latency_ms"))) for r in succ]; Ls=[x for x in Ls if x is not None]
    Cs=[fnum(r.get("success_cumulative_e2e_ms",r.get("cumulative_e2e_ms",r.get("cumulative_latency_ms")))) for r in succ]; Cs=[x for x in Cs if x is not None]
    L=float(np.mean(Ls)) if Ls else None; C=float(np.mean(Cs)) if Cs else None
    ms=[row_max_share(r) for r in sub]; ms=[x for x in ms if x is not None]
    es=[row_action_entropy(r) for r in sub]; es=[x for x in es if x is not None]
    return {"n":n,"avg_reward":float(np.mean(rv)) if rv else None,"reward_std":float(np.std(rv,ddof=1)) if len(rv)>1 else None,
            "sr_pct":sr*100.0,"L_success_ms":L,"C_success_ms":C,"SLE_train":(sr*(1-0.9*L/400.0) if L is not None else None),
            "max_node_share_mean":float(np.mean(ms)) if ms else None,"max_node_share_max":float(np.max(ms)) if ms else None,
            "action_entropy_mean":float(np.mean(es)) if es else None}

def checkpoint_manifest(rd):
    entries=[]
    for p in sorted(rd.glob("stage_*.pt"), key=lambda x:int(x.stem.split("_")[-1]) if x.stem.split("_")[-1].isdigit() else -1):
        try:
            st=p.stat(); entries.append({"checkpoint":str(p),"name":p.name,"episode":int(p.stem.split("_")[-1]),"bytes":st.st_size,
                                         "mtime":hc.datetime.fromtimestamp(st.st_mtime,hc.BJ).strftime("%Y-%m-%d %H:%M:%S"),"sha256":hc.sha256_file(p)})
        except Exception as e: entries.append({"checkpoint":str(p),"error":str(e)})
    for name in ("last.pt","prev.pt"):
        p=rd/name
        if p.exists():
            try:
                st=p.stat(); entries.append({"checkpoint":str(p),"name":name,"episode":None,"bytes":st.st_size,
                                             "mtime":hc.datetime.fromtimestamp(st.st_mtime,hc.BJ).strftime("%Y-%m-%d %H:%M:%S"),"sha256":hc.sha256_file(p)})
            except Exception: pass
    return entries

def plot_stage(tid,rows,curves,outdir,milestone):
    path_c=rows
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.grid":True,"grid.color":"#D9D9D9","grid.alpha":0.8,"lines.linewidth":1.5,"figure.facecolor":"white","savefig.facecolor":"white"})
    fig,axes=plt.subplots(2,2,figsize=(13,7.5),sharex=True)
    ep=[int(r["episode"]) for r in rows]
    panels=[(axes[0,0],"reward",100,"Reward M100"),(axes[0,1],"reward",200,"Reward M200"),(axes[1,0],"sr",100,"SR M100 (%)"),(axes[1,1],"lat",100,"Success single-step latency M100 (ms)")]
    for ax,key,W,title in panels:
        vals=curves[W][key]
        if key=="sr": vals=[v*100.0 if v is not None else None for v in vals]
        pts=[(e,v) for e,v in zip(ep,vals) if v is not None]
        if pts: ax.plot([p[0] for p in pts],[p[1] for p in pts],color=COL[tid],lw=1.5,linestyle="-")
        ax.set_title(title); ax.set_xlim(0,TASKS[tid]["milestones"][-1] if milestone is None else max(milestone,TASKS[tid]["milestones"][-1])); ax.set_xlabel("Episode")
    fig.suptitle(f"{TASKS[tid]['task_name']} — training curves to Episode {ep[-1] if ep else 0} (training-only; no closed-loop)",fontsize=10)
    fig.tight_layout()
    d=hc.ROOT/"plots"/"stages"; d.mkdir(parents=True,exist_ok=True)
    png=d/f"{tid}_ep{milestone or (ep[-1] if ep else 0)}_stage_curves.png"; pdf=png.with_suffix(".pdf")
    fig.savefig(png,dpi=DPI,bbox_inches="tight",facecolor="white"); fig.savefig(pdf,bbox_inches="tight",facecolor="white"); plt.close(fig)
    return png,pdf

def export_task(tid,milestone=None,final=False,out_root=None):
    global TID
    TID=tid
    t=TASKS[tid]; algo=t["algorithm"]; rd=Path(t["run_dir"]); hist_p=rd/"history.jsonl"
    cur_rows=hc.count_lines(hist_p) if hist_p.exists() else 0
    if milestone is None: milestone=cur_rows
    rows=load_jsonl_prefix(hist_p,max_ep=milestone)
    if not rows: raise RuntimeError(f"no history rows for {tid}")
    outdir=Path(out_root) if out_root else (hc.ROOT/tid)
    outdir.mkdir(parents=True,exist_ok=True)
    curves=rolling_curves(rows)
    raw,metrics=select_cols(rows,curves,algo)
    # required compact files
    hc.write_csv(outdir/"training_reward_raw.csv",raw,fieldnames=list(raw[0].keys()))
    hc.write_csv(outdir/"training_curves_source.csv",raw,fieldnames=list(raw[0].keys()))
    hc.write_csv(outdir/"training_metrics.csv",metrics,fieldnames=sorted({k for r in metrics for k in r}))
    # gzip full raw history up to milestone
    with gzip.open(outdir/"history.jsonl.gz","wt",encoding="utf-8") as gz:
        for r in rows: gz.write(json.dumps(r,ensure_ascii=False,default=str)+"\n")
    # config.json actual effective config copy
    if (rd/"effective_config.json").exists():
        shutil.copy2(rd/"effective_config.json",outdir/"config.json")
    elif not (outdir/"config.json").exists():
        hc.write_json_atomic(outdir/"config.json",t)
    # checkpoint manifest
    cks=checkpoint_manifest(rd)
    hc.write_csv(outdir/"checkpoint_manifest.csv",cks,fieldnames=sorted({k for e in cks for k in e}))
    # stage/final task reports
    last=rows[-1]; n=len(rows)
    def fmtw(w):
        if not w: return "—"
        return f"Reward={w.get('avg_reward'):.6f}, SR={w.get('sr_pct'):.2f}%, L={w.get('L_success_ms')} ms, C={w.get('C_success_ms')} ms, SLE_train={w.get('SLE_train')}, max_node_share_mean={w.get('max_node_share_mean')}, action_entropy={w.get('action_entropy_mean')}" if w.get("avg_reward") is not None else str(w)
    first500=window(rows,1,500) if n>=500 else None
    last500=window(rows,n-499,n) if n>=500 else None
    last1000=window(rows,n-999,n) if n>=1000 else None
    last100=window(rows,n-99,n) if n>=100 else None
    last200=window(rows,n-199,n) if n>=200 else None
    # action concentration last500 / full
    def conc(sub):
        ex={}
        for r in sub:
            e=r.get("selected_expert_counts",r.get("expert_selection_counts")) or {}
            if isinstance(e,dict):
                for k,v in e.items(): ex[k]=ex.get(k,0)+int(v)
        ms=[row_max_share(r) for r in sub]; ms=[x for x in ms if x is not None]
        es=[row_action_entropy(r) for r in sub]; es=[x for x in es if x is not None]
        fm=[fnum(r.get("feasible_action_count_mean",r.get("feasible_mean"))) for r in sub]; fm=[x for x in fm if x is not None]
        return {"max_node_share_mean":float(np.mean(ms)) if ms else None,"max_node_share_max":float(np.max(ms)) if ms else None,
                "normalized_action_entropy_mean":float(np.mean(es)) if es else None,"expert_selection_counts":ex,
                "feasible_action_count_mean":float(np.mean(fm)) if fm else None}
    c_last500=conc(rows[max(1,n-499):n])
    env_cfg={}
    try: env_cfg=json.load(open(outdir/"config.json")); env_cfg=env_cfg.get("config",env_cfg)
    except Exception: pass
    L=[f"# {t['task_name']} — {'FINAL Task Report' if final else f'Stage Report Episode {milestone}'}","",
       f"- Generated: {hc.now_bjt()}",
       f"- Scope: K11-A training-only (fresh Episode 0, seed42); **no Dev-300/C1/Val-Seen/Val-Unseen/Test/closed-loop**. Not closed-loop performance.",
       f"- Progress: {n}/{t['episodes']} episodes; last episode={last.get('episode')}; DONE={(rd/'DONE').exists() and n>=int(t['episodes'])}",
       f"- Actual config: algorithm={algo}; hidden_dims={t['hidden_dims']}; LR={t['actor_lr']}/{t['critic_lr']} fixed; batch={t['batch_size']}; episodes={t['episodes']}; seed=42" + (f"; sac_eta={t['sac_eta']}; alpha_init={t['sac_alpha_init']}; alpha_min={t['sac_alpha_min']}; alpha_max={t['sac_alpha_max']}; alpha_optimizer_lr={t['sac_alpha_optimizer_lr']}; auto_alpha={t['sac_auto_alpha']}" if algo=="sac" else "; TD3 policy_delay=2; target policy smoothing categorical; exploration epsilon schedule unchanged"),
       f"- Last row actual LR actor/critic={last.get('actor_lr')}/{last.get('critic_lr')}; actual_batch_size={last.get('actual_batch_size')}; lr_check_ok={last.get('lr_check_ok')}",
       f"- Integrity: nonfinite update diagnostics count={sum(1 for r in rows if r.get('terminal_events') is not None and fnum(r.get('episode_reward')) is None)}; reward identity max abs error={max([abs(fnum(r.get('reward_identity_error')) or 0.0) for r in rows])}","",
       "## Current windows (original episode reward; strict complete windows)","",
       f"- First500 (n=500): {fmtw(first500)}" if first500 else f"- First500: 窗口未满（当前{n}<500，不冒充完整窗口）",
       f"- Last100 (n=100): {fmtw(last100)}" if last100 else f"- Last100: 窗口未满（当前{n}<100）",
       f"- Last200 (n=200): {fmtw(last200)}" if last200 else f"- Last200: 窗口未满（当前{n}<200）",
       f"- Last500 (n=500): {fmtw(last500)}" if last500 else f"- Last500: 窗口未满（当前{n}<500）",
       f"- Last1000 (n=1000): {fmtw(last1000)}" if last1000 else f"- Last1000: 窗口未满（当前{n}<1000）",
       f"- Last500 action concentration: {json.dumps(c_last500,ensure_ascii=False)}",""]
    if algo=="td3":
        last_r=[r for r in rows[-500:] if r.get("episode_update_count") is not None]
        def avgk(k):
            vv=[fnum(r.get(k)) for r in last_r]; vv=[x for x in vv if x is not None]; return float(np.mean(vv)) if vv else None
        L += ["## TD3 diagnostics (last500 means unless noted)","",
              f"- Q_mean={avgk('Q_mean')}; Q_max max={max([fnum(r.get('Q_max')) or -1e9 for r in rows]) if rows else None}; Q1_mean={avgk('Q1_mean')}; Q2_mean={avgk('Q2_mean')}; Q1-Q2 abs diff={avgk('Q1_Q2_abs_diff')}; TargetQ_mean={avgk('Target_Q_mean')}; TD_error={avgk('TD_error')}; critic_loss={avgk('critic_loss')}; actor_loss={avgk('actor_loss')}; grad_norm={avgk('gradient_norm')}",
              f"- policy_delay={last.get('policy_delay')}; total critic_updates={last.get('critic_updates')}; actor_updates={last.get('actor_updates')}; target_updates={last.get('target_updates')}",
              f"- exploration_noise(last)={last.get('exploration_noise')}; deterministic max_prob mean={avgk('deterministic_max_prob_mean')}; action agreement(executed vs deterministic) mean={avgk('action_agreement_rate')}; exploration step fraction={avgk('exploration_step_fraction')}",
              f"- last row executed_actions/deterministic_actions counts: executed={last.get('executed_action_counts')}; deterministic={last.get('deterministic_action_counts')}; actor_output_distribution_mean(last)={last.get('actor_output_distribution_mean')}",
              "- Note: exploration noise is original epsilon-greedy exploration; deterministic action is argmax of actor logits after removing exploration. Offline deterministic action diagnostics at checkpoints 3000/3500/4000/4500/5000 are generated separately (fixed seeded probe set from prior TD3 audit, no new environment rollout).",""]
    else:
        la=[r for r in rows[-500:] if r.get("n_updates_this_episode") is not None]
        def avgk_s(k):
            vv=[fnum(r.get(k)) for r in la]; vv=[x for x in vv if x is not None]; return float(np.mean(vv)) if vv else None
        nupd=sum(int(r.get("n_updates_this_episode") or 0) for r in rows); low=sum(int(r.get("alpha_clamp_low_updates") or 0) for r in rows); high=sum(int(r.get("alpha_clamp_high_updates") or 0) for r in rows); hit=sum(int(r.get("alpha_bound_hit_updates") or 0) for r in rows)
        L += ["## SAC temperature/entropy diagnostics","",
              f"- alpha last={last.get('sac_alpha',last.get('actual_alpha'))}; log_alpha={last.get('log_alpha')}; alpha_min={last.get('sac_alpha_min',t['sac_alpha_min'])}; alpha_max={last.get('sac_alpha_max',t['sac_alpha_max'])}; alpha_lr={last.get('actual_alpha_lr',last.get('alpha_lr'))}",
              f"- last500 mean alpha={avgk_s('sac_alpha')}; min alpha(last500 history)={min([fnum(r.get('sac_alpha')) or 1e9 for r in la]) if la else None}; max alpha(last500)={max([fnum(r.get('sac_alpha')) or -1 for r in la]) if la else None}; std alpha(last500)={float(np.std([fnum(r.get('sac_alpha')) for r in la if fnum(r.get('sac_alpha')) is not None])) if la else None}",
              f"- last500 actual_policy_entropy={avgk_s('actual_policy_entropy_mean_updates')}; target_entropy={avgk_s('target_entropy')}; entropy_gap={avgk_s('entropy_gap_mean_updates')}; temp_loss={avgk_s('temperature_loss_mean')}; alpha_loss={avgk_s('alpha_loss_mean_updates')}",
              f"- update-level clamp counts all updates={nupd}: alpha_clamp_low={low}; alpha_clamp_high={high}; bound_hit={hit}; ratios={(low/nupd if nupd else None)}/{(high/nupd if nupd else None)}/{(hit/nupd if nupd else None)}",
              f"- last500 action entropy={c_last500.get('normalized_action_entropy_mean')}; max_node_share={c_last500.get('max_node_share_mean')}; feasible_count={c_last500.get('feasible_action_count_mean')}; selected_expert_counts={c_last500.get('expert_selection_counts')}",
              "- update-level alpha clamp ratios are also retained per update in server `updates_diag.jsonl`; no per-episode-only approximation is used for formal update clamp statistics.",""]
    L += ["## Checkpoints and artifacts","",
          f"- Checkpoints saved (server): {[ (e.get('name'),e.get('sha256','')[:16]) for e in cks if e.get('name','').startswith('stage_')]}",
          f"- Files: `training_reward_raw.csv`, `training_curves_source.csv`, `training_metrics.csv`, `history.jsonl.gz`, `config.json`, `checkpoint_manifest.csv`",
          f"- Stage/final curves: `plots/stages/{tid}_ep{milestone or n}_stage_curves.png` / `.pdf`; source CSV `training_curves_source.csv`; export script `scripts/hp_export.py`",""]
    if final:
        L += ["## Final task status","",f"- Task reached target episodes: {n}/{t['episodes']}; no automatic extension. Training-only; no Dev-300/C1/Val-Seen/Test/closed-loop.",f"- Server run dir: `{rd}` (large checkpoints stay on server; SHA manifest above).",""]
    rp=outdir/("final_report.md" if final else f"stage_report.md")
    hc.write_text_atomic(rp,"\n".join(L))
    if final:
        dst=outdir/"final_report.md"
        if rp.resolve()!=dst.resolve(): shutil.copy2(rp,dst)
    # curves plot (also stage plot under plots/stages)
    png,pdf=plot_stage(tid,rows,curves,hc.ROOT,milestone)
    sdir=outdir/"plots"; sdir.mkdir(exist_ok=True)
    # copy curve source into task dir already exists; keep stage plot in plots/stages and also task copy? final figure scripts later
    return {"task_id":tid,"milestone":milestone,"rows":n,"done":(rd/"DONE").exists() and n>=int(t["episodes"]),"outdir":str(outdir),"report":str(rp),
            "stage_png":str(png),"stage_pdf":str(pdf),"files":{"training_reward_raw.csv":str(outdir/"training_reward_raw.csv"),
            "training_curves_source.csv":str(outdir/"training_curves_source.csv"),"training_metrics.csv":str(outdir/"training_metrics.csv"),
            "history.jsonl.gz":str(outdir/"history.jsonl.gz"),"config.json":str(outdir/"config.json"),"checkpoint_manifest.csv":str(outdir/"checkpoint_manifest.csv")}}

TID=None
def main():
    global TID
    ap=argparse.ArgumentParser(); ap.add_argument("--task",choices=list(TASKS),required=True); ap.add_argument("--milestone",type=int,default=None); ap.add_argument("--final",action="store_true"); ap.add_argument("--out-root",default="")
    args=ap.parse_args(); TID=args.task
    res=export_task(args.task,args.milestone,final=args.final,out_root=(args.out_root or None))
    print(json.dumps(res,ensure_ascii=False))
if __name__=="__main__": main()
