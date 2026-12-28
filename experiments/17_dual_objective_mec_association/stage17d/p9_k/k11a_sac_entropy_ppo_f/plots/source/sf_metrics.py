#!/usr/bin/env python3
"""Shared real-data metric utilities for K11-A-SAC-Entropy-PPO-F deliverables."""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np

def fnum(x):
    try:
        if x is None: return None
        v=float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None

def gv(r, *keys):
    for k in keys:
        if isinstance(r, dict) and r.get(k) is not None:
            v=fnum(r.get(k))
            if v is not None: return v
    return None

def reward(r): return gv(r, "episode_reward", "actual_episode_reward", "reward")
def success(r): return bool(r.get("success"))
def latency(r, only_success=True):
    if only_success and not success(r): return None
    return gv(r, "success_single_step_latency_ms", "avg_single_step_latency_ms", "mean_step_latency_ms")
def cumlat(r, only_success=True):
    if only_success and not success(r): return None
    return gv(r, "success_cumulative_e2e_ms", "cumulative_e2e_ms", "cumulative_latency_ms", "cumulative_e2e_latency_ms")

def norm_row(r):
    """Normalize a training/eval row without inventing missing fields."""
    ep=int(r.get("episode", r.get("checkpoint_episode", 0)) or 0)
    d={"episode": ep, "success": success(r), "reward": reward(r),
       "latency": latency(r), "cum": cumlat(r),
       "learning_rate": gv(r, "learning_rate"), "batch_size": gv(r, "batch_size"),
       "actual_batch_size": gv(r, "actual_batch_size"),
       "sac_alpha": gv(r, "sac_alpha"), "alpha_bound_hit_ratio": gv(r, "alpha_bound_hit_ratio"),
       "target_entropy": gv(r, "target_entropy", "sac_target_entropy"),
       "policy_entropy": gv(r, "actual_policy_entropy_mean_updates", "policy_entropy_mean_updates", "policy_entropy", "entropy"),
       "temperature_loss": gv(r, "temperature_loss_mean", "loss_alpha_mean"),
       "action_entropy": gv(r, "action_distribution_entropy"),
       "max_node_share": gv(r, "max_node_share"),
       "q1": gv(r, "q1_mean_updates", "mean_q1", "q_value"),
       "q2": gv(r, "q2_mean_updates", "mean_q2", "q_value"),
       "target_q": gv(r, "target_q_mean_updates", "target_q", "target_q_value", "mean_bellman_target"),
       "q_value": gv(r, "q_value", "mean_q1"),
       "td_error": gv(r, "td_error"),
       "critic_loss": gv(r, "critic_loss_value", "critic_loss"),
       "actor_loss": gv(r, "actor_loss_value", "actor_loss"),
       "loss_q1": gv(r, "loss_q1_mean_updates", "loss_q1"),
       "loss_q2": gv(r, "loss_q2_mean_updates", "loss_q2"),
       "gradient_norm": gv(r, "gradient_norm"),
       "feasible_mean": gv(r, "feasible_action_count_mean_updates", "feasible_action_count_mean", "feasible_count_mean", "feasible_mean"),
       "feasible_min": gv(r, "feasible_action_count_min", "feasible_count_min", "feasible_min"),
       "feasible_max": gv(r, "feasible_action_count_max", "feasible_count_max"),
       # PPO-F fields
       "asym_trigger": gv(r, "asym_clip_actual_trigger_frac"),
       "typeI_frac": gv(r, "typeI_frac"), "typeII_frac": gv(r, "typeII_frac"),
       "other_type_frac": gv(r, "type_other_frac"),
       "sign_conflict_frac": gv(r, "branch_sign_conflict_frac"),
       "orig_clip_theory": gv(r, "original_clip_theoretical_trigger_frac", "clip_frac_original", "clip_frac"),
       "actual_clip_frac": gv(r, "clip_frac", "clip_fraction"),
       "approx_kl": gv(r, "approx_kl"), "policy_entropy_pf": gv(r, "policy_entropy"),
       "policy_grad_diff": gv(r, "policy_grad_diff_norm"),
       "policy_grad_cos": gv(r, "policy_grad_cosine_vs_original_clip"),
       "ratio_mean": gv(r, "ratio_mean"), "ratio_q10": gv(r, "ratio_q10"), "ratio_q50": gv(r, "ratio_q50"), "ratio_q90": gv(r, "ratio_q90"),
       "loss_vs": gv(r, "loss_vs"), "loss_vl": gv(r, "loss_vl"), "value_loss": gv(r, "value_loss", "loss_v"),
       "branch_latency_reward_sum": gv(r, "branch_latency_reward_sum", "episode_branch_latency_reward_sum"),
       "branch_success_reward_sum": gv(r, "branch_success_reward_sum", "episode_branch_success_reward_sum"),
       "reward_branch_identity_error": gv(r, "reward_branch_identity_error"),
       "early_stop": gv(r, "target_kl_early_stop"),
       "standard_clip_trigger_frac": gv(r, "standard_clip_trigger_frac"),
       "asym_specific_trigger_frac": gv(r, "asym_specific_trigger_frac"),
       "asym_objective_differs_frac": gv(r, "asym_objective_differs_round_to_orig_frac"),
       "policy_grad_norm_actual": gv(r, "policy_grad_norm_actual"),
       "policy_grad_norm_original_clip": gv(r, "policy_grad_norm_original_clip"),
       "gradient_clipping_triggered": gv(r, "gradient_clipping_triggered"),
       "ratio_std": gv(r, "ratio_std"), "ratio_q25": gv(r, "ratio_q25"), "ratio_q75": gv(r, "ratio_q75"),
       "success_advantage_mean": gv(r, "success_advantage_mean"), "latency_advantage_mean": gv(r, "latency_advantage_mean"),
       "success_value_loss": gv(r, "success_value_loss"), "latency_value_loss": gv(r, "latency_value_loss"),
       "combined_value_loss": gv(r, "combined_value_loss"), "update_id": gv(r, "update_id"), "update_count": gv(r, "update_count"),
       "entropy_coef": gv(r, "ppo_entropy")}
    # action_distribution entropy/max share if present
    dist=r.get("action_distribution")
    if isinstance(dist,(list,tuple)) and dist:
        try:
            p=np.asarray([max(0.0,float(x)) for x in dist],dtype=float)
            s=p.sum()
            if s>0:
                p=p/s; nz=p[p>0]
                if d["action_entropy"] is None:
                    d["action_entropy"]=float(-(nz*np.log(nz)).sum()/np.log(len(p))) if len(p)>1 else 0.0
                if d["max_node_share"] is None:
                    d["max_node_share"]=float(p.max())
        except Exception:
            pass
    return d

def load_history(path, limit=None):
    rows=[]
    p=Path(path)
    if not p.exists(): return rows
    with open(p, encoding="utf-8", errors="replace") as f:
        for ln in f:
            ln=ln.strip()
            if not ln: continue
            try: raw=json.loads(ln)
            except Exception: continue
            d=norm_row(raw)
            # preserve raw ids sometimes useful
            for k in ("task_name","experiment_name","sac_eta","target_entropy_coef","experiment","task_id"):
                if k in raw and k not in d: d[k]=raw.get(k)
            rows.append(d)
            if limit and len(rows)>=limit: break
    return rows

def window(rows, a, b):
    sub=[r for r in rows if a<=int(r.get("episode",0))<=b]
    n=len(sub)
    if not n: return None
    rv=[r["reward"] for r in sub if r.get("reward") is not None]
    succ=[r for r in sub if r.get("success")]
    lv=[r["latency"] for r in succ if r.get("latency") is not None]
    cv=[r["cum"] for r in succ if r.get("cum") is not None]
    sr=len(succ)/n
    L=float(np.mean(lv)) if lv else None
    C=float(np.mean(cv)) if cv else None
    def avg(k):
        vv=[r[k] for r in sub if r.get(k) is not None]
        return float(np.mean(vv)) if vv else None
    def std(k):
        vv=[r[k] for r in sub if r.get(k) is not None]
        return float(np.std(vv, ddof=1)) if len(vv)>1 else None
    out={"a":a,"b":b,"n":n,"n_success":len(succ),"n_failure":n-len(succ),
         "avg_reward":float(np.mean(rv)) if rv else None,
         "reward_std":std("reward"),"sr":sr,"sr_pct":sr*100.0,
         "L_success_ms":L,"C_success_ms":C,"SLE_train":(sr*(1.0-0.9*L/400.0) if L is not None else None),
         "action_entropy":avg("action_entropy"),"max_node_share":avg("max_node_share"),
         "q_value":avg("q_value"),"q1":avg("q1"),"q2":avg("q2"),"target_q":avg("target_q"),
         "td_error":avg("td_error"),"critic_loss":avg("critic_loss"),"actor_loss":avg("actor_loss"),
         "loss_q1":avg("loss_q1"),"loss_q2":avg("loss_q2"),"gradient_norm":avg("gradient_norm"),
         "sac_alpha":avg("sac_alpha"),"policy_entropy":avg("policy_entropy"),
         "temperature_loss":avg("temperature_loss"),"alpha_bound_hit_ratio":avg("alpha_bound_hit_ratio"),
         "target_entropy":avg("target_entropy"),"feasible_mean":avg("feasible_mean"),
         "asym_trigger":avg("asym_trigger"),"typeI_frac":avg("typeI_frac"),"typeII_frac":avg("typeII_frac"),
         "sign_conflict_frac":avg("sign_conflict_frac"),"orig_clip_theory":avg("orig_clip_theory"),
         "approx_kl":avg("approx_kl"),"policy_entropy_pf":avg("policy_entropy_pf"),
         "policy_grad_diff":avg("policy_grad_diff"),"policy_grad_cos":avg("policy_grad_cos"),
         "loss_vs":avg("loss_vs"),"loss_vl":avg("loss_vl"),"value_loss":avg("value_loss"),
         "branch_latency_reward_sum":avg("branch_latency_reward_sum"),
         "branch_success_reward_sum":avg("branch_success_reward_sum"),
         "standard_clip_trigger_frac":avg("standard_clip_trigger_frac"),
         "asym_specific_trigger_frac":avg("asym_specific_trigger_frac"),
         "asym_objective_differs_frac":avg("asym_objective_differs_frac"),
         "policy_grad_norm_actual":avg("policy_grad_norm_actual"),
         "policy_grad_norm_original_clip":avg("policy_grad_norm_original_clip"),
         "gradient_clipping_triggered":avg("gradient_clipping_triggered"),
         "ratio_std":avg("ratio_std"),"ratio_q25":avg("ratio_q25"),"ratio_q75":avg("ratio_q75"),
         "success_advantage_mean":avg("success_advantage_mean"),"latency_advantage_mean":avg("latency_advantage_mean"),
         "success_value_loss":avg("success_value_loss"),"latency_value_loss":avg("latency_value_loss"),
         "combined_value_loss":avg("combined_value_loss")}
    return out

def rolling_series(rows, Ws=(100,150,200)):
    """Return dict W -> list aligned with rows of rolling metrics (reward/SR/lat/L/C/SLE)."""
    n=len(rows); out={}
    for W in Ws:
        rr=[None]*n
        for i in range(n):
            if i+1<W: continue
            sub=rows[i+1-W:i+1]
            rv=[r["reward"] for r in sub if r.get("reward") is not None]
            if rv: rr[i]=float(np.mean(rv))
        # SR and successful latency with sliding sums
        sr=[None]*n; lat=[None]*n; cum=[None]*n
        scnt=0; lsum=0.0; lcnt=0; csum=0.0; ccnt=0
        for i,r in enumerate(rows):
            if i>=W:
                old=rows[i-W]
                if old.get("success"): scnt-=1
                if old.get("latency") is not None: lsum-=old["latency"]; lcnt-=1
                if old.get("cum") is not None: csum-=old["cum"]; ccnt-=1
            if r.get("success"): scnt+=1
            if r.get("latency") is not None: lsum+=r["latency"]; lcnt+=1
            if r.get("cum") is not None: csum+=r["cum"]; ccnt+=1
            if i+1>=W:
                sr[i]=scnt/W
                lat[i]=(lsum/lcnt) if lcnt else None
                cum[i]=(csum/ccnt) if ccnt else None
        out[W]={"reward":rr,"sr":sr,"lat":lat,"cum":cum,
                "sle": [(sr[i]*(1.0-0.9*lat[i]/400.0) if (sr[i] is not None and lat[i] is not None) else None) for i in range(n)]}
    return out

def summarize(rows):
    n=len(rows); last=rows[-1] if rows else {}
    s={"n":n,"first_episode":rows[0]["episode"] if rows else None,"last_episode":last.get("episode")}
    for w in (100,200,500,1000):
        a=max(1,n-w+1); b=n
        s[f"last{w}"]=window(rows,a,b) if n else None
    for w in (100,200):
        s[f"m{w}"]=window(rows,max(1,n-w+1),n) if n else None
    s["first500"]=window(rows,1,min(500,n)) if n else None
    s["last_row"]={k:last.get(k) for k in ("episode","learning_rate","batch_size","actual_batch_size","sac_alpha","target_entropy","policy_entropy","temperature_loss","alpha_bound_hit_ratio","asym_trigger","typeI_frac","typeII_frac","sign_conflict_frac","orig_clip_theory","approx_kl","policy_entropy_pf","policy_grad_diff","loss_vs","loss_vl","value_loss") if last.get(k) is not None}
    # integrity
    nonfinite=0
    for r in rows:
        for v in r.values():
            if isinstance(v,float) and not math.isfinite(v): nonfinite+=1
    lr=[r["learning_rate"] for r in rows if r.get("learning_rate") is not None]
    s["integrity"]={"nonfinite_fields":nonfinite,"lr_min":min(lr) if lr else None,"lr_max":max(lr) if lr else None,
                    "lr_first":lr[0] if lr else None,"lr_last":lr[-1] if lr else None}
    return s
