#!/usr/bin/env python3
"""K9 complete analysis: 30,000-episode reward/parameter/replay audit,
per-500 statistics, M100 source data, stage-1000 statistics, failure/latency/
reward decomposition, convergence/SR-constraint metrics, historical comparison
(read-only K7-D/K8-A/K8-B/K8-C1/K8-C2 logs) and final audit report."""
from __future__ import annotations
import argparse, csv, hashlib, itertools, json, math, sys, time
from collections import Counter
from datetime import datetime
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; K9=HERE.parent; REPO=K9.parents[4]
for p in [HERE, REPO/"experiments/17_dual_objective_mec_association/stage17d/p9_k/scripts",
          REPO/"experiments/17_dual_objective_mec_association/stage17d/p9/scripts",
          REPO/"experiments/17_dual_objective_mec_association/stage17d/p7",
          REPO/"experiments/17_dual_objective_mec_association/stage17d/p6",
          REPO/"experiments/17_dual_objective_mec_association/stage17c"]:
    sys.path.insert(0,str(p))
import k_common as kc  # noqa: F401
from k9_common import (K9AReplay, K9BReplay, K9BParamUpdater, D_REF_MS, K9A_ALPHA, K9A_BETA,
                       K9B_RHO_INIT, K9B_LAMBDA_INIT, K9B_UPDATE_EVERY, K9B_RHO_MOMENTUM, K9B_LAMBDA_LR, K9B_SR_TARGET)
RUNROOT=Path("/data/citynav_mec/runs/p9_k/k9"); LOGD=Path("/data/citynav_mec/logs/p9_k9")
REP=K9/"reports"; DATA=K9/"data"; PLOTS=K9/"plots"
CONFIGS=["K9-A","K9-B"]; ALGOS=["dqn","ddpg","sac"]; ALG_UP={a:a.upper() for a in ALGOS}; ALG_NAMES={"K9-A":"K9-A","K9-B":"K9-B"}
DREF=D_REF_MS; FAILURE_TYPES=["out_of_bounds","premature_stop","step_cap","collision","energy_budget_exhausted","no_feasible_mec","invalid_mec_action"]
REQ_FIELDS=["episode","task_id","algorithm","config_name","success","failure","termination_reason","T_i",
 "effective_mec_service_count","service_count","service_attempt_count","nav_steps","steps","D_i_ms","d_sum_ms",
 "L_i_ms","mean_step_latency_ms","c_i","reward","reward_actual","training_reward","reward_identity_expected",
 "reward_identity_diff","reward_identity_abs_err","step_sum_identity_diff","sr_subreward","delay_subreward",
 "step_latency_feedback_sum","success_terminal_reward","failure_terminal_compensation","terminal_compensation",
 "terminal_events","full_lagrangian_reward","constant_removed","k9_reference_reward","negative_success_training_reward",
 "rho_used","lambda_used","rho_after_update","lambda_after_update","param_update_this_episode","sr_m100","m100_window_len",
 "constraint_violation","sr_base","historical_sr","buffer_reward_matches_log","buffered_reward_sum",
 "n_learning_transitions","no_feasible_initial","no_feasible_after_action","no_feasible_mec_count","lr","epsilon",
 "sac_alpha","episode_time_sec","expert_selection","model_selection","alpha","beta","d_ref_ms","reward_mechanism"]

def nowstr(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def F(v,d=6):
    if v is None: return ""
    if isinstance(v,(float,np.floating)):
        if not np.isfinite(v): return ""
        return round(float(v),d)
    return v
def write_csv(path, rows, fields=None):
    if fields is None: fields=list(rows[0].keys()) if rows else []
    with open(path,"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore"); w.writeheader(); w.writerows(rows)
def sha_file(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for c in iter(lambda:f.read(1024*1024),b""): h.update(c)
    return h.hexdigest()
def hist_path(cfg,algo): return RUNROOT/cfg/f"D_{algo}/history.jsonl"
def load_hist(cfg,algo,strict=False):
    p=hist_path(cfg,algo); rows=[]
    if p.exists():
        for ln in p.read_text().splitlines():
            if ln.strip():
                try: rows.append(json.loads(ln))
                except Exception: pass
    rows.sort(key=lambda r:int(r.get("episode",0)))
    if strict:
        eps=[int(r["episode"]) for r in rows]
        if eps!=list(range(1,5001)): raise RuntimeError(f"history incomplete/noncontiguous {cfg} {algo}: n={len(rows)}")
    for r in rows:
        r["_episode"]=int(r["episode"]); r["_success"]=bool(r.get("success")); r["_D"]=float(r.get("d_sum_ms",r.get("D_i_ms",0.0)))
        r["_T"]=int(r.get("T_i",r.get("effective_mec_service_count",0))); r["_c"]=float(r.get("c_i", (r["_D"]/(r["_T"]*DREF)) if r["_T"]>0 else 0.0))
        r["_L"]=float(r.get("L_i_ms")) if r.get("L_i_ms") is not None else ((r["_D"]/r["_T"]) if r["_T"]>0 else None)
        r["_steps"]=int(r.get("steps",0))
    return rows

def basic_metrics(rows):
    if not rows: return {"n":0}
    n=len(rows); succ=[r for r in rows if r["_success"]]; fail=[r for r in rows if not r["_success"]]
    ns,nf=len(succ),len(fail); sr=ns/n
    D=np.asarray([r["_D"] for r in rows],float); T=np.asarray([r["_T"] for r in rows],float); ST=np.asarray([r["_steps"] for r in rows],float)
    out={"n":n,"n_success":ns,"n_failure":nf,"sr":sr,"d_all_avg_ms":float(D.mean()),
         "steps_all_mean":float(ST.mean()),"T_all_mean":float(T.mean()),
         "success_single_step_avg_ms":None,"success_single_step_pooled_ms":None,
         "success_D_avg_ms":None,"success_steps_mean":None,"success_T_mean":None,
         "failure_D_avg_ms":None,"failure_steps_mean":None,"failure_T_mean":None,
         "failure_steps_median":None,"failure_steps_q10":None,"failure_steps_q25":None,
         "failure_steps_q75":None,"failure_steps_q90":None}
    if succ:
        Ds=np.asarray([r["_D"] for r in succ],float); Ts=np.asarray([r["_T"] for r in succ],float)
        Ss=np.asarray([r["_steps"] for r in succ],float)
        Ls=np.asarray([r["_L"] for r in succ if r.get("_L") is not None],float)
        out.update({"success_D_avg_ms":float(Ds.mean()),"success_steps_mean":float(Ss.mean()),
                    "success_T_mean":float(Ts.mean()),
                    "success_single_step_avg_ms":float(Ls.mean()) if len(Ls)==ns else None,
                    "success_single_step_pooled_ms":float(Ds.sum()/Ts.sum()) if Ts.sum()>0 else None})
    if fail:
        Df=np.asarray([r["_D"] for r in fail],float); Tf=np.asarray([r["_T"] for r in fail],float); Sf=np.asarray([r["_steps"] for r in fail],float)
        out.update({"failure_D_avg_ms":float(Df.mean()),"failure_steps_mean":float(Sf.mean()),
                    "failure_T_mean":float(Tf.mean()),"failure_steps_median":float(np.median(Sf)),
                    "failure_steps_q10":float(np.percentile(Sf,10)),"failure_steps_q25":float(np.percentile(Sf,25)),
                    "failure_steps_q75":float(np.percentile(Sf,75)),"failure_steps_q90":float(np.percentile(Sf,90))})
    fc=Counter(r.get("failure") for r in fail); out["_failure_counts"]=dict(fc)
    for ft in FAILURE_TYPES:
        out[f"failure_{ft}_count"]=int(fc.get(ft,0))
        out[f"failure_{ft}_share_of_failures"]=(fc.get(ft,0)/nf if nf else None)
        out[f"failure_{ft}_share_of_tasks"]=(fc.get(ft,0)/n if n else None)
    return out

def agg(rows,cfg):
    b=basic_metrics(rows)
    if b["n"]==0: return b
    rw=np.asarray([float(r.get("training_reward",r.get("reward",0.0))) for r in rows],float)
    ref=np.asarray([float(r.get("k9_reference_reward",0.0)) for r in rows],float)
    full=np.asarray([float(r.get("full_lagrangian_reward",0.0)) for r in rows],float)
    out={"config_name":cfg,"n":b["n"],"n_success":b["n_success"],"n_failure":b["n_failure"],"SR":b["sr"],"sr":b["sr"],
         "actual_reward_mean":float(rw.mean()),"k9_reference_reward_mean":float(ref.mean()),
         "full_lagrangian_mean":float(full.mean()),
         "sr_subreward_mean":float(np.mean([float(r.get("sr_subreward",0.0)) for r in rows])),
         "delay_subreward_mean":float(np.mean([float(r.get("delay_subreward",0.0)) for r in rows])),
         "c_avg_success":(float(np.mean([r["_c"] for r in rows if r["_success"]])) if b["n_success"] else None),
         "k9_reference_formula":None,"k9_ref_identity_diff":None,
         "d_all_avg_ms":b["d_all_avg_ms"],"steps_all_mean":b["steps_all_mean"],"T_all_mean":b["T_all_mean"],
         "success_single_step_avg_ms":b["success_single_step_avg_ms"],
         "success_single_step_pooled_ms":b["success_single_step_pooled_ms"],
         "success_D_avg_ms":b["success_D_avg_ms"],"success_steps_mean":b["success_steps_mean"],"success_T_mean":b["success_T_mean"],
         "failure_D_avg_ms":b["failure_D_avg_ms"],"failure_steps_mean":b["failure_steps_mean"],"failure_T_mean":b["failure_T_mean"],
         "failure_steps_median":b["failure_steps_median"],"failure_steps_q10":b["failure_steps_q10"],
         "failure_steps_q25":b["failure_steps_q25"],"failure_steps_q75":b["failure_steps_q75"],"failure_steps_q90":b["failure_steps_q90"],
         "failure_reward_max_abs":float(max([abs(float(r.get("training_reward",0.0))) for r in rows if not r["_success"]],default=0.0)),
         "failure_reward_nonzero_count":int(sum(1 for r in rows if not r["_success"] and abs(float(r.get("training_reward",0.0)))>1e-12)),
         "negative_success_training_reward_count":int(sum(1 for r in rows if r["_success"] and float(r.get("training_reward",0.0))<0)),
         "max_identity_abs_err":float(max(abs(float(r.get("reward_identity_abs_err",0.0))) for r in rows)),
         "max_step_sum_identity_diff":float(max(abs(float(r.get("step_sum_identity_diff",0.0))) for r in rows)),
         "buffer_all_consistent":bool(all(bool(r.get("buffer_reward_matches_log")) for r in rows)),
         "terminal_events_all_one":bool(all(int(r.get("terminal_events",0))==1 for r in rows)),
         "success_T_positive_all":bool(all(r["_T"]>0 for r in rows if r["_success"])),
         "no_feasible_initial_count":int(sum(1 for r in rows if r.get("no_feasible_initial"))),
         "no_feasible_after_action_count":int(sum(1 for r in rows if r.get("no_feasible_after_action"))),
         "no_feasible_mec_total":int(sum(int(r.get("no_feasible_mec_count",0)) for r in rows)),
         "mean_lambda":(float(np.mean([float(r["lambda_used"]) for r in rows if r.get("lambda_used") is not None])) if cfg=="K9-B" else None),
         "mean_rho":(float(np.mean([float(r["rho_used"]) for r in rows if r.get("rho_used") is not None])) if cfg=="K9-B" else None),
         "min_lambda":(float(min(float(r["lambda_used"]) for r in rows if r.get("lambda_used") is not None)) if cfg=="K9-B" else None),
         "max_lambda":(float(max(float(r["lambda_used"]) for r in rows if r.get("lambda_used") is not None)) if cfg=="K9-B" else None),
         "final_lambda":(float(rows[-1].get("lambda_after_update") if rows[-1].get("lambda_after_update") is not None else rows[-1].get("lambda_used")) if cfg=="K9-B" else None),
         "final_rho":(float(rows[-1].get("rho_after_update") if rows[-1].get("rho_after_update") is not None else rows[-1].get("rho_used")) if cfg=="K9-B" else None),
         "constraint_violation_mean":(float(np.mean([float(r.get("constraint_violation",0.0)) for r in rows])) if cfg=="K9-B" else None),
         "constraint_violation_max":(float(max(float(r.get("constraint_violation",0.0)) for r in rows)) if cfg=="K9-B" else None),
         "sr_m100_ge50_fraction_rows":(float(np.mean([1.0 if float(r.get("sr_m100",0.0))>=0.5 else 0.0 for r in rows])) if cfg=="K9-B" else None)}
    for ft in FAILURE_TYPES:
        for key_suffix in ("count","share_of_failures","share_of_tasks"):
            src=b.get(f"failure_{ft}_{key_suffix}")
            out[f"failure_{ft}_{key_suffix}"]=src
    ref_from = out["sr"]*(1.0-0.7*out["c_avg_success"]) if out["c_avg_success"] is not None else 0.0
    out["k9_reference_formula"]=float(ref_from); out["k9_ref_identity_diff"]=float(out["k9_reference_reward_mean"]-ref_from)
    out["_failure_counts"]=b["_failure_counts"]
    return out

def m100_rows(cfg,algo,rows,window=100):
    n=len(rows)
    if n<window: return []
    out=[]
    for end in range(window,n+1):
        sub=rows[end-window:end]
        m=agg(sub,cfg)
        q={"config_name":cfg,"algorithm":ALG_UP[algo],"window_start":end-window+1,"window_end":end,"n_episodes":window,
           "n_success":m["n_success"],"n_failure":m["n_failure"],"sr":m["SR"],
           "actual_reward_mean":m["actual_reward_mean"],"k9_reference_reward_mean":m["k9_reference_reward_mean"],
           "full_lagrangian_mean":m["full_lagrangian_mean"],
           "success_single_step_avg_ms":m["success_single_step_avg_ms"],
           "success_single_step_pooled_ms":m["success_single_step_pooled_ms"],
           "success_D_avg_ms":m["success_D_avg_ms"],"d_all_avg_ms":m["d_all_avg_ms"],
           "success_steps_mean":m["success_steps_mean"],"failure_steps_mean":m["failure_steps_mean"],
           "failure_D_avg_ms":m["failure_D_avg_ms"],"success_T_mean":m["success_T_mean"],"failure_T_mean":m["failure_T_mean"],
           "success_c_mean":m["c_avg_success"],
           "constraint_violation_M100":(max(0.0,0.5-m["SR"]) if cfg=="K9-B" else None),
           "rho_mean":(float(np.mean([float(r.get("rho_used",0.0)) for r in sub if r.get("rho_used") is not None])) if cfg=="K9-B" else None),
           "lambda_mean":(float(np.mean([float(r.get("lambda_used",0.0)) for r in sub if r.get("lambda_used") is not None])) if cfg=="K9-B" else None),
           "rho_last":(float(sub[-1].get("rho_after_update") if sub[-1].get("rho_after_update") is not None else sub[-1].get("rho_used")) if cfg=="K9-B" else None),
           "lambda_last":(float(sub[-1].get("lambda_after_update") if sub[-1].get("lambda_after_update") is not None else sub[-1].get("lambda_used")) if cfg=="K9-B" else None),
           "negative_success_reward_count":m["negative_success_training_reward_count"]}
        out.append(q)
    return out

def shapley_generic(f,early,late,names):
    contrib={k:0.0 for k in names}
    for perm in itertools.permutations(names):
        cur=dict(early)
        for k in perm:
            nxt=dict(cur); nxt[k]=late[k]; contrib[k]+=f(nxt)-f(cur); cur=nxt
    fact=math.factorial(len(names)); return {k:v/fact for k,v in contrib.items()}

def decompose_pair(es,ls):
    if any(v is None for v in (es["SR"],es["success_D_avg_ms"],es["failure_D_avg_ms"],ls["SR"],ls["success_D_avg_ms"],ls["failure_D_avg_ms"])):
        return None
    e={"SR":es["SR"],"Ds":es["success_D_avg_ms"],"Df":es["failure_D_avg_ms"]}; l={"SR":ls["SR"],"Ds":ls["success_D_avg_ms"],"Df":ls["failure_D_avg_ms"]}
    def f3(v): return v["SR"]*v["Ds"]+(1.0-v["SR"])*v["Df"]
    c3=shapley_generic(f3,e,l,["SR","Ds","Df"]); delta=f3(l)-f3(e)
    Ns0,Ls0=es["success_T_mean"],es["success_single_step_pooled_ms"]; Ns1,Ls1=ls["success_T_mean"],ls["success_single_step_pooled_ms"]
    Nf0,Lf0=es["failure_T_mean"],None; Nf1,Lf1=ls["failure_T_mean"],None
    # failure pooled L from D/T if means available
    Lf0 = (es["failure_D_avg_ms"]/Nf0) if (Nf0 and Nf0>0 and es.get("failure_D_avg_ms") is not None) else None
    Lf1 = (ls["failure_D_avg_ms"]/Nf1) if (Nf1 and Nf1>0 and ls.get("failure_D_avg_ms") is not None) else None
    if any(v is None for v in (Ns0,Ls0,Ns1,Ls1,Nf0,Lf0,Nf1,Lf1)): return None
    def prod2(n0,l0,n1,l1):
        cn=0.5*(l1+l0)*(n1-n0); cl=0.5*(n1+n0)*(l1-l0); tot=n1*l1-n0*l0; return cn,cl,tot,cn+cl-tot
    cNs,cLs,dDs,diffs=prod2(Ns0,Ls0,Ns1,Ls1); cNf,cLf,dDf,difff=prod2(Nf0,Lf0,Nf1,Lf1)
    e5={"SR":e["SR"],"Ns":Ns0,"Ls":Ls0,"Nf":Nf0,"Lf":Lf0}; l5={"SR":l["SR"],"Ns":Ns1,"Ls":Ls1,"Nf":Nf1,"Lf":Lf1}
    def f5(v): return v["SR"]*v["Ns"]*v["Ls"]+(1.0-v["SR"])*v["Nf"]*v["Lf"]
    c5=shapley_generic(f5,e5,l5,["SR","Ns","Ls","Nf","Lf"]); delta5=f5(l5)-f5(e5)
    return {"early_SR":e["SR"],"late_SR":l["SR"],"delta_SR":l["SR"]-e["SR"],
            "early_D_all_ms":f3(e),"late_D_all_ms":f3(l),"delta_D_all_ms":delta5,
            "early_D_success_ms":e["Ds"],"late_D_success_ms":l["Ds"],"delta_D_success_ms":l["Ds"]-e["Ds"],
            "early_D_failure_ms":e["Df"],"late_D_failure_ms":l["Df"],"delta_D_failure_ms":l["Df"]-e["Df"],
            "contrib_3f_SR_ms":c3["SR"],"contrib_3f_success_latency_ms":c3["Ds"],"contrib_3f_failure_latency_ms":c3["Df"],
            "sum_contrib_3f_ms":sum(c3.values()),"identity_diff_3f_ms":sum(c3.values())-delta,
            "early_success_T":Ns0,"late_success_T":Ns1,"delta_success_T":Ns1-Ns0,
            "early_success_pooled_L_ms":Ls0,"late_success_pooled_L_ms":Ls1,"delta_success_pooled_L_ms":Ls1-Ls0,
            "early_success_taskmean_L_ms":es["success_single_step_avg_ms"],"late_success_taskmean_L_ms":ls["success_single_step_avg_ms"],
            "delta_success_taskmean_L_ms":(ls["success_single_step_avg_ms"]-es["success_single_step_avg_ms"]) if (es.get("success_single_step_avg_ms") is not None and ls.get("success_single_step_avg_ms") is not None) else None,
            "early_success_steps_mean":es.get("success_steps_mean"),"late_success_steps_mean":ls.get("success_steps_mean"),
            "delta_success_steps_mean":(ls.get("success_steps_mean")-es.get("success_steps_mean")) if (es.get("success_steps_mean") is not None and ls.get("success_steps_mean") is not None) else None,
            "contrib_within_success_N_ms":cNs,"contrib_within_success_L_ms":cLs,"sum_within_success_ms":cNs+cLs,
            "within_success_identity_diff_ms":cNs+cLs-dDs,
            "early_failure_T":Nf0,"late_failure_T":Nf1,"delta_failure_T":Nf1-Nf0,
            "early_failure_L_ms":Lf0,"late_failure_L_ms":Lf1,"delta_failure_L_ms":Lf1-Lf0,
            "early_failure_steps_mean":es.get("failure_steps_mean"),"late_failure_steps_mean":ls.get("failure_steps_mean"),
            "contrib_within_failure_N_ms":cNf,"contrib_within_failure_L_ms":cLf,"sum_within_failure_ms":cNf+cLf,
            "within_failure_identity_diff_ms":cNf+cLf-dDf,
            "contrib5_SR_composition_ms":c5["SR"],"contrib5_success_T_ms":c5["Ns"],"contrib5_success_per_step_latency_ms":c5["Ls"],
            "contrib5_failure_T_ms":c5["Nf"],"contrib5_failure_per_step_latency_ms":c5["Lf"],
            "sum_contrib5_ms":sum(c5.values()),"identity_diff_5f_ms":sum(c5.values())-delta5}

def reward_decompose(es,ls):
    # unified reference R = SR*(1 - 0.7*Cbar) where Cbar=E[c|success]
    if es.get("c_avg_success") is None or ls.get("c_avg_success") is None: return None
    e={"SR":es["SR"],"C":es["c_avg_success"]}; l={"SR":ls["SR"],"C":ls["c_avg_success"]}
    def f(v): return v["SR"]*(1.0-0.7*v["C"])
    c=shapley_generic(f,e,l,["SR","C"]); delta=f(l)-f(e)
    return {"early_unified_ref":f(e),"late_unified_ref":f(l),"delta_unified_ref":delta,
            "contrib_SR":c["SR"],"contrib_single_step_c":c["C"],"sum_contrib":c["SR"]+c["C"],
            "identity_diff":c["SR"]+c["C"]-delta,"early_SR":e["SR"],"late_SR":l["SR"],
            "early_c_avg_success":e["C"],"late_c_avg_success":l["C"]}

def failure_type_rows(rows,cfg,algo,period,lo,hi):
    sub=[r for r in rows if lo<=r["_episode"]<=hi]
    if not sub: return []
    fails=[r for r in sub if not r["_success"]]; n=len(sub); nf=len(fails)
    types=list(FAILURE_TYPES)+[f for f in sorted({r.get("failure") for r in fails}) if f not in FAILURE_TYPES]
    out=[]
    for ft in types+["ALL_FAILURES"]:
        rs=fails if ft=="ALL_FAILURES" else [r for r in fails if r.get("failure")==ft]
        D=np.asarray([r["_D"] for r in rs],float) if rs else np.asarray([])
        T=np.asarray([r["_T"] for r in rs],float) if rs else np.asarray([])
        st=np.asarray([r["_steps"] for r in rs],float) if rs else np.asarray([])
        out.append({"config_name":cfg,"algorithm":ALG_UP[algo],"period":period,"ep_start":lo,"ep_end":hi,"failure_type":ft,
                    "n_type":len(rs),"n_all":n,"n_fail_total":nf,"share_of_failures":(len(rs)/nf if nf else None),
                    "share_of_all_tasks":(len(rs)/n if n else None),"mean_steps":(float(st.mean()) if len(st) else None),
                    "median_steps":(float(np.median(st)) if len(st) else None),"q10_steps":(float(np.percentile(st,10)) if len(st) else None),
                    "q25_steps":(float(np.percentile(st,25)) if len(st) else None),"q75_steps":(float(np.percentile(st,75)) if len(st) else None),
                    "q90_steps":(float(np.percentile(st,90)) if len(st) else None),"min_steps":(float(st.min()) if len(st) else None),
                    "max_steps":(float(st.max()) if len(st) else None),"mean_D_ms":(float(D.mean()) if len(D) else None),
                    "mean_T":(float(T.mean()) if len(T) else None),
                    "single_step_ratio_ms":(float(D.sum()/T.sum()) if len(T) and T.sum()>0 else None),
                    "max_abs_training_reward":(float(max(abs(float(r.get("training_reward",0.0))) for r in rs)) if rs else None)})
    return out

def failure_step_buckets(rows):
    st=[int(r.get("steps",0)) for r in rows if not r["_success"]]
    bins=[(1,10),(11,25),(26,50),(51,100),(101,150),(151,200),(201,1000000)]
    return {f"{lo}-{hi if hi<1000000 else 'max'}":int(sum(1 for x in st if lo<=x<=hi)) for lo,hi in bins}

def audit_k9b_params(rows,cfg,algo):
    out={"config_name":cfg,"algorithm":algo,"events":0,"pass":False}
    if cfg!="K9-B": out.update({"pass":True,"note":"K9-A no dynamic params"}); return out
    reasons=[]
    evp=RUNROOT/cfg/f"D_{algo}/param_updates.jsonl"; evs=[]
    if evp.exists():
        for ln in evp.read_text().splitlines():
            if ln.strip(): evs.append(json.loads(ln))
    else: reasons.append("missing param_updates.jsonl")
    if len(evs)!=50: reasons.append(f"events={len(evs)} !=50")
    rho=K9B_RHO_INIT; lam=K9B_LAMBDA_INIT; bad=0; block_bad=0
    for i,ev in enumerate(evs):
        ep_expected=100*(i+1)
        if int(ev.get("episode",-1))!=ep_expected: reasons.append(f"event {i} episode {ev.get('episode')} != {ep_expected}"); break
        block=rows[100*i:100*(i+1)]
        if len(block)!=100: reasons.append(f"block {i} len {len(block)}"); break
        sr=sum(1 for r in block if r["_success"])/100.0
        succ_c=[r["_c"] for r in block if r["_success"]]
        chat=float(np.mean(succ_c)) if succ_c else None
        rho_new=K9B_RHO_MOMENTUM*rho+(1-K9B_RHO_MOMENTUM)*chat if chat is not None else rho
        lam_new=max(0.0,lam+K9B_LAMBDA_LR*(K9B_SR_TARGET-sr))
        for k,v in (("sr_m100",sr),("rho_before",rho),("lambda_before",lam),("rho_after",rho_new),("lambda_after",lam_new)):
            if ev.get(k) is None or abs(float(ev[k])-v)>1e-7: bad+=1
        if chat is None:
            if ev.get("rho_hat") is not None: bad+=1
        elif abs(float(ev.get("rho_hat"))-chat)>1e-7: bad+=1
        for r in block:
            if r.get("rho_used") is None or r.get("lambda_used") is None: block_bad+=1; continue
            if abs(float(r["rho_used"])-rho)>1e-9 or abs(float(r["lambda_used"])-lam)>1e-9: block_bad+=1
        # rolling sr_m100 and constraint violation per row
        for j,r in enumerate(block):
            ep=100*i+j+1
            win=rows[max(0,ep-100):ep]
            sr_roll=sum(1 for x in win if x["_success"])/len(win)
            if abs(float(r.get("sr_m100",-1))-sr_roll)>1e-9: bad+=1
            if abs(float(r.get("constraint_violation",-1))-max(0.0,0.5-sr_roll))>1e-9: bad+=1
        rho,lam=rho_new,lam_new
    if bad: reasons.append(f"param value mismatches={bad}")
    if block_bad: reasons.append(f"rows with rho/lambda not matching block active params={block_bad}")
    if rows and (abs(float(rows[-1].get("rho_after_update",-1))-rho)>1e-7 or abs(float(rows[-1].get("lambda_after_update",-1))-lam)>1e-7):
        reasons.append("final row after-update params mismatch")
    out.update({"events":len(evs),"final_rho":rho,"final_lambda":lam,"bad_values":bad,"block_bad":block_bad,
                "pass":len(reasons)==0,"fail_reasons":reasons})
    return out

def ckpt_audit(cfg,algo):
    out={"config_name":cfg,"algorithm":algo,"checkpoint":str(RUNROOT/cfg/f"D_{algo}/last.pt")}
    p=Path(out["checkpoint"])
    if not p.exists(): out["pass"]=False; return out
    out["exists"]=True; out["size_bytes"]=p.stat().st_size; out["sha256"]=sha_file(p)
    import torch
    ck=torch.load(str(p),map_location="cpu",weights_only=False)
    out["k9"]=bool(ck.get("k9")); out["k9_config"]=ck.get("k9_config"); out["config_match"]=(ck.get("k9_config")==cfg)
    out["algorithm_match"]=(ck.get("algorithm")==algo); out["episode"]=int(ck.get("episode",-1))
    out["dref_match"]=abs(float(ck.get("d_ref_ms",-1))-DREF)<1e-9
    out["weights_match"]=(abs(float(ck.get("alpha",-1))-K9A_ALPHA)<1e-12 and abs(float(ck.get("beta",-1))-K9A_BETA)<1e-12) if cfg=="K9-A" else True
    out["param_state_present"]=(ck.get("param_state") is not None) if cfg=="K9-B" else (ck.get("param_state") is None)
    if cfg=="K9-A":
        rp=K9AReplay(159,10,50000,42,DREF,K9A_BETA); rp.load_state_dict(ck["replay"]); audit=rp.audit()
    else:
        rp=K9BReplay(159,10,50000,42,DREF,K9B_RHO_INIT,K9B_LAMBDA_INIT); rp.load_state_dict(ck["replay"])
        up=K9BParamUpdater(); up.load_state_dict(ck["param_state"]); rp.set_params(up.rho,up.lam); audit=rp.audit()
        out["param_events"]=len(up.events); out["param_last_episode"]=up.last_episode
    out["buffer_rows"]=int(rp.size); out["buffer_audit"]=audit
    out["pass"]=bool(out["k9"] and out["config_match"] and out["algorithm_match"] and out["episode"]==5000 and out["dref_match"] and out["weights_match"]
                      and out["param_state_present"] and audit.get("pass",False))
    return out

def historical_metrics():
    specs=[("K7-D",Path("/data/citynav_mec/runs/p9_k/k7d")),("K8-A",Path("/data/citynav_mec/runs/p9_k/k8a")),
           ("K8-B",Path("/data/citynav_mec/runs/p9_k/k8b")),("K8-C1",Path("/data/citynav_mec/runs/p9_k/k8c/K8-C1")),
           ("K8-C2",Path("/data/citynav_mec/runs/p9_k/k8c/K8-C2"))]
    out={}
    for exp,root in specs:
        for algo in ALGOS:
            p=root/f"D_{algo}/history.jsonl"
            if not p.exists(): continue
            rows=[]
            try:
                for ln in p.read_text().splitlines():
                    if not ln.strip(): continue
                    r=json.loads(ln)
                    r["_episode"]=int(r.get("episode",0)); r["_success"]=bool(r.get("success"))
                    r["_D"]=float(r.get("d_sum_ms",r.get("D_i_ms",0.0))); r["_T"]=int(r.get("service_count",r.get("T_i",0)))
                    r["_steps"]=int(r.get("steps",0))
                    r["_L"]=(r["_D"]/r["_T"]) if r["_T"]>0 else None
                    r["_c"]=(r["_D"]/(r["_T"]*DREF)) if r["_T"]>0 else 0.0
                    r["_ref"]=((1.0-0.7*r["_c"]) if r["_success"] else 0.0)
                    rows.append(r)
            except Exception as e:
                out[f"{exp}:{algo}:error"]={"error":str(e)}; continue
            rows.sort(key=lambda r:r["_episode"])
            for pname,lo,hi in (("all5000",1,5000),("last500",4501,5000)):
                sub=[r for r in rows if lo<=r["_episode"]<=hi]
                if not sub: continue
                b=basic_metrics(sub)
                ref=np.asarray([r["_ref"] for r in sub],float)
                out[f"{exp}:{algo}:{pname}"]={"experiment":exp,"algorithm":ALG_UP[algo],"period":pname,"n":len(sub),
                    "sr":b["sr"],"success_single_step_avg_ms":b["success_single_step_avg_ms"],
                    "success_single_step_pooled_ms":b["success_single_step_pooled_ms"],
                    "success_D_avg_ms":b["success_D_avg_ms"],"success_steps_mean":b["success_steps_mean"],
                    "failure_steps_mean":b["failure_steps_mean"],"failure_D_avg_ms":b["failure_D_avg_ms"],
                    "k9_reference_reward_mean":float(ref.mean()),
                    "success_T_mean":b.get("success_T_mean"),
                    "note":("task-equal mean L_i computed from raw logs; historical reports may quote pooled ratio" if exp in ("K7-D","K8-A","K8-B","K8-C1","K8-C2") else "")}
    return out

def historical_m100_summary():
    specs=[("K7-D",Path("/data/citynav_mec/runs/p9_k/k7d")),("K8-A",Path("/data/citynav_mec/runs/p9_k/k8a")),
           ("K8-B",Path("/data/citynav_mec/runs/p9_k/k8b")),("K8-C1",Path("/data/citynav_mec/runs/p9_k/k8c/K8-C1")),
           ("K8-C2",Path("/data/citynav_mec/runs/p9_k/k8c/K8-C2"))]
    out={}
    for exp,root in specs:
        per_algo={}; disc_inputs={}
        for algo in ALGOS:
            p=root/f"D_{algo}/history.jsonl"
            if not p.exists(): continue
            rows=[]
            try:
                for ln in p.read_text().splitlines():
                    if not ln.strip(): continue
                    r=json.loads(ln)
                    r["_episode"]=int(r.get("episode",0)); r["_success"]=bool(r.get("success"))
                    r["_D"]=float(r.get("d_sum_ms",r.get("D_i_ms",0.0))); r["_T"]=int(r.get("service_count",r.get("T_i",0)))
                    r["_L"]=(r["_D"]/r["_T"]) if r["_T"]>0 else None
                    r["_c"]=(r["_D"]/(r["_T"]*DREF)) if r["_T"]>0 else 0.0
                    r["_ref"]=(1.0-0.7*r["_c"]) if r["_success"] else 0.0
                    rows.append(r)
            except Exception: continue
            rows.sort(key=lambda r:r["_episode"])
            if len(rows)<100: continue
            series=[]
            for end in range(100,len(rows)+1):
                sub=rows[end-100:end]; succ=[r for r in sub if r["_success"]]
                sr=len(succ)/100.0
                ref_mean=float(np.mean([r["_ref"] for r in sub]))
                Ls=[r["_L"] for r in succ if r["_L"] is not None]
                ss=float(np.mean(Ls)) if len(Ls)==len(succ) and succ else None
                sd=float(np.mean([r["_D"] for r in succ])) if succ else None
                series.append({"window_end":end,"k9_reference_reward_mean":ref_mean,"sr":sr,
                               "success_single_step_avg_ms":ss,"success_D_avg_ms":sd})
            last=[r for r in series if r["window_end"]>4000]
            stats={}
            for key in ("k9_reference_reward_mean","sr","success_single_step_avg_ms","success_D_avg_ms"):
                v=np.asarray([float(r[key]) for r in last if r.get(key) is not None],float)
                stats[key]={"mean":float(v.mean()) if len(v) else None,"std":float(v.std(ddof=0)) if len(v) else None,
                            "min":float(v.min()) if len(v) else None,"max":float(v.max()) if len(v) else None}
                pts=[(float(r["window_end"]),float(r[key])) for r in series if r.get(key) is not None]
                if len(pts)>=2 and key in ("k9_reference_reward_mean","sr","success_single_step_avg_ms"):
                    x=np.asarray([q[0] for q in pts[-1000:]],float); y=np.asarray([q[1] for q in pts[-1000:]],float)
                    stats[key]["trend_last1000"]=float(np.polyfit(x,y,1)[0])
                else: stats[key]["trend_last1000"]=None
            per_algo[ALG_UP[algo]]=stats; disc_inputs[ALG_UP[algo]]=stats
        if per_algo:
            def stats_avg(key, field="std"):
                vs=[v[key][field] for v in per_algo.values() if v[key].get(field) is not None]
                return float(np.mean(vs)) if vs else None
            stability={"avg_m100_ref_reward_last1000_std":stats_avg("k9_reference_reward_mean","std"),
                       "avg_m100_ref_reward_last1000_cv":(stats_avg("k9_reference_reward_mean","std")/stats_avg("k9_reference_reward_mean","mean") if stats_avg("k9_reference_reward_mean","std") is not None and stats_avg("k9_reference_reward_mean","mean") else None),
                       "avg_m100_sr_last1000_std":stats_avg("sr","std"),
                       "avg_m100_success_single_step_last1000_std":stats_avg("success_single_step_avg_ms","std"),
                       "avg_m100_success_D_last1000_std":stats_avg("success_D_avg_ms","std")}
            disc={}
            for key in ("k9_reference_reward_mean","sr","success_single_step_avg_ms","success_D_avg_ms"):
                means=[v[key]["mean"] for v in per_algo.values() if v[key].get("mean") is not None]
                stds=[v[key]["std"] for v in per_algo.values() if v[key].get("std") is not None]
                rng=float(max(means)-min(means)) if len(means)>=2 else None
                mw=float(np.mean(stds)) if stds else None
                sep=(rng/mw) if (rng is not None and mw and mw>0) else None
                disc[key]={"range_of_algo_means":rng,"mean_within_algo_std":mw,"separation_range_over_within":sep}
            out[exp]={"stability":stability,"discrimination":disc,"per_algo":per_algo}
    return out

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--require-complete",action="store_true"); ap.add_argument("--dry-run",action="store_true"); args=ap.parse_args()
    t0=time.time(); per_run_info={}; all_complete=True
    for cfg in CONFIGS:
        for algo in ALGOS:
            rows=load_hist(cfg,algo,strict=False); hp=hist_path(cfg,algo); done=(RUNROOT/cfg/f"D_{algo}/DONE").exists(); n=len(rows)
            if not (done and n==5000): all_complete=False
            per_run_info[f"{cfg}-{algo}"]={"n":n,"done":done}
    if args.require_complete and not all_complete:
        print("NOT_COMPLETE",json.dumps({k:v["n"] for k,v in per_run_info.items()}),flush=True); return 2
    print(f"K9_ANALYSIS start complete={all_complete}",flush=True)
    histories={(c,a):load_hist(c,a,strict=all_complete) for c in CONFIGS for a in ALGOS}
    # audit each run
    run_audit={}
    for cfg in CONFIGS:
        for algo in ALGOS:
            rows=histories[(cfg,algo)]; rid=f"{cfg}-{algo}"; ra={"config_name":cfg,"algorithm":algo,"n":len(rows),"done":(RUNROOT/cfg/f"D_{algo}/DONE").exists()}
            missing=Counter()
            for r in rows:
                for k in REQ_FIELDS:
                    if k not in r: missing[k]+=1
            ra["required_fields_missing"]=dict(missing); ra["fields_complete"]=not bool(missing)
            if rows:
                eps=[int(r["episode"]) for r in rows]; ra["episode_contiguous_1_5000"]=(eps==list(range(1,5001)))
                max_id=0.0; max_step=0.0; max_ref=0.0; max_full=0.0; bad_term=0; bad_fc=0; bad_st=0; bad_T=0; bad_c=0; bad_buf=0; fail_nonzero=0; fail_max=0.0; bad_mech=0; bad_alpha=0; bad_rho=0; neg_succ=0; max_L_ref=0.0; bad_lat=0
                for r in rows:
                    s=bool(r["success"]); D=float(r.get("d_sum_ms",r.get("D_i_ms",0.0))); T=int(r.get("T_i",-1)); si=int(r.get("effective_mec_service_count",-2)); steps=int(r.get("steps",0))
                    c=(D/(T*DREF)) if T>0 else 0.0
                    if T<0 or si!=T or int(r.get("service_count",si))!=T: bad_T+=1
                    if s and T<=0: bad_T+=1
                    if abs(float(r.get("c_i",-1))-c)>1e-9: bad_c+=1
                    L=(D/T) if T>0 else None
                    if L is None:
                        if r.get("L_i_ms") is not None: bad_lat+=1
                    elif abs(float(r.get("L_i_ms",-1))-L)>1e-7: bad_lat+=1
                    if abs(float(r.get("mean_step_latency_ms",-1))-(L if L is not None else float(r.get("mean_step_latency_ms",0.0))))>1e-7 and L is not None: bad_lat+=1
                    rw=float(r.get("training_reward",r.get("reward",0.0)))
                    if cfg=="K9-A":
                        exp=(1.0-0.7*c) if s else 0.0; full=exp; ref=exp
                        st_exp=1.0 if s else 0.0; fc_exp=0.0 if s else 0.7*c; rl_exp=-0.7*c
                        beta_ok = abs(float(r.get("beta",-1))-K9A_BETA)<=1e-12
                        if algo=="sac":
                            a_val=r.get("alpha"); sa_val=r.get("sac_alpha")
                            alpha_ok = abs(float(a_val if a_val is not None else -1)-K9A_ALPHA)<=1e-12 or (sa_val is not None and a_val is not None and abs(float(a_val)-float(sa_val))<=1e-12)
                        else:
                            alpha_ok = abs(float(r.get("alpha",-1))-K9A_ALPHA)<=1e-12
                        if not (alpha_ok and beta_ok): bad_alpha+=1
                        if r.get("rho_used") is not None or r.get("lambda_used") is not None or r.get("param_update_this_episode"): bad_rho+=1
                    else:
                        rho=r.get("rho_used"); lam=r.get("lambda_used")
                        if rho is None or lam is None or not math.isfinite(float(rho)) or not math.isfinite(float(lam)) or float(lam)<0: bad_rho+=1; rho=float(rho or 0); lam=float(lam or 0)
                        rho=float(rho); lam=float(lam)
                        exp=(rho+lam-c) if s else 0.0; full=(rho-c+lam*(1.0-0.5)) if s else -0.5*lam
                        ref=(1.0-0.7*c) if s else 0.0; st_exp=(rho+lam) if s else 0.0; fc_exp=0.0 if s else c; rl_exp=-c
                        if s and rw<0: neg_succ+=1
                    max_id=max(max_id,abs(rw-exp)); max_step=max(max_step,abs(float(r.get("step_sum_identity_diff",0.0))))
                    if abs(float(r.get("reward_identity_expected",exp))-exp)>1e-7: max_ref=max(max_ref,abs(float(r.get("reward_identity_expected",0))-exp))
                    if abs(float(r.get("k9_reference_reward",ref))-ref)>1e-9: max_ref=max(max_ref,abs(float(r.get("k9_reference_reward",0))-ref))
                    if cfg=="K9-B" and abs(float(r.get("full_lagrangian_reward",full))-full)>1e-7: max_full=max(max_full,abs(float(r.get("full_lagrangian_reward",0))-full))
                    if abs(float(r.get("step_latency_feedback_sum",rl_exp))-rl_exp)>1e-8: bad_lat+=1
                    if abs(float(r.get("success_terminal_reward",st_exp))-st_exp)>1e-8: bad_st+=1
                    if abs(float(r.get("failure_terminal_compensation",fc_exp))-fc_exp)>1e-8: bad_fc+=1
                    if abs((float(r.get("step_latency_feedback_sum",0.0))+float(r.get("success_terminal_reward",0.0))+float(r.get("failure_terminal_compensation",0.0)))-rw)>1e-7: bad_term+=1
                    if int(r.get("terminal_events",0))!=1: bad_term+=1
                    if not s:
                        fail_max=max(fail_max,abs(rw))
                        if abs(rw)>1e-10: fail_nonzero+=1
                    if not bool(r.get("buffer_reward_matches_log")): bad_buf+=1
                    if r.get("reward_mechanism") not in ("K9-A-linear-success-gated-single-step-latency","K9-B-fractional-lambda-single-step-latency"): bad_mech+=1
                ag=agg(rows,cfg)
                ra.update({"max_abs_reward_identity_err_recomputed":max_id,"max_abs_step_sum_identity_err":max_step,
                           "max_abs_reference_err":max_ref,"max_abs_full_lagrangian_err":max_full,
                           "bad_terminal_rows":bad_term,"bad_success_terminal_rows":bad_st,"bad_failure_comp_rows":bad_fc,
                           "bad_T_rows":bad_T,"bad_c_rows":bad_c,"bad_latency_rows":bad_lat,
                           "bad_buffer_rows":bad_buf,"failure_reward_max_abs":fail_max,"failure_reward_nonzero_count":fail_nonzero,
                           "bad_mechanism_rows":bad_mech,"bad_alpha_rows":bad_alpha,"bad_rho_lambda_rows":bad_rho,
                           "negative_success_training_reward_count":neg_succ,
                           "sr_all":ag["SR"],"k9_reference_formula_minus_actual":ag["k9_ref_identity_diff"]})
                ra["params_audit"]=audit_k9b_params(rows,cfg,algo)
                ra["episode_all_checks"]=bool(ra["episode_contiguous_1_5000"] and ra["fields_complete"] and max_id<=1e-5 and max_step<=1e-7
                    and max_ref<=1e-8 and max_full<=1e-6 and bad_term==0 and bad_st==0 and bad_fc==0 and bad_T==0 and bad_c==0
                    and bad_lat==0 and bad_buf==0 and fail_nonzero==0 and bad_mech==0 and bad_alpha==0 and bad_rho==0
                    and ra["params_audit"].get("pass"))
                for fn in ("last.pt","stage_5000.pt","final_buffer_audit.json","training_summary.json")+tuple(f"stage_stats_ep{k}.json" for k in (1000,2000,3000,4000,5000)):
                    ra[f"file_{fn}_exists"]=(RUNROOT/cfg/f"D_{algo}"/fn).exists()
                if (RUNROOT/cfg/f"D_{algo}/final_buffer_audit.json").exists():
                    try: ra["final_buffer_audit"]=json.loads((RUNROOT/cfg/f"D_{algo}/final_buffer_audit.json").read_text())
                    except Exception as e: ra["final_buffer_audit"]={"pass":False,"error":str(e)}
                else: ra["final_buffer_audit"]={"pass":False,"missing":True}
                if not args.dry_run:
                    ra["ckpt_audit"]=ckpt_audit(cfg,algo)
                else: ra["ckpt_audit"]={"pass":False,"skipped":True}
                ra["pass"]=bool(ra["episode_all_checks"] and ra["final_buffer_audit"].get("pass") and ra["ckpt_audit"].get("pass")
                                and all((RUNROOT/cfg/f"D_{algo}"/fn).exists() for fn in ("last.pt","stage_5000.pt","stage_stats_ep1000.json","stage_stats_ep2000.json","stage_stats_ep3000.json","stage_stats_ep4000.json","stage_stats_ep5000.json")) and ra["done"])
            else: ra["pass"]=False
            run_audit[rid]=ra; print(f"audit {rid} n={ra.get('n')} pass={ra.get('pass')} max_id={ra.get('max_abs_reward_identity_err_recomputed')}",flush=True)
    audit_pass=all(v.get("pass") for v in run_audit.values()) and all_complete
    periods=[("all5000",1,5000),("first500",1,500),("last500",4501,5000),("first1000",1,1000),("last1000",4001,5000),("first100",1,100),("last100",4901,5000)]
    per_run={}; decomp_rows=[]; reward_decomp_rows=[]; failure_rows=[]; m100_all=[]; per500_rows=[]; stage_rows=[]
    for cfg in CONFIGS:
        for algo in ALGOS:
            rows=histories[(cfg,algo)]; rid=f"{cfg}-{algo}"; pr={"config_name":cfg,"algorithm":algo,"periods":{}}
            for pname,lo,hi in periods:
                sub=[r for r in rows if lo<=r["_episode"]<=hi]; m=agg(sub,cfg) if sub else None
                if m:
                    m["failure_step_buckets"]=failure_step_buckets(sub); m["failure_step_buckets_json"]=json.dumps(m["failure_step_buckets"])
                pr["periods"][pname]=m
            for label,p0,p1 in (("first500_to_last500","first500","last500"),("first1000_to_last1000","first1000","last1000"),("first100_to_last100","first100","last100")):
                e=pr["periods"].get(p0); l=pr["periods"].get(p1)
                if e and l:
                    d=decompose_pair(e,l)
                    if d: d.update({"config_name":cfg,"algorithm":algo,"pair":label}); decomp_rows.append(d)
                    rd=reward_decompose(e,l)
                    if rd: rd.update({"config_name":cfg,"algorithm":algo,"pair":label}); reward_decomp_rows.append(rd)
            m100=m100_rows(cfg,algo,rows,100); m100_all.extend(m100); pr["m100_count"]=len(m100)
            conv={}
            if m100:
                last1000_m=[r for r in m100 if r["window_end"]>4000]; last2000_m=[r for r in m100 if r["window_end"]>3000]
                def stats(rs,k):
                    v=np.asarray([float(r[k]) for r in rs if r.get(k) is not None],float)
                    if len(v)==0: return None,None,None,None
                    return float(v.mean()),float(v.std(ddof=0)),float(v.min()),float(v.max())
                def slope(rs,k):
                    pts=[(float(r["window_end"]),float(r[k])) for r in rs if r.get(k) is not None]
                    if len(pts)<2: return None
                    x=np.asarray([p[0] for p in pts],float); y=np.asarray([p[1] for p in pts],float)
                    return float(np.polyfit(x,y,1)[0])
                for key,field in (("ref_reward","k9_reference_reward_mean"),("actual_reward","actual_reward_mean"),("sr","sr"),
                                  ("success_single_step","success_single_step_avg_ms"),("success_D","success_D_avg_ms")):
                    conv[f"m100_{key}_last1000_mean"],conv[f"m100_{key}_last1000_std"],conv[f"m100_{key}_last1000_min"],conv[f"m100_{key}_last1000_max"]=stats(last1000_m,field)
                    conv[f"m100_{key}_last1000_trend_per_ep"]=slope(last1000_m,field)
                    conv[f"m100_{key}_last2000_mean"],conv[f"m100_{key}_last2000_std"],_,_=stats(last2000_m,field)
                conv["m100_ref_reward_last1000_cv"]=(conv["m100_ref_reward_last1000_std"]/conv["m100_ref_reward_last1000_mean"]) if conv.get("m100_ref_reward_last1000_mean") not in (None,0) else None
                conv["m100_sr_last1000_cv"]=(conv["m100_sr_last1000_std"]/conv["m100_sr_last1000_mean"]) if conv.get("m100_sr_last1000_mean") not in (None,0) else None
                conv["m100_success_single_step_last1000_cv"]=(conv["m100_success_single_step_last1000_std"]/conv["m100_success_single_step_last1000_mean"]) if conv.get("m100_success_single_step_last1000_mean") not in (None,0) else None
                conv["m100_sr_ge50_fraction_all"]=float(np.mean([1.0 if r["sr"]>=0.5 else 0.0 for r in m100]))
                conv["m100_sr_ge50_fraction_last1000"]=float(np.mean([1.0 if r["sr"]>=0.5 else 0.0 for r in last1000_m]))
                conv["first_m100_episode_sr_ge50"]=next((int(r["window_end"]) for r in m100 if r["sr"]>=0.5),None)
                conv["last_m100_sr"]=float(m100[-1]["sr"]); conv["last_m100_ref_reward"]=float(m100[-1]["k9_reference_reward_mean"])
                conv["last_m100_success_single_step_ms"]=m100[-1]["success_single_step_avg_ms"]
                conv["last_m100_success_D_ms"]=m100[-1]["success_D_avg_ms"]
                conv["last1000_episode_ref_reward_std"]=float(np.std([float(r.get("k9_reference_reward",0.0)) for r in rows if r["_episode"]>4000]))
                conv["last1000_episode_success_single_step_std"]=float(np.std([r["_L"] for r in rows if r["_episode"]>4000 and r["_success"] and r.get("_L") is not None])) if any(r["_episode"]>4000 and r["_success"] for r in rows) else None
            pr["convergence"]=conv
            pr["first500_vs_last500"]={"sr_delta":(pr["periods"]["last500"]["SR"]-pr["periods"]["first500"]["SR"]) if pr["periods"]["first500"] and pr["periods"]["last500"] else None,
                "success_single_step_delta_ms":((pr["periods"]["last500"]["success_single_step_avg_ms"]-pr["periods"]["first500"]["success_single_step_avg_ms"]) if (pr["periods"]["first500"] and pr["periods"]["last500"] and pr["periods"]["first500"]["success_single_step_avg_ms"] is not None and pr["periods"]["last500"]["success_single_step_avg_ms"] is not None) else None),
                "success_D_delta_ms":((pr["periods"]["last500"]["success_D_avg_ms"]-pr["periods"]["first500"]["success_D_avg_ms"]) if (pr["periods"]["first500"] and pr["periods"]["last500"] and pr["periods"]["first500"]["success_D_avg_ms"] is not None and pr["periods"]["last500"]["success_D_avg_ms"] is not None) else None),
                "failure_steps_delta":((pr["periods"]["last500"]["failure_steps_mean"]-pr["periods"]["first500"]["failure_steps_mean"]) if (pr["periods"]["first500"] and pr["periods"]["last500"] and pr["periods"]["first500"]["failure_steps_mean"] is not None and pr["periods"]["last500"]["failure_steps_mean"] is not None) else None),
                "success_steps_delta":((pr["periods"]["last500"]["success_steps_mean"]-pr["periods"]["first500"]["success_steps_mean"]) if (pr["periods"]["first500"] and pr["periods"]["last500"] and pr["periods"]["first500"]["success_steps_mean"] is not None and pr["periods"]["last500"]["success_steps_mean"] is not None) else None),
                "ref_reward_delta":((pr["periods"]["last500"]["k9_reference_reward_mean"]-pr["periods"]["first500"]["k9_reference_reward_mean"]) if (pr["periods"]["first500"] and pr["periods"]["last500"]) else None)}
            per_run[rid]=pr
            for pname,lo,hi in (("all5000",1,5000),("first500",1,500),("last500",4501,5000),("first1000",1,1000),("last1000",4001,5000)):
                failure_rows.extend(failure_type_rows(rows,cfg,algo,pname,lo,hi))
            for wi,(lo,hi) in enumerate([(1+500*i,500*(i+1)) for i in range(10)],1):
                sub=[r for r in rows if lo<=r["_episode"]<=hi]
                if not sub: continue
                m=agg(sub,cfg)
                rec={"config_name":cfg,"algorithm":ALG_UP[algo],"window_index":wi,"ep_start":lo,"ep_end":hi,"n_episodes":len(sub),
                     "sr":m["SR"],"n_success":m["n_success"],"n_failure":m["n_failure"],
                     "actual_reward_mean":m["actual_reward_mean"],"k9_reference_reward_mean":m["k9_reference_reward_mean"],
                     "full_lagrangian_mean":m["full_lagrangian_mean"],
                     "success_single_step_avg_ms":m["success_single_step_avg_ms"],
                     "success_single_step_pooled_ms":m["success_single_step_pooled_ms"],
                     "success_D_avg_ms":m["success_D_avg_ms"],"d_all_avg_ms":m["d_all_avg_ms"],
                     "success_steps_mean":m["success_steps_mean"],"failure_steps_mean":m["failure_steps_mean"],
                     "failure_D_avg_ms":m["failure_D_avg_ms"],"success_T_mean":m["success_T_mean"],"failure_T_mean":m["failure_T_mean"],
                     "negative_success_training_reward_count":m["negative_success_training_reward_count"],
                     "mean_lambda":m["mean_lambda"],"mean_rho":m["mean_rho"],
                     "max_lambda":m["max_lambda"],"final_lambda":m["final_lambda"],"final_rho":m["final_rho"],
                     "constraint_violation_mean":m["constraint_violation_mean"],
                     "sr_m100_ge50_fraction_rows":m["sr_m100_ge50_fraction_rows"],
                     "max_reward_identity_abs_err":m["max_identity_abs_err"],"buffer_consistency_all":m["buffer_all_consistent"],
                     "failure_reward_max_abs":m["failure_reward_max_abs"],
                     "failure_type_counts_json":json.dumps(dict(sorted(m["_failure_counts"].items())))}
                per500_rows.append(rec)
            for ms in (1000,2000,3000,4000,5000):
                sub=[r for r in rows if r["_episode"]<=ms]; last5=[r for r in rows if max(1,ms-499)<=r["_episode"]<=ms]
                ma=agg(sub,cfg); ml=agg(last5,cfg)
                stage_rows.append({"config_name":cfg,"algorithm":ALG_UP[algo],"stage_episode":ms,
                                   "cumulative_sr":ma["SR"],"cumulative_k9_reference_reward_mean":ma["k9_reference_reward_mean"],
                                   "cumulative_actual_reward_mean":ma["actual_reward_mean"],
                                   "cumulative_success_single_step_avg_ms":ma["success_single_step_avg_ms"],
                                   "cumulative_success_D_avg_ms":ma["success_D_avg_ms"],
                                   "last500_sr":ml["SR"],"last500_k9_reference_reward_mean":ml["k9_reference_reward_mean"],
                                   "last500_actual_reward_mean":ml["actual_reward_mean"],
                                   "last500_success_single_step_avg_ms":ml["success_single_step_avg_ms"],
                                   "last500_success_single_step_pooled_ms":ml["success_single_step_pooled_ms"],
                                   "last500_success_D_avg_ms":ml["success_D_avg_ms"],
                                   "last500_success_steps_mean":ml["success_steps_mean"],
                                   "last500_failure_steps_mean":ml["failure_steps_mean"],
                                   "last500_failure_D_avg_ms":ml["failure_D_avg_ms"],
                                   "last500_mean_lambda":ml["mean_lambda"],"last500_mean_rho":ml["mean_rho"],
                                   "last500_negative_success_reward_count":ml["negative_success_training_reward_count"],
                                   "stage_stats_file_present":(RUNROOT/cfg/f"D_{algo}/stage_stats_ep{ms}.json").exists()})
    # config summary / stability / discrimination
    config_summary={}
    for cfg in CONFIGS:
        cs={"config_name":cfg,"algos":{}}
        for algo in ALGOS:
            pr=per_run[f"{cfg}-{algo}"]; a5=pr["periods"]["all5000"]; l5=pr["periods"]["last500"]; l1=pr["periods"]["last1000"]
            cs["algos"][ALG_UP[algo]]={
                "all_sr":a5["SR"],"all_ref_reward":a5["k9_reference_reward_mean"],"all_actual_reward":a5["actual_reward_mean"],
                "all_success_single_step_avg_ms":a5["success_single_step_avg_ms"],"all_success_single_step_pooled_ms":a5["success_single_step_pooled_ms"],
                "all_success_D_avg_ms":a5["success_D_avg_ms"],"all_success_steps_mean":a5["success_steps_mean"],"all_failure_steps_mean":a5["failure_steps_mean"],
                "last500_sr":l5["SR"],"last500_ref_reward":l5["k9_reference_reward_mean"],"last500_actual_reward":l5["actual_reward_mean"],
                "last500_success_single_step_avg_ms":l5["success_single_step_avg_ms"],"last500_success_single_step_pooled_ms":l5["success_single_step_pooled_ms"],
                "last500_success_D_avg_ms":l5["success_D_avg_ms"],"last500_success_steps_mean":l5["success_steps_mean"],
                "last500_failure_steps_mean":l5["failure_steps_mean"],"last500_failure_D_avg_ms":l5["failure_D_avg_ms"],
                "last1000_sr":l1["SR"],"last1000_ref_reward":l1["k9_reference_reward_mean"],
                "last1000_success_single_step_avg_ms":l1["success_single_step_avg_ms"],"last1000_success_D_avg_ms":l1["success_D_avg_ms"],
                "last1000_negative_success_reward_count":l1["negative_success_training_reward_count"],
                "final_lambda":a5["final_lambda"],"final_rho":a5["final_rho"],
                "convergence":pr["convergence"]}
        # discrimination: M100 last1000 mean/std per algo and between/within separation
        def series_metric(field):
            vals={}
            for algo in ALGOS:
                rows=[r for r in m100_all if r["config_name"]==cfg and r["algorithm"]==ALG_UP[algo] and r["window_end"]>4000]
                v=np.asarray([float(r[field]) for r in rows if r.get(field) is not None],float)
                vals[ALG_UP[algo]]={"mean":float(v.mean()) if len(v) else None,"std":float(v.std(ddof=0)) if len(v) else None,
                                    "min":float(v.min()) if len(v) else None,"max":float(v.max()) if len(v) else None,"n":len(v)}
            means=[v["mean"] for v in vals.values() if v["mean"] is not None]
            stds=[v["std"] for v in vals.values() if v["std"] is not None]
            range_means=float(max(means)-min(means)) if len(means)>=2 else None
            mean_within=float(np.mean(stds)) if stds else None
            pooled=float(np.sqrt(np.mean(np.asarray(stds)**2))) if stds else None
            sep=(range_means/mean_within) if (range_means is not None and mean_within and mean_within>0) else None
            sep_pooled=(range_means/pooled) if (range_means is not None and pooled and pooled>0) else None
            pairs=[]
            names=list(vals.keys())
            for i in range(len(names)):
                for j in range(i+1,len(names)):
                    a=vals[names[i]]; b=vals[names[j]]
                    if a["mean"] is not None and b["mean"] is not None:
                        sd=math.sqrt(0.5*(a["std"]**2+b["std"]**2)) if (a["std"] is not None and b["std"] is not None) else 0.0
                        pairs.append(abs(a["mean"]-b["mean"])/(sd if sd>0 else 1e-12))
            return {"by_algo":vals,"range_of_algo_means":range_means,"mean_within_algo_std":mean_within,
                    "pooled_within_std":pooled,"separation_range_over_within":sep,"separation_range_over_pooled":sep_pooled,
                    "pairwise_mean_abs_sep":float(np.mean(pairs)) if pairs else None,"pairwise_max_abs_sep":float(max(pairs)) if pairs else None,
                    "pairwise_min_abs_sep":float(min(pairs)) if pairs else None}
        cs["discrimination_last1000_m100"]={
            "k9_reference_reward":series_metric("k9_reference_reward_mean"),
            "sr":series_metric("sr"),
            "success_single_step_avg_ms":series_metric("success_single_step_avg_ms"),
            "success_single_step_pooled_ms":series_metric("success_single_step_pooled_ms"),
            "success_D_avg_ms":series_metric("success_D_avg_ms")}
        # stability averages
        def avg_conv(key):
            vs=[cs["algos"][ALG_UP[a]]["convergence"].get(key) for a in ALGOS if cs["algos"][ALG_UP[a]]["convergence"].get(key) is not None]
            return float(np.mean(vs)) if vs else None
        cs["stability_means"]={"m100_ref_reward_last1000_std":avg_conv("m100_ref_reward_last1000_std"),
                               "m100_ref_reward_last1000_cv":avg_conv("m100_ref_reward_last1000_cv"),
                               "m100_sr_last1000_std":avg_conv("m100_sr_last1000_std"),
                               "m100_success_single_step_last1000_std":avg_conv("m100_success_single_step_last1000_std"),
                               "m100_success_single_step_last1000_cv":avg_conv("m100_success_single_step_last1000_cv"),
                               "m100_success_D_last1000_std":avg_conv("m100_success_D_last1000_std")}
        config_summary[cfg]=cs
    # K9-B param events summary per algo + constraint analysis
    param_summary={}; constraint_cmp={}
    for algo in ALGOS:
        rows=histories[("K9-B",algo)]; evs=[]
        ep=RUNROOT/"K9-B"/f"D_{algo}/param_updates.jsonl"
        if ep.exists():
            for ln in ep.read_text().splitlines():
                if ln.strip(): evs.append(json.loads(ln))
        if evs:
            lam=[float(e["lambda_after"]) for e in evs]; rho=[float(e["rho_after"]) for e in evs]
            param_summary[ALG_UP[algo]]={"n_events":len(evs),"lambda_first":float(evs[0]["lambda_before"]),"lambda_last":lam[-1],
                "lambda_min":min(lam),"lambda_max":max(lam),"rho_first":float(evs[0]["rho_before"]),"rho_last":rho[-1],
                "rho_min":min(rho),"rho_max":max(rho),
                "lambda_increase_events":int(sum(1 for i in range(len(evs)) if lam[i]>float(evs[i]["lambda_before"]))),
                "lambda_decrease_events":int(sum(1 for i in range(len(evs)) if lam[i]<float(evs[i]["lambda_before"]))),
                "lambda_hit_zero_events":int(sum(1 for v in lam if v<=0.0)),
                "mean_sr_m100_events":float(np.mean([float(e["sr_m100"]) for e in evs])),
                "first_ep_sr_ge50":next((int(e["episode"]) for e in evs if float(e["sr_m100"])>=0.5),None),
                "last_event_sr_m100":float(evs[-1]["sr_m100"]),
                "events_sr_below_50":int(sum(1 for e in evs if float(e["sr_m100"])<0.5)),
                "negative_success_training_reward_count":int(sum(1 for r in rows if r["_success"] and float(r.get("training_reward",0.0))<0))}
        else: param_summary[ALG_UP[algo]]={}
        pa=per_run[f"K9-A-{algo}"]; pb=per_run[f"K9-B-{algo}"]
        def getm(pr,p,k): return (pr["periods"].get(p) or {}).get(k)
        constraint_cmp[ALG_UP[algo]]={
            "A_last500_sr":getm(pa,"last500","SR"),"B_last500_sr":getm(pb,"last500","SR"),
            "A_last1000_sr":getm(pa,"last1000","SR"),"B_last1000_sr":getm(pb,"last1000","SR"),
            "A_last1000_m100_sr_ge50_fraction":pa["convergence"].get("m100_sr_ge50_fraction_last1000"),
            "B_last1000_m100_sr_ge50_fraction":pb["convergence"].get("m100_sr_ge50_fraction_last1000"),
            "A_last500_success_single_step_avg_ms":getm(pa,"last500","success_single_step_avg_ms"),
            "B_last500_success_single_step_avg_ms":getm(pb,"last500","success_single_step_avg_ms"),
            "A_last500_success_D_avg_ms":getm(pa,"last500","success_D_avg_ms"),"B_last500_success_D_avg_ms":getm(pb,"last500","success_D_avg_ms"),
            "A_last500_ref_reward":getm(pa,"last500","k9_reference_reward_mean"),"B_last500_ref_reward":getm(pb,"last500","k9_reference_reward_mean"),
            "B_last1000_constraint_violation_M100_mean":float(np.mean([max(0.0,0.5-r["sr"]) for r in m100_all if r["config_name"]=="K9-B" and r["algorithm"]==ALG_UP[algo] and r["window_end"]>4000])),
            "B_last1000_constraint_violation_M100_max":float(max([max(0.0,0.5-r["sr"]) for r in m100_all if r["config_name"]=="K9-B" and r["algorithm"]==ALG_UP[algo] and r["window_end"]>4000])),
            "A_stability":config_summary["K9-A"]["algos"][ALG_UP[algo]]["convergence"],
            "B_stability":config_summary["K9-B"]["algos"][ALG_UP[algo]]["convergence"]}
    historical=historical_metrics()
    historical_stability=historical_m100_summary()
    summary={"generated_at":nowstr(),"all_tasks_complete":all_complete,"audit_pass":audit_pass,"run_audit":run_audit,
             "per_run":per_run,"config_summary":config_summary,"k9b_param_summary":param_summary,
             "sr_constraint_comparison":constraint_cmp,"historical_comparison":historical,
             "historical_stability_discrimination":historical_stability,
             "periods_defined":{p:[lo,hi] for p,lo,hi in periods},
             "m100_definition":"trailing 100 consecutive episodes; success single-step latency = equal-weight mean over window successes of per-task L_i=D_i/T_i (primary); pooled sum D/sum T recorded separately; no interpolation/smoothing/outlier deletion",
             "analysis_elapsed_sec":time.time()-t0}
    if args.dry_run:
        print("DRY_RUN_SUMMARY",json.dumps({"all_tasks_complete":all_complete,"audit_pass":audit_pass,
            "runs_pass":{k:v.get("pass") for k,v in run_audit.items()},"n_m100":len(m100_all),"n_per500":len(per500_rows),"n_stage":len(stage_rows)},indent=1))
        return 0
    REP.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True); PLOTS.mkdir(exist_ok=True)
    (DATA/"analysis_summary.json").write_text(json.dumps(summary,indent=2,default=str)+"\n")
    # M100 source data
    m_fields=["config_name","algorithm","window_start","window_end","n_episodes","n_success","n_failure","sr",
              "actual_reward_mean","k9_reference_reward_mean","full_lagrangian_mean",
              "success_single_step_avg_ms","success_single_step_pooled_ms","success_D_avg_ms","d_all_avg_ms",
              "success_steps_mean","failure_steps_mean","failure_D_avg_ms","success_T_mean","failure_T_mean","success_c_mean",
              "constraint_violation_M100","rho_mean","lambda_mean","rho_last","lambda_last","negative_success_reward_count"]
    write_csv(DATA/"K9_M100_SOURCE_DATA.csv",[{k:F(r.get(k)) for k in m_fields} for r in m100_all],m_fields)
    pfields=["config_name","algorithm","window_index","ep_start","ep_end","n_episodes","sr","n_success","n_failure",
             "actual_reward_mean","k9_reference_reward_mean","full_lagrangian_mean","success_single_step_avg_ms",
             "success_single_step_pooled_ms","success_D_avg_ms","d_all_avg_ms","success_steps_mean","failure_steps_mean",
             "failure_D_avg_ms","success_T_mean","failure_T_mean","negative_success_training_reward_count",
             "mean_lambda","mean_rho","max_lambda","final_lambda","final_rho","constraint_violation_mean",
             "sr_m100_ge50_fraction_rows","max_reward_identity_abs_err","buffer_consistency_all","failure_reward_max_abs",
             "failure_type_counts_json"]
    write_csv(REP/"K9_TRAINING_STATISTICS.csv",[{k:F(r.get(k)) for k in pfields} for r in per500_rows],pfields)
    sfields=list(stage_rows[0].keys()) if stage_rows else []
    write_csv(DATA/"K9_STAGE_1000_EPISODE_STATS.csv",[{k:F(v) for k,v in r.items()} for r in stage_rows],sfields)
    write_csv(REP/"K9_FAILURE_TYPE_ANALYSIS.csv",[{k:F(v) for k,v in r.items()} for r in failure_rows],list(failure_rows[0].keys()) if failure_rows else [])
    write_csv(REP/"K9_LATENCY_DECOMPOSITION.csv",[{k:F(v) for k,v in r.items()} for r in decomp_rows],list(decomp_rows[0].keys()) if decomp_rows else [])
    write_csv(DATA/"K9_REWARD_DECOMPOSITION.csv",[{k:F(v) for k,v in r.items()} for r in reward_decomp_rows],list(reward_decomp_rows[0].keys()) if reward_decomp_rows else [])
    hfields=["experiment","algorithm","period","n","sr","success_single_step_avg_ms","success_single_step_pooled_ms",
             "success_D_avg_ms","success_steps_mean","failure_steps_mean","failure_D_avg_ms","k9_reference_reward_mean","success_T_mean","note"]
    hrows=[r for r in historical.values() if "experiment" in r]
    write_csv(REP/"K9_HISTORICAL_COMPARISON.csv",[{k:F(r.get(k)) for k in hfields} for r in hrows],hfields)
    # final audit report
    total_eps=sum(v.get("n",0) for v in run_audit.values())
    lines=["# K9 奖励正确性审计（最终）","",f"生成时间：{nowstr()}。","",
           f"总体：{total_eps}/30000 Episode 审计；all_tasks_complete={all_complete}；audit_pass={audit_pass}。","",
           "## 1. 逐局奖励恒等、步和、失败零、终止一次、参数与 Buffer 审计","",
           "| 配置 | 算法 | 局数 | SR | 最大奖励恒等误差 | 最大步和误差 | 最大完整拉格朗日误差 | 参考奖励最大误差 | 失败奖励最大绝对值 | 失败非零数 | 负成功奖励数 | bad terminal | bad T/c/latency | Buffer不一致 | K9-B参数审计 | 审计 |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    for cfg in CONFIGS:
        for algo in ALGOS:
            ra=run_audit[f"{cfg}-{algo}"]; pa=ra.get("params_audit",{})
            lines.append(f"| {cfg} | {ALG_UP[algo]} | {ra.get('n')} | {ra.get('sr_all',0)*100:.2f}% | {ra.get('max_abs_reward_identity_err_recomputed',0):.3e} | {ra.get('max_abs_step_sum_identity_err',0):.3e} | {ra.get('max_abs_full_lagrangian_err',0):.3e} | {ra.get('max_abs_reference_err',0):.3e} | {ra.get('failure_reward_max_abs',0):.3e} | {ra.get('failure_reward_nonzero_count')} | {ra.get('negative_success_training_reward_count')} | {ra.get('bad_terminal_rows')} | {ra.get('bad_T_rows')}/{ra.get('bad_c_rows')}/{ra.get('bad_latency_rows')} | {ra.get('bad_buffer_rows')} | {'PASS events='+str(pa.get('events')) if pa.get('pass') else 'FAIL '+str(pa.get('fail_reasons'))} | {'PASS' if ra.get('pass') else 'FAIL'} |")
    lines+=["","## 2. Checkpoint / Replay 审计","",
            "| 配置 | 算法 | last.pt存在(字节) | episode | k9/config/算法/权重匹配 | Buffer行数 | Replay审计 | 审计 |",
            "|---|---|---|---:|---|---:|---|---|"]
    for cfg in CONFIGS:
        for algo in ALGOS:
            ra=run_audit[f"{cfg}-{algo}"]; ck=ra.get("ckpt_audit",{})
            lines.append(f"| {cfg} | {ALG_UP[algo]} | {ck.get('exists')} ({ck.get('size_bytes')}) | {ck.get('episode')} | {ck.get('k9')}/{ck.get('config_match')}/{ck.get('algorithm_match')}/{ck.get('weights_match')} | {ck.get('buffer_rows')} | {ck.get('buffer_audit',{}).get('pass')} | {'PASS' if ck.get('pass') else 'FAIL'} |")
    lines+=["","## 3. K9-B 动态参数更新审计","",
            "| 算法 | 事件数 | 最终ρ | 最终λ | 参数值错误数 | 每100局块参数不一致行数 | 审计 |",
            "|---|---:|---:|---:|---:|---:|---|"]
    for algo in ALGOS:
        pa=run_audit[f"K9-B-{algo}"].get("params_audit",{})
        lines.append(f"| {ALG_UP[algo]} | {pa.get('events')} | {F(pa.get('final_rho'))} | {F(pa.get('final_lambda'))} | {pa.get('bad_values')} | {pa.get('block_bad')} | {'PASS' if pa.get('pass') else 'FAIL'} |")
    lines+=["","## 4. 结论与口径检查","",
            f"- 逐局字段完整：{all(not v for v in (run_audit[f'{c}-{a}'].get('required_fields_missing') or {} for c in CONFIGS for a in ALGOS))}；奖励恒等/步和/终止一次/失败训练奖励严格0/Buffer一致/K9-B参数更新规则/Replay动态重算 审计：{'PASS' if audit_pass else 'FAIL'}。",
            "- K9-A：R_i=S_i(1−0.7c_i)，失败0；K9-B：剥离训练奖励R_i=S_i(ρ+λ−c_i)，完整拉格朗日=S_i(ρ−c_i)+λ(S_i−0.5) 单独记录；所有失败任务训练奖励严格0（K9-B失败完整拉格朗日=-0.5λ仅记录）。",
            "- K9-B 成功训练奖励可为负（上表负成功奖励数列出）；未忽略/删除该现象，分析报告将结合λ、SR与约束违反程度评估。",
            "- T_i=有效MEC服务次数（env.completed_inference_count），T=0 时 c=0 无除零，无可用MEC不构造虚假服务；159维状态空间未扩充。",
            "- 历史SR通道仅作状态，未作为时延归一化分母；统一评价参考 R_ref=S(1−0.7c) 与K9-B训练奖励分离。"]
    (REP/"K9_REWARD_CORRECTNESS_AUDIT.md").write_text("\n".join(lines)+"\n")
    print(f"K9_ANALYSIS_DONE audit_pass={audit_pass} m100={len(m100_all)} per500={len(per500_rows)} stage={len(stage_rows)} elapsed={time.time()-t0:.1f}s",flush=True)
    return 0 if (audit_pass or not args.require_complete) else 3
if __name__=="__main__":
    raise SystemExit(main())
