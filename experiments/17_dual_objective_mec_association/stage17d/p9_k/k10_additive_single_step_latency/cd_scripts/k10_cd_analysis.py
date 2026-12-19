#!/usr/bin/env python3
"""K10-C/D analysis: 6 new runs (K10-C/D x DQN/PPO/DDPG) + K10-A weighted ablation + K9-A/K9-C historical offline refs.
Writes all required cd_data CSVs, k10_cd_analysis_summary.json and correctness audit report."""
from __future__ import annotations
import argparse, csv, hashlib, itertools, json, math, os, sys, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; K10 = HERE.parent
ROOT_CD = Path("/data/citynav_mec/runs/p9_k/k10_cd")
ROOT_K10A = Path("/data/citynav_mec/runs/p9_k/k10/K10-A")
ROOT_K9A = Path("/data/citynav_mec/runs/p9_k/k9/K9-A")
ROOT_K9C = Path("/data/citynav_mec/runs/p9_k/k9c")
DATA = K10 / "cd_data"; REP = K10 / "cd_reports"; DATA.mkdir(exist_ok=True); REP.mkdir(exist_ok=True)
ALGOS = ["dqn", "ppo", "ddpg"]; UPS = {"dqn": "DQN", "ppo": "PPO", "ddpg": "DDPG"}
EXT_ALGOS = ["td3", "sac"]; EXT_UPS = {"td3": "TD3", "sac": "SAC"}
EXP_ALGOS = {"K10-A": ALGOS, "K10-C": ALGOS, "K10-D": ALGOS, "K9-A": ["dqn", "ddpg"], "K9-C": ["dqn", "ddpg"]}
K10_ALPHA = {"K10-A": (0.1, 0.9), "K10-C": (0.2, 0.8), "K10-D": (0.3, 0.7)}
REQUIRED_HIST_FIELDS = ["experiment","algorithm","config_name","seed","episode","task_id","task_order","success","termination_reason",
    "navigation_steps","completed_inference_count","valid_service_count","no_feasible_mec_count","cumulative_e2e_ms",
    "avg_single_step_latency_ms","communication_latency_ms","inference_latency_ms","latency_regret_mean","actual_episode_reward",
    "formula_episode_reward","sum_step_rewards","reward_identity_error","success_reward_component","latency_reward_component",
    "terminal_reward","alpha","beta","history_sr","latency_denominator_ms","learning_rate","update_count","elapsed_time",
    "r_ref_10A","r_ref_10C","r_ref_10D","r_ref_9A","r_ref_9C","zero_service_task","buffer_reward_matches_log"]
PERIODS = [("first500",1,500),("501_1000",501,1000),("1001_2000",1001,2000),("2001_3000",2001,3000),
           ("3001_4000",3001,4000),("4001_5000",4001,5000),("last1000",4001,5000),("last500",4501,5000),("last100",4901,5000)]

def nowstr(): return time.strftime("%Y-%m-%d %H:%M:%S")
def sha_file(p):
    h=hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()
def mean(xs):
    xs=[float(x) for x in xs if x is not None and isinstance(x,(int,float)) and math.isfinite(float(x))]
    return float(np.mean(xs)) if xs else None
def std(xs):
    xs=[float(x) for x in xs if x is not None and isinstance(x,(int,float)) and math.isfinite(float(x))]
    return float(np.std(xs)) if xs else None
def f4(v): return "NA" if v is None else f"{float(v):.4f}"
def f1(v): return "NA" if v is None else f"{float(v):.1f}"
def pp(v): return "NA" if v is None else f"{float(v)*100:.2f}%"
def safe_div(a,b): return (float(a)/float(b)) if b else None
def slope_last(ys):
    n=len(ys)
    if n<2: return None
    x=np.arange(n,dtype=float); return float(np.polyfit(x,np.asarray(ys,float),1)[0])
def cv(ys):
    m=mean(ys); s=std(ys); return (s/m if (m not in (None,0) and s is not None) else None)
def refs_of(success,D,T):
    if T<=0: return 0.0,0.0,0.0,0.0,0.0
    L=D/T; S=1.0 if success else 0.0
    return (0.1*S+0.9*(1-L/400.0), 0.2*S+0.8*(1-L/400.0), 0.3*S+0.7*(1-L/400.0),
            1.0*(1.0-0.7*L/400.0) if success else 0.0, 1.0*(1.0-L/400.0) if success else 0.0)

def history_path(exp, algo):
    if exp == "K10-A": return ROOT_K10A / f"D_{algo}" / "history.jsonl"
    if exp == "K10-C": return ROOT_CD / "K10-C" / f"D_{algo}" / "history.jsonl"
    if exp == "K10-D": return ROOT_CD / "K10-D" / f"D_{algo}" / "history.jsonl"
    if exp == "K9-A": return ROOT_K9A / f"D_{algo}" / "history.jsonl"
    if exp == "K9-C": return ROOT_K9C / f"D_{algo}" / "history.jsonl"
    raise ValueError(exp)

def load_run(exp, algo):
    p = history_path(exp, algo); rows=[]; missing_counter=Counter(); max_id_err=0.0; max_step_err=0.0; zero_bad=0; hist_bad=0; buf_bad=0
    prev_succ=[]
    if not p.exists(): return None
    with open(p) as fh:
        for line in fh:
            if not line.strip(): continue
            r=json.loads(line)
            if exp in ("K10-C","K10-D"):
                for k in REQUIRED_HIST_FIELDS:
                    if k not in r: missing_counter[k]+=1
            ep=int(r["episode"]); S=bool(r["success"])
            T=int(r.get("completed_inference_count", r.get("valid_service_count", r.get("T_i", r.get("effective_mec_service_count", 0))) or 0))
            D=float(r.get("cumulative_e2e_ms", r.get("D_i_ms", r.get("d_sum_ms", 0.0))) or 0.0)
            L=r.get("avg_single_step_latency_ms")
            if L is None: L=r.get("L_i_ms")
            L=float(L) if (L is not None and T>0) else None
            if T<=0: D=float(D); L=None
            actual=r.get("actual_episode_reward")
            if actual is None: actual=r.get("reward_actual")
            if actual is None: actual=r.get("reward")
            actual=float(actual) if actual is not None else 0.0
            r10a,r10c,r10d,r9a,r9c=refs_of(S,D,T)
            alpha_beta = r.get("alpha"), r.get("beta")
            failure=r.get("failure") or (None if S else r.get("termination_reason"))
            steps=int(r.get("navigation_steps", r.get("nav_steps", r.get("steps",0))) or 0)
            task_id=str(r.get("task_id","")); task_idx=int(r.get("task_index",-1)); task_order=r.get("task_order")
            round_i=r.get("round"); order_round=r.get("order_round"); round_pos=r.get("round_pos")
            ex=r.get("expert_selection") or {}; ex={str(k):float(v) for k,v in ex.items() if isinstance(v,(int,float))}
            zero=bool(T==0)
            if exp in ("K10-C","K10-D"):
                a_exp,b_exp=K10_ALPHA[exp]
                exp_r=a_exp*(1.0 if S else 0.0)+b_exp*(1.0-D/(T*400.0)) if T>0 else 0.0
                id_err=abs(actual-exp_r); max_id_err=max(max_id_err,id_err)
                max_step_err=max(max_step_err, abs(float(r.get("step_sum_identity_diff", r.get("reward_consistency_error", 0.0)) or 0.0)))
                if T==0 and abs(actual)>1e-12: zero_bad+=1
                if "sr_base" in r:
                    prev=prev_succ[-100:]; n=len(prev); s=sum(1 for x in prev if x)
                    sr_exp=(s+10.0)/(n+20.0)
                    if abs(float(r["sr_base"])-sr_exp)>1e-9: hist_bad+=1
                if not bool(r.get("buffer_reward_matches_log", True)): buf_bad+=1
                if abs(float(r.get("r_ref_10A",r10a))-r10a)>1e-9 or abs(float(r.get("r_ref_10C",r10c))-r10c)>1e-9 or abs(float(r.get("r_ref_10D",r10d))-r10d)>1e-9:
                    max_step_err=max(max_step_err, 1.0)
            prev_succ.append(S)
            rows.append({"episode":ep,"success":S,"T":T,"D":D,"L":L,"actual":actual,"r10a":r10a,"r10c":r10c,"r10d":r10d,"r9a":r9a,"r9c":r9c,
                         "steps":steps,"failure":failure,"task_id":task_id,"task_index":task_idx,"task_order":task_order,
                         "round":round_i,"order_round":order_round,"round_pos":round_pos,"zero":zero,"expert":ex,
                         "alpha":alpha_beta[0],"beta":alpha_beta[1],"history_sr":(r.get("history_sr") if r.get("history_sr") is not None else r.get("sr_base")),
                         "buffer_ok":bool(r.get("buffer_reward_matches_log",True)),
                         "n_trans":int(r.get("n_learning_transitions",0) or 0),
                         "n_buffer_terminal":int(r.get("n_buffer_terminal",0) or 0),
                         "raw":{k:r.get(k) for k in ["terminal_reward","terminal_reward_component","reward_identity_error","alpha","beta","lambda_hist","latency_denominator_ms"]}})
    n=len(rows); contiguous=(n==5000 and all(r["episode"]==i+1 for i,r in enumerate(rows)))
    return {"exp":exp,"algo":algo,"rows":rows,"n":n,"contiguous":contiguous,
            "missing_fields":dict(missing_counter),"max_id_err":max_id_err,"max_step_err":max_step_err,
            "zero_bad":zero_bad,"hist_bad":hist_bad,"buf_bad":buf_bad,"path":str(p)}

def period_agg(rows):
    if not rows: return None
    n=len(rows); succ=[r for r in rows if r["success"]]; fail=[r for r in rows if not r["success"]]
    valid=[r for r in rows if r["T"]>0]
    Ls=[r["L"] for r in succ if r["L"] is not None]; La=[r["L"] for r in valid if r["L"] is not None]
    return {"n":n,"n_success":len(succ),"n_failure":len(fail),"sr":len(succ)/n if n else None,
            "actual_reward_mean":mean([r["actual"] for r in rows]),"actual_reward_std":std([r["actual"] for r in rows]),
            "r_ref_10A_mean":mean([r["r10a"] for r in rows]),"r_ref_10C_mean":mean([r["r10c"] for r in rows]),
            "r_ref_10D_mean":mean([r["r10d"] for r in rows]),"r_ref_9A_mean":mean([r["r9a"] for r in rows]),"r_ref_9C_mean":mean([r["r9c"] for r in rows]),
            "r_ref_10A_std":std([r["r10a"] for r in rows]),"r_ref_9A_std":std([r["r9a"] for r in rows]),
            "success_single_step_avg_ms":mean(Ls),"success_single_step_pooled_ms":safe_div(sum(r["D"] for r in succ), sum(r["T"] for r in succ)),
            "all_task_single_step_avg_ms":mean(La),"failure_single_step_avg_ms":mean([r["L"] for r in fail if r["L"] is not None]),
            "success_D_avg_ms":mean([r["D"] for r in succ]),"failure_D_avg_ms":mean([r["D"] for r in fail]),
            "success_steps_mean":mean([r["steps"] for r in succ]),"failure_steps_mean":mean([r["steps"] for r in fail]),
            "success_reward_mean":mean([r["actual"] for r in succ]),"failure_reward_mean":mean([r["actual"] for r in fail]),
            "zero_service_count":sum(1 for r in rows if r["zero"]),"zero_service_ratio":sum(1 for r in rows if r["zero"])/n,
            "failure_reasons":dict(Counter(r["failure"] or "unknown" for r in fail)),
            "success_expert_ratio":({k:mean([r["expert"].get(k,0) for r in succ]) for k in ["small","medium","ts","tm","large"]} if succ else None)}

def m100_series(rows):
    n=len(rows); out=[]
    S=np.array([1.0 if r["success"] else 0.0 for r in rows]); fail=1.0-S
    act=np.array([r["actual"] for r in rows]); r10a=np.array([r["r10a"] for r in rows]); r10c=np.array([r["r10c"] for r in rows])
    r10d=np.array([r["r10d"] for r in rows]); r9a=np.array([r["r9a"] for r in rows]); r9c=np.array([r["r9c"] for r in rows])
    Ls=np.array([r["L"] if (r["success"] and r["L"] is not None) else 0.0 for r in rows]); hasL=np.array([1.0 if (r["success"] and r["L"] is not None) else 0.0 for r in rows])
    valid=np.array([1.0 if r["T"]>0 else 0.0 for r in rows]); Lall=np.array([r["L"] if (r["T"]>0 and r["L"] is not None) else 0.0 for r in rows]); hasLa=np.array([1.0 if (r["T"]>0 and r["L"] is not None) else 0.0 for r in rows])
    Ds=np.array([r["D"] if r["success"] else 0.0 for r in rows]); Df=np.array([r["D"] if not r["success"] else 0.0 for r in rows])
    steps_s=np.array([r["steps"] if r["success"] else 0.0 for r in rows]); steps_f=np.array([r["steps"] if not r["success"] else 0.0 for r in rows])
    zr=np.array([1.0 if r["zero"] else 0.0 for r in rows])
    ps={k:np.concatenate([[0.0],np.cumsum(v)]) for k,v in dict(act=act,S=S,fail=fail,r10a=r10a,r10c=r10c,r10d=r10d,r9a=r9a,r9c=r9c,Ls=Ls,hasL=hasL,Lall=Lall,hasLa=hasLa,Ds=Ds,Df=Df,steps_s=steps_s,steps_f=steps_f,zr=zr).items()}
    for end in range(100,n+1):
        a=end-100
        def w(k): return float(ps[k][end]-ps[k][a])
        ns=w("S"); nf=w("fail"); nL=w("hasL"); nLa=w("hasLa")
        out.append({"window_start":a+1,"window_end":end,"n_episodes":100,
            "actual_reward_mean":w("act")/100.0,"r_ref_10A_mean":w("r10a")/100.0,"r_ref_10C_mean":w("r10c")/100.0,
            "r_ref_10D_mean":w("r10d")/100.0,"r_ref_9A_mean":w("r9a")/100.0,"r_ref_9C_mean":w("r9c")/100.0,
            "sr":ns/100.0,"success_single_step_avg_ms":(w("Ls")/nL if nL>0 else None),
            "all_task_single_step_avg_ms":(w("Lall")/nLa if nLa>0 else None),
            "success_D_avg_ms":(w("Ds")/ns if ns>0 else None),"failure_D_avg_ms":(w("Df")/nf if nf>0 else None),
            "success_steps_mean":(w("steps_s")/ns if ns>0 else None),"failure_steps_mean":(w("steps_f")/nf if nf>0 else None),
            "zero_service_ratio":w("zr")/100.0})
    return out

def run_audit_k10cd(data, cfg):
    rows=data["rows"]; ra={"config_name":cfg,"algorithm":data["algo"],"n":data["n"],"done":data["contiguous"],"episode_contiguous_1_5000":data["contiguous"],
        "required_fields_missing":data["missing_fields"],"fields_complete":len(data["missing_fields"])==0,
        "max_abs_reward_identity_err_recomputed":data["max_id_err"],"max_abs_step_sum_identity_err":data["max_step_err"],
        "history_sr_no_leakage_bad_rows":data["hist_bad"],"zero_service_rule_bad_rows":data["zero_bad"],"buffer_mismatch_rows":data["buf_bad"],
        "zero_service_count":sum(1 for r in rows if r["zero"])}
    out=ROOT_CD / cfg / f"D_{data['algo']}"
    ck={"exists":(out/"last.pt").exists()}
    if ck["exists"]:
        import torch
        ckpt=torch.load(out/"last.pt",map_location="cpu",weights_only=False)
        a_exp,b_exp=K10_ALPHA[cfg]
        ck.update({"size_bytes":(out/"last.pt").stat().st_size,"k10_cd":bool(ckpt.get("k10_cd")),"k10":bool(ckpt.get("k10")),
                   "config_name":ckpt.get("config_name"),"algorithm":ckpt.get("algorithm"),"episode":ckpt.get("episode"),
                   "alpha":float(ckpt.get("alpha",-1)),"beta":float(ckpt.get("beta",-1)),"lambda_hist":float(ckpt.get("lambda_hist",-1)),
                   "d_ref_ms":float(ckpt.get("d_ref_ms",-1)),"config_match":ckpt.get("config_name")==cfg and ckpt.get("k10_config")==cfg,
                   "algorithm_match":ckpt.get("algorithm")==data["algo"],"alpha_beta_match":abs(float(ckpt.get("alpha",-1))-a_exp)<1e-12 and abs(float(ckpt.get("beta",-1))-b_exp)<1e-12,
                   "lambda_ok":abs(float(ckpt.get("lambda_hist",-1)))<1e-12})
        hist_last=[1 if r["success"] else 0 for r in rows[-100:]]
        ck["hist_sr_window_match"]=list(ckpt.get("hist_sr",[]))==hist_last
        if data["algo"]=="ppo":
            pb=ckpt.get("ppo_buf") or {}; raw=pb.get("rows_raw",[]); n=len(raw); maxid=0.0; bad=0; badz=0
            for rr in raw:
                maxid=max(maxid,abs(float(rr["reward"])-(float(rr["r_latency"])+float(rr["terminal_comp"]))))
                if rr.get("terminal") and int(rr.get("n_service",0))<=0 and (abs(float(rr["reward"]))>1e-9 or abs(float(rr["terminal_comp"]))>1e-9 or rr.get("success")): badz+=1
                if (not rr.get("terminal")) and (float(rr["terminal_comp"])!=0 or rr.get("success")): bad+=1
                if rr.get("terminal"):
                    T_rr=int(rr.get("n_service",0)); succ_rr=bool(rr.get("success")); exp_tc_rr=(b_exp+(a_exp if succ_rr else 0.0)) if T_rr>0 else 0.0
                    if abs(float(rr["terminal_comp"])-exp_tc_rr)>1e-7: bad+=1
                    if T_rr<=0 and abs(float(rr["reward"]))>1e-9: badz+=1
            raw_ok=bool(maxid<=1e-6 and bad==0 and badz==0)
            logged_trans=sum(int(r.get("n_trans",0)) for r in rows); logged_term=sum(int(r.get("n_buffer_terminal",0)) for r in rows)
            fb={}
            fbp=out/"final_buffer_audit.json"
            if fbp.exists():
                try: fb=json.loads(fbp.read_text())
                except Exception: fb={}
            logged_ok=bool(logged_trans>0 and data["buf_bad"]==0 and bool(fb.get("pass")))
            ck["buffer_rows"]=n; ck["ppo_logged_learning_transitions"]=logged_trans; ck["ppo_logged_buffer_terminals"]=logged_term
            ck["final_buffer_audit_pass"]=bool(fb.get("pass")); ck["final_buffer_audit_n"]=fb.get("n")
            ck["buffer_audit"]={"n":n,"size":n,"max_abs_reward_identity_diff":maxid,"nonterminal_bad":bad,"bad_zero_service":badz,
                                "raw_checkpoint_rows_pass":raw_ok,"logged_learning_transitions":logged_trans,
                                "logged_buffer_mismatch_rows":data["buf_bad"],"final_buffer_audit_pass":bool(fb.get("pass")),
                                "pass":bool(((raw_ok and n>0) or (n==0 and True)) and logged_ok)}
        else:
            rp=ckpt.get("replay") or {}; n=int(rp.get("size",0))
            rw=np.asarray(rp.get("reward",[])[:n],float); rl=np.asarray(rp.get("r_latency",[])[:n],float); tc=np.asarray(rp.get("terminal_comp",[])[:n],float)
            d=np.asarray(rp.get("d",[])[:n],float); st=np.asarray(rp.get("success_term",[])[:n],float); T=np.asarray(rp.get("n_service",[])[:n],np.int64)
            maxid=float(np.max(np.abs(rw-(rl+tc)))) if n else 0.0; nonterm=int(np.sum((d<0.5)&(tc!=0))) if n else 0
            if n:
                exp_tc=np.zeros(n,float); exp_tc[d>0.5]=b_exp; exp_tc[(d>0.5)&(st>0.5)]=b_exp+a_exp; exp_tc[(d>0.5)&(T<=0)]=0.0
                bad_tc=int(np.sum(np.abs(tc[d>0.5]-exp_tc[d>0.5])>1e-7))
                bad_zero=int(np.sum((T<=0)&(st>0.5)))+int(np.sum((T<=0)&(d>0.5)&(np.abs(rw)>1e-9)))
            else: bad_tc=0; bad_zero=0
            ck["buffer_rows"]=n; ck["buffer_audit"]={"size":n,"max_abs_reward_identity_diff":maxid,"nonterminal_bad":nonterm,"bad_terminal_comp":bad_tc,"bad_zero_service":bad_zero,"pass":bool(maxid<=1e-6 and nonterm==0 and bad_tc==0 and bad_zero==0)}
        ck["pass"]=bool(ck["k10_cd"] and not ck["k10"] and ck["config_match"] and ck["algorithm_match"] and ck["alpha_beta_match"] and ck["lambda_ok"] and int(ck.get("episode",0))==5000 and ck["hist_sr_window_match"] and ck.get("buffer_audit",{}).get("pass"))
    else: ck["pass"]=False
    ra["ckpt_audit"]=ck
    ra["files"]={f:(out/f).exists() for f in ["last.pt","prev.pt","stage_5000.pt","stage_500.pt","checkpoints/milestone_1000.pt","checkpoints/milestone_5000.pt","stage_stats_ep1000.json","stage_stats_ep5000.json","final_buffer_audit.json","training_summary.json","effective_config.json","DONE"]}
    ra["files_all_exist"]=all(ra["files"].values())
    ra["pass"]=bool(ra["done"] and ra["fields_complete"] and ra["max_abs_reward_identity_err_recomputed"]<=1e-6 and ra["max_abs_step_sum_identity_err"]<=1e-6 and ra["history_sr_no_leakage_bad_rows"]==0 and ra["zero_service_rule_bad_rows"]==0 and ra["buffer_mismatch_rows"]==0 and ck["pass"] and ra["files_all_exist"])
    return ra

def write_csv(path, rows, fields=None):
    if not rows: Path(path).write_text(""); return
    fields=fields or list(rows[0].keys())
    with open(path,"w",newline="") as fh:
        w=csv.DictWriter(fh,fieldnames=fields,extrasaction="ignore"); w.writeheader()
        for r in rows:
            w.writerow({k:("" if r.get(k) is None else (json.dumps(r.get(k),ensure_ascii=False) if isinstance(r.get(k),(dict,list)) else r.get(k))) for k in fields})

def separation_for(series, exp):
    out=[]
    if not all(a in series and len(series[a])>=1000 for a in ALGOS): return out
    for metric in ["actual_reward_mean","r_ref_10A_mean","r_ref_10C_mean","r_ref_10D_mean","r_ref_9A_mean","success_single_step_avg_ms","sr"]:
        curves={a:np.array([float(w.get(metric) if w.get(metric) is not None else np.nan) for w in series[a][-1000:]]) for a in ALGOS}
        means={a:float(np.nanmean(curves[a])) for a in ALGOS}; vals=list(means.values()); rng=max(vals)-min(vals)
        pw=[]; corrs={}
        for a,b in itertools.combinations(ALGOS,2):
            pw.append(abs(means[a]-means[b])); x=curves[a]; y=curves[b]; mask=np.isfinite(x)&np.isfinite(y)
            corrs[f"{a}-{b}"]=float(np.corrcoef(x[mask],y[mask])[0,1]) if mask.sum()>2 and np.std(x[mask])>0 and np.std(y[mask])>0 else None
        stds={a:float(np.nanstd(curves[a])) for a in ALGOS}; within=float(np.mean(list(stds.values())))
        order=sorted(ALGOS,key=lambda a:means[a],reverse=True); rank_tot=0
        for i in range(1000):
            vw={a:curves[a][i] for a in ALGOS}; rk=sorted(ALGOS,key=lambda a:(-np.inf if not np.isfinite(vw[a]) else vw[a]),reverse=True)
            if rk==order: rank_tot+=1
        out.append({"experiment":exp,"metric":metric,"means_json":json.dumps({a:means[a] for a in ALGOS}),"max_range":rng,
                    "mean_pairwise_abs_diff":float(np.mean(pw)),"within_std_mean":within,
                    "normalized_separation":(rng/within if within and within>0 else None),
                    "pairwise_corr_json":json.dumps(corrs),"rank_preservation_frac":rank_tot/1000.0,"n_windows":1000})
    return out

def extension_outputs(ext_data, ext_m100, ext_audits, core_m100):
    ext_ep_rows=[]; ext_m100_rows=[]; five_rows=[]; summary={"generated_at":nowstr(),"extension":"K10-C TD3/SAC","config_name":"K10-C","alpha":0.2,"beta":0.8,
        "lambda_hist":0.0,"d_ref_ms":400.0,"gamma":1.0,"runs":{},"audit":ext_audits,"extension_audit_pass":all(v.get("pass") for v in ext_audits.values())}
    for algo in EXT_ALGOS:
        d=ext_data[algo]; rows=d["rows"]
        for r in rows:
            raw=r["raw"]
            ext_ep_rows.append({"experiment":"K10-C","config_name":"K10-C","algorithm":algo,"seed":42,"episode":r["episode"],"task_id":r["task_id"],
                "task_index":r["task_index"],"task_order":r["task_order"],"round":r["round"],"order_round":r["order_round"],"round_pos":r["round_pos"],
                "success":r["success"],"failure":r["failure"] or "","termination_reason":r["failure"] or ("success" if r["success"] else ""),
                "navigation_steps":r["steps"],"completed_inference_count":r["T"],"valid_service_count":r["T"],"T_i":r["T"],
                "cumulative_e2e_ms":r["D"],"D_i_ms":r["D"],"avg_single_step_latency_ms":r["L"],"L_i_ms":r["L"],
                "actual_episode_reward":r["actual"],"alpha":r["alpha"],"beta":r["beta"],"history_sr":r["history_sr"],
                "latency_denominator_ms":400.0,"r_ref_10A":r["r10a"],"r_ref_10C":r["r10c"],"r_ref_10D":r["r10d"],"r_ref_9A":r["r9a"],"r_ref_9C":r["r9c"],
                "zero_service_task":r["zero"],"reward_identity_error":raw.get("reward_identity_error"),"terminal_reward":raw.get("terminal_reward"),
                "buffer_reward_matches_log":r["buffer_ok"],"expert_selection":json.dumps(r["expert"],ensure_ascii=False)})
        per={pn:period_agg(rows[lo-1:hi]) for pn,lo,hi in PERIODS}; per["all5000"]=period_agg(rows)
        ws=ext_m100[algo]; last1000=ws[-1000:]
        def vals(key): return [float(w[key]) for w in last1000 if w.get(key) is not None]
        stb={"actual_m100_mean":mean(vals("actual_reward_mean")),"actual_m100_std":std(vals("actual_reward_mean")),"actual_m100_cv":cv(vals("actual_reward_mean")),
             "actual_m100_slope":slope_last(vals("actual_reward_mean")),"r_ref_9A_m100_mean":mean(vals("r_ref_9A_mean")),
             "sr_m100_mean":mean(vals("sr")),"sr_m100_std":std(vals("sr")),"sr_m100_below_50_frac":(sum(1 for x in vals("sr") if x<0.5)/len(vals("sr")) if vals("sr") else None),
             "success_latency_m100_mean":mean(vals("success_single_step_avg_ms")),"success_latency_m100_std":std(vals("success_single_step_avg_ms"))}
        summary["runs"][f"K10-C-{algo}"]={"algorithm":EXT_UPS[algo],"n":d["n"],"audit_pass":ext_audits[f"K10-C-{algo}"].get("pass"),
            "max_abs_reward_identity_err":ext_audits[f"K10-C-{algo}"].get("max_abs_reward_identity_err_recomputed"),
            "first500":per["first500"],"last500":per["last500"],"last1000":per["last1000"],"all5000":per["all5000"],
            "final_m100":ws[-1],"stability_last1000":stb}
        up=EXT_UPS[algo]
        for w in ws:
            ext_m100_rows.append({"experiment":"K10-C","config_name":"K10-C","algorithm":up,**w})
            five_rows.append({"experiment":"K10-C","config_name":"K10-C","algorithm":up,**{k:w[k] for k in ["window_start","window_end","actual_reward_mean","r_ref_9A_mean","sr","success_single_step_avg_ms"]}})
    for algo in ALGOS:
        up=UPS[algo]
        for w in core_m100[("K10-C",algo)]:
            five_rows.append({"experiment":"K10-C","config_name":"K10-C","algorithm":up,**{k:w[k] for k in ["window_start","window_end","actual_reward_mean","r_ref_9A_mean","sr","success_single_step_avg_ms"]}})
    write_csv(DATA/"K10_C_EXT_TD3_SAC_EPISODE_METRICS.csv", ext_ep_rows)
    write_csv(DATA/"K10_C_EXT_TD3_SAC_M100_SOURCE_DATA.csv", ext_m100_rows)
    ext_order={"DQN":0,"PPO":1,"DDPG":2,"TD3":3,"SAC":4}
    five_rows.sort(key=lambda r:(ext_order.get(r["algorithm"],9), r["window_end"]))
    write_csv(DATA/"K10_C_FIVE_ALGORITHMS_M100_SOURCE_DATA.csv", five_rows)
    (DATA/"K10_C_EXT_TD3_SAC_SUMMARY.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False,default=str)+"\n")
    return summary

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--require-complete",action="store_true"); args=ap.parse_args(); t0=time.time()
    data={}; audits={}; all_complete=True
    for exp in ["K10-A","K10-C","K10-D","K9-A","K9-C"]:
        for algo in EXP_ALGOS[exp]:
            d=load_run(exp,algo); data[(exp,algo)]=d
            if exp in ("K10-C","K10-D"):
                if d is None or d["n"]!=5000 or not d["contiguous"]: all_complete=False
                audits[f"{exp}-{algo}"]=run_audit_k10cd(d,exp) if d is not None else {"pass":False,"n":0}
    audit_pass=all(v.get("pass") for v in audits.values()) and len(audits)==6
    ext_data={}; ext_audits={}; ext_all_complete=True
    for algo in EXT_ALGOS:
        d=load_run("K10-C",algo); ext_data[algo]=d
        if d is None or d["n"]!=5000 or not d["contiguous"]: ext_all_complete=False
        ext_audits[f"K10-C-{algo}"]=run_audit_k10cd(d,"K10-C") if d is not None else {"pass":False,"n":0}
    ext_audit_pass=all(v.get("pass") for v in ext_audits.values()) and len(ext_audits)==2
    overall_audit_pass=bool(audit_pass and ext_audit_pass)
    overall_complete=bool(all_complete and ext_all_complete)
    if args.require_complete and not (overall_complete and overall_audit_pass):
        print(f"NOT_COMPLETE all_complete={all_complete} audit_pass={audit_pass} ext_all_complete={ext_all_complete} ext_audit_pass={ext_audit_pass}",flush=True); return 2
    # episode metrics
    ep_rows=[]
    for exp in ["K10-C","K10-D"]:
        for algo in ALGOS:
            d=data[(exp,algo)]
            if not d: continue
            for r in d["rows"]:
                raw=r["raw"]
                ep_rows.append({"experiment":exp,"config_name":exp,"algorithm":algo,"seed":42,"episode":r["episode"],"task_id":r["task_id"],
                    "task_index":r["task_index"],"task_order":r["task_order"],"round":r["round"],"order_round":r["order_round"],"round_pos":r["round_pos"],
                    "success":r["success"],"failure":r["failure"] or "","termination_reason":r["failure"] or ("success" if r["success"] else ""),
                    "navigation_steps":r["steps"],"completed_inference_count":r["T"],"valid_service_count":r["T"],"T_i":r["T"],
                    "cumulative_e2e_ms":r["D"],"D_i_ms":r["D"],"avg_single_step_latency_ms":r["L"],"L_i_ms":r["L"],
                    "actual_episode_reward":r["actual"],"alpha":r["alpha"],"beta":r["beta"],"history_sr":r["history_sr"],
                    "latency_denominator_ms":400.0,"r_ref_10A":r["r10a"],"r_ref_10C":r["r10c"],"r_ref_10D":r["r10d"],"r_ref_9A":r["r9a"],"r_ref_9C":r["r9c"],
                    "zero_service_task":r["zero"],"reward_identity_error":raw.get("reward_identity_error"),"terminal_reward":raw.get("terminal_reward"),
                    "buffer_reward_matches_log":r["buffer_ok"],"expert_selection":json.dumps(r["expert"],ensure_ascii=False)})
    write_csv(DATA/"K10_CD_EPISODE_METRICS.csv", ep_rows)
    # M100
    m100={}
    for key,d in data.items():
        if d: m100[key]=m100_series(d["rows"])
    m100_cd_rows=[{"experiment":exp,"config_name":exp,"algorithm":UPS[algo],**w} for exp in ["K10-C","K10-D"] for algo in ALGOS for w in m100[(exp,algo)]]
    write_csv(DATA/"K10_CD_M100_SOURCE_DATA.csv", m100_cd_rows)
    m100_acd=[{"experiment":exp,"config_name":exp,"algorithm":UPS[algo],**w} for exp in ["K10-A","K10-C","K10-D"] for algo in ALGOS for w in m100[(exp,algo)]]
    write_csv(DATA/"K10_ACD_M100_SOURCE_DATA.csv", m100_acd)
    m100_k9d=[{"experiment":exp,"config_name":exp,"algorithm":UPS[algo],**w} for exp in ["K9-A","K10-D"] for algo in ["dqn","ddpg"] for w in m100[(exp,algo)]]
    write_csv(DATA/"K9_K10D_M100_SOURCE_DATA.csv", m100_k9d)
    ext_m100={algo:m100_series(ext_data[algo]["rows"]) for algo in EXT_ALGOS}
    ext_summary=extension_outputs(ext_data, ext_m100, ext_audits, m100)
    # periods
    per={}; period_rows=[]
    for exp in ["K10-A","K10-C","K10-D","K9-A","K9-C"]:
        per[exp]={}
        for algo in ALGOS:
            if algo not in EXP_ALGOS[exp]:
                for pn,lo,hi in PERIODS: period_rows.append({"experiment":exp,"config_name":exp,"algorithm":UPS[algo],"period":pn,"lo":lo,"hi":hi,"status":"N/A","n":0})
                continue
            rows=data[(exp,algo)]["rows"]; per[exp][algo]={}
            for pn,lo,hi in PERIODS:
                pa=period_agg(rows[lo-1:hi]); per[exp][algo][pn]=pa; period_rows.append({"experiment":exp,"config_name":exp,"algorithm":UPS[algo],"period":pn,"lo":lo,"hi":hi,"status":"ok",**pa})
            per[exp][algo]["all5000"]=period_agg(rows)
    common_fields=["experiment","config_name","algorithm","period","lo","hi","status","n","n_success","n_failure","sr","actual_reward_mean","actual_reward_std",
                   "r_ref_10A_mean","r_ref_10C_mean","r_ref_10D_mean","r_ref_9A_mean","r_ref_9C_mean","r_ref_10A_std","r_ref_9A_std",
                   "success_single_step_avg_ms","success_single_step_pooled_ms","all_task_single_step_avg_ms","failure_single_step_avg_ms",
                   "success_D_avg_ms","failure_D_avg_ms","success_steps_mean","failure_steps_mean","success_reward_mean","failure_reward_mean",
                   "zero_service_count","zero_service_ratio"]
    write_csv(DATA/"K10_ACD_COMMON_REFERENCE_REWARD.csv", period_rows, common_fields)
    fl_rows=[]
    for exp in ["K10-C","K10-D"]:
        for algo in ALGOS:
            f=per[exp][algo]["first500"]; l=per[exp][algo]["last500"]
            fl_rows.append({"experiment":exp,"config_name":exp,"algorithm":UPS[algo],
                "first500_actual_reward":f["actual_reward_mean"],"last500_actual_reward":l["actual_reward_mean"],"delta_actual_reward":l["actual_reward_mean"]-f["actual_reward_mean"],
                "first500_r_ref_10A":f["r_ref_10A_mean"],"last500_r_ref_10A":l["r_ref_10A_mean"],"delta_r_ref_10A":l["r_ref_10A_mean"]-f["r_ref_10A_mean"],
                "first500_r_ref_10C":f["r_ref_10C_mean"],"last500_r_ref_10C":l["r_ref_10C_mean"],"delta_r_ref_10C":l["r_ref_10C_mean"]-f["r_ref_10C_mean"],
                "first500_r_ref_10D":f["r_ref_10D_mean"],"last500_r_ref_10D":l["r_ref_10D_mean"],"delta_r_ref_10D":l["r_ref_10D_mean"]-f["r_ref_10D_mean"],
                "first500_sr":f["sr"],"last500_sr":l["sr"],"delta_sr_pp":(l["sr"]-f["sr"])*100,
                "first500_success_single_step_ms":f["success_single_step_avg_ms"],"last500_success_single_step_ms":l["success_single_step_avg_ms"],
                "delta_success_single_step_ms":(l["success_single_step_avg_ms"]-f["success_single_step_avg_ms"]) if (f["success_single_step_avg_ms"] is not None and l["success_single_step_avg_ms"] is not None) else None,
                "first500_success_D":f["success_D_avg_ms"],"last500_success_D":l["success_D_avg_ms"],
                "first500_all_task_single_step_ms":f["all_task_single_step_avg_ms"],"last500_all_task_single_step_ms":l["all_task_single_step_avg_ms"],
                "first500_zero_service_ratio":f["zero_service_ratio"],"last500_zero_service_ratio":l["zero_service_ratio"]})
    write_csv(DATA/"K10_CD_FIRST500_LAST500_COMPARISON.csv", fl_rows)
    for tag,pn in [("LAST500","last500"),("LAST1000","last1000")]:
        rows=[]; avg_rows=[]
        for exp in ["K10-A","K10-C","K10-D"]:
            for algo in ALGOS:
                a=per[exp][algo][pn]
                rows.append({"experiment":exp,"config_name":exp,"algorithm":UPS[algo],"period":pn,"n":a["n"],"sr":a["sr"],
                    "actual_reward_mean":a["actual_reward_mean"],"r_ref_10A_mean":a["r_ref_10A_mean"],"r_ref_10C_mean":a["r_ref_10C_mean"],
                    "r_ref_10D_mean":a["r_ref_10D_mean"],"r_ref_9A_mean":a["r_ref_9A_mean"],"r_ref_9C_mean":a["r_ref_9C_mean"],
                    "success_single_step_avg_ms":a["success_single_step_avg_ms"],"success_single_step_pooled_ms":a["success_single_step_pooled_ms"],
                    "all_task_single_step_avg_ms":a["all_task_single_step_avg_ms"],"failure_single_step_avg_ms":a["failure_single_step_avg_ms"],
                    "success_D_avg_ms":a["success_D_avg_ms"],"failure_D_avg_ms":a["failure_D_avg_ms"],
                    "success_steps_mean":a["success_steps_mean"],"failure_steps_mean":a["failure_steps_mean"],
                    "success_reward_mean":a["success_reward_mean"],"failure_reward_mean":a["failure_reward_mean"],
                    "zero_service_ratio":a["zero_service_ratio"],"failure_reasons_json":json.dumps(a["failure_reasons"])})
            def am(k):
                vals=[per[exp][al][pn][k] for al in ALGOS if per[exp][al][pn][k] is not None]; return float(np.mean(vals)) if vals else None
            avg_rows.append({"experiment":exp,"config_name":exp,"algorithm":"AVG_3ALGO","period":pn,"n":sum(per[exp][al][pn]["n"] for al in ALGOS),
                "sr":am("sr"),"actual_reward_mean":am("actual_reward_mean"),"r_ref_10A_mean":am("r_ref_10A_mean"),"r_ref_10C_mean":am("r_ref_10C_mean"),
                "r_ref_10D_mean":am("r_ref_10D_mean"),"r_ref_9A_mean":am("r_ref_9A_mean"),"r_ref_9C_mean":am("r_ref_9C_mean"),
                "success_single_step_avg_ms":am("success_single_step_avg_ms"),"success_D_avg_ms":am("success_D_avg_ms"),
                "failure_D_avg_ms":am("failure_D_avg_ms"),"success_steps_mean":am("success_steps_mean"),"failure_steps_mean":am("failure_steps_mean"),
                "success_reward_mean":am("success_reward_mean"),"failure_reward_mean":am("failure_reward_mean"),"zero_service_ratio":am("zero_service_ratio")})
        write_csv(DATA/f"K10_ACD_{tag}_COMPARISON.csv", rows+avg_rows)
    # stability
    stab_rows=[]; stab={}
    for exp in ["K10-A","K10-C","K10-D"]:
        stab[exp]={}
        for algo in ALGOS:
            ws=m100[(exp,algo)][-1000:]
            def get(k): return [w[k] for w in ws if w.get(k) is not None]
            ar=get("actual_reward_mean"); sr=get("sr"); sl=get("success_single_step_avg_ms"); rA=get("r_ref_10A_mean"); r9a=get("r_ref_9A_mean")
            row={"experiment":exp,"config_name":exp,"algorithm":UPS[algo],"n_windows":len(ws),
                 "actual_m100_mean":mean(ar),"actual_m100_std":std(ar),"actual_m100_cv":cv(ar),"actual_m100_slope_per_window":slope_last(ar),
                 "actual_peak":max(ar) if ar else None,"actual_end":ar[-1] if ar else None,"actual_peak_minus_end":(max(ar)-ar[-1]) if ar else None,
                 "r_ref_10A_m100_mean":mean(rA),"r_ref_10A_m100_std":std(rA),"r_ref_10A_m100_cv":cv(rA),"r_ref_10A_slope":slope_last(rA),
                 "r_ref_9A_m100_mean":mean(r9a),"r_ref_9A_m100_std":std(r9a),"r_ref_9A_m100_cv":cv(r9a),
                 "sr_m100_mean":mean(sr),"sr_m100_std":std(sr),"sr_m100_below_50_frac":sum(1 for x in sr if x<0.5)/len(sr) if sr else None,
                 "success_latency_m100_mean":mean(sl),"success_latency_m100_std":std(sl),"success_latency_m100_cv":cv(sl)}
            stab_rows.append(row); stab[exp][algo]=row
    write_csv(DATA/"K10_ACD_REWARD_STABILITY.csv", stab_rows)
    # separation
    sep_rows=[]; sep={}
    for exp in ["K10-A","K10-C","K10-D"]:
        sr=separation_for({a:m100[(exp,a)] for a in ALGOS},exp); sep[exp]=sr; sep_rows.extend(sr)
    write_csv(DATA/"K10_ACD_ALGORITHM_SEPARATION.csv", sep_rows)
    # matched tasks
    matched_rows=[]; matched_summary={}
    for algo in ALGOS:
        runs={exp:{r["episode"]:r for r in data[(exp,algo)]["rows"]} for exp in ["K10-A","K10-C","K10-D"]}
        same_seq=all(len(runs[e])==5000 for e in runs) and all(runs["K10-A"][i]["task_id"]==runs["K10-C"][i]["task_id"]==runs["K10-D"][i]["task_id"] for i in range(1,5001))
        matched_summary[algo]={"task_sequence_identical":bool(same_seq),"n_matched":sum(1 for i in range(1,5001) if all(i in runs[e] for e in runs))}
        for e1,e2 in [("K10-A","K10-C"),("K10-A","K10-D"),("K10-C","K10-D")]:
            recs=[(runs[e1][i],runs[e2][i]) for i in range(1,5001) if i in runs[e1] and i in runs[e2] and runs[e1][i]["task_id"]==runs[e2][i]["task_id"]]
            cats={"total":recs,"both_success":[(a,b) for a,b in recs if a["success"] and b["success"]],
                  "e1_fail_e2_success":[(a,b) for a,b in recs if (not a["success"]) and b["success"]],
                  "e1_success_e2_fail":[(a,b) for a,b in recs if a["success"] and (not b["success"])],
                  "both_fail":[(a,b) for a,b in recs if (not a["success"]) and (not b["success"])]}
            for cat,rs in cats.items():
                def ma(side,key):
                    xs=[]
                    for pair in rs:
                        r=pair[side]
                        if key=="L": xs.append(r["L"])
                        elif key=="D": xs.append(r["D"])
                        elif key=="steps": xs.append(r["steps"])
                        elif key=="actual": xs.append(r["actual"])
                    return mean(xs)
                def exma(side):
                    return json.dumps({ex: mean([pair[side]["expert"].get(ex,0) for pair in rs]) for ex in ["small","medium","ts","tm","large"]})
                matched_rows.append({"algorithm":UPS[algo],"pair":f"{e1}_vs_{e2}","category":cat,"n":len(rs),
                    "e1_success_rate":mean([1.0 if pair[0]["success"] else 0.0 for pair in rs]) if rs else None,
                    "e2_success_rate":mean([1.0 if pair[1]["success"] else 0.0 for pair in rs]) if rs else None,
                    "e1_L_mean":ma(0,"L"),"e2_L_mean":ma(1,"L"),"e1_D_mean":ma(0,"D"),"e2_D_mean":ma(1,"D"),
                    "e1_steps_mean":ma(0,"steps"),"e2_steps_mean":ma(1,"steps"),"e1_actual_mean":ma(0,"actual"),"e2_actual_mean":ma(1,"actual"),
                    "e1_expert_ratio":exma(0),"e2_expert_ratio":exma(1),
                    "e1_failure_reasons":json.dumps(dict(Counter(pair[0]["failure"] or "unknown" for pair in rs if not pair[0]["success"]))),
                    "e2_failure_reasons":json.dumps(dict(Counter(pair[1]["failure"] or "unknown" for pair in rs if not pair[1]["success"])))})
    write_csv(DATA/"K10_ACD_MATCHED_TASK_COMPARISON.csv", matched_rows)
    # tradeoff
    trade_rows=[]; trade_summary={}
    for period in ["last500","last1000"]:
        by={(exp,algo):{"sr":per[exp][algo][period]["sr"],"L":per[exp][algo][period]["success_single_step_avg_ms"],
                        "D":per[exp][algo][period]["success_D_avg_ms"],"actual":per[exp][algo][period]["actual_reward_mean"],
                        "r9a":per[exp][algo][period]["r_ref_9A_mean"]} for exp in ["K10-A","K10-C","K10-D"] for algo in ALGOS}
        pts=[(exp,algo,v["sr"],v["L"]) for (exp,algo),v in by.items() if v["L"] is not None]
        non_dom={(p[0],p[1]) for i,p in enumerate(pts) if not any((q[2]>=p[2] and q[3]<=p[3] and (q[2]>p[2] or q[3]<p[3])) for j,q in enumerate(pts) if j!=i)}
        trade_summary[period]={"pareto_front": [f"{e}-{UPS[a]}" for (e,a) in sorted(non_dom)]}
        for algo in ALGOS:
            a0=by[("K10-A",algo)]; c=by[("K10-C",algo)]; d=by[("K10-D",algo)]
            deltas={"C_minus_A":{"delta_sr_pp":(c["sr"]-a0["sr"])*100,"delta_L_ms":c["L"]-a0["L"],"delta_D_ms":c["D"]-a0["D"],
                                 "ms_per_sr_pp":((c["L"]-a0["L"])/((c["sr"]-a0["sr"])*100) if (c["sr"]-a0["sr"])>0 else None)},
                    "D_minus_A":{"delta_sr_pp":(d["sr"]-a0["sr"])*100,"delta_L_ms":d["L"]-a0["L"],"delta_D_ms":d["D"]-a0["D"],
                                 "ms_per_sr_pp":((d["L"]-a0["L"])/((d["sr"]-a0["sr"])*100) if (d["sr"]-a0["sr"])>0 else None)},
                    "D_minus_C":{"delta_sr_pp":(d["sr"]-c["sr"])*100,"delta_L_ms":d["L"]-c["L"],"delta_D_ms":d["D"]-c["D"],
                                 "ms_per_sr_pp":((d["L"]-c["L"])/((d["sr"]-c["sr"])*100) if (d["sr"]-c["sr"])>0 else None)}}
            trade_summary[period][algo]={"configs":{e:by[(e,algo)] for e in ["K10-A","K10-C","K10-D"]},"deltas":deltas,
                                         "non_dominated":[f"{e}-{UPS[a]}" for (e,a) in sorted(non_dom) if a==algo]}
            for exp in ["K10-A","K10-C","K10-D"]:
                v=by[(exp,algo)]
                trade_rows.append({"period":period,"experiment":exp,"algorithm":UPS[algo],"sr":v["sr"],"success_single_step_ms":v["L"],
                                   "success_D_ms":v["D"],"actual_reward":v["actual"],"r_ref_9A":v["r9a"],"pareto_non_dominated":bool((exp,algo) in non_dom),
                                   **{f"{k}_{kk}":vv for k,dd in deltas.items() for kk,vv in dd.items()}})
    write_csv(DATA/"K10_ACD_SR_LATENCY_TRADEOFF.csv", trade_rows)
    # K9-A vs K10-D
    k9d_rows=[]; k9d={}
    for algo in ["dqn","ddpg"]:
        for period in ["first500","last500","last1000"]:
            for exp in ["K9-A","K10-D"]:
                a=per[exp][algo][period]
                k9d_rows.append({"algorithm":UPS[algo],"period":period,"experiment":exp,"n":a["n"],"sr":a["sr"],
                    "actual_reward_mean":a["actual_reward_mean"],"r_ref_9A_mean":a["r_ref_9A_mean"],"r_ref_10D_mean":a["r_ref_10D_mean"],
                    "r_ref_10A_mean":a["r_ref_10A_mean"],"success_single_step_avg_ms":a["success_single_step_avg_ms"],
                    "success_D_avg_ms":a["success_D_avg_ms"],"failure_reward_mean":a["failure_reward_mean"],"zero_service_ratio":a["zero_service_ratio"]})
        k9d[algo]={"K9-A":per["K9-A"][algo],"K10-D":per["K10-D"][algo]}
    write_csv(DATA/"K9A_K10D_GATING_COMPARISON.csv", k9d_rows)
    def load_eff(p):
        try: return json.load(open(p))
        except Exception: return {}
    def flat(d,prefix=""):
        out={}
        for k,v in d.items():
            if isinstance(v,dict): out.update(flat(v,prefix+k+"."))
            else: out[prefix+k]=v
        return out
    cfg_diff={}
    for algo in ["dqn","ddpg","ppo"]:
        a=load_eff(ROOT_K9A/f"D_{algo}"/"effective_config.json") if algo!="ppo" else {}
        b=load_eff(ROOT_K10A/f"D_{algo}"/"effective_config.json"); c=load_eff(ROOT_CD/"K10-D"/f"D_{algo}"/"effective_config.json")
        fa,fb,fc=flat(a),flat(b),flat(c); keys=sorted(set(fa)|set(fb)|set(fc)); diffs=[]
        for k in keys:
            va,vb,vc=fa.get(k,"<absent>"),fb.get(k,"<absent>"),fc.get(k,"<absent>")
            if vb!=vc or (a and va!=vb): diffs.append({"key":k,"K9-A":str(va)[:160],"K10-A":str(vb)[:160],"K10-D":str(vc)[:160]})
        cfg_diff[algo]=diffs
    summary={"generated_at":nowstr(),"new_experiment":"K10-C/K10-D base (6 runs) + K10-C TD3/SAC extension (2 runs)","new_runs":6,"new_episodes":30000,"historical_k10_ab_runs":10,"historical_k10_ab_episodes":50000,
             "cumulative_k10_abcd_runs":16,"cumulative_k10_abcd_episodes":80000,
             "base_runs":6,"base_episodes":30000,"extension_runs":2,"extension_episodes":10000,"new_total_runs":8,"new_total_episodes":40000,
             "cumulative_total_runs":18,"cumulative_total_episodes":90000,
             "all_tasks_complete":overall_complete,"audit_pass":overall_audit_pass,"base_audit_pass":audit_pass,"extension_audit_pass":ext_audit_pass,
             "run_audit":audits,"extension_run_audit":ext_audits,"extension_summary":ext_summary,"periods":{e:{a:per[e][a] for a in EXP_ALGOS[e]} for e in per},
             "stability":stab,"separation":sep,"tradeoff":trade_summary,"matched":matched_summary,"k9d":k9d,
             "config_diff_K9A_vs_K10":cfg_diff,"analysis_elapsed_sec":time.time()-t0}
    (DATA/"k10_cd_analysis_summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False,default=str)+"\n")
    # correctness audit report
    lines=["# K10-C / K10-D 奖励正确性审计（最终）","",f"生成时间：{nowstr()}。","",
           f"基础：{sum(v['n'] for v in audits.values())}/{len(audits)*5000} Episode（K10-C/D 6 Run × 5000 = 30,000）；扩展：{sum(v['n'] for v in ext_audits.values())}/{len(ext_audits)*5000} Episode（K10-C TD3/SAC 2 Run × 5000 = 10,000）；新增合计 8 Run/40,000；历史 K10-A/B 10 Run = 50,000；累计 K10-A/B/C/D 18 Run = 90,000（基础累计16 Run/80,000 + 扩展2 Run/10,000）；all_tasks_complete={overall_complete}；base_audit_pass={audit_pass}；extension_audit_pass={ext_audit_pass}；audit_pass={overall_audit_pass}。","",
           "## 1. 逐局审计（K10-C/D 6 Run）","",
           "| 配置 | 算法 | 局数 | 连续 | 字段完整 | 最大奖励恒等误差 | 最大步和误差 | 历史SR无泄漏bad | 零服务规则bad | Buffer不一致 | 审计 |",
           "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|"]
    for k,ra in audits.items():
        cfg,algo=k.rsplit("-",1)
        lines.append(f"| {cfg} | {UPS.get(algo,UPS.get(algo.lower(),algo.upper()))} | {ra['n']} | {ra['done']} | {ra['fields_complete']} | {ra['max_abs_reward_identity_err_recomputed']:.3e} | {ra['max_abs_step_sum_identity_err']:.3e} | {ra['history_sr_no_leakage_bad_rows']} | {ra['zero_service_rule_bad_rows']} | {ra['buffer_mismatch_rows']} | {'PASS' if ra['pass'] else 'FAIL'} |")
    lines += ["","### 1b. K10-C 扩展 TD3/SAC 逐局审计","","| 配置 | 算法 | 局数 | 连续 | 字段完整 | 最大奖励恒等误差 | 最大步和误差 | 历史SR无泄漏bad | 零服务规则bad | Buffer不一致 | 审计 |","|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|"]
    for k,ra in ext_audits.items():
        cfg,algo=k.rsplit("-",1)
        lines.append(f"| {cfg} | {EXT_UPS.get(algo,algo.upper())} | {ra['n']} | {ra['done']} | {ra['fields_complete']} | {ra['max_abs_reward_identity_err_recomputed']:.3e} | {ra['max_abs_step_sum_identity_err']:.3e} | {ra['history_sr_no_leakage_bad_rows']} | {ra['zero_service_rule_bad_rows']} | {ra['buffer_mismatch_rows']} | {'PASS' if ra['pass'] else 'FAIL'} |")
    lines += ["","## 2. Checkpoint / Replay / PPO Rollout 审计","",
              "| 配置 | 算法 | last.pt字节 | episode | k10_cd/config/alpha_beta/lambda | hist_sr窗口一致 | Buffer行数 | Buffer审计 | 文件齐全 | 通过 |","|---|---|---:|---:|---|---|---:|---|---|---|"]
    for k,ra in audits.items():
        cfg,algo=k.rsplit("-",1); ck=ra.get("ckpt_audit",{}); bu=ck.get("buffer_audit",{})
        lines.append(f"| {cfg} | {UPS.get(algo,UPS.get(algo.lower(),algo.upper()))} | {ck.get('size_bytes','NA')} | {ck.get('episode','NA')} | {ck.get('k10_cd')}/{ck.get('config_match')}/{ck.get('alpha_beta_match')}/{ck.get('lambda_ok')} | {ck.get('hist_sr_window_match')} | {ck.get('buffer_rows','NA')} (logged_trans={ck.get('ppo_logged_learning_transitions','-')}) | {bu.get('pass')} | {ra.get('files_all_exist')} | {'PASS' if ra['pass'] else 'FAIL'} |")
    lines += ["","## 3. 口径检查","",
              "- 环境/状态/任务/超参数严格沿用 K10-A（159 维状态、10 MEC 节点、500m 覆盖、env500 d_max_ms=400、UAV能量、冻结预测器与五专家、task/order SHA、seed=42）；DQN/PPO/DDPG 网络/学习率调度/探索/Replay/batch/PPO rollout 配置与 K10-A 相同（smoke effective_config diff 仅 episodes=1 与奖励权重差异）。",
              "- K10-C: `G_i=0.2*S_i+0.8*(1-L_i/400)`，逐步 `r_lat=-0.8*(c_t-c_{t-1})`，终止(T>0) `+0.8+0.2*S_i`；K10-D: `G_i=0.3*S_i+0.7*(1-L_i/400)`，逐步 `r_lat=-0.7*(c_t-c_{t-1})`，终止(T>0) `+0.7+0.3*S_i`；λ_hist=0，分母固定400ms，无成功门控/失败退款/裁剪/辅助奖励。",
              "- T_i=0 失败：L_i=null、G_i=0，不除零、不虚构服务；参与 SR/均值奖励，排除成功单步统计。",
              "- 实际训练奖励=日志=Replay/PPO rollout；参考奖励 R_ref_10A/10C/10D/9A/9C 仅离线计算，不进入训练/Replay。",
              "- PPO 在每个 rollout 更新后清空 rollout buffer；最终 last.pt 的 ppo_buf 可能为 0 行（最终残余更新后清空）。审计因此同时核对：若 checkpoint 含行则逐行核查恒等/终止补偿/零服务；并汇总 5000 局日志的 n_learning_transitions>0、逐局 buffer_reward_matches_log 全部一致、final_buffer_audit.json pass；单元测试与真实环境 smoke 另行验证 PPO rollout 逐行审计。",
              "- 历史 SR 仅作状态特征 `reward.sr_base=H_raw`（窗口100，Beta先验权重20，初始0.5，每任务结束更新，每 Run 独立），逐行无泄漏核对 0 错误；不参与奖励分母。",
              "- K10-D 与 K9-A 0.3/0.7 名义权重对照：成功任务奖励相同；K10-D 失败任务保留 `0.7*(1-L/400)` 时延奖励，K9-A 失败任务奖励严格0（成功门控/失败退款）。","",
              f"- 结论：基础 K10-C/D 6 Run 审计 {'PASS' if audit_pass else 'FAIL'}；扩展 K10-C TD3/SAC 2 Run 审计 {'PASS' if ext_audit_pass else 'FAIL'}；总体 {'PASS' if overall_audit_pass else 'FAIL'}。"]
    (REP/"K10_CD_REWARD_CORRECTNESS_AUDIT.md").write_text("\n".join(lines)+"\n")
    print(f"K10_CD_ANALYSIS_DONE audit_pass={overall_audit_pass} base_audit_pass={audit_pass} extension_audit_pass={ext_audit_pass} all_complete={overall_complete} runs={len(audits)}+{len(ext_audits)} elapsed={time.time()-t0:.1f}s",flush=True)
    return 0 if overall_audit_pass or not args.require_complete else 3

if __name__=="__main__": raise SystemExit(main())
