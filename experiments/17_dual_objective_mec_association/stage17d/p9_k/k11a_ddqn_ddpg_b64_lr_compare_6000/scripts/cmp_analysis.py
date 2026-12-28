#!/usr/bin/env python3
"""Training analysis for K11-A-DDQN-DDPG-B64-LR-Compare-6000 (all real logs, exact windows)."""
from __future__ import annotations
import json, math, sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import bb_common as bc

DATA=bc.DATA
# (key,label,algorithm,config_group,path,source_kind)
def series_defs():
    H=bc.CONFIG["historical"]; old=H["previous_b5e5_histories"]
    defs=[
      ("b64_lr5e5_ddqn","DDQN-B64-LR5e-5 (6000)","ddqn","b64_lr5e5",str(Path(bc.TASK_BY_ID["D1"]["run_dir"])/"history.jsonl"),"new_resume"),
      ("b64_lr5e5_ddpg","DDPG-B64-LR5e-5 (6000)","ddpg","b64_lr5e5",str(Path(bc.TASK_BY_ID["D2"]["run_dir"])/"history.jsonl"),"new_resume"),
      ("b64_lr1e3_ddqn","DDQN-B64-LR1e-3 (6000)","ddqn","b64_lr1e3",str(Path(bc.TASK_BY_ID["D3"]["run_dir"])/"history.jsonl"),"new_fresh"),
      ("b64_lr1e3_ddpg","DDPG-B64-LR1e-3 (6000)","ddpg","b64_lr1e3",str(Path(bc.TASK_BY_ID["D4"]["run_dir"])/"history.jsonl"),"new_fresh"),
      ("orig_ddqn","Original K11-A DDQN [256,256]+decay LR","ddqn","orig",H["original_a_histories"]["ddqn"],"history_5000"),
      ("orig_ddpg","Original K11-A DDPG [256,256]+decay LR","ddpg","orig",H["original_a_histories"]["ddpg"],"history_5000"),
      ("b128_lr1e4_ddqn","DDQN-B128-LR1e-4 (3-layer fixed)","ddqn","b128_lr1e4",H["all_three_layer_histories"]["ddqn"],"history_5000"),
      ("b128_lr1e4_ddpg","DDPG-B128-LR1e-4 (3-layer fixed)","ddpg","b128_lr1e4",H["all_three_layer_histories"]["ddpg"],"history_5000"),
      ("b128_lr1e4_td3","TD3-NetDepth-FixedLR (B128, 3-layer, LR1e-4)","td3","b128_lr1e4",H["all_three_layer_histories"]["td3"],"history_5000"),
      ("b128_lr1e4_sac","SAC-NetDepth-FixedLR (B128, 3-layer, LR1e-4)","sac","b128_lr1e4",H["all_three_layer_histories"]["sac"],"history_5000"),
      ("original_ppo","Original K11-A PPO","ppo","original_ppo",H["original_ppo_history"],"history_6000"),
    ]
    return defs

def val(r,*keys):
    for k in keys:
        if isinstance(r,dict) and r.get(k) is not None: return r.get(k)
    return None
def fnum(x):
    try:
        if x is None or str(x).strip() in ("","None","nan","NaN"): return None
        v=float(x); return v if math.isfinite(v) else None
    except Exception: return None
def reward_of(r): return fnum(val(r,"compromise_reward","reward","episode_reward","actual_episode_reward"))
def succ_of(r): return bool(r.get("success"))
def lat_of(r):
    if not succ_of(r): return None
    return fnum(val(r,"success_single_step_latency_ms","avg_single_step_latency_ms"))
def cum_of(r):
    if not succ_of(r): return None
    return fnum(val(r,"success_cumulative_e2e_ms","cumulative_e2e_ms","cumulative_latency_ms"))
def dist_metrics(r):
    d=r.get("action_distribution")
    ent=None; hhi=None; maxs=fnum(r.get("max_node_share"))
    if isinstance(d,list) and d:
        try:
            p=np.asarray([float(x) for x in d],dtype=np.float64)
            s=p.sum()
            if s>0:
                p=p/s; nz=p[p>0]
                ent=float(-(nz*np.log(nz)).sum()/np.log(len(p))) if len(p)>1 else 0.0
                hhi=float((p*p).sum())
                if maxs is None: maxs=float(p.max())
        except Exception: pass
    if ent is None:
        e=fnum(val(r,"entropy","action_entropy","actor_entropy"))
        ent=e
    if hhi is None: hhi=fnum(val(r,"action_hhi","hhi"))
    return ent,hhi,maxs

def load_series(d):
    key,label,algo,cg,path,kind=d
    rows=bc.read_history(path)
    if kind=="history_5000": rows=rows[:5000]
    elif kind=="history_6000": rows=rows[:6000]
    out=[]
    for r in rows:
        ent,hhi,maxs=dist_metrics(r)
        ep=int(r.get("episode",len(out)+1))
        out.append({"episode":ep,"reward":reward_of(r),"success":succ_of(r),"latency":lat_of(r),"cum":cum_of(r),
                    "entropy":ent,"hhi":hhi,"max_node_share":maxs,
                    "q_value":fnum(r.get("q_value")),"target_q":fnum(val(r,"target_q","target_q_value")),
                    "td_error":fnum(val(r,"td_error","td_error_mean_abs")),
                    "critic_loss":fnum(val(r,"critic_loss_value","critic_loss","q_loss_value","q_loss")),
                    "actor_loss":fnum(val(r,"actor_loss_value","actor_loss")),
                    "critic_grad_norm":fnum(val(r,"critic_grad_norm")),"actor_grad_norm":fnum(val(r,"actor_grad_norm")),
                    "gradient_norm":fnum(r.get("gradient_norm")),
                    "actor_logits_std":fnum(r.get("actor_logits_std")),"actor_entropy":fnum(val(r,"actor_entropy","actual_entropy")),
                    "actor_max_prob":fnum(r.get("actor_max_prob")),
                    "learning_rate":fnum(val(r,"learning_rate","actor_lr")),"actor_lr":fnum(r.get("actor_lr")),"critic_lr":fnum(r.get("critic_lr")),
                    "batch_size":fnum(val(r,"batch_size")),"actual_batch_size":fnum(val(r,"actual_batch_size","sampled_batch_size")),
                    "epsilon":fnum(r.get("epsilon"))})
    return {"key":key,"label":label,"algorithm":algo,"config_group":cg,"path":path,"kind":kind,"rows":out}

def rolling(rows,W,key):
    vals=[]
    out=[]
    for i,r in enumerate(rows):
        v=r[key]
        vals.append(v)
        if i+1<W: out.append(None); continue
        w=vals[i+1-W:i+1]
        # ignore None values? for latency/cum only success entries exist; denominator success count among W
        vv=[x for x in w if x is not None]
        out.append(float(np.mean(vv)) if vv else None)
    return out

def enrich(s):
    rows=s["rows"]
    def roll_metric(key,W,agg="mean"):
        res=[None]*len(rows); buf=[]
        for i,r in enumerate(rows):
            buf.append(r[key])
            if i+1>=W:
                w=buf[i+1-W:i+1]; vv=[x for x in w if x is not None]
                if vv:
                    res[i]=float(np.mean(vv)) if agg=="mean" else None
        return res
    s["rw100"]=roll_metric("reward",100); s["rw150"]=roll_metric("reward",150); s["rw200"]=roll_metric("reward",200)
    # success rate and latency rolling over last W episodes
    def roll_sr(W):
        out=[None]*len(rows); cnt=0; tot=0
        for i,r in enumerate(rows):
            if i>=W and rows[i-W]["success"]: tot-=1
            if r["success"]: tot+=1
            if i+1>=W: out[i]=tot/W
        return out
    def roll_success_mean(key,W):
        out=[None]*len(rows); vals=[0.0]*len(rows); ok=[False]*len(rows)
        ssum=0.0; scnt=0
        for i,r in enumerate(rows):
            if i>=W and rows[i-W][key] is not None:
                ssum-=rows[i-W][key]; scnt-=1
            v=r[key]
            if v is not None: ssum+=v; scnt+=1
            if i+1>=W and scnt>0: out[i]=ssum/scnt
        return out
    for W in (100,200):
        s[f"sr{W}"]=roll_sr(W)
        s[f"lat{W}"]=roll_success_mean("latency",W)
        s[f"cum{W}"]=roll_success_mean("cum",W)
        # entropy/concentration rolling
        s[f"ent{W}"]=roll_metric("entropy",W); s[f"maxs{W}"]=roll_metric("max_node_share",W)
        s[f"hhi{W}"]=roll_metric("hhi",W)
    # per-row convenience keys used by plots/report
    for i,r in enumerate(rows):
        r["reward_m100"]=s["rw100"][i]; r["reward_m150"]=s["rw150"][i]; r["reward_m200"]=s["rw200"][i]
        for W in (100,200):
            r[f"sr{W}"]=s[f"sr{W}"][i]; r[f"lat{W}"]=s[f"lat{W}"][i]; r[f"cum{W}"]=s[f"cum{W}"][i]
            r[f"ent{W}"]=s[f"ent{W}"][i]; r[f"maxs{W}"]=s[f"maxs{W}"][i]; r[f"hhi{W}"]=s[f"hhi{W}"][i]
    return s

def window_stats(rows, meta, a, b):
    sub=[r for r in rows if a<=r["episode"]<=b]
    n=len(sub)
    if n==0: return None
    def avg(key):
        vv=[r[key] for r in sub if r[key] is not None]
        return float(np.mean(vv)) if vv else None
    def std(key):
        vv=[r[key] for r in sub if r[key] is not None]
        return float(np.std(vv,ddof=1)) if len(vv)>1 else None
    succ=[r for r in sub if r["success"]]
    sr=len(succ)/n
    L=avg("latency"); C=avg("cum"); rew=avg("reward")
    # rolling M100/M200 std within window; use series enriched columns if available
    eps=[r["episode"] for r in sub]
    def slope(key):
        vv=[(r["episode"],r[key]) for r in sub if r[key] is not None]
        if len(vv)<2: return None
        x=np.array([p[0] for p in vv],dtype=float); y=np.array([p[1] for p in vv],dtype=float)
        if np.std(x)<1e-12: return None
        return float(np.polyfit(x,y,1)[0])
    def wavg(skey,key=a):
        # average of enriched rolling series already stored? caller passes full records list
        return None
    rec={"series_key":meta["key"],"series_label":meta["label"],"algorithm":meta["algorithm"],"config_group":meta["config_group"],
         "window":f"{a}-{b}","start":a,"end":b,"n":n,"n_success":len(succ),"n_failure":n-len(succ),
         "avg_reward":rew,"sr":sr,"sr_pct":sr*100,"L_success_ms":L,"C_success_ms":C,
         "reward_raw_std":std("reward"),"reward_trend_slope":slope("reward"),"sr_trend_slope":slope("success"),
         "latency_trend_slope":slope("latency"),"entropy_mean":avg("entropy"),"hhi_mean":avg("hhi"),
         "max_node_share_mean":avg("max_node_share"),"max_node_share_max":max([r["max_node_share"] for r in sub if r["max_node_share"] is not None],default=None),
         "training_sle_proxy":(sr*(1-0.9*L/400.0) if L is not None else None),
         "learning_rate_first":sub[0].get("learning_rate"),"learning_rate_last":sub[-1].get("learning_rate"),
         "q_value_mean":avg("q_value"),"q_value_std":std("q_value"),"q_value_max":max([r["q_value"] for r in sub if r["q_value"] is not None],default=None),
         "target_q_mean":avg("target_q"),"td_error_mean_abs":(float(np.mean([abs(r["td_error"]) for r in sub if r["td_error"] is not None])) if any(r["td_error"] is not None for r in sub) else None),
         "td_error_std":std("td_error"),"critic_loss_mean":avg("critic_loss"),"actor_loss_mean":avg("actor_loss"),
         "gradient_norm_mean":avg("gradient_norm"),"critic_grad_norm_mean":avg("critic_grad_norm"),"actor_grad_norm_mean":avg("actor_grad_norm"),
         "actor_logits_std_mean":avg("actor_logits_std"),"actor_entropy_mean":avg("actor_entropy"),"actor_max_prob_mean":avg("actor_max_prob"),
         "diagnostics_available":any(r[k] is not None for r in sub for k in ("q_value","target_q","td_error","critic_loss","actor_loss"))}
    # rolling stds require full series; compute separately in caller with enriched rows
    return rec

WINDOWS=[("1-500",1,500),("501-1000",501,1000),("1001-1500",1001,1500),("1501-2000",1501,2000),("2001-2500",2001,2500),
         ("2501-3000",2501,3000),("3001-3500",3001,3500),("3501-4000",3501,4000),("4001-4500",4001,4500),("4501-5000",4501,5000),
         ("5001-5500",5001,5500),("5501-6000",5501,6000),("5001-6000",5001,6000),("1-1000",1,1000),("1-5000",1,5000),("1-6000",1,6000)]

def main():
    bc.ensure_dirs(); data=[]; wm=[]; curves=[]; srl=[]; conc=[]; diag=[]
    for d in series_defs():
        s=enrich(load_series(d)); data.append(s)
        rows=s["rows"]; n=len(rows)
        # curves rows
        for i,r in enumerate(rows):
            curves.append({"series_key":s["key"],"series_label":s["label"],"algorithm":s["algorithm"],"config_group":s["config_group"],
                           "episode":r["episode"],"reward":r["reward"],"reward_m100":s["rw100"][i],"reward_m150":s["rw150"][i],"reward_m200":s["rw200"][i]})
            srl.append({"series_key":s["key"],"series_label":s["label"],"algorithm":s["algorithm"],"config_group":s["config_group"],
                        "episode":r["episode"],"sr_m100_pct":(s["sr100"][i]*100 if s["sr100"][i] is not None else None),
                        "sr_m200_pct":(s["sr200"][i]*100 if s["sr200"][i] is not None else None),
                        "success_latency_m100_ms":s["lat100"][i],"success_latency_m200_ms":s["lat200"][i],
                        "success_cumulative_m100_ms":s["cum100"][i],"success_cumulative_m200_ms":s["cum200"][i],
                        "training_sle_m100":(s["sr100"][i]*(1-0.9*s["lat100"][i]/400) if s["sr100"][i] is not None and s["lat100"][i] is not None else None),
                        "training_sle_m200":(s["sr200"][i]*(1-0.9*s["lat200"][i]/400) if s["sr200"][i] is not None and s["lat200"][i] is not None else None),
                        "action_entropy_m100":s["ent100"][i],"max_node_share_m100":s["maxs100"][i]})
        # window stats
        for w,a,b in WINDOWS:
            if b>n: continue
            rec=window_stats(rows,{"key":s["key"],"label":s["label"],"algorithm":s["algorithm"],"config_group":s["config_group"]},a,b)
            if rec:
                sub=[x for x in curves if x["series_key"]==s["key"] and a<=x["episode"]<=b]
                m100=[x["reward_m100"] for x in sub if x["reward_m100"] is not None]
                m200=[x["reward_m200"] for x in sub if x["reward_m200"] is not None]
                rec["reward_m100_std"]=float(np.std(m100,ddof=1)) if len(m100)>1 else None
                rec["reward_m200_std"]=float(np.std(m200,ddof=1)) if len(m200)>1 else None
                # last two metrics deltas/trend fields
                wm.append(rec)
                conc.append({"series_key":s["key"],"series_label":s["label"],"algorithm":s["algorithm"],"window":w,
                             "entropy_mean":rec["entropy_mean"],"hhi_mean":rec["hhi_mean"],"max_node_share_mean":rec["max_node_share_mean"],
                             "max_node_share_max":rec["max_node_share_max"],
                             "high_concentration_threshold_met":bool((rec["max_node_share_mean"] or 0)>=0.8 or (rec["entropy_mean"] is not None and rec["entropy_mean"]<=0.3)),
                             "note":"max_node_share>=0.8 or action_entropy<=0.3 is risk hint only, not alone collapse"})
                diag.append({k:rec[k] for k in ("series_key","series_label","algorithm","window","n","q_value_mean","q_value_std","q_value_max","target_q_mean","td_error_mean_abs","td_error_std","critic_loss_mean","actor_loss_mean","gradient_norm_mean","critic_grad_norm_mean","actor_grad_norm_mean","actor_logits_std_mean","actor_entropy_mean","actor_max_prob_mean","diagnostics_available")})
    # improvement summary per series (first500 vs last500; tail stability)
    imp=[]
    for s in data:
        rows=s["rows"]; n=len(rows)
        def avgw(a,b,key):
            vv=[r[key] for r in rows if a<=r["episode"]<=b and r[key] is not None]
            return float(np.mean(vv)) if vv else None
        def srw(a,b):
            sub=[r for r in rows if a<=r["episode"]<=b]
            return (sum(1 for r in sub if r["success"])/len(sub)) if sub else None
        f500=(1,min(500,n)); l500=(max(1,n-499),n); l1000=(max(1,n-999),n)
        rec={"series_key":s["key"],"series_label":s["label"],"algorithm":s["algorithm"],"config_group":s["config_group"],"kind":s["kind"],"n":n,
             "first500_avg_reward":avgw(*f500,"reward"),"last500_avg_reward":avgw(*l500,"reward"),
             "first500_sr_pct":(srw(*f500)*100 if srw(*f500) is not None else None),"last500_sr_pct":(srw(*l500)*100 if srw(*l500) is not None else None),
             "first500_L_success_ms":avgw(*f500,"latency"),"last500_L_success_ms":avgw(*l500,"latency"),
             "first500_C_success_ms":avgw(*f500,"cum"),"last500_C_success_ms":avgw(*l500,"cum"),
             "last1000_avg_reward":avgw(*l1000,"reward"),"last1000_sr_pct":(srw(*l1000)*100 if srw(*l1000) is not None else None),
             "last1000_L_success_ms":avgw(*l1000,"latency"),"last1000_C_success_ms":avgw(*l1000,"cum"),
             "reward_gain_first_to_last500":((avgw(*l500,"reward")-avgw(*f500,"reward")) if avgw(*l500,"reward") is not None and avgw(*f500,"reward") is not None else None),
             "sr_gain_pp_first_to_last500":((srw(*l500)-srw(*f500))*100 if srw(*l500) is not None and srw(*f500) is not None else None),
             "latency_change_ms_first_to_last500":((avgw(*l500,"latency")-avgw(*f500,"latency")) if avgw(*l500,"latency") is not None and avgw(*f500,"latency") is not None else None),
             "last500_entropy_mean":avgw(*l500,"entropy"),"last500_max_node_share_mean":avgw(*l500,"max_node_share"),
             "last500_training_sle_proxy":(srw(*l500)*(1-0.9*avgw(*l500,"latency")/400) if srw(*l500) is not None and avgw(*l500,"latency") is not None else None),
             "last500_q_mean":avgw(*l500,"q_value"),"last500_td_abs_mean":(float(np.mean([abs(r["td_error"]) for r in rows if l500[0]<=r["episode"]<=l500[1] and r["td_error"] is not None])) if any(r["td_error"] is not None for r in rows if l500[0]<=r["episode"]<=l500[1]) else None)}
        imp.append(rec)
    bc.write_csv(DATA/"training_curves_all_series.csv",curves)
    bc.write_csv(DATA/"training_reward_curves_m100_m150_m200.csv",curves,fieldnames=["series_key","series_label","algorithm","config_group","episode","reward_m100","reward_m150","reward_m200"])
    bc.write_csv(DATA/"training_sr_latency_m100_m200.csv",srl)
    bc.write_csv(DATA/"training_window_metrics.csv",wm)
    bc.write_csv(DATA/"training_action_concentration.csv",conc)
    bc.write_csv(DATA/"training_diagnostics_windows.csv",diag)
    bc.write_csv(DATA/"training_improvement_summary.csv",imp)
    # compact summary json
    summary={"time":bc.now_bjt(),"experiment":bc.EXP,"windows":[w[0] for w in WINDOWS],"series":{s["key"]:{"label":s["label"],"algorithm":s["algorithm"],"config_group":s["config_group"],"kind":s["kind"],"n":len(s["rows"]),"path":s["path"]} for s in data},
             "new_tasks":{t["id"]:{"task_name":t["task_name"],"label":t["label"],"algorithm":t["algorithm"],"lr_group":t["lr_group"],"fixed_lr":t["fixed_lr"],"mode":t["mode"]} for t in bc.TASKS},
             "improvement":{r["series_key"]:r for r in imp}}
    bc.write_json_atomic(DATA/"analysis_summary.json",summary)
    print(json.dumps({"series":len(data),"curve_rows":len(curves),"window_rows":len(wm),"new_done":{s["key"]:len(s["rows"]) for s in data[:4]}},ensure_ascii=False))
if __name__=="__main__": main()
