#!/usr/bin/env python3
"""K12-Joint-D full analysis: six-group? no — 18 Dev-300 candidates, 3 Val-Seen closed-loop results, training-vs-closed-loop comparison, resource/energy metrics (two calibers), Q&A stats."""
from __future__ import annotations
import csv, json, math, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import d_common as dc

def load_job_rows(split,algo,ep,prefer="server"):
    cands=[dc.server_job_dir(split,algo,ep)] + ([dc.DEV/algo/f"ep{int(ep)}"] if split=="dev300" else [dc.VAL/algo])
    for d in cands:
        jp=Path(d)/"journal.jsonl"
        if jp.exists():
            rows=dc.read_journal(jp)
            if len(rows)==int(dc.CONFIG["task_manifests"][split]["n"]): return rows,d
    raise RuntimeError(f"complete journal not found for {split}/{algo}/ep{ep}")

def mean(vals):
    v=[float(x) for x in vals if x is not None and isinstance(x,(int,float)) and math.isfinite(float(x))]
    return float(np.mean(v)) if v else None
def mine(vals):
    v=[float(x) for x in vals if x is not None and isinstance(x,(int,float)) and math.isfinite(float(x))]
    return float(np.min(v)) if v else None
def maxe(vals):
    v=[float(x) for x in vals if x is not None and isinstance(x,(int,float)) and math.isfinite(float(x))]
    return float(np.max(v)) if v else None
def sume(vals):
    v=[float(x) for x in vals if x is not None and isinstance(x,(int,float)) and math.isfinite(float(x))]
    return float(np.sum(v)) if v else 0.0

RESOURCE_KEYS=["mean_power_w","mean_bandwidth_mhz","power_sat90","power_sat95","power_sat99","bandwidth_sat90","bandwidth_sat95","bandwidth_sat99","joint_sat90","joint_sat95","joint_sat99","power_exact_max","bandwidth_exact_max","joint_exact_max","mean_uplink_rate_bps","mean_uplink_latency_ms","mean_service_latency_ms","mean_mec_inference_latency_ms","mean_uav_encoding_latency_ms","mean_uplink_latency_ms"]
def task_resource_value(r,key):
    if key.startswith("task_"): return r.get(key)
    if key in ("power_sat90","power_sat95","power_sat99","bandwidth_sat90","bandwidth_sat95","bandwidth_sat99","joint_sat90","joint_sat95","joint_sat99","power_exact_max","bandwidth_exact_max","joint_exact_max"):
        return r.get("task_"+key)
    return r.get(key)

def resource_stats(rows):
    out=[]
    for subset_name,sub in [("all",rows),("success",[r for r in rows if bool(r["success"])]),("failure",[r for r in rows if not bool(r["success"])])]:
        # A: task-equal
        rowA={"subset":subset_name,"method":"task_equal","n_tasks":len(sub),"n_service_steps":int(sum(int(r["valid_mec_service_count"]) for r in sub))}
        for k in RESOURCE_KEYS:
            rowA[k]=mean([task_resource_value(r,k) for r in sub])
        out.append(rowA)
        # B: valid service step-weighted
        rowB={"subset":subset_name,"method":"step_weighted","n_tasks":len(sub),"n_service_steps":int(sum(int(r["valid_mec_service_count"]) for r in sub))}
        Tsum=sum(int(r["valid_mec_service_count"]) for r in sub)
        for k in RESOURCE_KEYS:
            vals=[]; wts=[]
            for r in sub:
                v=task_resource_value(r,k); T=int(r["valid_mec_service_count"])
                if v is not None and isinstance(v,(int,float)) and math.isfinite(float(v)) and T>0:
                    vals.append(float(v)); wts.append(T)
            rowB[k]=float(np.average(vals,weights=wts)) if vals and sum(wts)>0 else None
        out.append(rowB)
    return out

def energy_stats(rows,algo,subset_name):
    sub=rows if subset_name=="all" else ([r for r in rows if bool(r["success"])] if subset_name=="success" else [r for r in rows if not bool(r["success"])])
    n=len(sub); succ=[r for r in sub if bool(r["success"])]
    total_sum=sum(float(r["total_task_energy_j"]) for r in sub)
    comps={k:sum(float(r[k]) for r in sub) for k in ["transmission_energy_j","hovering_energy_j","encoding_energy_j","service_energy_j","motion_energy_j","forward_energy_j","turn_energy_j","extra_energy_j"]}
    ev=sum(int((r.get("resource_feasibility_flags") or {}).get("energy_budget_violation_count",0)) for r in sub)
    ev_tasks=sum(1 for r in sub if int(r.get("energy_budget_violation_count",0))>0)
    erf=sum(1 for r in sub if bool(r.get("energy_related_failure")))
    cand_e=sum(int(r.get("candidate_energy_infeasible_count",0)) for r in sub)
    cand_e_tasks=sum(1 for r in sub if int(r.get("candidate_energy_infeasible_count",0))>0)
    cand_d=sum(int(r.get("candidate_deadline_infeasible_count",0)) for r in sub)
    dl=sum(int((r.get("resource_feasibility_flags") or {}).get("deadline_violation_count",0)) for r in sub)
    oob=sum(int(r.get("power_bandwidth_oob_steps",0)) for r in sub)
    inv=sum(int((r.get("resource_feasibility_flags") or {}).get("invalid_mec_action_count",0)) for r in sub)
    rca=sum(int(r.get("resource_constraint_active_steps",0)) for r in sub)
    proj=sum(int(r.get("projection_flag_steps",0)) for r in sub)
    term=Counter(str(r.get("termination_reason")) for r in sub)
    row={"algorithm":algo,"Algorithm":dc.LABELS[algo],"subset":subset_name,"n_tasks":n,"n_success":len(succ),"n_failure":n-len(succ),
      "mean_task_total_energy_j":mean([r["total_task_energy_j"] for r in sub]),"max_task_total_energy_j":maxe([r["total_task_energy_j"] for r in sub]),
      "mean_success_task_energy_j":mean([r["total_task_energy_j"] for r in succ]) if succ else None,"mean_failure_task_energy_j":mean([r["total_task_energy_j"] for r in sub if not bool(r["success"])]),
      "mean_transmission_energy_j":mean([r["transmission_energy_j"] for r in sub]),"mean_hovering_energy_j":mean([r["hovering_energy_j"] for r in sub]),
      "mean_encoding_energy_j":mean([r["encoding_energy_j"] for r in sub]),"mean_service_energy_j":mean([r["service_energy_j"] for r in sub]),
      "mean_motion_energy_j":mean([r["motion_energy_j"] for r in sub]),"mean_forward_energy_j":mean([r["forward_energy_j"] for r in sub]),
      "mean_turn_energy_j":mean([r["turn_energy_j"] for r in sub]),"mean_extra_energy_j":mean([r["extra_energy_j"] for r in sub]),
      "total_task_energy_sum_j":total_sum,"total_transmission_energy_j":comps["transmission_energy_j"],"total_hovering_energy_j":comps["hovering_energy_j"],
      "transmission_energy_share":(comps["transmission_energy_j"]/total_sum if total_sum>0 else None),"hovering_energy_share":(comps["hovering_energy_j"]/total_sum if total_sum>0 else None),
      "encoding_energy_share":(comps["encoding_energy_j"]/total_sum if total_sum>0 else None),"service_energy_share":(comps["service_energy_j"]/total_sum if total_sum>0 else None),
      "motion_energy_share":(comps["motion_energy_j"]/total_sum if total_sum>0 else None),
      "min_remaining_energy_j":mine([r["remaining_energy_j"] for r in sub]),"mean_remaining_energy_j":mean([r["remaining_energy_j"] for r in sub]),
      "max_battery_usage_ratio":maxe([r["battery_usage_ratio"] for r in sub]),"mean_battery_usage_ratio":mean([r["battery_usage_ratio"] for r in sub]),
      "energy_budget_violation_events":int(ev),"tasks_with_energy_budget_violation":int(ev_tasks),"energy_related_failure_tasks":int(erf),
      "energy_related_failure_rate":(erf/n if n else None),"candidate_energy_infeasible_events":int(cand_e),"candidate_energy_infeasible_tasks":int(cand_e_tasks),
      "candidate_deadline_infeasible_events":int(cand_d),"deadline_violation_events":int(dl),"power_bandwidth_oob_events":int(oob),"invalid_mec_action_events":int(inv),
      "resource_constraint_active_steps":int(rca),"projection_flag_steps":int(proj),
      "max_energy_identity_error":maxe([r.get("energy_identity_abs_error") for r in sub]),"max_reward_identity_error":maxe([r.get("reward_identity_error") for r in sub]),
      "max_step_reward_sum_error":maxe([r.get("step_reward_sum_error") for r in sub]),"max_sle_formula_error":None,
      "termination_reasons":json.dumps(dict(term),ensure_ascii=False)}
    return row

def main():
    dc.ensure_dirs(); t0=time.time()
    # require all jobs
    missing=[]
    for a in dc.ALGOS:
        for ep in dc.EPS:
            try: load_job_rows("dev300",a,ep)
            except Exception as e: missing.append(f"dev300/{a}/ep{ep}: {e}")
    sel=dc.read_json(dc.DEV/"selected_checkpoints.json",{}) or {}
    for a in dc.ALGOS:
        if not sel.get(a,{}).get("ready"): missing.append(f"selection missing {a}")
        else:
            ep=int(sel[a]["selected_episode"])
            try: load_job_rows("val_seen",a,ep)
            except Exception as e: missing.append(f"val_seen/{a}/ep{ep}: {e}")
    if missing: print(json.dumps({"ok":False,"missing":missing},ensure_ascii=False,indent=1)); return 2
    # 1) dev candidates full metrics
    devrows=[]; all_dev_task_rows=[]
    for a in dc.ALGOS:
        rank_rows={}
        if (dc.DEV/f"c1_ranking_{a}.csv").exists():
            with open(dc.DEV/f"c1_ranking_{a}.csv",newline="",encoding="utf-8") as f:
                for r in csv.DictReader(f): rank_rows[int(r["episode"])]=r
        for ep in dc.EPS:
            rows,_=load_job_rows("dev300",a,ep); m=dc.compute_metrics(rows)
            rs=resource_stats(rows); rsA=next(x for x in rs if x["subset"]=="all" and x["method"]=="task_equal"); rsB=next(x for x in rs if x["subset"]=="all" and x["method"]=="step_weighted")
            en=energy_stats(rows,a,"all")
            rr=rank_rows.get(ep,{})
            devrows.append({"algorithm":a,"Algorithm":dc.LABELS[a],"episode":ep,"checkpoint_sha256":(dc.read_json(dc.server_job_dir("dev300",a,ep)/"complete.json",{}) or {}).get("checkpoint_sha256"),
              "dev300_n":len(rows),"avg_reward":m["avg_reward"],"sr":m["sr"],"sr_pct":m["sr_pct"],"n_success":m["n_success"],"n_failure":m["n_failure"],"n_zero_service":m["n_zero_service"],
              "success_avg_single_step_latency_ms":m["success_avg_single_step_latency_ms"],"success_avg_cumulative_latency_ms":m["success_avg_cumulative_latency_ms"],
              "sle":m["sle"],"sle_independent_formula":m["sle_independent_formula"],"sle_formula_error":m["sle_formula_error"],
              "step_weighted_success_latency_ms_supplementary":m["step_weighted_success_latency_ms_supplementary"],
              "c1_rank":rr.get("c1_rank"),"selected":rr.get("selected"),
              "mean_power_w_task_equal":rsA["mean_power_w"],"mean_bandwidth_mhz_task_equal":rsA["mean_bandwidth_mhz"],"power_sat95_task_equal":rsA["power_sat95"],"bandwidth_sat95_task_equal":rsA["bandwidth_sat95"],"joint_sat95_task_equal":rsA["joint_sat95"],"joint_exact_max_task_equal":rsA["joint_exact_max"],
              "mean_power_w_step_weighted":rsB["mean_power_w"],"mean_bandwidth_mhz_step_weighted":rsB["mean_bandwidth_mhz"],"joint_sat95_step_weighted":rsB["joint_sat95"],"joint_exact_max_step_weighted":rsB["joint_exact_max"],
              "mean_task_total_energy_j":en["mean_task_total_energy_j"],"max_task_total_energy_j":en["max_task_total_energy_j"],"min_remaining_energy_j":en["min_remaining_energy_j"],
              "mean_transmission_energy_j":en["mean_transmission_energy_j"],"mean_hovering_energy_j":en["mean_hovering_energy_j"],"mean_service_energy_j":en["mean_service_energy_j"],"mean_motion_energy_j":en["mean_motion_energy_j"],
              "energy_budget_violation_events":en["energy_budget_violation_events"],"energy_related_failure_tasks":en["energy_related_failure_tasks"],"candidate_energy_infeasible_events":en["candidate_energy_infeasible_events"],
              "power_bandwidth_oob_events":en["power_bandwidth_oob_events"],"deadline_violation_events":en["deadline_violation_events"],
              "max_energy_identity_error":en["max_energy_identity_error"],"max_reward_identity_error":en["max_reward_identity_error"],"termination_reasons":en["termination_reasons"]})
            for r in rows:
                r2=dict(r); r2["resource_feasibility_flags"]=json.dumps(r.get("resource_feasibility_flags"),ensure_ascii=False); r2["selected_mec_counts"]=json.dumps(r.get("selected_mec_counts"),ensure_ascii=False); r2["selected_expert_counts"]=json.dumps(r.get("selected_expert_counts"),ensure_ascii=False)
                all_dev_task_rows.append(r2)
    # write dev full csv & combined task csv
    with open(dc.DATA/"dev300_candidate_metrics_full.csv","w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(devrows[0].keys())); w.writeheader(); [w.writerow(r) for r in devrows]
    with open(dc.DATA/"dev300_task_level_all.csv","w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(all_dev_task_rows[0].keys()),extrasaction="ignore"); w.writeheader(); [w.writerow(r) for r in all_dev_task_rows]
    # 2) Val-Seen summaries + resource/energy tables
    val_metrics=[]; res_rows=[]; energy_rows=[]; all_val_task_rows=[]; per_algo_rows={}; per_algo_res={}; per_algo_energy={}
    for a in dc.ALGOS:
        ep=int(sel[a]["selected_episode"]); rows,_=load_job_rows("val_seen",a,ep); per_algo_rows[a]=rows
        m=dc.compute_metrics(rows); per_algo_res[a]=resource_stats(rows)
        ens=[energy_stats(rows,a,s) for s in ["all","success","failure"]]; per_algo_energy[a]={r["subset"]:r for r in ens}
        # LCSR supplementary
        l=[float(r["cumulative_e2e_ms"])/max(int(r["valid_mec_service_count"]),1) for r in rows if bool(r["success"]) and int(r["valid_mec_service_count"])>0]
        larr=np.asarray(l,np.float64)
        vm={"algorithm":a,"Algorithm":dc.LABELS[a],"checkpoint_episode":ep,"checkpoint_sha256":sel[a]["selected_checkpoint_sha256"],"n":m["n"],"avg_reward":m["avg_reward"],
          "sr":m["sr"],"sr_pct":m["sr_pct"],"n_success":m["n_success"],"n_failure":m["n_failure"],"n_zero_service":m["n_zero_service"],
          "success_avg_single_step_latency_ms":m["success_avg_single_step_latency_ms"],"success_avg_cumulative_latency_ms":m["success_avg_cumulative_latency_ms"],
          "success_avg_cumulative_latency_s":m["success_avg_cumulative_latency_s"],"sle":m["sle"],"sle_independent_formula":m["sle_independent_formula"],"sle_formula_error":m["sle_formula_error"],
          "step_weighted_success_latency_ms_supplementary":m["step_weighted_success_latency_ms_supplementary"],
          "lcsr_100":float(np.sum(larr<=100)/len(rows)) if len(rows) else None,"lcsr_120":float(np.sum(larr<=120)/len(rows)) if len(rows) else None,
          "lcsr_150":float(np.sum(larr<=150)/len(rows)) if len(rows) else None,"lcsr_200":float(np.sum(larr<=200)/len(rows)) if len(rows) else None,
          "max_energy_identity_error":maxe([r.get("energy_identity_abs_error") for r in rows]),
          "max_reward_identity_error":maxe([r.get("reward_identity_error") for r in rows]),"max_step_reward_sum_error":maxe([r.get("step_reward_sum_error") for r in rows]),
          "max_sle_formula_error":m["sle_formula_error"]}
        # merge resource task_equal all for convenience
        rsA=next(x for x in per_algo_res[a] if x["subset"]=="all" and x["method"]=="task_equal"); rsB=next(x for x in per_algo_res[a] if x["subset"]=="all" and x["method"]=="step_weighted")
        for k in ["mean_power_w","mean_bandwidth_mhz","power_sat90","power_sat95","power_sat99","bandwidth_sat90","bandwidth_sat95","bandwidth_sat99","joint_sat90","joint_sat95","joint_sat99","joint_exact_max","mean_uplink_rate_bps","mean_uplink_latency_ms","mean_service_latency_ms","mean_uav_encoding_latency_ms","mean_mec_inference_latency_ms"]:
            vm[k+"_task_equal"]=rsA[k]; vm[k+"_step_weighted"]=rsB[k]
        enall=per_algo_energy[a]["all"]
        for k in ["mean_task_total_energy_j","max_task_total_energy_j","mean_success_task_energy_j","mean_transmission_energy_j","mean_hovering_energy_j","mean_encoding_energy_j","mean_service_energy_j","mean_motion_energy_j","min_remaining_energy_j","max_battery_usage_ratio","energy_budget_violation_events","energy_related_failure_tasks","candidate_energy_infeasible_events","candidate_deadline_infeasible_events","deadline_violation_events","power_bandwidth_oob_events","transmission_energy_share","hovering_energy_share","encoding_energy_share","service_energy_share","motion_energy_share"]:
            vm[k]=enall[k]
        val_metrics.append(vm)
        for rs in per_algo_res[a]:
            rr={"algorithm":a,"Algorithm":dc.LABELS[a],**rs}; res_rows.append(rr)
        for en in ens: energy_rows.append(en)
        for r in rows:
            r2=dict(r); r2["resource_feasibility_flags"]=json.dumps(r.get("resource_feasibility_flags"),ensure_ascii=False); r2["selected_mec_counts"]=json.dumps(r.get("selected_mec_counts"),ensure_ascii=False); r2["selected_expert_counts"]=json.dumps(r.get("selected_expert_counts"),ensure_ascii=False)
            all_val_task_rows.append(r2)
    # rankings
    def add_rank(key,rev,label):
        arr=sorted(val_metrics,key=lambda x:(x[key] if x[key] is not None else (-1e9 if rev else 1e9)),reverse=rev)
        for i,v in enumerate(arr,1): v[label]=i
    add_rank("avg_reward",True,"rank_avg_reward"); add_rank("sle",True,"rank_sle"); add_rank("sr",True,"rank_sr"); add_rank("success_avg_single_step_latency_ms",False,"rank_success_latency")
    with open(dc.DATA/"val_seen_metrics_summary.csv","w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(val_metrics[0].keys())); w.writeheader(); [w.writerow(r) for r in val_metrics]
    # resource and energy CSVs: include algorithm columns
    res_cols=["algorithm","Algorithm"]+[k for k in res_rows[0].keys() if k not in ("algorithm","Algorithm")]
    with open(dc.DATA/"val_seen_resource_stats.csv","w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=res_cols); w.writeheader(); [w.writerow(r) for r in res_rows]
    en_cols=["algorithm","Algorithm"]+[k for k in energy_rows[0].keys() if k not in ("algorithm","Algorithm")]
    with open(dc.DATA/"val_seen_energy_stats.csv","w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=en_cols); w.writeheader(); [w.writerow(r) for r in energy_rows]
    with open(dc.DATA/"val_seen_task_level_all.csv","w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(all_val_task_rows[0].keys()),extrasaction="ignore"); w.writeheader(); [w.writerow(r) for r in all_val_task_rows]
    # 3) training reference metrics (last500 raw + C1 selected 500-window)
    tr_rows=[]
    import j_export as je
    for a in dc.ALGOS:
        histp=Path(dc.CONFIG["algorithms"][a]["full_history"])
        rows=je.load_rows(histp.parent)
        sel_ep=int(sel[a]["selected_episode"])
        segments=[("last500_ep5501_6000",5501,6000),("c1_selected_500window",max(1,sel_ep-499),sel_ep)]
        for seg,s,e in segments:
            m=je.summarize_window(rows,s,e)
            sub=[r for r in rows if s<=int(r.get("episode",0))<=e]
            dsuc=[float(r.get("D_i_ms",r.get("cumulative_e2e_ms"))) for r in sub if bool(r.get("success")) and (r.get("D_i_ms",r.get("cumulative_e2e_ms")) is not None)]
            tr_rows.append({"algorithm":a,"Algorithm":dc.LABELS[a],"segment":seg,"episode_start":s,"episode_end":e,"n":m.get("n"),
              "avg_reward":m.get("reward_mean"),"reward_std":m.get("reward_std"),"sr":(m.get("sr")), "sr_pct":m.get("sr_pct"),
              "success_avg_single_step_latency_ms":m.get("L_success_ms"),"success_avg_cumulative_latency_ms":(float(np.mean(dsuc)) if dsuc else None),
              "sle":m.get("training_sle"),"mean_power_w":m.get("mean_power_w"),"mean_bandwidth_mhz":m.get("mean_bandwidth_mhz"),
              "joint_sat95":m.get("joint_sat95"),"source_history":str(histp),"source_history_sha256":dc.sha256_file(histp)})
    with open(dc.DATA/"training_reference_metrics.csv","w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(tr_rows[0].keys())); w.writeheader(); [w.writerow(r) for r in tr_rows]
    # 4) Q&A observational stats
    def pearson(x,y):
        x=np.asarray(x,np.float64); y=np.asarray(y,np.float64); ok=np.isfinite(x)&np.isfinite(y); x=x[ok]; y=y[ok]
        if len(x)<3 or x.std()<1e-12 or y.std()<1e-12: return None
        return float(np.corrcoef(x,y)[0,1])
    def spearman(x,y):
        x=np.asarray(x,np.float64); y=np.asarray(y,np.float64); ok=np.isfinite(x)&np.isfinite(y); x=x[ok]; y=y[ok]
        if len(x)<3: return None
        rx=np.argsort(np.argsort(x)).astype(float); ry=np.argsort(np.argsort(y)).astype(float)
        return pearson(rx,ry)
    allv=[r for a in dc.ALGOS for r in per_algo_rows[a]]
    qstats={}
    for a in dc.ALGOS:
        rows=per_algo_rows[a]; vm=next(x for x in val_metrics if x["algorithm"]==a); en=per_algo_energy[a]["all"]
        P=[float(r["mean_power_w"]) for r in rows if r.get("mean_power_w") is not None]
        B=[float(r["mean_bandwidth_mhz"]) for r in rows if r.get("mean_bandwidth_mhz") is not None]
        E=[float(r["total_task_energy_j"]) for r in rows]; H=[float(r["hovering_energy_j"]) for r in rows]
        TX=[float(r["transmission_energy_j"]) for r in rows]; MO=[float(r["motion_energy_j"]) for r in rows]
        SV=[float(r["service_energy_j"]) for r in rows]; T=[max(int(r["valid_mec_service_count"]),1) for r in rows]
        L=[float(r["mean_service_latency_ms"]) if r.get("mean_service_latency_ms") is not None else np.nan for r in rows]
        Hper=[h/t for h,t in zip(H,T)]; SVper=[s/t for s,t in zip(SV,T)]; TXper=[x/t for x,t in zip(TX,T)]
        qstats[a]={"mean_power_w":vm["mean_power_w_task_equal"],"mean_bandwidth_mhz":vm["mean_bandwidth_mhz_task_equal"],
          "joint_sat95":vm["joint_sat95_task_equal"],"joint_exact_max":vm["joint_exact_max_task_equal"],
          "mean_task_total_energy_j":en["mean_task_total_energy_j"],"mean_service_energy_j":en["mean_service_energy_j"],"mean_hovering_energy_j":en["mean_hovering_energy_j"],
          "mean_transmission_energy_j":en["mean_transmission_energy_j"],"mean_motion_energy_j":en["mean_motion_energy_j"],"mean_encoding_energy_j":en["mean_encoding_energy_j"],
          "transmission_energy_share":en["transmission_energy_share"],"hovering_energy_share":en["hovering_energy_share"],"service_energy_share":en["service_energy_share"],"motion_energy_share":en["motion_energy_share"],
          "mean_remaining_energy_j":en["mean_remaining_energy_j"],"min_remaining_energy_j":en["min_remaining_energy_j"],"max_battery_usage_ratio":en["max_battery_usage_ratio"],"mean_battery_usage_ratio":en["mean_battery_usage_ratio"],
          "corr_power_total_energy":pearson(P,E),"corr_bandwidth_total_energy":pearson(B,E),"corr_power_motion_energy":pearson(P,MO),"corr_power_service_latency":pearson(P,L),
          "corr_power_hover_per_step":pearson(P,Hper),"corr_power_service_energy_per_step":pearson(P,SVper),"corr_power_tx_energy_per_step":pearson(P,TXper),
          "corr_service_latency_hover_per_step":pearson(L,Hper),"corr_service_latency_service_energy_per_step":pearson(L,SVper),
          "spearman_power_total_energy":spearman(P,E),"spearman_power_hover_per_step":spearman(P,Hper),
          "energy_budget_violation_events":en["energy_budget_violation_events"],"energy_related_failure_tasks":en["energy_related_failure_tasks"],
          "candidate_energy_infeasible_events":en["candidate_energy_infeasible_events"],"deadline_violation_events":en["deadline_violation_events"],"power_bandwidth_oob_events":en["power_bandwidth_oob_events"],
          "lcsr_100":vm["lcsr_100"],"lcsr_120":vm["lcsr_120"],"lcsr_150":vm["lcsr_150"],"lcsr_200":vm["lcsr_200"]}
    # combined all-task correlations
    qall={"corr_power_total_energy":pearson([float(r["mean_power_w"]) for r in allv],[float(r["total_task_energy_j"]) for r in allv]),
          "corr_bandwidth_total_energy":pearson([float(r["mean_bandwidth_mhz"]) for r in allv],[float(r["total_task_energy_j"]) for r in allv]),
          "corr_power_hover_per_step":pearson([float(r["mean_power_w"]) for r in allv],[float(r["hovering_energy_j"])/max(int(r["valid_mec_service_count"]),1) for r in allv]),
          "corr_power_service_latency":pearson([float(r["mean_power_w"]) for r in allv],[float(r["mean_service_latency_ms"]) if r.get("mean_service_latency_ms") is not None else np.nan for r in allv])}
    # training ranks vs val ranks
    tr_by={}
    for r in tr_rows:
        if r["segment"]=="last500_ep5501_6000": tr_by[r["algorithm"]]=r
    compare={}
    for a in dc.ALGOS:
        vm=next(x for x in val_metrics if x["algorithm"]==a); tr=tr_by[a]
        compare[a]={"training_last500":{"avg_reward":tr["avg_reward"],"sr_pct":tr["sr_pct"],"success_avg_single_step_latency_ms":tr["success_avg_single_step_latency_ms"],"sle":tr["sle"]},
          "val_seen":{"avg_reward":vm["avg_reward"],"sr_pct":vm["sr_pct"],"success_avg_single_step_latency_ms":vm["success_avg_single_step_latency_ms"],"sle":vm["sle"]},
          "delta_val_minus_training":{"avg_reward":vm["avg_reward"]-tr["avg_reward"],"sr_pct":vm["sr_pct"]-tr["sr_pct"],"success_avg_single_step_latency_ms":vm["success_avg_single_step_latency_ms"]-tr["success_avg_single_step_latency_ms"],"sle":vm["sle"]-tr["sle"]}}
    answers={"time":dc.now_bjt(),"per_algorithm":qstats,"combined_task_level":qall,
      "training_vs_val":compare,"training_reference":tr_rows,"selected":{a:{"episode":int(sel[a]["selected_episode"]),"sha256":sel[a]["selected_checkpoint_sha256"]} for a in dc.ALGOS},
      "validation":{"all_dev_18_complete":True,"all_val_3_complete":True,"n_dev_tasks":18*300,"n_val_tasks":3*2498,"energy_identity_max_error":maxe([r["max_energy_identity_error"] for r in devrows]+[v["max_energy_identity_error"] for v in val_metrics]),
        "reward_identity_max_error":maxe([r["max_reward_identity_error"] for r in devrows]+[v["max_reward_identity_error"] for v in val_metrics]),
        "sle_formula_max_error":maxe([r["max_sle_formula_error"] for r in val_metrics])}}
    dc.write_json_atomic(dc.DATA/"analysis_answers.json",answers)
    dc.write_json_atomic(dc.DATA/"val_seen_metrics_summary.json",{"time":dc.now_bjt(),"metrics":val_metrics,"resource_stats":res_rows,"energy_stats":energy_rows})
    # summary markdown
    L=["# K12-Joint-D Analysis Summary","",f"- Generated: {dc.now_bjt()} (Beijing)","- Running status: evaluation complete; all 18 Dev-300 candidate journals (5400 tasks) and 3 Val-Seen journals (7494 tasks) audited and analyzed; ETA: final report/figures remaining.",""]
    L += ["## Val-Seen 2498 full closed-loop results","","| Algo | Ckpt ep | Avg Reward | SR% | Success single-step L (ms) | Success cumulative L (ms) | SLE | Mean P (W) | Mean B (MHz) | JointSat95 | JointExactMax | Mean task energy (J) | Mean tx energy (J) | Min remaining energy (J) |","|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for v in val_metrics:
        L.append(f"| {v['Algorithm']} | {v['checkpoint_episode']} | {v['avg_reward']:.6f} | {v['sr_pct']:.2f} | {v['success_avg_single_step_latency_ms']:.3f} | {v['success_avg_cumulative_latency_ms']:.3f} | {v['sle']:.6f} | {v['mean_power_w_task_equal']:.4f} | {v['mean_bandwidth_mhz_task_equal']:.4f} | {100*v['joint_sat95_task_equal']:.2f}% | {100*v['joint_exact_max_task_equal']:.2f}% | {v['mean_task_total_energy_j']:.2f} | {v['mean_transmission_energy_j']:.4f} | {v['min_remaining_energy_j']:.2f} |")
    L += ["","Training last500 vs Val-Seen:","","| Algo | Train Reward | Val Reward | Train SR% | Val SR% | Train L | Val L | Train SLE | Val SLE |","|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a in dc.ALGOS:
        c=compare[a]; t=c["training_last500"]; v=c["val_seen"]
        L.append(f"| {dc.LABELS[a]} | {t['avg_reward']:.4f} | {v['avg_reward']:.4f} | {t['sr_pct']:.2f} | {v['sr_pct']:.2f} | {t['success_avg_single_step_latency_ms']:.2f} | {v['success_avg_single_step_latency_ms']:.2f} | {t['sle']:.4f} | {v['sle']:.4f} |")
    L += ["","See `data/val_seen_metrics_summary.csv`, `val_seen_resource_stats.csv`, `val_seen_energy_stats.csv`, `dev300_candidate_metrics_full.csv`, `training_reference_metrics.csv`, `analysis_answers.json`.",""]
    dc.write_text_atomic(dc.REPORTS/"ANALYSIS_SUMMARY.md","\n".join(L))
    print(json.dumps({"ok":True,"dev_rows":len(devrows),"val_rows":len(val_metrics),"selected":{a:int(sel[a]["selected_episode"]) for a in dc.ALGOS},"elapsed":time.time()-t0},ensure_ascii=False,indent=1)); return 0
if __name__=="__main__": sys.exit(main())
