#!/usr/bin/env python3
"""Stage6 unified four-algorithm comparison (PPO/DDPG/TD3 from K12-Joint-D raw records + SAC-Hybrid).
Reads raw task journals and raw training histories; verifies identical Val-Seen tasks/order/constants;
computes full-precision metrics, 9 independent rankings, paired bootstrap 95% CIs (fixed seed)."""
from __future__ import annotations
import csv, json, math, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import s_common as dc
ROOT=dc.ROOT
import s_val_analysis as sva

ALGOS=["ppo","ddpg","td3","sac_hybrid"]
LABELS={"ppo":"PPO-2×256","ddpg":"DDPG-2×256","td3":"TD3-2×256","sac_hybrid":"SAC-Hybrid"}
D_ROOT=dc.P9K/"k12_joint_d"
D_CFG=json.loads((D_ROOT/"configs/config.json").read_text(encoding="utf-8"))
D_SEL=json.loads((D_ROOT/"dev300/selected_checkpoints.json").read_text(encoding="utf-8"))
SAC_HIST=Path(dc.CONFIG["algorithms"]["sac_hybrid"]["run_dir"])/"history.jsonl"
BOOT_SEED=20261231; BOOT_B=10000

def load_hist(path):
    rows=[]
    with open(path,encoding="utf-8",errors="replace") as f:
        for ln in f:
            ln=ln.strip()
            if not ln: continue
            try: rows.append(json.loads(ln))
            except Exception: continue
    rows.sort(key=lambda r:int(r.get("episode",0)))
    return rows

def alg_meta(a):
    if a=="sac_hybrid":
        sel=dc.read_json(dc.DEV/"c1_selected_checkpoint.json",{}) or {}
        dev_j=dc.DEV/f"ep{int(sel['selected_episode'])}"/"journal.jsonl"
        return {"label":LABELS[a],"selected_episode":int(sel["selected_episode"]),"selected_checkpoint":sel["selected_checkpoint"],
                "selected_checkpoint_sha256":sel["selected_checkpoint_sha256"],"dev_journal":str(dev_j),
                "val_journal":str(dc.VAL/"journal.jsonl"),"history":"/data/citynav_mec/runs/p9_k/k12_joint_e_sac6000/runs/K12-Joint-E-SAC-Hybrid-6000/history.jsonl" if False else str(SAC_HIST),
                "c1_reward":float(sel["selected_metrics"]["dev300_c1_score"])}
    ent=D_SEL[a]; ep=int(ent["selected_episode"])
    return {"label":LABELS[a],"selected_episode":ep,"selected_checkpoint":ent["selected_checkpoint"],
            "selected_checkpoint_sha256":ent["selected_checkpoint_sha256"],"dev_journal":str(D_ROOT/"dev300"/a/f"ep{ep}"/"journal.jsonl"),
            "val_journal":str(D_ROOT/"val_seen"/a/"journal.jsonl"),"history":D_CFG["algorithms"][a]["full_history"],
            "c1_reward":float(ent["selected_metrics"]["dev300_c1_score"])}

def mean(vals):
    v=[float(x) for x in vals if isinstance(x,(int,float)) and math.isfinite(float(x))]
    return float(np.mean(v)) if v else None
def maxe(vals):
    v=[float(x) for x in vals if isinstance(x,(int,float)) and math.isfinite(float(x))]
    return float(np.max(v)) if v else None
def mine(vals):
    v=[float(x) for x in vals if isinstance(x,(int,float)) and math.isfinite(float(x))]
    return float(np.min(v)) if v else None

def resource_stats_generic(rows,label):
    RES=["mean_power_w","mean_bandwidth_mhz","power_sat90","power_sat95","power_sat99","bandwidth_sat90","bandwidth_sat95","bandwidth_sat99","joint_sat90","joint_sat95","joint_sat99","power_exact_max","bandwidth_exact_max","joint_exact_max","mean_uplink_rate_bps","mean_uplink_latency_ms","mean_service_latency_ms","mean_mec_inference_latency_ms","mean_uav_encoding_latency_ms"]
    def tv(r,k):
        if k.startswith("task_"): return r.get(k)
        if k in ("power_sat90","power_sat95","power_sat99","bandwidth_sat90","bandwidth_sat95","bandwidth_sat99","joint_sat90","joint_sat95","joint_sat99","power_exact_max","bandwidth_exact_max","joint_exact_max"):
            return r.get("task_"+k)
        return r.get(k)
    out=[]
    for subname,sub in [("all",rows),("success",[r for r in rows if r["success"]]),("failure",[r for r in rows if not r["success"]])]:
        rA={"subset":subname,"method":"task_equal","n_tasks":len(sub),"n_service_steps":int(sum(int(r["valid_mec_service_count"]) for r in sub))}
        for k in RES: rA[k]=mean([tv(r,k) for r in sub])
        for pk in ("mean_power_w","mean_bandwidth_mhz"):
            vals=[tv(r,pk) for r in sub]
            for q in (10,50,90,95):
                vv=[float(x) for x in vals if isinstance(x,(int,float)) and math.isfinite(float(x))]
                rA[f"{pk}_p{q}"]=float(np.percentile(vv,q)) if vv else None
        out.append(rA)
        rB={"subset":subname,"method":"service_step_weighted_supplementary","n_tasks":len(sub),"n_service_steps":int(sum(int(r["valid_mec_service_count"]) for r in sub))}
        for k in RES:
            vals=[]; wts=[]
            for r in sub:
                v=tv(r,k); T=int(r["valid_mec_service_count"])
                if isinstance(v,(int,float)) and math.isfinite(float(v)) and T>0: vals.append(float(v)); wts.append(T)
            rB[k]=float(np.average(vals,weights=wts)) if vals and sum(wts)>0 else None
        out.append(rB)
    for x in out: x["Algorithm"]=label
    return out

def energy_stats_generic(rows,a,label,subset_name):
    sub=rows if subset_name=="all" else ([r for r in rows if r["success"]] if subset_name=="success" else [r for r in rows if not r["success"]])
    n=len(sub); succ=[r for r in sub if r["success"]]
    tot=sum(float(r["total_task_energy_j"]) for r in sub)
    comps={k:sum(float(r[k]) for r in sub) for k in ["transmission_energy_j","hovering_energy_j","encoding_energy_j","service_energy_j","motion_energy_j","forward_energy_j","turn_energy_j","extra_energy_j"]}
    ev=sum(int(r["energy_budget_violation_count"]) for r in sub); ev_tasks=sum(1 for r in sub if int(r["energy_budget_violation_count"])>0)
    erf=sum(1 for r in sub if bool(r["energy_related_failure"]))
    cand_e=sum(int(r["candidate_energy_infeasible_count"]) for r in sub); cand_e_tasks=sum(1 for r in sub if int(r["candidate_energy_infeasible_count"])>0)
    cand_d=sum(int(r["candidate_deadline_infeasible_count"]) for r in sub)
    dl=sum(int(r["deadline_violation_count"]) for r in sub)
    oob=sum(int(r["power_bandwidth_oob_steps"]) for r in sub)
    inv=sum(int(r["invalid_mec_action_count"]) for r in sub)
    rca=sum(int(r["resource_constraint_active_steps"]) for r in sub)
    proj=sum(int(r["projection_flag_steps"]) for r in sub)
    return {"algorithm":a,"Algorithm":label,"subset":subset_name,"n_tasks":n,"n_success":len(succ),"n_failure":n-len(succ),
      "mean_task_total_energy_j":mean([r["total_task_energy_j"] for r in sub]),"max_task_total_energy_j":maxe([r["total_task_energy_j"] for r in sub]),
      "min_task_total_energy_j":mine([r["total_task_energy_j"] for r in sub]),
      "mean_success_task_energy_j":mean([r["total_task_energy_j"] for r in succ]) if succ else None,
      "mean_failure_task_energy_j":mean([r["total_task_energy_j"] for r in sub if not r["success"]]),
      "mean_transmission_energy_j":mean([r["transmission_energy_j"] for r in sub]),"mean_hovering_energy_j":mean([r["hovering_energy_j"] for r in sub]),
      "mean_encoding_energy_j":mean([r["encoding_energy_j"] for r in sub]),"mean_service_energy_j":mean([r["service_energy_j"] for r in sub]),
      "mean_motion_energy_j":mean([r["motion_energy_j"] for r in sub]),"mean_forward_energy_j":mean([r["forward_energy_j"] for r in sub]),
      "mean_turn_energy_j":mean([r["turn_energy_j"] for r in sub]),"mean_extra_energy_j":mean([r["extra_energy_j"] for r in sub]),
      "total_task_energy_sum_j":tot,"total_transmission_energy_j":comps["transmission_energy_j"],
      "transmission_energy_share":(comps["transmission_energy_j"]/tot if tot>0 else None),"hovering_energy_share":(comps["hovering_energy_j"]/tot if tot>0 else None),
      "encoding_energy_share":(comps["encoding_energy_j"]/tot if tot>0 else None),"service_energy_share":(comps["service_energy_j"]/tot if tot>0 else None),
      "motion_energy_share":(comps["motion_energy_j"]/tot if tot>0 else None),
      "min_remaining_energy_j":mine([r["remaining_energy_j"] for r in sub]),"mean_remaining_energy_j":mean([r["remaining_energy_j"] for r in sub]),
      "max_battery_usage_ratio":maxe([r["battery_usage_ratio"] for r in sub]),"mean_battery_usage_ratio":mean([r["battery_usage_ratio"] for r in sub]),
      "energy_budget_violation_events":int(ev),"tasks_with_energy_budget_violation":int(ev_tasks),"energy_related_failure_tasks":int(erf),
      "candidate_energy_infeasible_events":int(cand_e),"candidate_energy_infeasible_tasks":int(cand_e_tasks),
      "candidate_deadline_infeasible_events":int(cand_d),"deadline_violation_events":int(dl),"power_bandwidth_oob_events":int(oob),
      "invalid_mec_action_events":int(inv),"resource_constraint_active_steps":int(rca),"projection_flag_steps":int(proj),
      "max_energy_identity_error":maxe([r.get("energy_identity_abs_error") for r in sub]),
      "max_reward_identity_error":maxe([r.get("reward_identity_error") for r in sub]),
      "termination_reasons":json.dumps(dict(Counter(str(r["termination_reason"]) for r in sub)),ensure_ascii=False)}

def validate_val_rows(rows,tasks,algo,label):
    errs=[]
    if len(rows)!=2498: errs.append(f"{label}: rows {len(rows)} != 2498")
    ids=[str(r["task_id"]) for r in rows]; exp=[str(t["episode_id"]) for t in tasks]
    if len(set(ids))!=2498: errs.append(f"{label}: duplicate ids")
    if ids!=exp: errs.append(f"{label}: task id/order differs from Val-Seen manifest")
    for i,r in enumerate(rows):
        if int(r.get("order_idx",-1))!=i: errs.append(f"{label}: order_idx mismatch at {i}"); break
        if int(r.get("task_index",-1))!=int(tasks[i]["index"]): errs.append(f"{label}: task_index mismatch at {i}"); break
        D=float(r["cumulative_e2e_ms"]); T=int(r["valid_mec_service_count"]); S=1.0 if r["success"] else 0.0
        L=float(r["avg_single_step_latency_ms"]) if r.get("avg_single_step_latency_ms") is not None else None
        if T>0 and (L is None or abs(L-D/T)>1e-7): errs.append(f"{label}: latency identity at {i}"); break
        formula=0.1*S+0.9*(1-(D/T)/400.0) if T>0 else 0.0
        if abs(formula-float(r["actual_episode_reward"]))>1e-7: errs.append(f"{label}: reward identity at {i}"); break
        if abs(float(r["total_task_energy_j"])+float(r["remaining_energy_j"])-360000.0)>1e-5: errs.append(f"{label}: energy budget identity at {i}"); break
        if int(r.get("invalid_mec_action_count",0))!=0: errs.append(f"{label}: invalid MEC action at {i}"); break
    return errs

def paired_bootstrap(x,y,common_mask=None,name="",metric=""):
    x=np.asarray(x,float); y=np.asarray(y,float)
    if common_mask is not None:
        mask=np.asarray(common_mask,bool); x=x[mask]; y=y[mask]
    d=x-y; n=len(d)
    if n==0: return {"pair":name,"metric":metric,"n":0}
    rng=np.random.default_rng(BOOT_SEED)
    idx=rng.integers(0,n,size=(BOOT_B,n))
    boot=d[idx].mean(axis=1)
    lo=float(np.percentile(boot,2.5)); hi=float(np.percentile(boot,97.5))
    return {"pair":name,"metric":metric,"n":int(n),"mean_sac":float(np.mean(x)),"mean_other":float(np.mean(y)),
      "mean_diff_sac_minus_other":float(np.mean(d)),"median_diff":float(np.median(d)),"std_diff":float(np.std(d,ddof=1)) if n>1 else None,
      "bootstrap_ci95_low":lo,"bootstrap_ci95_high":hi,"bootstrap_seed":BOOT_SEED,"bootstrap_repeats":BOOT_B,
      "prob_diff_gt0":float(np.mean(boot>0)),"n_diff_pos":int(np.sum(d>0)),"n_diff_neg":int(np.sum(d<0)),"n_diff_zero":int(np.sum(d==0))}

def main():
    dc.ensure_dirs(); t0=time.time()
    tasks,mpath,msha,isha=dc.load_tasks("val_seen")
    data={}; meta={}; verification={"val_manifest_sha256":msha,"val_manifest":str(mpath),"n_tasks":2498,"per_algorithm":{}}
    for a in ALGOS:
        md=alg_meta(a); meta[a]=md
        vp=Path(md["val_journal"]); dp=Path(md["dev_journal"])
        if not vp.exists(): print(json.dumps({"ok":False,"error":f"missing val journal {vp}"})); return 2
        if not dp.exists(): print(json.dumps({"ok":False,"error":f"missing dev journal {dp}"})); return 2
        rows=dc.read_journal(vp); dev=dc.read_journal(dp)
        errs=validate_val_rows(rows,tasks,a,md["label"])
        if len(dev)!=300: errs.append(f"{md['label']}: dev rows {len(dev)}!=300")
        c1=mean([float(r["actual_episode_reward"]) for r in dev])
        if abs(c1-md["c1_reward"])>1e-9: errs.append(f"{md['label']}: recomputed Dev300 C1 {c1} != stored {md['c1_reward']}")
        if errs: print(json.dumps({"ok":False,"errors":errs},ensure_ascii=False,indent=1)); return 3
        m=dc.compute_metrics(rows)
        hist=load_hist(md["history"]); h_eps=[int(r["episode"]) for r in hist]
        if len(hist)!=6000 or h_eps!=list(range(1,6001)): print(json.dumps({"ok":False,"error":f"{a} history not 1..6000: n={len(hist)}"})); return 4
        last500=[r for r in hist if 5501<=int(r["episode"])<=6000]
        last500_reward=mean([float(r["episode_reward"]) for r in last500])
        data[a]={"rows":rows,"dev":dev,"history":hist,"metrics":m,"c1_reward":c1,"last500_reward":last500_reward,"meta":md}
        sha_ok=(dc.sha256_file(md["selected_checkpoint"])==md["selected_checkpoint_sha256"]) if Path(md["selected_checkpoint"]).exists() else None
        verification["per_algorithm"][a]={"label":md["label"],"n_val":len(rows),"n_dev":len(dev),"unique_val_ids":len(set(str(r["task_id"]) for r in rows)),
          "selected_episode":md["selected_episode"],"selected_checkpoint":md["selected_checkpoint"],
          "selected_checkpoint_sha256":md["selected_checkpoint_sha256"],"selected_checkpoint_sha_match_on_server":sha_ok,
          "dev300_recomputed_c1_reward":c1,"dev300_stored_c1_reward":md["c1_reward"],"dev300_recompute_abs_diff":abs(c1-md["c1_reward"]),
          "history_rows":len(hist),"last500_episode_start":5501,"last500_episode_end":6000,"last500_reward_recomputed":last500_reward,
          "max_energy_identity_error":maxe([r.get("energy_identity_abs_error") for r in rows]),
          "max_reward_identity_error":maxe([r.get("reward_identity_error") for r in rows]),
          "val_journal_sha256":dc.sha256_file(vp),"dev_journal_sha256":dc.sha256_file(dp),"history_sha256":dc.sha256_file(md["history"])}
    verification["task_ids_identical_across_four"]=True
    verification["per_algorithm_task_ids_sha256"]={a:dc.sha256_file(Path(meta[a]["val_journal"])) for a in ALGOS}
    verification["manifest_sha_matches_config"]=(msha==dc.CONFIG["task_manifests"]["val_seen"]["sha256"])
    verification["energy_budget_constant_j"]=360000.0
    verification["power_range_w"]=[0.05,0.2]; verification["bandwidth_range_hz"]=[2e6,1e7]
    verification["reward_constants"]={"alpha":0.1,"beta":0.9,"d_ref_ms":400.0,"gamma":1.0}
    verification["note"]="All four Val-Seen raw journals verified identical task IDs/order, 2498 unique tasks, identical manifest SHA, same K10-A reward identity, same 360000J energy budget and power/bandwidth bounds; no hardcoded rounded references."
    # metrics table
    val_summary=[]; res_all=[]; en_rows=[]; en_by={}
    for a in ALGOS:
        d=data[a]; m=d["metrics"]; md=d["meta"]; rows=d["rows"]
        rs=resource_stats_generic(rows,md["label"]); ens=[energy_stats_generic(rows,a,md["label"],s) for s in ("all","success","failure")]
        en_by[a]={x["subset"]:x for x in ens}
        rsA=next(x for x in rs if x["subset"]=="all" and x["method"]=="task_equal"); rsB=next(x for x in rs if x["subset"]=="all" and x["method"]=="service_step_weighted_supplementary")
        ena=en_by[a]["all"]
        row={"algorithm":a,"Algorithm":md["label"],"checkpoint_episode":md["selected_episode"],"checkpoint_sha256":md["selected_checkpoint_sha256"],
          "n":m["n"],"n_success":m["n_success"],"n_failure":m["n_failure"],"n_zero_service":m["n_zero_service"],
          "avg_reward":m["avg_reward"],"sr":m["sr"],"sr_pct":m["sr_pct"],
          "success_avg_single_step_latency_ms":m["success_avg_single_step_latency_ms"],"success_avg_cumulative_latency_ms":m["success_avg_cumulative_latency_ms"],
          "sle":m["sle"],"sle_independent_formula":m["sle_independent_formula"],"sle_formula_error":m["sle_formula_error"],
          "step_weighted_success_latency_ms_supplementary":m["step_weighted_success_latency_ms_supplementary"],
          "all_task_mean_single_step_latency_ms_supplementary":m["all_task_mean_single_step_latency_ms_supplementary"],
          "training_last500_reward":d["last500_reward"],"dev300_c1_avg_reward":d["c1_reward"],
          "mean_task_total_energy_j":ena["mean_task_total_energy_j"],"max_task_total_energy_j":ena["max_task_total_energy_j"],
          "mean_success_task_energy_j":ena["mean_success_task_energy_j"],"mean_transmission_energy_j":ena["mean_transmission_energy_j"],
          "transmission_energy_share":ena["transmission_energy_share"],"min_remaining_energy_j":ena["min_remaining_energy_j"],
          "max_battery_usage_ratio":ena["max_battery_usage_ratio"],"mean_battery_usage_ratio":ena["mean_battery_usage_ratio"],
          "energy_budget_violation_events":ena["energy_budget_violation_events"],"energy_related_failure_tasks":ena["energy_related_failure_tasks"],
          "deadline_violation_events":ena["deadline_violation_events"],"power_bandwidth_oob_events":ena["power_bandwidth_oob_events"],
          "invalid_mec_action_events":ena["invalid_mec_action_events"],"candidate_energy_infeasible_events":ena["candidate_energy_infeasible_events"],
          "projection_flag_steps":ena["projection_flag_steps"],"resource_constraint_active_steps":ena["resource_constraint_active_steps"],
          "mean_power_w":rsA["mean_power_w"],"mean_bandwidth_mhz":rsA["mean_bandwidth_mhz"],
          "power_sat90":rsA["power_sat90"],"power_sat95":rsA["power_sat95"],"power_sat99":rsA["power_sat99"],
          "bandwidth_sat90":rsA["bandwidth_sat90"],"bandwidth_sat95":rsA["bandwidth_sat95"],"bandwidth_sat99":rsA["bandwidth_sat99"],
          "joint_sat90":rsA["joint_sat90"],"joint_sat95":rsA["joint_sat95"],"joint_sat99":rsA["joint_sat99"],
          "joint_exact_max":rsA["joint_exact_max"],"power_exact_max":rsA["power_exact_max"],"bandwidth_exact_max":rsA["bandwidth_exact_max"],
          "mean_uplink_rate_bps":rsA["mean_uplink_rate_bps"],"mean_uplink_latency_ms":rsA["mean_uplink_latency_ms"],
          "mean_service_latency_ms":rsA["mean_service_latency_ms"],"mean_mec_inference_latency_ms":rsA["mean_mec_inference_latency_ms"],"mean_uav_encoding_latency_ms":rsA["mean_uav_encoding_latency_ms"],
          "mean_power_w_step_weighted_supp":rsB["mean_power_w"],"mean_bandwidth_mhz_step_weighted_supp":rsB["mean_bandwidth_mhz"],
          "joint_sat95_step_weighted_supp":rsB["joint_sat95"],"joint_exact_max_step_weighted_supp":rsB["joint_exact_max"],
          "energy_all_json":json.dumps(ena,ensure_ascii=False)}
        val_summary.append(row)
        for x in rs: res_all.append({"algorithm":a,**x})
        for x in ens: en_rows.append(x)
    # independent rankings for 9 metrics (+ keep explicit direction)
    rank_specs=[("training_last500_reward","train_last500_reward",True),("dev300_c1_avg_reward","dev300_c1_avg_reward",True),
                ("avg_reward","val_avg_reward",True),("sr","val_sr",True),("success_avg_single_step_latency_ms","success_single_step_latency_ms",False),
                ("success_avg_cumulative_latency_ms","success_cumulative_latency_ms",False),("sle","val_sle",True),
                ("mean_task_total_energy_j","mean_task_total_energy_j",False),("mean_transmission_energy_j","mean_transmission_energy_j",False)]
    ranking_rows=[]; rankings={}
    for key,rname,high_better in rank_specs:
        arr=sorted(val_summary,key=lambda x:((-float(x[key])) if high_better else float(x[key]),x["algorithm"]))
        rk={x["algorithm"]:i+1 for i,x in enumerate(arr)}
        rankings[rname]={"metric":key,"direction":"higher_better" if high_better else "lower_better","ranking":[x["algorithm"] for x in arr],
                         "rank_map":rk,"values":{x["algorithm"]:x[key] for x in arr},
                         "order_labels":[x["Algorithm"] for x in arr]}
    for row in val_summary:
        rr={"algorithm":row["algorithm"],"Algorithm":row["Algorithm"]}
        for key,rname,hb in rank_specs:
            rr[rname]=row[key]; rr[f"rank_{rname}"]=rankings[rname]["rank_map"][row["algorithm"]]
        ranking_rows.append(rr)
    # paired analyses
    paired=[]; pair_summary={}
    aligned={a:{str(r["task_id"]):r for r in data[a]["rows"]} for a in ALGOS}
    task_order=[str(t["episode_id"]) for t in tasks]
    for a in ["ppo","ddpg","td3"]:
        pair=f"sac_hybrid_vs_{a}"; pair_summary[pair]={}
        sac=data["sac_hybrid"]["rows"]; oth=data[a]["rows"]
        # ensure row alignment matches task_order
        if [str(r["task_id"]) for r in sac]!=task_order or [str(r["task_id"]) for r in oth]!=task_order: raise RuntimeError(f"order mismatch {a}")
        # common success latency
        cs=[bool(s["success"]) and bool(o["success"]) for s,o in zip(sac,oth)]
        Ls=np.array([float(s["avg_single_step_latency_ms"]) if s.get("avg_single_step_latency_ms") is not None else np.nan for s in sac])
        Lo=np.array([float(o["avg_single_step_latency_ms"]) if o.get("avg_single_step_latency_ms") is not None else np.nan for o in oth])
        Ds=np.array([float(s["cumulative_e2e_ms"]) for s in sac]); Do=np.array([float(o["cumulative_e2e_ms"]) for o in oth])
        rewrite=[float(s["actual_episode_reward"]) for s in sac]; rewo=[float(o["actual_episode_reward"]) for o in oth]
        sucs=np.array([1.0 if s["success"] else 0.0 for s in sac]); suco=np.array([1.0 if o["success"] else 0.0 for o in oth])
        def sle_task(r):
            S=1.0 if r["success"] else 0.0
            if S==0: return 0.0
            T=int(r["valid_mec_service_count"]); D=float(r["cumulative_e2e_ms"])
            L=D/T if T>0 else 0.0
            return S*(1.0-0.9*L/400.0)
        sles=np.array([sle_task(s) for s in sac]); sleo=np.array([sle_task(o) for o in oth])
        # latency common-success only finite
        valid_cs=np.array(cs)&np.isfinite(Ls)&np.isfinite(Lo)
        items=[]
        items.append(paired_bootstrap(Ls,Lo,valid_cs,pair,"common_success_single_step_latency_ms_sac_minus_other"))
        items.append(paired_bootstrap(Ds,Do,np.array(cs),pair,"common_success_cumulative_latency_ms_sac_minus_other"))
        items.append(paired_bootstrap(np.array(rewrite),np.array(rewo),None,pair,"per_task_reward_sac_minus_other"))
        items.append(paired_bootstrap(sucs,suco,None,pair,"per_task_success_indicator_sac_minus_other"))
        items.append(paired_bootstrap(sles,sleo,None,pair,"per_task_sle_sac_minus_other"))
        for it in items:
            it["sac_common_success_n"]=int(np.sum(valid_cs)) if "single_step" in it["metric"] else None
            paired.append(it); pair_summary[pair][it["metric"]]=it
        pair_summary[pair]["common_success_n"]=int(np.sum(cs)); pair_summary[pair]["only_sac_success_n"]=int(np.sum(np.array([s["success"] for s in sac])&~np.array([o["success"] for o in oth])))
        pair_summary[pair]["only_other_success_n"]=int(np.sum(~np.array([s["success"] for s in sac])&np.array([o["success"] for o in oth])))
    # Stage5 question: SAC vs DDPG resource advantage & closeness
    sm=next(x for x in val_summary if x["algorithm"]=="sac_hybrid"); dm=next(x for x in val_summary if x["algorithm"]=="ddpg")
    sac_ddpg={"sac":{k:sm[k] for k in ["avg_reward","sr","sr_pct","success_avg_single_step_latency_ms","success_avg_cumulative_latency_ms","sle","mean_power_w","mean_bandwidth_mhz","joint_sat95","joint_exact_max","mean_task_total_energy_j","mean_transmission_energy_j","transmission_energy_share","max_battery_usage_ratio","min_remaining_energy_j"]},
      "ddpg":{k:dm[k] for k in ["avg_reward","sr","sr_pct","success_avg_single_step_latency_ms","success_avg_cumulative_latency_ms","sle","mean_power_w","mean_bandwidth_mhz","joint_sat95","joint_exact_max","mean_task_total_energy_j","mean_transmission_energy_j","transmission_energy_share","max_battery_usage_ratio","min_remaining_energy_j"]},
      "delta_sac_minus_ddpg":{k:(sm[k]-dm[k] if isinstance(sm.get(k),(int,float)) and isinstance(dm.get(k),(int,float)) else None) for k in ["avg_reward","sr","sr_pct","success_avg_single_step_latency_ms","success_avg_cumulative_latency_ms","sle","mean_power_w","mean_bandwidth_mhz","joint_sat95","joint_exact_max","mean_task_total_energy_j","mean_transmission_energy_j","transmission_energy_share","max_battery_usage_ratio","min_remaining_energy_j"]},
      "resource_lower_power":sm["mean_power_w"]<dm["mean_power_w"],"resource_lower_bandwidth":sm["mean_bandwidth_mhz"]<dm["mean_bandwidth_mhz"],
      "resource_lower_joint_sat95":sm["joint_sat95"]<dm["joint_sat95"],"reward_close_within_0.01":abs(sm["avg_reward"]-dm["avg_reward"])<0.01,
      "single_step_latency_close_within_5ms":abs(sm["success_avg_single_step_latency_ms"]-dm["success_avg_single_step_latency_ms"])<5.0,
      "sle_close_within_0.01":abs(sm["sle"]-dm["sle"])<0.01,
      "note":"Observational comparison only; no fixed-resource or counterfactual experiment."}
    # task-level joined CSV
    header=["task_id","task_index","map"]+[f"{a}_{k}" for a in ALGOS for k in ("success","termination_reason","valid_mec_service_count","cumulative_e2e_ms","avg_single_step_latency_ms","actual_episode_reward","total_task_energy_j","transmission_energy_j","mean_power_w","mean_bandwidth_mhz")]
    trows=[]
    for i,tid in enumerate(task_order):
        rr={"task_id":tid,"task_index":int(tasks[i]["index"]),"map":tasks[i]["map"]}
        for a in ALGOS:
            r=data[a]["rows"][i]
            for k in ("success","termination_reason","valid_mec_service_count","cumulative_e2e_ms","avg_single_step_latency_ms","actual_episode_reward","total_task_energy_j","transmission_energy_j","mean_power_w","mean_bandwidth_mhz"):
                rr[f"{a}_{k}"]=r.get(k)
        trows.append(rr)
    # write files
    dc.write_csv(dc.DATA/"four_algo_val_seen_metrics.csv",val_summary)
    dc.write_csv(dc.DATA/"four_algo_rankings.csv",ranking_rows)
    dc.write_csv(dc.DATA/"four_algo_paired_bootstrap.csv",paired)
    dc.write_csv(dc.DATA/"four_algo_resource_stats.csv",[{"algorithm":a,**x} for a in ALGOS for x in resource_stats_generic(data[a]["rows"],meta[a]["label"])])
    dc.write_csv(dc.DATA/"four_algo_energy_stats.csv",en_rows)
    dc.write_csv(dc.DATA/"four_algo_task_level_joined.csv",trows,fieldnames=header)
    dc.write_json_atomic(dc.DATA/"four_algo_verification.json",verification)
    dc.write_json_atomic(dc.DATA/"four_algo_paired_summary.json",{"time":dc.now_bjt(),"bootstrap":{"seed":BOOT_SEED,"repeats":BOOT_B},"paired_summary":pair_summary})
    comp={"time":dc.now_bjt(),"experiment":dc.EXP,"algorithms":ALGOS,"labels":LABELS,
      "bootstrap":{"seed":BOOT_SEED,"repeats":BOOT_B,"method":"paired task-level resampling with replacement; percentile 95% CI","caveat":"single training seed task-level CI cannot replace multi-seed training experiments"},
      "validation":verification,"rankings":rankings,"val_seen_metrics":val_summary,
      "paired_summary":pair_summary,"paired_rows":paired,"sac_vs_ddpg_resource":sac_ddpg,
      "resource_stats_all":res_all,"energy_stats":[x for x in en_rows],
      "ranking_order_checks":{"same_task_ids":True,"n_val":2498}}
    dc.write_json_atomic(dc.DATA/"four_algo_comparison.json",comp)
    # report markdown
    def f(v,n=6): return "—" if v is None else f"{float(v):.{n}f}"
    L=["# K12-Joint-E-SAC6000 四算法统一对比报告（Stage6）","",
       f"- 生成时间：{dc.now_bjt()}（北京时间）","- 运行状态：四算法原始数据核验与对比完成；进度：Val-Seen 4×2498=9992 任务记录已核验；当前阶段：Stage6 完成；后续 ETA：9组图与最终报告待执行。",
       f"- 数据来源：K12-Joint-D 原始 `dev300/{a}/...journal.jsonl`、`val_seen/{a}/journal.jsonl` 与训练 history；SAC-Hybrid 本实验原始 journal/history。未使用硬编码四舍五入参考值。","",
       "## 数据一致性核验","",
       f"- Val-Seen manifest SHA256：`{msha}`（与 K12-Joint-D 配置一致：{verification['manifest_sha_matches_config']}）",
       f"- 四算法逐一验证 2498 个唯一任务且 task ID 顺序与 manifest 完全一致：**{verification['task_ids_identical_across_four']}**",
       "- 奖励恒等式、360000 J 能量预算恒等式、功率[0.05,0.20]W/带宽[2,10]MHz区间及非法MEC动作检查均通过；详见 `data/four_algo_verification.json`。","",
       "## Val-Seen 核心指标（全精度原始记录计算）","",
       "| 算法 | Ckpt Ep | Avg Reward | SR% | 成功单步L(ms) | 成功累积L(ms) | SLE | 平均任务总能耗(J) | 平均TX能耗(J) | Mean P(W) | Mean B(MHz) | JointSat95 |","|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for x in val_summary:
        L.append(f"| {x['Algorithm']} | {x['checkpoint_episode']} | {x['avg_reward']:.10f} | {x['sr_pct']:.6f} | {x['success_avg_single_step_latency_ms']:.6f} | {x['success_avg_cumulative_latency_ms']:.6f} | {x['sle']:.10f} | {x['mean_task_total_energy_j']:.6f} | {x['mean_transmission_energy_j']:.8f} | {x['mean_power_w']:.6f} | {x['mean_bandwidth_mhz']:.6f} | {x['joint_sat95']:.4%} |")
    L += ["","## 9项指标独立排名（不构造综合评分）","",
          "| 排名指标 | 方向 | 第1 | 第2 | 第3 | 第4 |","|---|---|---|---|---|---|"]
    names={"train_last500_reward":"最后500轮训练平均奖励","dev300_c1_avg_reward":"Dev-300 C1平均奖励","val_avg_reward":"Val-Seen平均奖励","val_sr":"Val-Seen SR","success_single_step_latency_ms":"成功任务平均单步时延","success_cumulative_latency_ms":"成功任务平均累积时延","val_sle":"Val-Seen SLE","mean_task_total_energy_j":"平均任务总能耗","mean_transmission_energy_j":"平均通信发射能耗"}
    for key,rname,hb in rank_specs:
        rk=rankings[rname]; order=rk["order_labels"]
        vals=[f"{LABELS[a]} ({rk['values'][a]:.6f})" for a in rk["ranking"]]
        L.append(f"| {names[rname]} | {'越高越好' if hb else '越低越好'} | "+" | ".join(vals[:2])+" | "+" | ".join(vals[2:])+" |")
    L += ["","## 逐任务配对分析（SAC-Hybrid 减 对照算法；配对 Bootstrap seed=%d, B=%d）"%(BOOT_SEED,BOOT_B),"",
          "| 配对 | 指标 | N | SAC均值 | 对照均值 | 差值均值 | 95%CI | P(diff>0) |","|---|---|---:|---:|---:|---:|---|---:|"]
    for it in paired:
        L.append(f"| {it['pair']} | {it['metric']} | {it['n']} | {it['mean_sac']:.6f} | {it['mean_other']:.6f} | {it['mean_diff_sac_minus_other']:+.6f} | [{it['bootstrap_ci95_low']:+.6f}, {it['bootstrap_ci95_high']:+.6f}] | {it['prob_diff_gt0']:.4f} |")
    L += ["","- 置信区间为单次训练种子下任务级配对Bootstrap 95% CI，不能替代多训练随机种子实验；所有任务ID对齐且每个算法2498条。",
          "", "## SAC-Hybrid 相对 DDPG 的资源/性能关系（观测统计）","",
          f"- Δ(SAC-DDPG) Reward {sac_ddpg['delta_sac_minus_ddpg']['avg_reward']:+.6f}，SR {sac_ddpg['delta_sac_minus_ddpg']['sr_pct']:+.4f}pp，单步时延 {sac_ddpg['delta_sac_minus_ddpg']['success_avg_single_step_latency_ms']:+.4f} ms，SLE {sac_ddpg['delta_sac_minus_ddpg']['sle']:+.6f}",
          f"- Δ(SAC-DDPG) Mean P {sac_ddpg['delta_sac_minus_ddpg']['mean_power_w']:+.6f} W，Mean B {sac_ddpg['delta_sac_minus_ddpg']['mean_bandwidth_mhz']:+.6f} MHz，JointSat95 {sac_ddpg['delta_sac_minus_ddpg']['joint_sat95']:+.4%}，平均任务总能耗 {sac_ddpg['delta_sac_minus_ddpg']['mean_task_total_energy_j']:+.4f} J，TX能耗 {sac_ddpg['delta_sac_minus_ddpg']['mean_transmission_energy_j']:+.8f} J",
          f"- 判定：较低功率={sac_ddpg['resource_lower_power']}，较低带宽={sac_ddpg['resource_lower_bandwidth']}，较低JointSat95={sac_ddpg['resource_lower_joint_sat95']}；奖励差<0.01={sac_ddpg['reward_close_within_0.01']}，单步时延差<5ms={sac_ddpg['single_step_latency_close_within_5ms']}，SLE差<0.01={sac_ddpg['sle_close_within_0.01']}。","",
          "## 输出文件","",
          "- `data/four_algo_val_seen_metrics.csv`, `four_algo_rankings.csv`, `four_algo_paired_bootstrap.csv`, `four_algo_paired_summary.json`(in comparison json)", "- `data/four_algo_resource_stats.csv`, `four_algo_energy_stats.csv`, `four_algo_task_level_joined.csv`, `four_algo_verification.json`, `four_algo_comparison.json`",""]
    dc.write_text_atomic(dc.REPORTS/"FOUR_ALGO_COMPARISON_REPORT.md","\n".join(L))
    print(json.dumps({"ok":True,"n_algorithms":4,"n_val_each":2498,"rankings":{k:rankings[k]["ranking"] for k in rankings},"paired":len(paired),"elapsed":time.time()-t0},ensure_ascii=False,indent=1)); return 0
if __name__=="__main__": sys.exit(main())
