#!/usr/bin/env python3
"""Stage4/Stage5 Val-Seen analysis for K12-Joint-E-Branch-6000 (DDQN-Branch and DQN-Branch selected C1 checkpoints).
Official metrics + full resource/energy statistics (task-equal official + service-step-weighted
supplementary + exact step-level quantiles/constraint counts from server step log)."""
from __future__ import annotations
import csv, gzip, json, math, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import s_common as dc
ROOT=dc.ROOT
import s_export as de

ALGO="ddqn_branch"; LABEL="DDQN-Branch"

def mean(vals):
    v=[float(x) for x in vals if isinstance(x,(int,float)) and math.isfinite(float(x))]
    return float(np.mean(v)) if v else None
def med(vals):
    v=[float(x) for x in vals if isinstance(x,(int,float)) and math.isfinite(float(x))]
    return float(np.median(v)) if v else None
def pctl(vals,q):
    v=[float(x) for x in vals if isinstance(x,(int,float)) and math.isfinite(float(x))]
    return float(np.percentile(v,q)) if v else None
def maxe(vals):
    v=[float(x) for x in vals if isinstance(x,(int,float)) and math.isfinite(float(x))]
    return float(np.max(v)) if v else None
def mine(vals):
    v=[float(x) for x in vals if isinstance(x,(int,float)) and math.isfinite(float(x))]
    return float(np.min(v)) if v else None

def validate_rows(rows,tasks,algo):
    errs=[]
    if len(rows)!=2498: errs.append(f"rows {len(rows)}!=2498")
    if len(tasks)!=2498: errs.append("manifest n!=2498")
    ids=[str(r["task_id"]) for r in rows]; expected=[str(t["episode_id"]) for t in tasks]
    if len(set(ids))!=len(ids): errs.append("duplicate task ids")
    if ids!=expected: errs.append("task id order mismatch vs manifest")
    for i,r in enumerate(rows):
        if int(r.get("order_idx",-1))!=i: errs.append(f"order_idx mismatch {i}"); break
        if int(r.get("task_index",-1))!=int(tasks[i]["index"]): errs.append(f"task_index mismatch {i}"); break
        if r.get("algorithm")!=algo: errs.append(f"algorithm mismatch {i}"); break
        if bool(r["success"]) and not int(r["valid_mec_service_count"])>0: errs.append(f"success T=0 {i}"); break
        if not bool(r["success"]) and int(r["valid_mec_service_count"])<=0 and abs(float(r["actual_episode_reward"]))>1e-10: errs.append(f"zero-service reward {i}"); break
        D=float(r["cumulative_e2e_ms"]); T=int(r["valid_mec_service_count"]); L=float(r["avg_single_step_latency_ms"]) if r.get("avg_single_step_latency_ms") is not None else None
        if T>0 and (L is None or abs(L-D/T)>1e-7): errs.append(f"latency identity {i}"); break
        S=1.0 if r["success"] else 0.0
        formula=0.1*S + 0.9*(1.0 - (D/T)/400.0) if T>0 else 0.0
        if abs(formula-float(r["actual_episode_reward"]))>1e-7: errs.append(f"reward identity {i}"); break
        if abs(float(r["actual_episode_reward"])-float(r["formula_episode_reward"]))>1e-7: errs.append(f"formula field {i}"); break
        if abs(float(r["total_task_energy_j"])+float(r["remaining_energy_j"])-float(r["initial_energy_j"]))>1e-5: errs.append(f"energy identity {i}"); break
        if abs(float(r["total_task_energy_j"])-float(r["service_energy_j"])-float(r["motion_energy_j"]))>1e-5: errs.append(f"service+motion energy identity {i}"); break
        if int(r["deadline_violation_count"])!=0 or int(r["energy_budget_violation_count"])!=0 or int(r["invalid_mec_action_count"])!=0: errs.append(f"constraint violation {i}"); break
        if int(r["power_bandwidth_oob_steps"])!=0: errs.append(f"oob {i}"); break
        if float(r.get("energy_identity_abs_error",0))>1e-5: errs.append(f"energy error field {i}"); break
    return errs

def read_steps(step_path,expected_service_steps):
    P=[]; B=[]; rates=[]; uplats=[]; meclats=[]; uavenc=[]; svclats=[]; mec_counts=Counter(); exp_counts=Counter(); kinds=Counter()
    e_tx=0.0; e_hover=0.0; e_enc=0.0; e_svc=0.0; e_motion=0.0; e_extra=0.0
    p_oob=0; b_oob=0; proj=0; res_active=0; deadline_bad=0; energy_bad=0; coverage_bad=0; invalid_mec=0; no_feas=0
    n_steps=0; n_service=0; n_none=0
    with gzip.open(step_path,"rt",encoding="utf-8",errors="replace") as f:
        for ln in f:
            ln=ln.strip()
            if not ln: continue
            try: r=json.loads(ln)
            except Exception: continue
            n_steps+=1; kinds[str(r.get("kind"))]+=1
            if str(r.get("kind"))!="service": n_none+=1; continue
            n_service+=1
            p=float(r["selected_power_w"]); b=float(r["selected_bandwidth_hz"])
            P.append(p); B.append(b); rates.append(float(r.get("uplink_rate_bps") or 0.0))
            uplats.append(float(r.get("uplink_latency_ms",r.get("d_up_ms")) or 0.0))
            meclats.append(float(r.get("MEC_inference_latency_ms",r.get("d_inf_ms")) or 0.0))
            uavenc.append(float(r.get("UAV_compute_latency_ms",r.get("d_uav_total_ms")) or 0.0))
            svclats.append(float(r.get("service_latency_ms",r.get("d_coll_ms")) or 0.0))
            mec_counts[int(r.get("selected_mec"))]+=1; exp_counts[str(r.get("selected_expert"))]+=1
            e_tx+=float(r.get("e_tx_j") or 0.0); e_hover+=float(r.get("e_hover_j") or 0.0); e_enc+=float(r.get("e_enc_j") or 0.0)
            e_svc+=float(r.get("total_service_energy_j") or 0.0); e_motion+=float(r.get("e_motion_j") or 0.0); e_extra+=float(r.get("extra_energy_j") or 0.0)
            if p<0.05-1e-12 or p>0.2+1e-12: p_oob+=1
            if b<2e6-1.0 or b>1e7+1.0: b_oob+=1
            if bool(r.get("projection_flag")): proj+=1
            if bool(r.get("resource_constraint_active")): res_active+=1
            if not bool(r.get("deadline_valid")): deadline_bad+=1
            if not bool(r.get("energy_valid")): energy_bad+=1
            if not bool(r.get("coverage_valid")): coverage_bad+=1
            if int(r.get("feasible_mec_count",1) or 0)<=0: no_feas+=1
    P=np.asarray(P,float); B=np.asarray(B,float)
    def q(a,x): return float(np.percentile(a,x)) if len(a) else None
    def mn(a): return float(np.mean(a)) if len(a) else None
    def sat(a,thr,ref): return float(np.mean(a>=thr*ref)) if len(a) else None
    out={"n_step_records":n_steps,"n_service_steps":n_service,"n_none_steps":n_none,"step_kinds":dict(kinds),
      "service_steps_match_expected":bool(n_service==expected_service_steps),
      "step_mean_power_w":mn(P),"step_mean_bandwidth_hz":mn(B),"step_mean_bandwidth_mhz":(mn(B)/1e6 if mn(B) else None),
      "step_power_p10_w":q(P,10),"step_power_p50_w":q(P,50),"step_power_p90_w":q(P,90),"step_power_p95_w":q(P,95),
      "step_bandwidth_p10_mhz":(q(B,10)/1e6 if len(B) else None),"step_bandwidth_p50_mhz":(q(B,50)/1e6 if len(B) else None),"step_bandwidth_p90_mhz":(q(B,90)/1e6 if len(B) else None),"step_bandwidth_p95_mhz":(q(B,95)/1e6 if len(B) else None),
      "step_power_sat90":sat(P,0.90,0.2),"step_power_sat95":sat(P,0.95,0.2),"step_power_sat99":sat(P,0.99,0.2),
      "step_bandwidth_sat90":sat(B,0.90,1e7),"step_bandwidth_sat95":sat(B,0.95,1e7),"step_bandwidth_sat99":sat(B,0.99,1e7),
      "step_joint_sat90":(float(np.mean((P>=0.90*0.2)&(B>=0.90*1e7))) if len(P) else None),
      "step_joint_sat95":(float(np.mean((P>=0.95*0.2)&(B>=0.95*1e7))) if len(P) else None),
      "step_joint_sat99":(float(np.mean((P>=0.99*0.2)&(B>=0.99*1e7))) if len(P) else None),
      "step_power_exact_max":(float(np.mean(np.isclose(P,0.2,atol=1e-9))) if len(P) else None),
      "step_bandwidth_exact_max":(float(np.mean(np.isclose(B,1e7,atol=1.0))) if len(B) else None),
      "step_joint_exact_max":(float(np.mean(np.isclose(P,0.2,atol=1e-9)&np.isclose(B,1e7,atol=1.0))) if len(P) else None),
      "step_mean_uplink_rate_bps":mn(rates),"step_mean_uplink_latency_ms":mn(uplats),"step_mean_mec_inference_latency_ms":mn(meclats),
      "step_mean_uav_encoding_latency_ms":mn(uavenc),"step_mean_service_latency_ms":mn(svclats),
      "step_sum_uplink_latency_ms":float(np.sum(uplats)) if len(uplats) else 0.0,"step_sum_mec_inference_latency_ms":float(np.sum(meclats)) if len(meclats) else 0.0,
      "step_sum_uav_encoding_latency_ms":float(np.sum(uavenc)) if len(uavenc) else 0.0,"step_sum_service_latency_ms":float(np.sum(svclats)) if len(svclats) else 0.0,
      "step_mec_selection_counts":{str(i):int(mec_counts.get(i,0)) for i in range(10)},"step_expert_selection_counts":dict(exp_counts),
      "step_energy_components_sum":{"tx":e_tx,"hover":e_hover,"enc":e_enc,"service":e_svc,"motion":e_motion,"extra":e_extra},
      "step_constraint_counts":{"power_oob_steps":p_oob,"bandwidth_oob_steps":b_oob,"power_or_bandwidth_oob_steps":p_oob+b_oob,
        "projection_flag_steps":proj,"resource_constraint_active_steps":res_active,"deadline_invalid_steps":deadline_bad,
        "energy_invalid_steps":energy_bad,"coverage_invalid_steps":coverage_bad,"no_feasible_steps":no_feas}}
    return out

def resource_stats(rows):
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
        # task-equal quantiles of per-task mean P/B and task-level latency percentiles
        rA["task_power_p10_w"]=pctl([tv(r,"mean_power_w") for r in sub],10); rA["task_power_p50_w"]=pctl([tv(r,"mean_power_w") for r in sub],50)
        rA["task_power_p90_w"]=pctl([tv(r,"mean_power_w") for r in sub],90); rA["task_power_p95_w"]=pctl([tv(r,"mean_power_w") for r in sub],95)
        rA["task_bandwidth_p10_mhz"]=pctl([tv(r,"mean_bandwidth_mhz") for r in sub],10); rA["task_bandwidth_p50_mhz"]=pctl([tv(r,"mean_bandwidth_mhz") for r in sub],50)
        rA["task_bandwidth_p90_mhz"]=pctl([tv(r,"mean_bandwidth_mhz") for r in sub],90); rA["task_bandwidth_p95_mhz"]=pctl([tv(r,"mean_bandwidth_mhz") for r in sub],95)
        out.append(rA)
        rB={"subset":subname,"method":"service_step_weighted_supplementary","n_tasks":len(sub),"n_service_steps":int(sum(int(r["valid_mec_service_count"]) for r in sub))}
        Tsum=sum(int(r["valid_mec_service_count"]) for r in sub)
        for k in RES:
            vals=[]; wts=[]
            for r in sub:
                v=tv(r,k); T=int(r["valid_mec_service_count"])
                if isinstance(v,(int,float)) and math.isfinite(float(v)) and T>0: vals.append(float(v)); wts.append(T)
            rB[k]=float(np.average(vals,weights=wts)) if vals and sum(wts)>0 else None
        out.append(rB)
    return out

def energy_stats(rows,subset_name,algo="ddqn_branch"):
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
    term=Counter(str(r["termination_reason"]) for r in sub)
    return {"algorithm":algo,"Algorithm":dc.LABELS.get(algo,algo),"subset":subset_name,"n_tasks":n,"n_success":len(succ),"n_failure":n-len(succ),
      "mean_task_total_energy_j":mean([r["total_task_energy_j"] for r in sub]),"max_task_total_energy_j":maxe([r["total_task_energy_j"] for r in sub]),
      "min_task_total_energy_j":mine([r["total_task_energy_j"] for r in sub]),
      "mean_success_task_energy_j":mean([r["total_task_energy_j"] for r in succ]) if succ else None,
      "mean_failure_task_energy_j":mean([r["total_task_energy_j"] for r in sub if not r["success"]]),
      "mean_transmission_energy_j":mean([r["transmission_energy_j"] for r in sub]),"mean_hovering_energy_j":mean([r["hovering_energy_j"] for r in sub]),
      "mean_encoding_energy_j":mean([r["encoding_energy_j"] for r in sub]),"mean_service_energy_j":mean([r["service_energy_j"] for r in sub]),
      "mean_motion_energy_j":mean([r["motion_energy_j"] for r in sub]),"mean_forward_energy_j":mean([r["forward_energy_j"] for r in sub]),
      "mean_turn_energy_j":mean([r["turn_energy_j"] for r in sub]),"mean_extra_energy_j":mean([r["extra_energy_j"] for r in sub]),
      "total_task_energy_sum_j":tot,"total_transmission_energy_j":comps["transmission_energy_j"],"total_hovering_energy_j":comps["hovering_energy_j"],
      "transmission_energy_share":(comps["transmission_energy_j"]/tot if tot>0 else None),"hovering_energy_share":(comps["hovering_energy_j"]/tot if tot>0 else None),
      "encoding_energy_share":(comps["encoding_energy_j"]/tot if tot>0 else None),"service_energy_share":(comps["service_energy_j"]/tot if tot>0 else None),
      "motion_energy_share":(comps["motion_energy_j"]/tot if tot>0 else None),
      "min_remaining_energy_j":mine([r["remaining_energy_j"] for r in sub]),"mean_remaining_energy_j":mean([r["remaining_energy_j"] for r in sub]),
      "max_battery_usage_ratio":maxe([r["battery_usage_ratio"] for r in sub]),"mean_battery_usage_ratio":mean([r["battery_usage_ratio"] for r in sub]),
      "energy_budget_violation_events":int(ev),"tasks_with_energy_budget_violation":int(ev_tasks),"energy_related_failure_tasks":int(erf),"energy_related_failure_rate":(erf/n if n else None),
      "candidate_energy_infeasible_events":int(cand_e),"candidate_energy_infeasible_tasks":int(cand_e_tasks),
      "candidate_deadline_infeasible_events":int(cand_d),"deadline_violation_events":int(dl),"power_bandwidth_oob_events":int(oob),
      "invalid_mec_action_events":int(inv),"resource_constraint_active_steps":int(rca),"projection_flag_steps":int(proj),
      "energy_constraint_active_events":int(sum(int(r.get("resource_constraint_active_steps",0)) for r in sub)),
      "max_energy_identity_error":maxe([r.get("energy_identity_abs_error") for r in sub]),
      "max_reward_identity_error":maxe([r.get("reward_identity_error") for r in sub]),
      "max_step_reward_sum_error":maxe([r.get("step_reward_sum_error") for r in sub]),
      "termination_reasons":json.dumps(dict(term),ensure_ascii=False)}

def process_algo(algo):
    sel=dc.read_json(dc.DEV/f"c1_selected_{algo}.json",{}) or {}
    if not sel.get("ready") and not sel.get("selected_episode"): return {"ok":False,"algorithm":algo,"error":"C1 selection missing"}
    ep=int(sel["selected_episode"]); src=dc.server_job_dir("val_seen",algo,ep)
    if not (src/"DONE").exists(): return {"ok":False,"algorithm":algo,"error":f"Val-Seen not DONE {src}"}
    ex=de.export_job("val_seen",algo,ep)
    tasks,mpath,msha,isha=dc.load_tasks("val_seen")
    rows=dc.read_journal(dc.VAL/algo/"journal.jsonl")
    errs=validate_rows(rows,tasks,algo)
    if errs: raise RuntimeError(f"{algo} validation errors: {errs[:3]}")
    m=dc.compute_metrics(rows)
    comp=dc.read_json(dc.VAL/algo/"complete.json",{}) or {}
    step_path=Path(comp.get("steps_log_path") or (src/"steps.jsonl.gz"))
    expected_steps=int(sum(int(r["valid_mec_service_count"]) for r in rows))
    step_stats=read_steps(step_path,expected_steps)
    if not step_stats["service_steps_match_expected"]: raise RuntimeError(f"{algo} step service count mismatch")
    rs=resource_stats(rows); ens=[energy_stats(rows,s_,algo) for s_ in ("all","success","failure")]; ena={x["subset"]:x for x in ens}
    succ=[r for r in rows if r["success"]]; fail=[r for r in rows if not r["success"]]
    term=Counter(str(r["termination_reason"]) for r in rows)
    nav=[int(r["navigation_steps"]) for r in rows]; T=[int(r["valid_mec_service_count"]) for r in rows]
    lat_components={
      "task_equal_all":{"mean_uplink_latency_ms":mean([r["mean_uplink_latency_ms"] for r in rows]),
        "mean_mec_inference_latency_ms":mean([r["mean_mec_inference_latency_ms"] for r in rows]),
        "mean_uav_encoding_latency_ms":mean([r["mean_uav_encoding_latency_ms"] for r in rows]),
        "mean_service_latency_ms":mean([r["mean_service_latency_ms"] for r in rows]),
        "mean_uplink_rate_bps":mean([r["mean_uplink_rate_bps"] for r in rows])},
      "task_equal_success":{"mean_uplink_latency_ms":mean([r["mean_uplink_latency_ms"] for r in succ]),
        "mean_mec_inference_latency_ms":mean([r["mean_mec_inference_latency_ms"] for r in succ]),
        "mean_uav_encoding_latency_ms":mean([r["mean_uav_encoding_latency_ms"] for r in succ]),
        "mean_service_latency_ms":mean([r["mean_service_latency_ms"] for r in succ]),
        "mean_uplink_rate_bps":mean([r["mean_uplink_rate_bps"] for r in succ])},
      "step_weighted_all":{"mean_uplink_latency_ms":step_stats["step_mean_uplink_latency_ms"],"mean_mec_inference_latency_ms":step_stats["step_mean_mec_inference_latency_ms"],
        "mean_uav_encoding_latency_ms":step_stats["step_mean_uav_encoding_latency_ms"],"mean_service_latency_ms":step_stats["step_mean_service_latency_ms"],
        "mean_uplink_rate_bps":step_stats["step_mean_uplink_rate_bps"]},
      "step_sum_ms":{"uplink":step_stats["step_sum_uplink_latency_ms"],"mec_inference":step_stats["step_sum_mec_inference_latency_ms"],
        "uav_encoding":step_stats["step_sum_uav_encoding_latency_ms"],"service":step_stats["step_sum_service_latency_ms"]}}
    mec_task_counts=Counter(str(r.get("selected_mec")) for r in rows); exp_task_counts=Counter(str(r.get("selected_expert")) for r in rows)
    # aggregate power/bandwidth slot counts from task rows
    power_slots=Counter(); bw_slots=Counter(); q_sel=[float(r["mean_selected_q"]) for r in rows if isinstance(r.get("mean_selected_q"),(int,float))]
    for r in rows:
        pc=r.get("selected_power_slot_counts")
        if isinstance(pc,dict):
            for k,v in pc.items(): power_slots[str(k)]+=int(v or 0)
        bc=r.get("selected_bandwidth_slot_counts")
        if isinstance(bc,dict):
            for k,v in bc.items(): bw_slots[str(k)]+=int(v or 0)
    resource_full={"task_equal_all":next(x for x in rs if x["subset"]=="all" and x["method"]=="task_equal"),
      "step_weighted_tasksupp_all":next(x for x in rs if x["subset"]=="all" and x["method"]=="service_step_weighted_supplementary"),
      "step_level_exact_all":step_stats,"all_subsets":rs}
    constraint_totals={
      "power_oob_steps_step_level":step_stats["step_constraint_counts"]["power_oob_steps"],
      "bandwidth_oob_steps_step_level":step_stats["step_constraint_counts"]["bandwidth_oob_steps"],
      "power_bandwidth_oob_steps_task_sum":sum(int(r["power_bandwidth_oob_steps"]) for r in rows),
      "invalid_mec_action_count":sum(int(r["invalid_mec_action_count"]) for r in rows),
      "projection_flag_steps":sum(int(r["projection_flag_steps"]) for r in rows),
      "resource_constraint_active_steps":sum(int(r["resource_constraint_active_steps"]) for r in rows),
      "candidate_energy_infeasible_events":sum(int(r["candidate_energy_infeasible_count"]) for r in rows),
      "candidate_deadline_infeasible_events":sum(int(r["candidate_deadline_infeasible_count"]) for r in rows),
      "energy_budget_violation_count":sum(int(r["energy_budget_violation_count"]) for r in rows),
      "energy_budget_violation_tasks":sum(1 for r in rows if int(r["energy_budget_violation_count"])>0),
      "energy_related_failure_tasks":sum(1 for r in rows if bool(r["energy_related_failure"])),
      "deadline_violation_count":sum(int(r["deadline_violation_count"]) for r in rows),
      "no_feasible_mec_count_task_sum":sum(int(r["no_feasible_mec_count"]) for r in rows),
      "step_deadline_invalid":step_stats["step_constraint_counts"]["deadline_invalid_steps"],
      "step_energy_invalid":step_stats["step_constraint_counts"]["energy_invalid_steps"],
      "step_coverage_invalid":step_stats["step_constraint_counts"]["coverage_invalid_steps"],
      "step_level_projection":step_stats["step_constraint_counts"]["projection_flag_steps"],
      "step_level_resource_constraint_active":step_stats["step_constraint_counts"]["resource_constraint_active_steps"]}
    official={k:m[k] for k in ["n","n_success","n_failure","n_zero_service","sr","sr_pct","avg_reward","success_avg_single_step_latency_ms","success_avg_cumulative_latency_ms","success_avg_cumulative_latency_s","sle","sle_independent_formula","sle_formula_error","step_weighted_success_latency_ms_supplementary","all_task_mean_single_step_latency_ms_supplementary"]}
    nav_stats={"mean":mean(nav),"median":med(nav),"p90":pctl(nav,90),"min":mine(nav),"max":maxe(nav),"sum":int(sum(nav)),
      "success_mean":mean([int(r["navigation_steps"]) for r in succ]),"failure_mean":mean([int(r["navigation_steps"]) for r in fail])}
    svc_stats={"mean":mean(T),"median":med(T),"p90":pctl(T,90),"min":mine(T),"max":maxe(T),"sum":int(sum(T)),
      "zero_service_tasks":int(sum(1 for x in T if x==0)),"success_mean":mean([int(r["valid_mec_service_count"]) for r in succ]),"failure_mean":mean([int(r["valid_mec_service_count"]) for r in fail])}
    out={"time":dc.now_bjt(),"experiment":dc.EXP,"algorithm":algo,"label":dc.LABELS[algo],"checkpoint_episode":ep,
      "selected_checkpoint":sel.get("selected_checkpoint"),"checkpoint_sha256":sel.get("selected_checkpoint_sha256"),
      "checkpoint_experiment":sel.get("selected_checkpoint_experiment"),"c1_dev300_score":sel.get("selected_metrics",{}).get("dev300_c1_score"),
      "validation":{"rows":len(rows),"unique_tasks":len(set(str(r["task_id"]) for r in rows)),"task_ids_match_manifest":True,"manifest_sha256":msha,"task_ids_sha256":isha,
        "single_process_unsharded":True,"all_identity_checks_passed":True,"energy_identity_max_error":ena["all"]["max_energy_identity_error"],"reward_identity_max_error":ena["all"]["max_reward_identity_error"]},
      "official_metrics":official,"nav_steps":nav_stats,"mec_service_counts":svc_stats,"termination_reasons":dict(term),
      "latency_components":lat_components,"resource_full":resource_full,"energy_stats_all_subsets":ens,
      "mec_node_selection_counts_task_mode":{str(i):int(mec_task_counts.get(str(i),0)) for i in range(10)},
      "mec_node_selection_counts_step":step_stats["step_mec_selection_counts"],
      "expert_selection_counts_task_mode":{k:int(exp_task_counts.get(k,0)) for k in ["small","medium","ts","tm","large"]},
      "expert_selection_counts_step":step_stats["step_expert_selection_counts"],
      "power_slot_selection_counts_task":dict(power_slots),"bandwidth_slot_selection_counts_task":dict(bw_slots),
      "eval_deployment_policy":"online Q network greedy argmax over feasible 240 joint actions; epsilon=0; no target network selection; no grad/replay",
      "mean_selected_q_task":(float(np.mean(q_sel)) if q_sel else None),
      "constraint_totals":constraint_totals,"source_server_job_dir":str(src),"steps_log_server_path":str(step_path),
      "steps_log_bytes":step_path.stat().st_size if step_path.exists() else None,
      "steps_log_sha256":dc.sha256_file(step_path) if step_path.exists() else None,
      "journal_sha256":dc.sha256_file(dc.VAL/algo/"journal.jsonl")}
    dc.write_json_atomic(dc.DATA/f"val_seen_{algo}_metrics.json",out)
    dc.write_csv(dc.DATA/f"val_seen_{algo}_metrics_summary.csv",[{"algorithm":algo,"Algorithm":dc.LABELS[algo],"checkpoint_episode":ep,"checkpoint_sha256":out["checkpoint_sha256"],**official}])
    allr=[{"algorithm":algo,"Algorithm":dc.LABELS[algo],**x} for x in rs]
    res_cols=["algorithm","Algorithm"]+[k for k in rs[0].keys() if k not in ("algorithm","Algorithm")]
    dc.write_csv(dc.DATA/f"val_seen_{algo}_resource_stats.csv",allr,fieldnames=res_cols)
    en_cols=["algorithm","Algorithm"]+[k for k in ens[0].keys() if k not in ("algorithm","Algorithm")]
    dc.write_csv(dc.DATA/f"val_seen_{algo}_energy_stats.csv",ens,fieldnames=en_cols)
    tr=[]
    for r in rows:
        r2=dict(r)
        for k in ("resource_feasibility_flags","selected_mec_counts","selected_expert_counts","selected_power_slot_counts","selected_bandwidth_slot_counts"):
            if isinstance(r2.get(k),(dict,list)): r2[k]=json.dumps(r2[k],ensure_ascii=False)
        tr.append(r2)
    dc.write_csv(dc.DATA/f"val_seen_task_level_{algo}.csv",tr)
    rsA=resource_full["task_equal_all"]; eall=ena["all"]
    q5={"algorithm":algo,"sac_or_branch_task_equal":{"mean_power_w":rsA["mean_power_w"],"mean_bandwidth_mhz":rsA["mean_bandwidth_mhz"],"joint_sat95":rsA["joint_sat95"],"joint_exact_max":rsA["joint_exact_max"],"mean_uplink_latency_ms":rsA["mean_uplink_latency_ms"]},
        "constraints_all_zero_energy":(constraint_totals["energy_budget_violation_count"]==0 and constraint_totals["energy_related_failure_tasks"]==0),
        "note":"Cross-algorithm comparison computed in Stage6 s_compare6.py from raw records; no fixed-resource/counterfactual experiment."}
    dc.write_json_atomic(dc.DATA/f"stage5_{algo}_resource_energy_answers.json",q5)
    L=[f"# K12-Joint-E-Branch-6000 Val-Seen 完整闭环测试报告 — {dc.LABELS[algo]}","",
       f"- 生成时间：{dc.now_bjt()}（北京时间）",f"- 运行状态：Val-Seen 已完成；进度：2498/2498 任务（100%）；当前阶段：Stage3 {dc.LABELS[algo]} 分析完成；后续 ETA：另一算法/六算法对比/图/报告。",
       f"- 唯一 C1 入选 checkpoint：Ep{ep}（SHA256 `{out['checkpoint_sha256']}`；来源 `{out['selected_checkpoint']}`）",
       f"- 单进程、不分片完成；任务集与顺序严格复用 Val-Seen manifest（SHA256 `{msha}`，2498唯一任务，ID顺序校验通过）。",
       "- 评测确定性策略：ONLINE Q网络在可行240联合动作中贪心argmax；epsilon=0；无探索/无梯度/无Replay更新；不使用Target网络选动作。","",
       "## 官方核心指标（K12-Joint-D 同口径）","",
       "| 指标 | 数值 |","|---|---:|",
       f"| Average Reward（2498任务实际episode reward均值） | {m['avg_reward']:.10f} |",
       f"| SR | {m['sr_pct']:.6f}% ({m['n_success']}/{m['n']}) |",
       f"| 成功任务平均单步时延（等权） | {m['success_avg_single_step_latency_ms']:.6f} ms |",
       f"| 成功任务平均累积时延 | {m['success_avg_cumulative_latency_ms']:.6f} ms |",
       f"| SLE = SR*(1-0.9*L/400) | {m['sle']:.10f} |",
       f"| 独立逐任务加权 SLE=(1/N)ΣS_i(1-0.9L_i/400) | {m['sle_independent_formula']:.10f}（公式误差 {m['sle_formula_error']:.3e}） |",
       f"| 服务步加权成功时延（补充，非官方） | {m['step_weighted_success_latency_ms_supplementary']:.6f} ms |",
       f"| 成功/失败任务数 | {m['n_success']} / {m['n_failure']} |","",
       f"- 导航步数：均值 {nav_stats['mean']:.4f}，中位 {nav_stats['median']:.1f}，P90 {nav_stats['p90']:.1f}；成功均值 {nav_stats['success_mean']:.4f}，失败均值 {nav_stats['failure_mean']:.4f}",
       f"- MEC有效服务次数：总 {svc_stats['sum']}，均值 {svc_stats['mean']:.4f}，中位 {svc_stats['median']:.1f}，零服务任务 {svc_stats['zero_service_tasks']}",
       f"- 终止原因分布：`{json.dumps(dict(term),ensure_ascii=False)}`","",
       "## 时延分量","",
       "| 口径 | 通信上行(ms) | MEC推理(ms) | UAV编码(ms) | 服务总时延(ms) | 上行速率(bps) |","|---|---:|---:|---:|---:|---:|"]
    for key,lab in [("task_equal_all","任务等权(all)"),("task_equal_success","任务等权(success)")]:
        x=lat_components[key]
        L.append(f"| {lab} | {x['mean_uplink_latency_ms']:.6f} | {x['mean_mec_inference_latency_ms']:.6f} | {x['mean_uav_encoding_latency_ms']:.6f} | {x['mean_service_latency_ms']:.6f} | {x['mean_uplink_rate_bps']:.3f} |")
    x=lat_components["step_weighted_all"]
    L.append(f"| 服务步加权(all) | {x['mean_uplink_latency_ms']:.6f} | {x['mean_mec_inference_latency_ms']:.6f} | {x['mean_uav_encoding_latency_ms']:.6f} | {x['mean_service_latency_ms']:.6f} | {x['mean_uplink_rate_bps']:.3f} |")
    L += ["","## 资源利用（任务等权官方口径 + 服务步加权补充 + 步级精确分布）","",
       "| 口径 | Mean P(W) | Mean B(MHz) | P10/P50/P90/P95 P(W) | P10/P50/P90/P95 B(MHz) | PowerSat95 | BwSat95 | JointSat95 | JointExactMax | 上行时延(ms) |","|---|---:|---:|---|---|---:|---:|---:|---:|---:|"]
    def fmt_q(a,b,c,d): return f"{a:.4f}/{b:.4f}/{c:.4f}/{d:.4f}" if None not in (a,b,c,d) else "—"
    L.append(f"| 任务等权(all) | {rsA['mean_power_w']:.6f} | {rsA['mean_bandwidth_mhz']:.6f} | {fmt_q(rsA['task_power_p10_w'],rsA['task_power_p50_w'],rsA['task_power_p90_w'],rsA['task_power_p95_w'])} | {fmt_q(rsA['task_bandwidth_p10_mhz'],rsA['task_bandwidth_p50_mhz'],rsA['task_bandwidth_p90_mhz'],rsA['task_bandwidth_p95_mhz'])} | {rsA['power_sat95']:.4%} | {rsA['bandwidth_sat95']:.4%} | {rsA['joint_sat95']:.4%} | {rsA['joint_exact_max']:.4%} | {rsA['mean_uplink_latency_ms']:.6f} |")
    rsB=resource_full["step_weighted_tasksupp_all"]; ss=step_stats
    L.append(f"| 服务步加权补充 | {rsB['mean_power_w']:.6f} | {rsB['mean_bandwidth_mhz']:.6f} | — | — | {rsB['power_sat95']:.4%} | {rsB['bandwidth_sat95']:.4%} | {rsB['joint_sat95']:.4%} | {rsB['joint_exact_max']:.4%} | {rsB['mean_uplink_latency_ms']:.6f} |")
    L.append(f"| 步级精确(服务步 {ss['n_service_steps']}) | {ss['step_mean_power_w']:.6f} | {ss['step_mean_bandwidth_mhz']:.6f} | {fmt_q(ss['step_power_p10_w'],ss['step_power_p50_w'],ss['step_power_p90_w'],ss['step_power_p95_w'])} | {fmt_q(ss['step_bandwidth_p10_mhz'],ss['step_bandwidth_p50_mhz'],ss['step_bandwidth_p90_mhz'],ss['step_bandwidth_p95_mhz'])} | {ss['step_power_sat95']:.4%} | {ss['step_bandwidth_sat95']:.4%} | {ss['step_joint_sat95']:.4%} | {ss['step_joint_exact_max']:.4%} | {ss['step_mean_uplink_latency_ms']:.6f} |")
    L += ["",f"- 步级功率 Sat90/95/99：{ss['step_power_sat90']:.4%} / {ss['step_power_sat95']:.4%} / {ss['step_power_sat99']:.4%}；带宽 Sat90/95/99：{ss['step_bandwidth_sat90']:.4%} / {ss['step_bandwidth_sat95']:.4%} / {ss['step_bandwidth_sat99']:.4%}；JointSat90/95/99：{ss['step_joint_sat90']:.4%} / {ss['step_joint_sat95']:.4%} / {ss['step_joint_sat99']:.4%}",
          f"- MEC节点选择（步级）：`{json.dumps(ss['step_mec_selection_counts'])}`",
          f"- 专家选择（步级）：`{json.dumps(ss['step_expert_selection_counts'],ensure_ascii=False)}`",
          f"- 功率档位选择（任务汇总）：`{json.dumps(dict(power_slots))}`；带宽档位选择（任务汇总）：`{json.dumps(dict(bw_slots))}`","",
          "## UAV 能耗（任务等权）","",
          "| 子集 | 平均总能耗(J) | 最大总能耗(J) | 平均成功任务能耗(J) | 平均失败任务能耗(J) | 平均TX(J) | 编码(J) | 悬停(J) | 运动(J) | 前进(J) | 转向(J) | TX占比 | 最低剩余(J) | 平均/最大电池使用比例 |","|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for x in ens:
        L.append(f"| {x['subset']} | {x['mean_task_total_energy_j']:.4f} | {x['max_task_total_energy_j']:.4f} | {x['mean_success_task_energy_j'] if x['mean_success_task_energy_j'] is not None else 0:.4f} | {x['mean_failure_task_energy_j'] if x['mean_failure_task_energy_j'] is not None else 0:.4f} | {x['mean_transmission_energy_j']:.6f} | {x['mean_encoding_energy_j']:.4f} | {x['mean_hovering_energy_j']:.4f} | {x['mean_motion_energy_j']:.4f} | {x['mean_forward_energy_j']:.4f} | {x['mean_turn_energy_j']:.4f} | {x['transmission_energy_share']:.4%} | {x['min_remaining_energy_j']:.2f} | {x['mean_battery_usage_ratio']:.4%} / {x['max_battery_usage_ratio']:.4%} |")
    L += ["","## 约束检查（真实计数）","", "| 约束项 | 计数 |","|---|---:|"]
    for k,v in constraint_totals.items(): L.append(f"| {k} | {v} |")
    L += ["",f"- 能耗恒等式：E_initial(360000 J)=E_consumed+E_remaining，最大误差 {ena['all']['max_energy_identity_error']:.3e} J；服务+运动能耗恒等检查通过。",
          f"- 奖励恒等式最大误差 {ena['all']['max_reward_identity_error']:.3e}；SLE公式独立复核误差 {m['sle_formula_error']:.3e}。",""]
    dc.write_text_atomic(dc.REPORTS/f"VAL_SEEN_{algo.upper()}_REPORT.md","\n".join(L))
    return {"ok":True,"algorithm":algo,"episode":ep,"n":len(rows),"metrics":{k:official[k] for k in ["avg_reward","sr","success_avg_single_step_latency_ms","success_avg_cumulative_latency_ms","sle","sle_independent_formula"]},"service_steps":ss["n_service_steps"]}

def main():
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument("--algorithm",choices=dc.ALGOS+["all"],default="all"); args=ap.parse_args()
    dc.ensure_dirs(); t0=time.time(); outs={}
    algos=dc.ALGOS if args.algorithm=="all" else [args.algorithm]
    for algo in algos:
        try: outs[algo]=process_algo(algo)
        except Exception as e: outs[algo]={"ok":False,"algorithm":algo,"error":str(e)}
    # combined summary CSV if any ready
    rows_sum=[]
    for a in dc.ALGOS:
        p=dc.DATA/f"val_seen_{a}_metrics_summary.csv"
        if p.exists():
            with open(p,newline="",encoding="utf-8") as f: rows_sum.extend(list(csv.DictReader(f)))
    if rows_sum: dc.write_csv(dc.DATA/"val_seen_metrics_summary.csv",rows_sum)
    print(json.dumps({"ok":all(v.get("ok") for v in outs.values()),"results":outs,"elapsed":time.time()-t0},ensure_ascii=False,indent=1))
    return 0 if all(v.get("ok") for v in outs.values()) else 2
if __name__=="__main__": sys.exit(main())
