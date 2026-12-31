#!/usr/bin/env python3
"""Export completed K12-Joint-E-Branch-6000 server job results into repo dev300/val_seen dirs (per-task logs + summaries)."""
from __future__ import annotations
import argparse, csv, json, shutil, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import s_common as dc
ROOT=dc.ROOT
TASK_CSV_FIELDS=["split","algorithm","checkpoint_episode","checkpoint_sha256","task_id","task_index","order_idx","map","success","failure","termination_reason",
 "navigation_steps","service_attempt_count","valid_mec_service_count","cumulative_e2e_ms","avg_single_step_latency_ms","actual_episode_reward","formula_episode_reward","reward_identity_error",
 "sum_step_rewards","history_sr_before","history_sr_after","selected_mec","selected_expert","mean_power_w","mean_bandwidth_hz","mean_bandwidth_mhz","mean_uplink_rate_bps",
 "mean_uplink_latency_ms","mean_mec_inference_latency_ms","mean_uav_encoding_latency_ms","mean_service_latency_ms",
 "transmission_energy_j","hovering_energy_j","encoding_energy_j","service_energy_j","motion_energy_j","forward_energy_j","turn_energy_j","extra_energy_j",
 "total_task_energy_j","remaining_energy_j","initial_energy_j","battery_usage_ratio","energy_identity_abs_error",
 "task_power_sat90","task_power_sat95","task_power_sat99","task_bandwidth_sat90","task_bandwidth_sat95","task_bandwidth_sat99","task_joint_sat90","task_joint_sat95","task_joint_sat99",
 "power_exact_max","bandwidth_exact_max","joint_exact_max","n_decision_steps","n_none_steps","candidate_energy_infeasible_count","candidate_deadline_infeasible_count","candidate_coverage_invalid_count",
 "min_candidate_count","deadline_violation_count","energy_budget_violation_count","invalid_mec_action_count","energy_related_failure",
 "resource_constraint_active_steps","projection_flag_steps","power_bandwidth_oob_steps","max_node_share","node_entropy_norm","max_expert_share","expert_entropy_norm",
 "task_wall_sec","no_feasible_mec_count","zero_service_task","selected_mec_counts","selected_expert_counts","resource_feasibility_flags"]

def export_job(split,algo,ep):
    src=dc.server_job_dir(split,algo,ep)
    dst=(dc.DEV/algo/f"ep{int(ep)}") if split=="dev300" else (dc.VAL/algo)
    dst.mkdir(parents=True,exist_ok=True)
    if not (src/"DONE").exists(): raise SystemExit(f"job not DONE: {src}")
    comp=dc.read_json(src/"complete.json",{}) or {}
    expected=int(dc.CONFIG["task_manifests"][split]["n"])
    if not comp.get("audit_pass") or int(comp.get("n_rows",0))!=expected: raise SystemExit(f"complete invalid for {src}")
    rows=dc.read_journal(src/"journal.jsonl")
    for fn in ["journal.jsonl","complete.json","run_meta.json","state.json"]:
        if (src/fn).exists(): shutil.copyfile(src/fn,dst/fn)
    with open(dst/"task_results.csv","w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=TASK_CSV_FIELDS,extrasaction="ignore"); w.writeheader()
        for r in rows:
            rr=dict(r)
            for k in ("resource_feasibility_flags","selected_mec_counts","selected_expert_counts"):
                if isinstance(rr.get(k),(dict,list)): rr[k]=json.dumps(rr[k],ensure_ascii=False)
            w.writerow(rr)
    m=dc.compute_metrics(rows)
    dc.write_json_atomic(dst/"metrics.json",{"time":dc.now_bjt(),"split":split,"algorithm":algo,"checkpoint_episode":int(ep),"n":len(rows),"metrics":m,
        "source_server_job_dir":str(src),"steps_log_server_path":comp.get("steps_log_path"),"steps_log_bytes":comp.get("steps_log_bytes"),"steps_log_sha256":comp.get("steps_log_sha256")})
    row={"split":split,"algorithm":algo,"Algorithm":dc.LABELS[algo],"episode":int(ep),"checkpoint_sha256":comp.get("checkpoint_sha256"),"n":len(rows),
         "avg_reward":m.get("avg_reward"),"sr":m.get("sr"),"sr_pct":m.get("sr_pct"),"n_success":m.get("n_success"),"n_failure":m.get("n_failure"),"n_zero_service":m.get("n_zero_service"),
         "success_avg_single_step_latency_ms":m.get("success_avg_single_step_latency_ms"),"success_avg_cumulative_latency_ms":m.get("success_avg_cumulative_latency_ms"),
         "sle":m.get("sle"),"sle_independent_formula":m.get("sle_independent_formula"),"sle_formula_error":m.get("sle_formula_error"),
         "step_weighted_success_latency_ms_supplementary":m.get("step_weighted_success_latency_ms_supplementary"),
         "source_journal_sha256":dc.sha256_file(src/"journal.jsonl")}
    sp=dst/(f"dev300_ep{int(ep)}_summary.csv" if split=="dev300" else "val_seen_summary.csv")
    with open(sp,"w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(row.keys())); w.writeheader(); w.writerow(row)
    return {"split":split,"algorithm":algo,"episode":int(ep),"dst":str(dst),"n":len(rows),"metrics":m}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--split",choices=["dev300","val_seen"]); ap.add_argument("--algorithm",choices=dc.ALGOS); ap.add_argument("--episode",type=int)
    ap.add_argument("--all-completed",action="store_true"); args=ap.parse_args(); dc.ensure_dirs()
    if args.all_completed:
        outs=[]
        for a in dc.ALGOS:
            for ep in dc.EPS:
                src=dc.server_job_dir("dev300",a,ep)
                if (src/"DONE").exists(): outs.append(export_job("dev300",a,ep))
            sel=dc.read_json(dc.DEV/f"c1_selected_{a}.json",{}) or {}
            ep=sel.get("selected_episode")
            if ep:
                src=dc.server_job_dir("val_seen",a,int(ep))
                if (src/"DONE").exists(): outs.append(export_job("val_seen",a,int(ep)))
        print(json.dumps({"ok":True,"exported":len(outs)},ensure_ascii=False)); return 0
    if not (args.split and args.algorithm and args.episode): raise SystemExit("specify split/algo/episode or --all-completed")
    r=export_job(args.split,args.algorithm,args.episode); print(json.dumps({"ok":True,**r},ensure_ascii=False)); return 0
if __name__=="__main__": sys.exit(main())
