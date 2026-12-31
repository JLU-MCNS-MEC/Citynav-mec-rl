#!/usr/bin/env python3
"""K12-Joint-E-SAC6000 Dev-300 C1 selection (official historical C1 rule, unchanged)."""
from __future__ import annotations
import argparse, csv, json, math, shutil, sys
from pathlib import Path
from collections import Counter
import numpy as np
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import s_common as dc
ROOT=dc.ROOT

def checkpoint_audit(algo,ep):
    out=dc.server_job_dir("dev300",algo,ep); tasks,mpath,msha,isha=dc.load_tasks("dev300")
    chk_path=dc.ckpt_path(algo,ep); chk_sha=dc.sha256_file(chk_path) if chk_path.exists() else None
    DONE=(out/"DONE").exists(); comp=dc.read_json(out/"complete.json",{}) or {}; meta=dc.read_json(out/"run_meta.json",{}) or {}
    jp=out/"journal.jsonl"; rows=dc.read_journal(jp) if jp.exists() else []
    errs=[]
    if not DONE: errs.append("DONE_missing")
    if not jp.exists(): errs.append("journal_missing")
    if len(rows)!=300: errs.append(f"rows_{len(rows)}!=300")
    if comp.get("n_rows")!=300: errs.append(f"complete_n_{comp.get('n_rows')}!=300")
    if comp.get("checkpoint_sha256")!=chk_sha: errs.append("checkpoint_sha_mismatch")
    if meta.get("checkpoint_sha256")!=chk_sha: errs.append("run_meta_sha_mismatch")
    if meta.get("manifest_sha256")!=msha: errs.append("manifest_sha_mismatch")
    if meta.get("max_tasks_smoke"): errs.append("smoke_not_formal")
    if meta.get("algorithm")!=algo or int(meta.get("checkpoint_episode",-1))!=int(ep): errs.append("run_meta_identity_mismatch")
    ent=dc.ckpt_entry(algo,ep)
    if meta.get("checkpoint_meta",{}).get("experiment")!=ent.get("experiment"): errs.append("experiment_chain_mismatch")
    seen=set(); idx_ok=True
    for i,r in enumerate(rows):
        tid=str(r.get("task_id")); t=tasks[i] if i<len(tasks) else None
        if tid in seen: errs.append(f"dup_{tid}"); break
        seen.add(tid)
        if t is None or tid!=str(t["episode_id"]) or int(r.get("order_idx",-1))!=i or int(r.get("task_index",-1))!=int(t["index"]):
            idx_ok=False; errs.append(f"order_mismatch_at_{i}"); break
        if r.get("split")!="dev300" or r.get("algorithm")!=algo or int(r.get("checkpoint_episode",-1))!=int(ep) or r.get("checkpoint_sha256")!=chk_sha:
            errs.append(f"meta_mismatch_at_{i}"); break
    try: metrics=dc.compute_metrics(rows) if len(rows)>0 else {}
    except Exception as e: metrics={}; errs.append(f"metrics_error:{e}")
    if comp.get("finished_at") and metrics:
        em=comp.get("metrics",{}) or {}
        if abs(float(em.get("avg_reward",-9))-float(metrics.get("avg_reward",-1)))>1e-9: errs.append("complete_metric_mismatch")
    return {"ok":len(errs)==0,"errors":errs,"rows":rows,"metrics":metrics,"out_dir":str(out),"checkpoint_sha256":chk_sha,"checkpoint_path":str(chk_path),"experiment":ent.get("experiment"),"complete":comp,"tasks_sha":msha,"task_ids_sha256":isha}

def summarize_row(algo,ep,aud):
    m=aud["metrics"]; rows=aud["rows"]
    el=[float(r["total_task_energy_j"]) for r in rows]; rem=[float(r["remaining_energy_j"]) for r in rows]
    reasons=Counter(str(r.get("termination_reason")) for r in rows)
    def mean_of(k,subset=None):
        vals=[float(r[k]) for r in rows if (subset is None or bool(r["success"])==subset) and isinstance(r.get(k),(int,float)) and math.isfinite(float(r[k]))]
        return float(np.mean(vals)) if vals else None
    succ=[r for r in rows if bool(r["success"])]; fail=[r for r in rows if not bool(r["success"])]
    e_viol=sum(int((r.get("resource_feasibility_flags") or {}).get("energy_budget_violation_count",0)) for r in rows)
    d_viol=sum(int((r.get("resource_feasibility_flags") or {}).get("deadline_violation_count",0)) for r in rows)
    return {"algorithm":algo,"Algorithm":dc.LABELS[algo],"episode":int(ep),"checkpoint_sha256":aud["checkpoint_sha256"],"checkpoint_path":aud["checkpoint_path"],
      "checkpoint_experiment":aud["experiment"],"dev300_n":len(rows),"dev300_audit_pass":aud["ok"],"dev300_c1_score":m.get("avg_reward"),"avg_reward":m.get("avg_reward"),
      "sr":m.get("sr"),"sr_pct":m.get("sr_pct"),"n_success":m.get("n_success"),"n_failure":m.get("n_failure"),"n_zero_service":m.get("n_zero_service"),
      "success_avg_single_step_latency_ms":m.get("success_avg_single_step_latency_ms"),"success_avg_cumulative_latency_ms":m.get("success_avg_cumulative_latency_ms"),
      "sle":m.get("sle"),"sle_independent_formula":m.get("sle_independent_formula"),"sle_formula_error":m.get("sle_formula_error"),
      "mean_power_w":mean_of("mean_power_w"),"mean_bandwidth_mhz":mean_of("mean_bandwidth_mhz"),
      "power_sat90":mean_of("task_power_sat90"),"power_sat95":mean_of("task_power_sat95"),"power_sat99":mean_of("task_power_sat99"),
      "bandwidth_sat90":mean_of("task_bandwidth_sat90"),"bandwidth_sat95":mean_of("task_bandwidth_sat95"),"bandwidth_sat99":mean_of("task_bandwidth_sat99"),
      "joint_sat95":mean_of("task_joint_sat95"),"joint_exact_max":mean_of("task_joint_exact_max"),
      "mean_task_total_energy_j":float(np.mean(el)) if el else None,"max_task_total_energy_j":float(np.max(el)) if el else None,"min_remaining_energy_j":float(np.min(rem)) if rem else None,
      "mean_transmission_energy_j":mean_of("transmission_energy_j"),"mean_hovering_energy_j":mean_of("hovering_energy_j"),"mean_encoding_energy_j":mean_of("encoding_energy_j"),"mean_motion_energy_j":mean_of("motion_energy_j"),
      "energy_constraint_violation_total":int(e_viol),"deadline_violation_total":int(d_viol),
      "success_mean_task_energy_j":float(np.mean([float(r["total_task_energy_j"]) for r in succ])) if succ else None,
      "failure_mean_task_energy_j":float(np.mean([float(r["total_task_energy_j"]) for r in fail])) if fail else None,
      "termination_reasons":json.dumps(dict(reasons),ensure_ascii=False)}
FIELDS=["algorithm","Algorithm","episode","checkpoint_sha256","checkpoint_path","checkpoint_experiment","dev300_n","dev300_audit_pass","dev300_c1_score","avg_reward","sr","sr_pct","n_success","n_failure","n_zero_service",
 "success_avg_single_step_latency_ms","success_avg_cumulative_latency_ms","sle","sle_independent_formula","sle_formula_error","mean_power_w","mean_bandwidth_mhz",
 "power_sat90","power_sat95","power_sat99","bandwidth_sat90","bandwidth_sat95","bandwidth_sat99","joint_sat95","joint_exact_max",
 "mean_task_total_energy_j","max_task_total_energy_j","min_remaining_energy_j","mean_transmission_energy_j","mean_hovering_energy_j","mean_encoding_energy_j","mean_motion_energy_j",
 "energy_constraint_violation_total","deadline_violation_total","success_mean_task_energy_j","failure_mean_task_energy_j","termination_reasons"]

def export_task_results(ep,aud):
    d=dc.DEV/f"ep{int(ep)}"; d.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(aud["out_dir"]+"/journal.jsonl", d/"journal.jsonl")
    for fn in ("complete.json","run_meta.json"):
        src=Path(aud["out_dir"])/fn
        if src.exists(): shutil.copyfile(src, d/fn)
    rows=aud["rows"]
    keys=["task_index","task_id","order_idx","map","success","failure","termination_reason","navigation_steps","service_attempt_count",
          "valid_mec_service_count","cumulative_e2e_ms","avg_single_step_latency_ms","actual_episode_reward","formula_episode_reward",
          "mean_power_w","mean_bandwidth_mhz","mean_uplink_rate_bps","mean_uplink_latency_ms","transmission_energy_j","hovering_energy_j",
          "encoding_energy_j","service_energy_j","motion_energy_j","total_task_energy_j","remaining_energy_j","battery_usage_ratio",
          "selected_mec","selected_expert","resource_constraint_active_steps","projection_flag_steps","power_bandwidth_oob_steps",
          "deadline_violation_count","energy_budget_violation_count","invalid_mec_action_count","no_feasible_mec_count",
          "task_power_sat95","task_bandwidth_sat95","task_joint_sat95","task_joint_exact_max","checkpoint_episode","checkpoint_sha256","algorithm"]
    with open(d/"task_results.csv","w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=keys,extrasaction="ignore"); w.writeheader()
        for r in rows: w.writerow(r)

def select_for(algo):
    entries=[]; missing=[]; audit_all=[]
    for ep in dc.EPS:
        aud=checkpoint_audit(algo,ep)
        audit_all.append({"algorithm":algo,"episode":int(ep),"ok":aud["ok"],"errors":aud["errors"],"out_dir":aud["out_dir"],
                          "checkpoint_path":aud["checkpoint_path"],"checkpoint_sha256":aud["checkpoint_sha256"],
                          "rows":len(aud["rows"]),"tasks_sha":aud["tasks_sha"],"task_ids_sha256":aud["task_ids_sha256"]})
        if not aud["ok"]: missing.append({"episode":ep,"errors":aud["errors"]}); continue
        entries.append(summarize_row(algo,ep,aud)); export_task_results(ep,aud)
    dc.write_json_atomic(dc.DEV/"checkpoint_audit.json",{"time":dc.now_bjt(),"algorithm":algo,"all_6_ok":len(entries)==6 and not missing,
        "n_expected":6,"n_checked":len(audit_all),"checkpoints":audit_all,"missing":missing,"dev300_manifest_sha256":dc.CONFIG["task_manifests"]["dev300"]["sha256"]})
    if len(entries)!=6:
        return {"ready":False,"algorithm":algo,"completed":len(entries),"missing":missing}
    def key(e):
        lat=e["success_avg_single_step_latency_ms"] if e["success_avg_single_step_latency_ms"] is not None else float("inf")
        return (-float(e["dev300_c1_score"]),-float(e["sr"]),float(lat),int(e["episode"]))
    ranked=sorted(entries,key=key)
    for i,e in enumerate(ranked,1): e["c1_rank"]=i; e["selected"]=bool(i==1)
    best=ranked[0]
    res={"ready":True,"experiment":dc.EXP,"algorithm":algo,"label":dc.LABELS[algo],"criterion":"C1 max full-precision Dev-300 mean K10-A reward",
         "tie_rule":"higher SR -> lower successful-task avg single-step latency ms -> lower episode",
         "selected_episode":int(best["episode"]),"selected_checkpoint":best["checkpoint_path"],"selected_checkpoint_sha256":best["checkpoint_sha256"],
         "selected_checkpoint_experiment":best["checkpoint_experiment"],
         "selected_metrics":{k:best.get(k) for k in ["dev300_c1_score","avg_reward","sr","sr_pct","success_avg_single_step_latency_ms","success_avg_cumulative_latency_ms","sle"]},
         "all_candidates_ranked":[{k:e.get(k) for k in FIELDS+["c1_rank","selected"]} for e in ranked],
         "selected_detail":{k:best.get(k) for k in FIELDS},"generated_at":dc.now_bjt(),"val_seen_used_for_selection":False,
         "dev300_manifest_sha256":dc.CONFIG["task_manifests"]["dev300"]["sha256"],
         "n_checkpoints":6,"n_tasks_per_checkpoint":300,"total_dev300_tasks":1800}
    dc.write_json_atomic(dc.DEV/"c1_selected_checkpoint.json",res)
    allsel=dc.read_json(dc.DEV/"selected_checkpoints.json",{}) or {}; allsel[algo]=res; allsel["time"]=dc.now_bjt()
    dc.write_json_atomic(dc.DEV/"selected_checkpoints.json",allsel)
    dc.write_json_atomic(dc.SERVER_ROOT/"dev300"/"selected_checkpoints.json",allsel)
    algo_rows=res["all_candidates_ranked"]
    def write_csv(path,rows):
        with open(path,"w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=FIELDS+["c1_rank","selected"],extrasaction="ignore"); w.writeheader(); [w.writerow(r) for r in rows]
    write_csv(dc.DEV/f"c1_ranking_{algo}.csv",algo_rows)
    write_csv(dc.DEV/"all_6_checkpoint_metrics.csv",algo_rows)
    write_csv(dc.DEV/"c1_ranking.csv",algo_rows)
    md=["# K12-Joint-E-SAC6000 Dev-300 C1 Selection Report","",f"- Generated: {dc.now_bjt()} (Beijing)",
        "- Official historical C1 rule: maximum **full-precision Dev-300 mean K10-A actual_episode_reward over all 300 tasks**; exact tie-break: higher SR, lower successful-task avg single-step latency ms, lower episode. No SLE used for C1, no SR threshold, no Val-Seen used.","",
        "## Selected checkpoint","",
        f"- Algorithm: {res['label']}",f"- Selected episode: **Ep{res['selected_episode']}**",f"- Checkpoint: `{res['selected_checkpoint']}`",
        f"- SHA256: `{res['selected_checkpoint_sha256']}`",
        f"- Dev-300 C1 score (Avg Reward): {res['selected_metrics']['dev300_c1_score']:.10f}",
        f"- SR: {res['selected_metrics']['sr_pct']:.4f}%",f"- Success single-step latency: {res['selected_metrics']['success_avg_single_step_latency_ms']:.6f} ms",
        f"- SLE: {res['selected_metrics']['sle']:.8f}","",
        "## All 6 candidate checkpoints ranked","",
        "| Rank | Ep | Dev-300 Avg Reward | SR% | Single-step Latency (ms) | Cumulative (ms) | SLE | Mean P (W) | Mean B (MHz) | Selected |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for e in ranked:
        md.append(f"| {e['c1_rank']} | {e['episode']} | {float(e['dev300_c1_score']):.10f} | {float(e['sr_pct']):.4f} | {float(e['success_avg_single_step_latency_ms']):.4f} | {float(e['success_avg_cumulative_latency_ms']):.4f} | {float(e['sle']):.8f} | {float(e['mean_power_w']):.6f} | {float(e['mean_bandwidth_mhz']):.6f} | {e['selected']} |")
    md += ["","- Full metrics: `dev300/all_6_checkpoint_metrics.csv`, `dev300/c1_ranking_sac_hybrid.csv`; selection: `dev300/c1_selected_checkpoint.json`; audit: `dev300/checkpoint_audit.json`.",
           "- Val-Seen is run only on the C1-selected checkpoint; Val-Seen is not used to re-select or alter selection.",""]
    dc.write_text_atomic(dc.DEV/"C1_SELECTION_REPORT.md","\n".join(md))
    return {"ready":True,"algorithm":algo,"selected_episode":int(best["episode"]),"selected_checkpoint_sha256":best["checkpoint_sha256"],
            "dev300_c1_score":best["dev300_c1_score"],"sr":best["sr"],"latency":best["success_avg_single_step_latency_ms"]}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--algorithm",choices=dc.ALGOS+["all"],default="all"); args=ap.parse_args()
    dc.ensure_dirs(); dc.DEV.mkdir(parents=True,exist_ok=True)
    algos=dc.ALGOS if args.algorithm=="all" else [args.algorithm]
    outs=[]; allok=True
    for a in algos:
        r=select_for(a); outs.append(r); allok=allok and r["ready"]
    print(json.dumps({"all_ready":allok,"results":outs},ensure_ascii=False)); return 0 if allok else 2
if __name__=="__main__": sys.exit(main())
