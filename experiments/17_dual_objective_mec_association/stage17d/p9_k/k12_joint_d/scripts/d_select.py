#!/usr/bin/env python3
"""K12-Joint-D Dev-300 C1 selection (official historical C1 rule, unchanged)."""
from __future__ import annotations
import argparse, csv, json, math, sys
from pathlib import Path
from collections import Counter
import numpy as np
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import d_common as dc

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
    seen=set(); idx_ok=True
    for i,r in enumerate(rows):
        tid=str(r.get("task_id")); t=tasks[i] if i<len(tasks) else None
        if tid in seen: errs.append(f"dup_{tid}"); break
        seen.add(tid)
        if t is None or tid!=str(t["episode_id"]) or int(r.get("order_idx",-1))!=i or int(r.get("task_index",-1))!=int(t["index"]):
            idx_ok=False; errs.append(f"order_mismatch_at_{i}"); break
        if r.get("split")!="dev300" or r.get("algorithm")!=algo or int(r.get("checkpoint_episode",-1))!=int(ep) or r.get("checkpoint_sha256")!=chk_sha:
            errs.append(f"meta_mismatch_at_{i}"); break
    if not idx_ok and not any(e.startswith("order_mismatch") for e in errs): errs.append("order_mismatch")
    try: metrics=dc.compute_metrics(rows) if len(rows)>0 else {}
    except Exception as e: metrics={}; errs.append(f"metrics_error:{e}")
    if comp.get("finished_at") and metrics:
        em=comp.get("metrics",{}) or {}
        if abs(float(em.get("avg_reward",-9))-float(metrics.get("avg_reward",-1)))>1e-9: errs.append("complete_metric_mismatch")
    return {"ok":len(errs)==0,"errors":errs,"rows":rows,"metrics":metrics,"out_dir":str(out),"checkpoint_sha256":chk_sha,"complete":comp,"tasks_sha":msha}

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
    return {"algorithm":algo,"Algorithm":dc.LABELS[algo],"episode":int(ep),"checkpoint_sha256":aud["checkpoint_sha256"],"checkpoint_path":str(dc.ckpt_path(algo,ep)),
      "dev300_n":len(rows),"dev300_audit_pass":aud["ok"],"dev300_c1_score":m.get("avg_reward"),"avg_reward":m.get("avg_reward"),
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
FIELDS=["algorithm","Algorithm","episode","checkpoint_sha256","checkpoint_path","dev300_n","dev300_audit_pass","dev300_c1_score","avg_reward","sr","sr_pct","n_success","n_failure","n_zero_service",
 "success_avg_single_step_latency_ms","success_avg_cumulative_latency_ms","sle","sle_independent_formula","sle_formula_error","mean_power_w","mean_bandwidth_mhz",
 "power_sat90","power_sat95","power_sat99","bandwidth_sat90","bandwidth_sat95","bandwidth_sat99","joint_sat95","joint_exact_max",
 "mean_task_total_energy_j","max_task_total_energy_j","min_remaining_energy_j","mean_transmission_energy_j","mean_hovering_energy_j","mean_encoding_energy_j","mean_motion_energy_j",
 "energy_constraint_violation_total","deadline_violation_total","success_mean_task_energy_j","failure_mean_task_energy_j","termination_reasons"]

def select_for(algo,write_all=True):
    entries=[]; missing=[]
    for ep in dc.EPS:
        aud=checkpoint_audit(algo,ep)
        if not aud["ok"]: missing.append({"episode":ep,"errors":aud["errors"]}); continue
        entries.append(summarize_row(algo,ep,aud))
    if len(entries)!=6:
        return {"ready":False,"algorithm":algo,"completed":len(entries),"missing":missing}
    def key(e):
        lat=e["success_avg_single_step_latency_ms"] if e["success_avg_single_step_latency_ms"] is not None else float("inf")
        return (-float(e["dev300_c1_score"]),-float(e["sr"]),float(lat),int(e["episode"]))
    ranked=sorted(entries,key=key)
    for i,e in enumerate(ranked,1): e["c1_rank"]=i; e["selected"]=bool(i==1)
    best=ranked[0]
    res={"ready":True,"algorithm":algo,"label":dc.LABELS[algo],"criterion":"C1 max full-precision Dev-300 mean K10-A reward",
         "tie_rule":"higher SR -> lower successful-task avg single-step latency ms -> lower episode",
         "selected_episode":int(best["episode"]),"selected_checkpoint":best["checkpoint_path"],"selected_checkpoint_sha256":best["checkpoint_sha256"],
         "selected_metrics":{k:best.get(k) for k in ["dev300_c1_score","avg_reward","sr","sr_pct","success_avg_single_step_latency_ms","success_avg_cumulative_latency_ms","sle"]},
         "all_candidates_ranked":[{k:e.get(k) for k in FIELDS+["c1_rank","selected"]} for e in ranked],
         "selected_detail":best,"generated_at":dc.now_bjt(),"val_seen_used_for_selection":False,"dev300_manifest_sha256":dc.CONFIG["task_manifests"]["dev300"]["sha256"]}
    selp=dc.DEV/"selected_checkpoints.json"
    allsel=dc.read_json(selp,{}) or {}
    allsel[algo]=res; allsel["time"]=dc.now_bjt()
    dc.write_json_atomic(selp,allsel)
    dc.write_json_atomic(dc.SERVER_ROOT/"dev300"/"selected_checkpoints.json",allsel)
    # write per-algo ranking csv and global files if all done
    algo_rows=[{k:e.get(k) for k in FIELDS+["c1_rank","selected"]} for e in ranked]
    for pref,rows in [(dc.DEV/f"c1_ranking_{algo}.csv",algo_rows)]:
        with open(pref,"w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=FIELDS+["c1_rank","selected"],extrasaction="ignore"); w.writeheader(); [w.writerow(r) for r in rows]
    # update global all metrics/ranking with all available algorithms ranked per algorithm
    all_rows=[]
    for a in dc.ALGOS:
        p=dc.DEV/f"c1_ranking_{a}.csv"
        if p.exists():
            with open(p,newline="",encoding="utf-8") as f:
                all_rows.extend(list(csv.DictReader(f)))
    with open(dc.DEV/"all_18_checkpoint_metrics.csv","w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=FIELDS+["c1_rank","selected"],extrasaction="ignore"); w.writeheader(); [w.writerow(r) for r in all_rows]
    # selection report
    md=["# K12-Joint-D Dev-300 C1 Selection Report","",f"- Generated: {dc.now_bjt()} (Beijing)","- Official historical C1 rule: maximum **full-precision Dev-300 mean K10-A actual_episode_reward over all 300 tasks**; exact tie-break: higher SR, lower successful-task avg single-step latency ms, lower episode. No SLE used for C1, no SR threshold, no Val-Seen used.",""]
    md += ["## Selected checkpoints","","| Algo | Selected Ep | Dev-300 C1 Score (Avg Reward) | SR% | Single-step Latency (ms) | Cumulative Latency (ms) | SLE | Checkpoint SHA256 |","|---|---:|---:|---:|---:|---:|---:|---|"]
    for a in dc.ALGOS:
        r=allsel.get(a,{})
        if r.get("ready"): md.append(f"| {r['label']} | {r['selected_episode']} | {r['selected_metrics']['dev300_c1_score']:.6f} | {r['selected_metrics']['sr_pct']:.2f} | {r['selected_metrics']['success_avg_single_step_latency_ms']:.2f} | {r['selected_metrics']['success_avg_cumulative_latency_ms']:.2f} | {r['selected_metrics']['sle']:.4f} | `{r['selected_checkpoint_sha256']}` |")
    md += ["","## All candidate ranking (per algorithm)","","| Algo | Rank | Ep | C1 Score | SR% | Latency(ms) | SLE | Selected |","|---|---:|---:|---:|---:|---:|---:|---|"]
    for a in dc.ALGOS:
        r=allsel.get(a,{})
        if not r.get("ready"): continue
        for e in r["all_candidates_ranked"]:
            md.append(f"| {r['label']} | {e['c1_rank']} | {e['episode']} | {float(e['dev300_c1_score']):.6f} | {float(e['sr_pct']):.2f} | {float(e['success_avg_single_step_latency_ms']):.2f} | {float(e['sle']):.4f} | {e['selected']} |")
    md += ["","- Full metrics: `dev300/all_18_checkpoint_metrics.csv`, `dev300/c1_ranking.csv`; machine-readable selections: `dev300/selected_checkpoints.json`.","- Val-Seen is run only on each algorithm's C1-selected checkpoint; Val-Seen is not used to re-select or alter selection.",""]
    dc.write_text_atomic(dc.DEV/"C1_SELECTION_REPORT.md","\n".join(md))
    # global c1_ranking.csv duplicates all metrics sorted per algorithm
    if len(all_rows)==18:
        shutil_copy=Path(dc.DEV/"all_18_checkpoint_metrics.csv").read_text(encoding="utf-8")
        dc.write_text_atomic(dc.DEV/"c1_ranking.csv",shutil_copy)
    return {"ready":True,"algorithm":algo,"selected_episode":int(best["episode"]),"selected_checkpoint_sha256":best["checkpoint_sha256"],"dev300_c1_score":best["dev300_c1_score"],"sr":best["sr"],"latency":best["success_avg_single_step_latency_ms"],"n_completed_all":len(all_rows)}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--algorithm",choices=dc.ALGOS+["all"],default="all"); args=ap.parse_args()
    dc.ensure_dirs(); (dc.DEV/"ppo").mkdir(parents=True,exist_ok=True); (dc.DEV/"ddpg").mkdir(parents=True,exist_ok=True); (dc.DEV/"td3").mkdir(parents=True,exist_ok=True)
    if args.algorithm=="all":
        outs=[]; allok=True
        for a in dc.ALGOS:
            r=select_for(a); outs.append(r); allok=allok and r["ready"]
        print(json.dumps({"all_ready":allok,"results":outs},ensure_ascii=False)); return 0 if allok else 2
    r=select_for(args.algorithm); print(json.dumps(r,ensure_ascii=False)); return 0 if r["ready"] else 2
if __name__=="__main__": sys.exit(main())
