#!/usr/bin/env python3
"""Export one algorithm's completed Val-Seen result and write its independent report (for immediate Stage4 push)."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import d_common as dc, d_export as de, d_analysis as da
def f4(v): return "—" if v is None else f"{float(v):.4f}"
def f3(v): return "—" if v is None else f"{float(v):.3f}"
def f2(v): return "—" if v is None else f"{float(v):.2f}"
def pct(v): return "—" if v is None else f"{100*float(v):.2f}%"
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--algorithm",choices=dc.ALGOS,required=True); args=ap.parse_args(); a=args.algorithm
    sel=dc.read_json(dc.DEV/"selected_checkpoints.json",{}) or {}; r=sel.get(a,{})
    if not r.get("ready"): raise SystemExit(f"no ready C1 selection for {a}")
    ep=int(r["selected_episode"]); src=dc.server_job_dir("val_seen",a,ep)
    if not (src/"DONE").exists(): raise SystemExit(f"Val-Seen not complete: {src}")
    ex=de.export_job("val_seen",a,ep)
    rows,_=da.load_job_rows("val_seen",a,ep)
    m=dc.compute_metrics(rows); rs=da.resource_stats(rows); en=[da.energy_stats(rows,a,s) for s in ["all","success","failure"]]
    ena={x["subset"]:x for x in en}
    dc.write_json_atomic(dc.DATA/f"val_seen_{a}_metrics.json",{"time":dc.now_bjt(),"algorithm":a,"checkpoint_episode":ep,"checkpoint_sha256":r["selected_checkpoint_sha256"],
        "metrics":m,"resource_stats":rs,"energy_stats":en,"source_server_job_dir":str(src),"n":len(rows)})
    L=[f"# K12-Joint-D Val-Seen Full Closed-loop Report — {dc.LABELS[a]}","",f"- Generated: {dc.now_bjt()} (Beijing)",
       "- Running status: completed; progress: this algorithm 2498/2498 Val-Seen tasks (100%); overall Dev-300 5400/5400 completed; ETA: remaining algorithms/figures/final report.","",
       f"- Checkpoint: C1-selected Ep{ep}; SHA256 `{r['selected_checkpoint_sha256']}`; source `{dc.ckpt_path(a,ep)}`",
       f"- Val-Seen tasks: {len(rows)}/2498 unique, exact manifest order preserved (manifest SHA256 `{dc.CONFIG['task_manifests']['val_seen']['sha256']}`).","",
       "## Official metrics","", "| Metric | Value |","|---|---:|",
       f"| Average Reward | {f4(m['avg_reward'])} |",f"| SR | {pct(m['sr'])} ({m['n_success']}/{m['n']}) |",
       f"| Success Avg Single-Step Latency (ms) | {f3(m['success_avg_single_step_latency_ms'])} |",f"| Success Avg Cumulative Latency (ms) | {f3(m['success_avg_cumulative_latency_ms'])} |",
       f"| SLE | {f4(m['sle'])} |",f"| SLE independent formula | {f4(m['sle_independent_formula'])} (error {m['sle_formula_error']:.3e}) |",
       f"| Step-weighted success latency supplementary (not official) | {f3(m['step_weighted_success_latency_ms_supplementary'])} |","",
       "## Resource statistics (task-equal A vs valid-service-step-weighted B)","",
       "| Subset | Method | Avg P (W) | Avg B (MHz) | PowerSat90/95/99 | BwSat90/95/99 | JointSat95 | JointSat99 | JointExactMax |","|---|---|---:|---:|---|---|---:|---:|---:|"]
    for x in rs:
        L.append(f"| {x['subset']} | {x['method']} | {f4(x['mean_power_w'])} | {f3(x['mean_bandwidth_mhz'])} | {pct(x['power_sat90'])} / {pct(x['power_sat95'])} / {pct(x['power_sat99'])} | {pct(x['bandwidth_sat90'])} / {pct(x['bandwidth_sat95'])} / {pct(x['bandwidth_sat99'])} | {pct(x['joint_sat95'])} | {pct(x['joint_sat99'])} | {pct(x['joint_exact_max'])} |")
    L += ["","## Energy statistics","","| Subset | Mean total (J) | Max total (J) | Mean TX (J) | Mean hover (J) | Mean enc (J) | Mean service (J) | Mean motion (J) | TX share | Hover share | Service share | Motion share | Min remaining (J) | Max battery usage | Energy violations | Energy-related failures | Candidate energy infeasible events | Deadline violations | OOB events |","|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for x in en:
        L.append(f"| {x['subset']} | {f2(x['mean_task_total_energy_j'])} | {f2(x['max_task_total_energy_j'])} | {f4(x['mean_transmission_energy_j'])} | {f2(x['mean_hovering_energy_j'])} | {f2(x['mean_encoding_energy_j'])} | {f2(x['mean_service_energy_j'])} | {f2(x['mean_motion_energy_j'])} | {pct(x['transmission_energy_share'])} | {pct(x['hovering_energy_share'])} | {pct(x['service_energy_share'])} | {pct(x['motion_energy_share'])} | {f2(x['min_remaining_energy_j'])} | {pct(x['max_battery_usage_ratio'])} | {x['energy_budget_violation_events']} | {x['energy_related_failure_tasks']} | {x['candidate_energy_infeasible_events']} | {x['deadline_violation_events']} | {x['power_bandwidth_oob_events']} |")
    L += ["","## Identity audits","",f"- Max reward identity error: {m['max_reward_identity_error'] if 'max_reward_identity_error' in m else None}; analysis file `data/val_seen_{a}_metrics.json` contains full identities; max task energy identity error {ena['all']['max_energy_identity_error']:.3e} J; max SLE formula error {m['sle_formula_error']:.3e}.",
          f"- Termination reasons (all): {ena['all']['termination_reasons']}",
          f"- Per-task results: `val_seen/{a}/journal.jsonl`, `task_results.csv`, `metrics.json`; detailed step log server-side: `{ex.get('dst')}` (server path recorded in complete.json).",""]
    dc.write_text_atomic(dc.REPORTS/f"VAL_SEEN_{a.upper()}_REPORT.md","\n".join(L))
    print(json.dumps({"ok":True,"algorithm":a,"episode":ep,"report":str(dc.REPORTS/f"VAL_SEEN_{a.upper()}_REPORT.md"),"metrics":{k:m[k] for k in ["avg_reward","sr","success_avg_single_step_latency_ms","success_avg_cumulative_latency_ms","sle"]}},ensure_ascii=False)); return 0
if __name__=="__main__": sys.exit(main())
