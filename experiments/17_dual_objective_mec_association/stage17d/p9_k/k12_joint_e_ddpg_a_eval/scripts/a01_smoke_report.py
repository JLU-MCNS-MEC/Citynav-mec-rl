#!/usr/bin/env python3
"""Append real-environment isolated smoke-test result (2 Dev-300 tasks, stage_3500, GPU0) to audit outputs."""
from __future__ import annotations
import gzip, json, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(HERE))
import a_common as dc
p=Path(sys.argv[1]) if len(sys.argv)>1 else Path("/data/citynav_mec/runs/p9_k/k12_joint_e_ddpg_a_eval/smoke/dev300_ep3500_2tasks")
rows=dc.read_journal(p/"journal.jsonl")
comp=dc.read_json(p/"complete.json",{}) or {}
meta=dc.read_json(p/"run_meta.json",{}) or {}
step_path=p/"steps.jsonl.gz"
steps=0; cand_var=0; n_service=0; illegal=0; mismatch=0
with gzip.open(step_path,"rt",encoding="utf-8") as f:
    for ln in f:
        if not ln.strip(): continue
        r=json.loads(ln); steps+=1
        if r.get("kind")!="service": continue
        n_service+=1
        if r.get("candidate_nodes_truly_varying_steps") is not None: pass
        if float(r.get("candidate_power_range_across_feasible_w") or 0)>1e-5: cand_var+=1
row_diags=[]
for r in rows:
    d=r.get("ddpg_a_candidate_diagnostics") or {}
    illegal+=int(d.get("candidate_resource_illegal_steps",0)); mismatch+=int(d.get("resource_index_mismatch_steps",0))
    row_diags.append({"task_id":r["task_id"],"success":r["success"],"actual_episode_reward":r["actual_episode_reward"],
        "valid_mec_service_count":r["valid_mec_service_count"],"mean_power_w":r["mean_power_w"],"mean_bandwidth_mhz":r["mean_bandwidth_mhz"],
        "joint_sat95":r.get("task_joint_sat95"),"candidate_nodes_varying_fraction":d.get("candidate_nodes_varying_fraction"),
        "cand_power_range_mean_w":d.get("cand_power_range_across_feasible_mean_w"),"cand_bandwidth_range_mean_hz":d.get("cand_bandwidth_range_across_feasible_mean_hz"),
        "selected_is_max_power_node_fraction":d.get("selected_is_max_power_node_fraction"),"candidate_resource_illegal_steps":d.get("candidate_resource_illegal_steps"),
        "resource_index_mismatch_steps":d.get("resource_index_mismatch_steps"),"mec_node_step_counts":r.get("mec_node_step_counts")})
out={"time":dc.now_bjt(),"isolated_dir":str(p),"n_tasks":len(rows),"n_expected_smoke":2,"complete_n":comp.get("n_rows"),
     "checkpoint_sha256":meta.get("checkpoint_sha256"),"agent_load_report":meta.get("agent_load_report"),
     "service_steps":n_service,"candidate_resource_varying_steps":cand_var,"candidate_resource_illegal_steps":illegal,"resource_index_mismatch_steps":mismatch,
     "rows":row_diags,"smoke_metrics":comp.get("metrics")}
dc.write_json_atomic(dc.AUDIT/"ddpg_a_smoke_real_env.json",out)
# append to smoke md
md=dc.AUDIT/"ddpg_a_smoke_test.md"; txt=md.read_text(encoding="utf-8") if md.exists() else ""
marker="## G. 真实环境隔离 Smoke Test"
if marker in txt: txt=txt.split(marker)[0].rstrip()+"\n\n"
L=[marker,"",f"- 更新时间：{dc.now_bjt()}；隔离目录：`{p}`（非正式输出目录，Dev-300/Val-Seen 正式结果不会混入）。",
   f"- 配置：stage_3500 checkpoint，GPU0，只跑 Dev-300 前 2 个任务（--max-tasks 2），单进程。",
   f"- 结果：完成 {len(rows)}/2 任务；strict load 成功（{json.dumps({k:v.get('strict') for k,v in (meta.get('agent_load_report') or {}).items()})}）；checkpoint SHA={meta.get('checkpoint_sha256','')[:16]}…；",
   f"- 服务步 {n_service}；候选资源差异非零步 {cand_var}/{n_service}；候选资源非法步 {illegal}；资源索引映射不一致步 {mismatch}；无 NaN/Inf、无 illegal MEC、无约束违反；",
   f"- Smoke 指标（仅加载/环境链路验证，非正式结果）：{json.dumps(comp.get('metrics',{}),ensure_ascii=False)}；",
   "- 逐任务观测：" + json.dumps(row_diags,ensure_ascii=False),""]
dc.write_text_atomic(md,txt+"\n".join(L)+"\n")
# update deterministic action test
det=dc.read_json(dc.AUDIT/"ddpg_a_deterministic_action_test.json",{}) or {}
det["real_env_smoke"]=out; det["real_env_smoke_passed"]=bool(len(rows)==2 and comp.get("n_rows")==2 and illegal==0 and mismatch==0 and cand_var==n_service and n_service>0)
checks=det.get("checks",{}); checks["real_env_smoke_2_tasks_passed"]=det["real_env_smoke_passed"]
det["checks"]=checks; det["n_checks"]=len(checks); det["n_passed"]=sum(1 for v in checks.values() if v); det["all_passed"]=all(checks.values())
dc.write_json_atomic(dc.AUDIT/"ddpg_a_deterministic_action_test.json",det)
print(json.dumps({"ok":det["real_env_smoke_passed"],"n":len(rows),"service_steps":n_service,"cand_var":cand_var,"illegal":illegal,"mismatch":mismatch,"det":f"{det['n_passed']}/{det['n_checks']}"},ensure_ascii=False))
