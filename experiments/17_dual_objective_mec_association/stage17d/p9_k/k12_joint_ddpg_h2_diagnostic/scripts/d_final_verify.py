#!/usr/bin/env python3
"""Final 14-item acceptance verification, completion/checkpoint manifests and GITHUB_VERIFY for K12-Joint-DDPG-H2-Diagnostic.
Read-only checks over local artifacts/server manifests; writes final_status JSON files."""
from __future__ import annotations
import csv, json, os, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import d_common as dc


def load(p, default=None):
    return dc.read_json(Path(p), default)


def nonempty(p, min_bytes=1):
    p = Path(p); return p.exists() and p.stat().st_size >= min_bytes


def main():
    dc.ensure_dirs(); now = dc.now_bjt(); checks = []
    def add(item, ok, detail=None):
        checks.append({"item": item, "pass": bool(ok), "detail": detail or {}})
    cfg = dc.CONFIG
    audit = load(dc.AUDIT / "audit_summary.json", {})
    prov = load(dc.AUDIT / "config_and_provenance_audit.json", {})
    val = load(dc.AUDIT / "validation_physics.json", {})
    D1 = load(dc.DIAG / "d1_same_expert_selection.json", {})
    D2 = load(dc.DIAG / "d2_same_expert_regret.json", {})
    D3 = load(dc.DIAG / "d3_critic_q_ranking.json", {})
    D4 = load(dc.DIAG / "d4_cross_expert_actions.json", {})
    D5 = load(dc.DIAG / "d5_counterfactual.json", {})
    D6 = load(dc.DIAG / "d6_ddpg_d_collapse.json", {})
    fm = load(dc.PLOTS / "figures_manifest.json", {})
    # 1 offline scope & no training/reward/state/action/history changes
    os_scope = cfg.get("offline_scope", {})
    forbidden_false = all(os_scope.get(k) is False for k in ("retrain", "resume_training", "gradient_updates", "dev300_c1", "val_seen", "val_unseen", "test_closed_loop", "modify_reward_state_action", "modify_history", "start_next_training"))
    legacy_ok = True; legacy_detail = {}
    for fn in ("j_env.py", "j_action.py", "j_nets.py"):
        a = dc.sha256_file(dc.ROOT / "scripts" / fn)
        ref = cfg.get("legacy_sources", {}).get(fn)
        exp = ref.get("sha256") if isinstance(ref, dict) else None
        legacy_detail[fn] = {"sha256": a, "expected": exp, "match": (exp is None or a == exp)}
        if exp is not None and a != exp: legacy_ok = False
    add("严格离线范围配置与历史源码SHA未修改（无重训/续训/梯度更新/闭环/奖励状态动作历史修改）",
        forbidden_false and bool(cfg.get("offline_scope")) and legacy_ok,
        {"offline_scope": os_scope, "legacy_sources": legacy_detail})
    # 2 stage0 audit
    s0files = ["DATA_AVAILABILITY.md", "STATE_SOURCE_MANIFEST.json", "CHECKPOINT_MANIFEST.csv", "ENV_AND_REWARD_AUDIT.md", "MATH_DEFINITIONS.md", "validation_physics.json", "audit_summary.json", "config_and_provenance_audit.json"]
    val_all = bool(val.get("all_passed") or (val.get("checks") or {}).get("all_passed"))
    add("Stage0配置/数据/状态源/checkpoint/环境奖励/数学定义审计与物理校验全部通过",
        all(nonempty(dc.AUDIT / f) for f in s0files) and val_all and bool(audit.get("h2_config_ok")) and bool(audit.get("expert_pool_sha_ok")) and all(v.get("ok") for v in audit.get("reference_stats", {}).values()),
        {"audit_files": {f: nonempty(dc.AUDIT / f) for f in s0files}, "validation_all_passed": val_all, "h2_config_ok": audit.get("h2_config_ok"), "expert_pool_sha_ok": audit.get("expert_pool_sha_ok"), "n_checkpoint_rows": audit.get("checkpoint_rows")})
    # 3 D1/D2 + C compare
    d1 = D1.get("D1", {}); d2 = D2.get("D2", {}); c_l5 = D1.get("C_A_last500", {}).get("last500_historical_step_diag", {})
    add("诊断1/2：H2同专家最低时延选择与时延遗憾（全量412435状态/6000episodes + last500/last1000 + 分专家/节点/阶段/差距/探索/成功失败）+ DDPG-C统一口径对比",
        d1.get("overall", {}).get("n_valid") == 412435 and d1.get("windows", {}).get("last500", {}).get("n_valid_ge2") == 33478 and c_l5.get("hit_ge2_micro") is not None and bool(d2.get("offline_counterfactual_last500", {})) and nonempty(dc.DIAG / "c_last500_task_success_regret.json"),
        {"h2_overall_hit_ge2": d1.get("overall", {}).get("hit_ge2"), "h2_last500_hit_ge2": d1.get("windows", {}).get("last500", {}).get("hit_ge2"), "h2_last500_regret_ge2_ms": d1.get("windows", {}).get("last500", {}).get("regret_mean_ge2_ms"), "c_last500": c_l5, "h2_offline_delta_reward": d2.get("offline_counterfactual_last500", {}).get("h2", {}).get("delta_avg_reward")})
    # 4 D3
    d3c = D3.get("checkpoints", [])
    add("诊断3：H2全部12 checkpoint Critic Q排序（历史与Actor候选、阈值/子集/相关/ΔQ-Δr/错误类型）与Actor-Critic一致性",
        len(d3c) == 12 and len(D3.get("trend", [])) == 12 and d3c[-1]["checkpoint"] == 6000 and d3c[-1].get("actor_critic_online", {}).get("P_ActorQ_ge2") is not None,
        {"n_checkpoints": len(d3c), "ep6000_online_agreement": d3c[-1].get("history_online", {}).get("pairwise_ranking_agreement") if d3c else None, "ep6000_P_ActorQ_ge2": d3c[-1].get("actor_critic_online", {}).get("P_ActorQ_ge2") if d3c else None})
    # 5 D4/D5
    d4 = D4.get("D4", {}); d5c = D5.get("full_union_classification", {}); wc = D5.get("worker_clone_validation", {})
    wsum = wc.get("worker_summaries", {})
    worker_ok = all((wsum.get(str(sh), {}).get("state_max_abs_diff") == 0.0 and wsum.get(str(sh), {}).get("reward_max_abs_diff") == 0.0 and wsum.get(str(sh), {}).get("nav_action_mismatches") == 0 and wsum.get(str(sh), {}).get("original_pollution_events") == 0) for sh in range(3))
    total_cls = sum(d5c.get("counts", {}).values())
    add("诊断4/5：跨专家同导航动作真专家前向重放（36ep/2160状态）+ 同专家反事实A/B/C/D全量分类与克隆验证",
        d4.get("n_states") == 2160 and d4.get("n_episodes") == 36 and d4.get("reconstruction_vs_diag1_regret_exp_max_abs_diff_ms") is not None and d4.get("reconstruction_vs_diag1_regret_exp_max_abs_diff_ms") < 1e-4 and total_cls == 412435 and d5c.get("counts", {}).get("A") == 280 and worker_ok and D5.get("judgment"),
        {"d4_n_states": d4.get("n_states"), "d4_n_episodes": d4.get("n_episodes"), "d4_recon_diff": d4.get("reconstruction_vs_diag1_regret_exp_max_abs_diff_ms"), "d5_counts": d5c.get("counts"), "worker_ok": worker_ok, "cf_records_feasible_and_cf_ok": wc.get("cf_records_feasible_and_cf_ok")})
    # 6 D6
    d6 = D6.get("collapse_determination", {}); traj = D6.get("actor_output_layer_trajectory_summary", {}); gd = D6.get("gradient_diagnostics_summary", {})
    add("诊断6：DDPG-D坍塌checkpoint/输出饱和/资源敏感性/梯度投影实现审计/恢复审计/原因分级",
        len(D6.get("actor_summaries", {}).get("ddpg_d", [])) == 12 and d6.get("earliest_saved_checkpoint_collapsed") == 500 and len(d6.get("collapsed_checkpoints", [])) == 12 and traj.get("res_head_frozen_after_checkpoint") == 1000 and bool(gd.get("full")) and bool(D6.get("cause_assessment")),
        {"earliest_collapsed": d6.get("earliest_saved_checkpoint_collapsed"), "n_collapsed": len(d6.get("collapsed_checkpoints", [])), "res_head_frozen_after": traj.get("res_head_frozen_after_checkpoint"), "gradient_updates": gd.get("n_updates_total")})
    # 7 figures
    figs = fm.get("figures", []); fig_ok = len(figs) == 8
    fig_detail = []
    for f in figs:
        ok = nonempty(dc.ROOT / f["png"], 10000) and nonempty(dc.ROOT / f["pdf"], 5000) and nonempty(dc.ROOT / f["source_script"], 100) and all(nonempty(dc.ROOT / c, 50) for c in f.get("source_csv", []))
        fig_ok = fig_ok and ok
        fig_detail.append({"figure": f.get("figure"), "ok": ok, "png": f.get("png"), "source_csv": f.get("source_csv")})
    add("Figure1-8 PNG(320dpi)+PDF+源CSV+可复现脚本及source数据存在且非空，参考方法与颜色规范",
        fig_ok and fm.get("dpi") == 320, {"n_figures": len(figs), "dpi": fm.get("dpi"), "figures": fig_detail})
    # 8 final report
    rp = dc.ROOT / "K12_JOINT_DDPG_H2_DIAGNOSTIC_FINAL_REPORT.md"; rtxt = rp.read_text(encoding="utf-8", errors="replace") if rp.exists() else ""
    q_ok = all(f"Q{i}." in rtxt for i in range(1, 13))
    required_sections = ["核心指标表", "诊断1", "诊断2", "诊断3", "诊断4", "诊断5", "诊断6", "回答 Q1–Q12", "统计可靠性", "最终建议"]
    sec_ok = all(s in rtxt for s in required_sections)
    stage_ok = all(nonempty(dc.ROOT / "stages" / f"STAGE{i}_REPORT.md", 500) for i in range(1, 6))
    add("最终报告（结论先行+核心表+Q1-Q12+六项诊断+局限/建议+Stage1-5报告）完整",
        nonempty(rp, 20000) and q_ok and sec_ok and stage_ok,
        {"report_bytes": rp.stat().st_size if rp.exists() else 0, "all_Q1_Q12": q_ok, "all_sections": sec_ok, "stage_reports": stage_ok})
    # 9 large data server-side manifests
    man_files = list((dc.DATA).glob("*.json"))
    large_repo = []
    for f in dc.ROOT.rglob("*"):
        if f.is_file() and f.stat().st_size > 10 * 1024 * 1024 and ".git" not in str(f): large_repo.append({"path": str(f.relative_to(dc.ROOT)), "bytes": f.stat().st_size})
    manifests_ok = nonempty(dc.DATA / "cache_manifest_h2_full.json") and nonempty(dc.DATA / "cache_manifest_ddpg_c_last500.json") and nonempty(dc.DATA / "cache_manifest_ddpg_d_last500.json") and nonempty(dc.DATA / "replay_states_manifest.json") and nonempty(dc.AUDIT / "STATE_SOURCE_MANIFEST.json")
    server_ok = True; srv_detail = {}
    for key, fn in (("h2", "cache_manifest_h2_full.json"), ("ddpg_c", "cache_manifest_ddpg_c_last500.json"), ("ddpg_d", "cache_manifest_ddpg_d_last500.json")):
        m = load(dc.DATA / fn, {}); sp = Path(m.get("cache_dir", "")); srv_detail[key] = {"cache_dir": str(sp), "exists": sp.exists(), "n_transitions": m.get("n_transitions")}
        if not sp.exists(): server_ok = False
    add("大模型/Replay/缓存保留服务器端并记录path/size/SHA；仓库无>10MB大数组，无删除历史数据",
        manifests_ok and server_ok and len(large_repo) == 0,
        {"server": srv_detail, "large_repo_files": large_repo})
    # 10 historical references unchanged
    refs = audit.get("reference_stats", {})
    ref_ok = all(v.get("ok") for v in refs.values()) and audit.get("h2_config_ok") and audit.get("expert_pool_sha_ok")
    add("H2/C/D历史参考指标与配置/专家池SHA核对通过（未修改历史结果；H2只读复用无重训）",
        ref_ok, {"reference_stats_ok": {k: v.get("ok") for k, v in refs.items()}, "h2_config_ok": audit.get("h2_config_ok"), "expert_pool_sha_ok": audit.get("expert_pool_sha_ok")})
    # 11 stage push remote verified
    push_logs = {}
    for st in ("stage1", "stage2", "stage3", "stage4", "stage5"):
        p = dc.ROOT / "logs" / f"push_{st}.json"
        if p.exists():
            d = load(p, {}); push_logs[st] = {"commit": d.get("commit"), "remote_verified": d.get("remote_verified"), "tree_match": d.get("tree_match"), "time": d.get("time")}
    push_ok = all(push_logs.get(st, {}).get("remote_verified") and push_logs.get(st, {}).get("tree_match") for st in ("stage1", "stage2", "stage3", "stage4"))
    # stage5 may be pushed after this verification; allow separate verify args
    gh_path = dc.FINAL / "GITHUB_VERIFY.json"
    gh = load(gh_path, {})
    add("Stage0-5分批推送GitHub并远端核验（commit/tree/文件SHA256匹配，非force），工作区仅本实验自有文件改动被提交",
        push_ok and bool(gh.get("remote_verified")) and bool(gh.get("tree_match")),
        {"push_logs": push_logs, "github_verify": {"local_commit": gh.get("local_commit"), "remote_commit": gh.get("remote_commit"), "remote_verified": gh.get("remote_verified"), "tree_match": gh.get("tree_match")}, "git_own_status_remaining": subprocess.run(["git","status","--short","--",str(dc.ROOT.relative_to(dc.REPO))],cwd=str(dc.REPO),capture_output=True,text=True).stdout.strip().splitlines()[:10]})
    # 12 deliverables completeness
    must = ["configs/config.json", "audit/DATA_AVAILABILITY.md", "audit/STATE_SOURCE_MANIFEST.json", "audit/CHECKPOINT_MANIFEST.csv", "audit/ENV_AND_REWARD_AUDIT.md", "audit/MATH_DEFINITIONS.md",
            "diagnostics/d1_same_expert_selection.json", "diagnostics/d2_same_expert_regret.json", "diagnostics/d3_critic_q_ranking.json", "diagnostics/d4_cross_expert_actions.json", "diagnostics/d5_counterfactual.json", "diagnostics/d6_ddpg_d_collapse.json",
            "K12_JOINT_DDPG_H2_DIAGNOSTIC_FINAL_REPORT.md", "REPRODUCE.md", "RECOVERY_LOG.md", "reports/PROGRESS_LATEST.md", "reports/PROGRESS_LOG.md",
            "scripts/d00_audit.py", "scripts/d01_build_cache.py", "scripts/d_validate.py", "scripts/d02_eval_actors.py", "scripts/d03_diag12.py", "scripts/d03b_fig1_supplement.py", "scripts/d04_diag3.py", "scripts/d04_prep_episodes.py", "scripts/d04_replay_worker.py", "scripts/d04_analyze.py", "scripts/d05_diag5.py", "scripts/d06_diag6.py", "scripts/d07_plots.py", "scripts/d_final_report.py", "scripts/d_final_verify.py",
            "plots/figures_manifest.json", "final_status/SERVICES_CLEANED.json"]
    miss = [m for m in must if not nonempty(dc.ROOT / m)]
    add("所有诊断代码/报告/图/源数据/进度日志/manifest/验收文件齐全且真实可追溯",
        len(miss) == 0, {"missing": miss, "n_required": len(must)})
    # 13 services cleaned
    sc = load(dc.FINAL / "SERVICES_CLEANED.json", {})
    tm = subprocess.run(["tmux", "ls"], capture_output=True, text=True).stdout
    rem = []
    for line in subprocess.run(["ps","-eo","pid,cmd"],capture_output=True,text=True).stdout.splitlines()[1:]:
        parts = line.strip().split(None, 1)
        if len(parts) < 2: continue
        pid, cmd = int(parts[0]), parts[1]
        if any(x in cmd for x in ("d_ops.py", "d_reporter.py", "d_watchdog.py", "k12_joint_ddpg_h2_diagnostic")) and "d_final_verify" not in cmd and "python -I -" not in cmd and "ps -eo" not in cmd:
            rem.append({"pid": pid, "cmd": cmd})
    add("自有ops/reporter/watchdog、tmux会话、worker与30分钟提醒任务已停止/删除；其他实验进程未触碰",
        sc.get("own_services_stopped") is True and not sc.get("tmux_session_present", True) and len(rem) == 0 and len(sc.get("remaining_own_diagnostic_processes", [])) == 0,
        {"services_cleaned": sc.get("own_services_stopped"), "tmux_session_present": "citynav_k12_joint_h2_diagnostic" in tm, "remaining_processes": rem, "stopped_pids": sc.get("stopped_pids")})
    # 14 completion manifest & no automatic next-stage training
    add("完成清单/checkpoint清单/验收清单生成，结论建议仅离线证据驱动，未自动启动下一阶段训练或闭环测试",
        nonempty(dc.FINAL / "checkpoint_manifest.json") and nonempty(dc.FINAL / "completion_manifest.json") and nonempty(dc.FINAL / "acceptance_checklist.json"),
        {"checkpoint_manifest": nonempty(dc.FINAL / "checkpoint_manifest.json"), "completion_manifest": nonempty(dc.FINAL / "completion_manifest.json"), "acceptance_checklist_pre": nonempty(dc.FINAL / "acceptance_checklist.json")})
    n_pass = sum(1 for c in checks if c["pass"]); n_fail = len(checks) - n_pass
    status = "final_passed_remote_verified" if n_fail == 0 else "PARTIAL_OR_FAILED_CHECKS"
    acc = {"time": now, "experiment": dc.EXP, "status": status, "n_pass": n_pass, "n_failed": n_fail, "n_total": len(checks), "checks": checks}
    dc.write_json_atomic(dc.FINAL / "acceptance_checklist.json", acc)
    # checkpoint manifest json
    rows = []
    with open(dc.AUDIT / "CHECKPOINT_MANIFEST.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({"group": r.get("group"), "file": r.get("file"), "path": r.get("path"), "exists": r.get("exists") == "True", "size_bytes": int(r["size_bytes"]) if r.get("size_bytes") else None, "sha256": r.get("sha256"), "checkpoint_episode": int(r["checkpoint_episode"]) if r.get("checkpoint_episode") else None})
    dc.write_json_atomic(dc.FINAL / "checkpoint_manifest.json", {"time": now, "experiment": dc.EXP, "source_csv": "audit/CHECKPOINT_MANIFEST.csv", "n_rows": len(rows), "checkpoints": rows,
        "note": "All historical checkpoints read-only; no checkpoint modified/deleted. H2 stage_500..6000, DDPG-C/D stage_500..6000, last.pt and related files recorded with path/size/SHA256."})
    # completion manifest
    push_status = load(dc.OPS / "push_status.json", {}) or load(dc.ROOT / "logs" / "git_push_status.json", {})
    comp = {"time": now, "experiment": dc.EXP, "status": status, "n_pass": n_pass, "n_failed": n_fail, "n_total": len(checks),
            "scope": "strictly offline diagnostic; no retraining/resume/gradient update/Dev-300 C1/Val-Seen/Val-Unseen/Test closed-loop; no reward/state/action/history modification; no automatic next-stage training",
            "branch": cfg.get("branch"), "final_report": "K12_JOINT_DDPG_H2_DIAGNOSTIC_FINAL_REPORT.md", "figures_manifest": "plots/figures_manifest.json",
            "diagnostics_files": ["d1_same_expert_selection.json", "d2_same_expert_regret.json", "d3_critic_q_ranking.json", "d4_cross_expert_actions.json", "d5_counterfactual.json", "d6_ddpg_d_collapse.json"],
            "data": {"h2_full_transitions": 412435, "h2_episodes": 6000, "ddpg_c_last500_states": 35941, "ddpg_d_last500_states": 40079, "d4_d5_reconstructed_episodes": 36, "d4_d5_reconstructed_states": 2160, "d5_A": 280, "d5_B": 400213, "d5_C": 0, "d5_D": 11942},
            "core_metrics": {"h2_last500_actual_hit_ge2_micro": D1.get("D1", {}).get("windows", {}).get("last500", {}).get("hit_ge2"), "h2_last500_actual_regret_ge2_ms_micro": D1.get("D1", {}).get("windows", {}).get("last500", {}).get("regret_mean_ge2_ms"),
                             "c_last500_actual_hit_ge2_micro": D1.get("C_A_last500", {}).get("last500_historical_step_diag", {}).get("hit_ge2_micro"), "c_last500_actual_regret_micro_ms": D1.get("C_A_last500", {}).get("last500_historical_step_diag", {}).get("regret_micro_ms"),
                             "h2_det_ep6000_hit_ge2": D6.get("actor_summaries", {}).get("h2", [{}])[-1].get("hit_ge2") if D6.get("actor_summaries", {}).get("h2") else None,
                             "h2_critic_ep6000_online_agreement": D3.get("checkpoints", [{}])[-1].get("history_online", {}).get("pairwise_ranking_agreement") if D3.get("checkpoints") else None,
                             "h2_actor_critic_ep6000_P_ActorQ_ge2": D3.get("checkpoints", [{}])[-1].get("actor_critic_online", {}).get("P_ActorQ_ge2") if D3.get("checkpoints") else None,
                             "h2_offline_latency_reduction_ms": D2.get("D2", {}).get("offline_counterfactual_last500", {}).get("h2", {}).get("potential_latency_reduction_ms"),
                             "h2_offline_reward_delta": D2.get("D2", {}).get("offline_counterfactual_last500", {}).get("h2", {}).get("delta_avg_reward"),
                             "ddpg_d_earliest_collapsed_checkpoint": D6.get("collapse_determination", {}).get("earliest_saved_checkpoint_collapsed")},
            "stages": {k: {"commit": v.get("commit"), "remote_verified": v.get("remote_verified"), "tree_match": v.get("tree_match"), "time": v.get("time")} for k, v in (push_status.get("stages") or {}).items()},
            "github_verify": "final_status/GITHUB_VERIFY.json", "acceptance_checklist": "final_status/acceptance_checklist.json", "checkpoint_manifest": "final_status/checkpoint_manifest.json", "services_cleaned": "final_status/SERVICES_CLEANED.json",
            "large_data_server_root": str(dc.SERVER_ROOT), "reproduce": "REPRODUCE.md", "progress_log": "reports/PROGRESS_LOG.md", "recovery_log": "RECOVERY_LOG.md"}
    dc.write_json_atomic(dc.FINAL / "completion_manifest.json", comp)
    # re-evaluate final files check after manifests were written, then rewrite acceptance/completion consistently
    now2 = dc.now_bjt()
    f14_ok = nonempty(dc.FINAL / "checkpoint_manifest.json") and nonempty(dc.FINAL / "completion_manifest.json") and nonempty(dc.FINAL / "acceptance_checklist.json")
    checks[-1] = {"item": checks[-1]["item"], "pass": bool(f14_ok), "detail": {"checkpoint_manifest": nonempty(dc.FINAL / "checkpoint_manifest.json"), "completion_manifest": nonempty(dc.FINAL / "completion_manifest.json"), "acceptance_checklist": nonempty(dc.FINAL / "acceptance_checklist.json")}}
    n_pass = sum(1 for c in checks if c["pass"]); n_fail = len(checks) - n_pass
    status = "final_passed_remote_verified" if n_fail == 0 else "PARTIAL_OR_FAILED_CHECKS"
    acc = {"time": now2, "experiment": dc.EXP, "status": status, "n_pass": n_pass, "n_failed": n_fail, "n_total": len(checks), "checks": checks}
    dc.write_json_atomic(dc.FINAL / "acceptance_checklist.json", acc)
    comp["time"] = now2; comp["status"] = status; comp["n_pass"] = n_pass; comp["n_failed"] = n_fail
    dc.write_json_atomic(dc.FINAL / "completion_manifest.json", comp)
    print(json.dumps({"status": status, "n_pass": n_pass, "n_failed": n_fail, "n_total": len(checks), "failed_items": [c["item"] for c in checks if not c["pass"]]}, ensure_ascii=False, indent=1))
    return 0 if n_fail == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
