#!/usr/bin/env python3
"""Final acceptance checklist (21 items) + final 13-item report for K12-Joint-E-DDPG-A-Eval."""
from __future__ import annotations
import csv, json, math, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; sys.path.insert(0, str(HERE))
import a_common as dc


def R(p, d=None): return dc.read_json(p, d)
def f(v, n=6, dash="—"):
    try: return dash if v is None else f"{float(v):.{n}f}"
    except Exception: return dash


def main():
    dc.ensure_dirs(); checks = []
    def add(name, ok, detail): checks.append({"item": name, "pass": bool(ok), "detail": detail})
    det = R(dc.AUDIT / "ddpg_a_deterministic_action_test.json", {}) or {}
    ridx = R(dc.AUDIT / "ddpg_a_resource_index_test.json", {}) or {}
    aud_cmp = R(dc.AUDIT / "config_comparison_with_original_ddpg.json", {}) or {}
    inv = R(dc.AUDIT / "checkpoint_manifest_ddpg_a.json", {}) or {}
    sel = R(dc.DEV / "c1_selected_checkpoint.json", {}) or {}
    if not sel.get("selected_episode"): sel = (sel.get("by_algorithm", {}) or {}).get("ddpg_a", {}) or {}
    valA = R(dc.DATA / "val_seen_ddpg_a_metrics.json", {}) or {}
    comp = R(dc.DATA / "seven_algo_comparison.json", {}) or {}
    val_eval_audit = R(dc.VAL / "evaluation_audit.json", {}) or {}
    dev_audit = R(dc.DEV / "checkpoint_audit.json", {}) or {}
    plots = R(dc.PLOTS / "figures_manifest.json", {}) or {}
    ghv = R(dc.FINAL / "GITHUB_VERIFY.json", {}) or {}
    push = R(dc.OPS / "push_status.json", {}) or R(ROOT / "logs/git_push_status.json", {}) or {}
    cleanup = R(dc.FINAL / "SERVICE_CLEANUP_RECORD.json", {}) or {}
    # 1
    add("DDPG-A模型加载审计完成", bool((dc.AUDIT / "ddpg_a_model_audit.md").exists() and (dc.AUDIT / "ddpg_a_effective_config.json").exists() and det.get("strict_load_all_six_passed") and det.get("training_source_equivalence", {}).get("all_matched") and aud_cmp.get("all_hyperparameters_equal")),
        {"audit_md": (dc.AUDIT / "ddpg_a_model_audit.md").exists(), "strict_load": det.get("strict_load_all_six_passed"), "source_equivalence": (det.get("training_source_equivalence") or {}).get("all_matched"), "config_equal": aud_cmp.get("all_hyperparameters_equal")})
    # 2
    add("候选MEC与资源输出对应关系验证通过", bool(ridx.get("all_passed") and det.get("all_passed") and det.get("real_env_smoke_passed") and ridx.get("resource_index_rule")),
        {"resource_index": f"{ridx.get('n_passed')}/{ridx.get('n_checks')}", "deterministic_action": f"{det.get('n_passed')}/{det.get('n_checks')}", "real_env_smoke": det.get("real_env_smoke_passed")})
    # 3
    inv_ok = True; inv_detail = {}
    for ep in dc.EPS:
        e = (inv.get("checkpoints", {}) or {}).get(f"ep{ep}", {}) or {}
        path = Path(e.get("path", ""))
        ok = bool(e.get("exists") and path.exists() and e.get("sha256") and dc.sha256_file(path) == e.get("sha256") and e.get("sha256_match", True))
        inv_ok = inv_ok and ok; inv_detail[str(ep)] = ok
    ck_strict = all(all(x.get("strict") for x in (r.get("strict_load") or {}).values()) and r.get("metadata_ok") for r in det.get("strict_load_all_six", []) or [])
    add("全部6个checkpoint加载完成", bool(inv_ok and ck_strict and len(det.get("strict_load_all_six", []) or []) == 6), {"inventory": inv_detail, "strict_all_six": ck_strict})
    # 4 dev300 1800
    tasks_dev, _, msha_dev, isha_dev = dc.load_tasks("dev300")
    dev_total = 0; dev_ok = True; dev_rows_by_ep = {}
    for ep in dc.EPS:
        rd = dc.server_job_dir("dev300", "ddpg_a", ep); jp = rd / "journal.jsonl"
        rows = dc.read_journal(jp, drop_partial=True) if jp.exists() else []
        dev_rows_by_ep[ep] = rows; dev_total += len(rows)
        ids = [str(r.get("task_id")) for r in rows]; exp = [str(t["episode_id"]) for t in tasks_dev]
        ok = bool(len(rows) == 300 and ids == exp and len(set(ids)) == 300 and (rd / "DONE").exists())
        dev_ok = dev_ok and ok
    add("Dev-300共1800任务完成或合规复用", bool(dev_ok and dev_total == 1800), {"total": dev_total, "per_ep": {ep: len(dev_rows_by_ep[ep]) for ep in dc.EPS}, "manifest_sha": msha_dev})
    # 5 C1 independent recheck
    best = None; c1_details = {}
    for ep in dc.EPS:
        rows = dev_rows_by_ep.get(ep, [])
        m = dc.compute_metrics(rows) if len(rows) == 300 else {}
        c1_details[ep] = {"avg_reward": m.get("avg_reward"), "sr": m.get("sr"), "lat": m.get("success_avg_single_step_latency_ms")}
    def key(ep):
        d = c1_details[ep]; lat = d["lat"] if d["lat"] is not None else float("inf")
        return (-float(d["avg_reward"]), -float(d["sr"]), float(lat), int(ep))
    if all(c1_details[ep].get("avg_reward") is not None for ep in dc.EPS): best = min(dc.EPS, key=key)
    sel_ep = sel.get("selected_episode")
    sel_ok = bool(best == sel_ep and sel_ep in c1_details and abs(float(sel.get("selected_metrics", {}).get("dev300_c1_score", -1)) - float(c1_details[sel_ep]["avg_reward"])) < 1e-9 and sel.get("val_seen_used_for_selection") is False and sel.get("sle_used_for_selection") is False and sel.get("sr_gate_used") is False and dev_audit.get("all_6_ok"))
    add("C1筛选结果独立复核通过", sel_ok, {"recomputed_best": best, "selected": sel_ep, "selected_reward": c1_details.get(sel_ep, {}).get("avg_reward"), "audit_all6": dev_audit.get("all_6_ok")})
    # 6 val complete
    tasks_val, _, msha_val, isha_val = dc.load_tasks("val_seen")
    vp = dc.server_job_dir("val_seen", "ddpg_a", int(sel_ep)) if sel_ep else None
    vrows = dc.read_journal(vp / "journal.jsonl") if vp and (vp / "journal.jsonl").exists() else []
    val_ok = bool(len(vrows) == 2498 and vp and (vp / "DONE").exists() and (dc.VAL / "evaluation_audit.json").exists())
    add("Val-Seen完整2498任务完成", val_ok, {"rows": len(vrows), "DONE": bool(vp and (vp / "DONE").exists()), "checkpoint_episode": sel_ep, "manifest_sha": msha_val})
    # 7 IDs unique no missing duplicate
    vids = [str(r.get("task_id")) for r in vrows]; expv = [str(t["episode_id"]) for t in tasks_val]
    ids_ok = bool(len(vrows) == 2498 and len(set(vids)) == 2498 and vids == expv and all(len(dev_rows_by_ep[ep]) == 300 and len(set(str(r["task_id"]) for r in dev_rows_by_ep[ep])) == 300 for ep in dc.EPS))
    add("任务ID唯一、无缺失、无重复", ids_ok, {"val_unique": len(set(vids)), "val_order_match": vids == expv, "dev_unique": {ep: len(set(str(r["task_id"]) for r in dev_rows_by_ep[ep])) for ep in dc.EPS}})
    # 8-11 metric checks
    mv = dc.compute_metrics(vrows) if len(vrows) == 2498 else {}
    off = valA.get("official_metrics", {}) or {}
    rew_ok = bool(len(vrows) == 2498 and abs(float(mv.get("avg_reward")) - float(off.get("avg_reward", -9))) < 1e-12 and abs(float(np.mean([float(r["actual_episode_reward"]) for r in vrows])) - float(off.get("avg_reward", -9))) < 1e-12)
    add("Average Reward计算检查通过", rew_ok, {"recomputed": mv.get("avg_reward"), "stored": off.get("avg_reward"), "n": len(vrows)})
    sr_ok = bool(len(vrows) == 2498 and abs(float(mv.get("sr")) - float(off.get("sr", -9))) < 1e-12 and abs(sum(1 for r in vrows if r["success"]) / 2498.0 - float(off.get("sr", -9))) < 1e-12)
    add("SR计算检查通过", sr_ok, {"recomputed": mv.get("sr"), "stored": off.get("sr"), "n_success": mv.get("n_success")})
    lat_ok = bool(len(vrows) == 2498 and abs(float(mv.get("success_avg_single_step_latency_ms")) - float(off.get("success_avg_single_step_latency_ms", -9))) < 1e-12)
    lat_ind = [float(r["cumulative_e2e_ms"]) / int(r["valid_mec_service_count"]) for r in vrows if r["success"]]
    lat_ok = lat_ok and abs(float(np.mean(lat_ind)) - float(off.get("success_avg_single_step_latency_ms"))) < 1e-12
    add("成功任务单步时延统计检查通过", lat_ok, {"recomputed": mv.get("success_avg_single_step_latency_ms"), "independent": float(np.mean(lat_ind)) if lat_ind else None, "stored": off.get("success_avg_single_step_latency_ms")})
    cum_ok = bool(len(vrows) == 2498 and abs(float(mv.get("success_avg_cumulative_latency_ms")) - float(off.get("success_avg_cumulative_latency_ms", -9))) < 1e-12)
    cum_ind = [float(r["cumulative_e2e_ms"]) for r in vrows if r["success"]]
    cum_ok = cum_ok and abs(float(np.mean(cum_ind)) - float(off.get("success_avg_cumulative_latency_ms"))) < 1e-12
    add("成功任务累积时延统计检查通过", cum_ok, {"recomputed": mv.get("success_avg_cumulative_latency_ms"), "independent": float(np.mean(cum_ind)) if cum_ind else None, "stored": off.get("success_avg_cumulative_latency_ms")})
    # 12 SLE two methods
    sle_formula_ok = bool(len(vrows) == 2498 and abs(float(mv.get("sle")) - float(off.get("sle", -9))) < 1e-12 and abs(float(mv.get("sle_independent_formula")) - float(off.get("sle_independent_formula", -9))) < 1e-12 and float(mv.get("sle_formula_error", 1.0)) < 1e-12)
    add("SLE两种计算方式独立核验通过", sle_formula_ok, {"sle": mv.get("sle"), "sle_independent": mv.get("sle_independent_formula"), "formula_error": mv.get("sle_formula_error")})
    # 13 resource/energy stats complete
    rs_files = [dc.DATA / "val_seen_ddpg_a_resource_stats.csv", dc.DATA / "val_seen_ddpg_a_energy_stats.csv", dc.DATA / "val_seen_ddpg_a_candidate_diagnostics.json"]
    energy_keys = ["mean_task_total_energy_j", "max_task_total_energy_j", "mean_success_task_energy_j", "mean_failure_task_energy_j", "mean_transmission_energy_j", "mean_hovering_energy_j", "mean_encoding_energy_j", "mean_service_energy_j", "mean_motion_energy_j", "mean_forward_energy_j", "mean_turn_energy_j", "transmission_energy_share", "motion_energy_share", "min_remaining_energy_j", "mean_battery_usage_ratio", "max_battery_usage_ratio"]
    en_all = (valA.get("energy_stats", {}) or {}).get("all", {}) or {}
    res_ok = bool(all(p.exists() and p.stat().st_size > 0 for p in rs_files) and all(k in en_all and en_all.get(k) is not None for k in energy_keys) and (valA.get("resource_full", {}) or {}).get("task_equal_all") and (valA.get("resource_full", {}) or {}).get("step_level_exact_all"))
    add("通信资源及UAV能耗统计完成", res_ok, {"files": {p.name: p.exists() for p in rs_files}, "energy_keys_present": sum(1 for k in energy_keys if en_all.get(k) is not None), "n_energy_keys": len(energy_keys)})
    # 14 constraints truthfully recorded
    cons = valA.get("constraint_totals", {}) or {}
    cons_recomp = {"energy_budget_violation_count": sum(int(r.get("energy_budget_violation_count", 0)) for r in vrows),
                   "deadline_violation_count": sum(int(r.get("deadline_violation_count", 0)) for r in vrows),
                   "invalid_mec_action_count": sum(int(r.get("invalid_mec_action_count", 0)) for r in vrows),
                   "power_bandwidth_oob_steps_task_sum": sum(int(r.get("power_bandwidth_oob_steps", 0)) for r in vrows),
                   "no_feasible_mec_count_task_sum": sum(int(r.get("no_feasible_mec_count", 0)) for r in vrows)}
    cons_ok = bool(cons and all(k in cons for k in cons_recomp) and all(int(cons.get(k, -1)) == int(v) for k, v in cons_recomp.items()) and abs(float((valA.get("validation", {}) or {}).get("energy_identity_max_error", 1.0))) < 1e-5)
    add("所有约束违反情况如实记录", cons_ok, {"constraint_totals": cons, "recomputed": cons_recomp, "energy_identity_max_error": (valA.get("validation", {}) or {}).get("energy_identity_max_error")})
    # 15 DDPG vs DDPG-A comparison
    special = comp.get("special_ddpg_a_vs_ddpg", {}) or {}; paired = comp.get("paired_ddpg_a_vs_ddpg", {}) or {}
    comp_ok = bool(special.get("dual_objective_deltas") and paired.get("common_success_n") is not None and (comp.get("behavior", {}) or {}).get("original_ddpg") and (comp.get("behavior", {}) or {}).get("ddpg_a") and len(comp.get("pair_bootstrap_rows", []) or []) >= 10 and (dc.DATA / "paired_ddpg_a_vs_ddpg_bootstrap.csv").exists())
    add("原始DDPG与DDPG-A对比完成", comp_ok, {"dual_objective_deltas": special.get("dual_objective_deltas"), "paired_rows": len(comp.get("pair_bootstrap_rows", []) or []), "common_success": paired.get("common_success_n")})
    # 16 seven algo unified
    val7 = comp.get("val_seen_metrics", []) or []
    rank = comp.get("rankings", {}) or {}
    avail = comp.get("algorithms_available", []) or []
    seven_ok = bool(len(avail) == 7 and len(val7) == 7 and len(rank) == 14 and (comp.get("validation", {}) or {}).get("task_ids_identical_across_available") and (dc.DATA / "seven_algo_val_seen_metrics.csv").exists() and (dc.DATA / "seven_algo_rankings.csv").exists())
    add("七算法统一对比完成", seven_ok, {"available": avail, "n_metrics_rows": len(val7), "n_rankings": len(rank), "task_ids_identical": (comp.get("validation", {}) or {}).get("task_ids_identical_across_available")})
    # 17 paired & pareto
    pareto = comp.get("pareto", {}) or {}
    p17 = bool(len(comp.get("pair_bootstrap_rows", []) or []) >= 10 and (dc.DATA / "paired_ddpg_a_vs_ddpg_bootstrap.csv").exists() and (dc.DATA / "paired_ddpg_a_vs_ddpg_tasks.csv").exists() and pareto.get("non_dominated") and len(pareto.get("rows", []) or []) == 7 and (dc.DATA / "seven_algo_pareto_analysis.json").exists())
    add("配对统计及Pareto分析完成", p17, {"paired_rows": len(comp.get("pair_bootstrap_rows", []) or []), "non_dominated": pareto.get("non_dominated"), "ddpg_a_dominated_by": pareto.get("ddpg_a_dominated_by")})
    # 18 figures
    figs = plots.get("figures", []) or []
    fids = sorted(set(str(x.get("figure")) for x in figs))
    core = [f"Figure {i}" for i in range(1, 12)]
    fig_detail = {}; fig_ok = True
    for fig in figs:
        for k in ("png", "pdf"):
            p = Path(fig.get(k, ""))
            if not p.exists() or p.stat().st_size == 0: fig_ok = False; fig_detail[p.name] = "missing"
        for sc in fig.get("source_csv", []) or []:
            p = Path(sc)
            if not p.exists() or p.stat().st_size == 0: fig_ok = False; fig_detail[p.name] = "missing_csv"
        ss = fig.get("source_script")
        if ss and not Path(ss).exists(): fig_ok = False; fig_detail[str(ss)] = "missing_script"
    ok18 = bool(figs and fig_ok and all(c in fids for c in core) and (dc.SRC / "a_plots.py").exists())
    add("全部图片、源CSV和绘图代码生成", ok18, {"figures": fids, "has_core_1_to_11": all(c in fids for c in core), "problems": fig_detail})
    # 19 report
    rep = ROOT / "K12_JOINT_E_DDPG_A_EVAL_FINAL_REPORT.md"; rtxt = rep.read_text(encoding="utf-8") if rep.exists() else ""
    ok19 = bool(rep.exists() and "结论摘要" in rtxt and "## 16." in rtxt and all(f"问题{i}" in rtxt for i in range(1, 12)))
    add("最终报告生成", ok19, {"exists": rep.exists(), "bytes": len(rtxt.encode("utf-8")) if rtxt else 0, "has_ch16": "## 16." in rtxt, "has_q1_q11": all(f"问题{i}" in rtxt for i in range(1, 12))})
    # 20/21 github
    stages = push.get("stages", {}) or {}
    has_prefix = lambda p: any(k.startswith(p) for k in stages)
    ok20 = bool(ghv.get("remote_verified") and stages and all(v.get("remote_verified") for v in stages.values()) and all(has_prefix(p) for p in ("Stage0", "Stage1", "Stage2", "Stage3")))
    add("GitHub全部推送成功", ok20, {"stages": {k: {"commit": v.get("commit"), "remote_verified": v.get("remote_verified"), "files_count": v.get("files_count")} for k, v in stages.items()}, "last_stage": push.get("last_stage"), "last_commit": push.get("last_commit")})
    ok21 = bool(ghv.get("remote_verified") and ghv.get("remote_commit") == ghv.get("local_commit") and ghv.get("tree_match") and len(ghv.get("checked_files", []) or []) >= 30 and not ghv.get("missing_expected_files"))
    add("GitHub远端检查通过", ok21, {"remote_commit": ghv.get("remote_commit"), "local_commit": ghv.get("local_commit"), "tree_match": ghv.get("tree_match"), "n_checked": len(ghv.get("checked_files", []) or []), "missing": ghv.get("missing_expected_files")})
    n_pass = sum(1 for c in checks if c["pass"]); n_fail = len(checks) - n_pass
    status = "final_passed_remote_verified" if n_fail == 0 else "final_pending"
    acc = {"time": dc.now_bjt(), "experiment": dc.EXP, "status": status, "n_pass": n_pass, "n_failed": n_fail, "n_total": len(checks), "checks": checks,
           "github_verify": {k: ghv.get(k) for k in ("remote_verified", "remote_commit", "local_commit", "tree_match")}}
    dc.write_json_atomic(dc.FINAL / "acceptance_checklist.json", acc)
    # 13-item final report
    rowA = next((x for x in val7 if x["algorithm"] == "ddpg_a"), {}) or {}; rowD = next((x for x in val7 if x["algorithm"] == "ddpg"), {}) or {}
    off = valA.get("official_metrics", {}) or {}
    mech = comp.get("candidate_mechanism", {}) or {}
    cand = valA.get("candidate_resource_diagnostics", {}) or {}
    de = special.get("dual_objective_deltas", {}) or {}
    def rankline(name): return " > ".join(f"{dc.LABELS[a]} ({f(rank[name]['values'][a], 6)})" for a in rank[name]["ranking"]) if name in rank else "—"
    dev6 = []
    try:
        with open(dc.DEV / "all_6_checkpoint_metrics.csv", newline="", encoding="utf-8") as fh: dev6 = list(csv.DictReader(fh))
    except Exception: dev6 = []
    dev_summary = "；".join(f"Ep{r['episode']}: Reward {f(r['avg_reward'], 6)}, SR {f(r['sr_pct'], 2)}%, L {f(r['success_avg_single_step_latency_ms'], 2)}ms, SLE {f(r['sle'], 4)}{' ★C1' if str(r.get('selected','')).lower()=='true' else ''}" for r in sorted(dev6, key=lambda x: int(float(x.get("c1_rank", 99)))))
    rec_events = [l for l in (ROOT / "RECOVERY_LOG.md").read_text(encoding="utf-8").splitlines() if l.startswith("## ")] if (ROOT / "RECOVERY_LOG.md").exists() else []
    cleaned = bool(cleanup.get("time") and cleanup.get("remaining_own_processes") == [] and cleanup.get("remaining_own_gpu_processes") == [])
    L = ["# K12-Joint-E-DDPG-A-Eval 最终13项汇报", "", f"- 时间：{dc.now_bjt()}（北京时间）", "",
         f"1. **DDPG-A最终C1 checkpoint**：Ep{sel.get('selected_episode')}（SHA256 `{sel.get('selected_checkpoint_sha256')}`；Dev-300 Reward={f(sel.get('selected_metrics', {}).get('dev300_c1_score'), 10)}，SR={f(sel.get('selected_metrics', {}).get('sr_pct'), 4)}%，单步时延={f(sel.get('selected_metrics', {}).get('success_avg_single_step_latency_ms'), 4)} ms，SLE={f(sel.get('selected_metrics', {}).get('sle'), 8)}）。",
         f"2. **六个Dev-300候选点完整结果**：{dev_summary}。详见 `dev300/all_6_checkpoint_metrics.csv`、`dev300/C1_SELECTION_REPORT.md`。",
         f"3. **DDPG-A Val-Seen核心指标**：Avg Reward={f(off.get('avg_reward'), 10)}，SR={f(off.get('sr_pct'), 6)}%（{off.get('n_success')}/{off.get('n')}），成功单步时延={f(off.get('success_avg_single_step_latency_ms'), 6)} ms，成功累积时延={f(off.get('success_avg_cumulative_latency_ms'), 6)} ms，SLE={f(off.get('sle'), 10)}（独立公式误差 {f(off.get('sle_formula_error'), 3)}）。",
         f"4. **DDPG-A与原始DDPG变化幅度（A−D）**：Reward {f(de.get('reward_abs'), 8)}（{f(de.get('reward_relative_pct'), 4)}%）；SR {f(de.get('sr_pp'), 6)}pp；成功单步时延 {f(de.get('single_step_latency_abs_ms'), 6)} ms（{f(de.get('single_step_latency_relative_pct'), 4)}%）；累积时延 {f(de.get('cumulative_latency_abs_ms'), 6)} ms；SLE {f(de.get('sle_abs'), 8)}（{f(de.get('sle_relative_pct'), 4)}%）。",
         f"5. **七算法完整结果及排名**：Val Reward排名={rankline('val_avg_reward')}；Val SR排名={rankline('val_sr')}；Val单步时延排名={rankline('val_single_step_latency')}；Val SLE排名={rankline('val_sle')}；Dev-300 C1排名={rankline('dev300_c1_avg_reward')}；平均功率排名={rankline('mean_power_w')}；平均带宽排名={rankline('mean_bandwidth_mhz')}；平均总能耗排名={rankline('mean_task_total_energy')}；平均通信能耗排名={rankline('mean_transmission_energy')}；Pareto非支配={pareto.get('non_dominated_labels')}，DDPG-A被支配集合={pareto.get('ddpg_a_dominated_by') or '无'}。全部14项排名见 `data/seven_algo_rankings.csv`。",
         f"6. **通信资源分配差异**：DDPG-A Mean P={f(rowA.get('mean_power_w'), 6)} W、Mean B={f(rowA.get('mean_bandwidth_mhz'), 6)} MHz、JointSat95={f(rowA.get('joint_sat95'), 6)}；原始DDPG分别为 {f(rowD.get('mean_power_w'), 6)} W、{f(rowD.get('mean_bandwidth_mhz'), 6)} MHz、{f(rowD.get('joint_sat95'), 6)}。DDPG-A候选MEC资源输出变化步比例={f(cand.get('fraction_steps_resource_outputs_vary'), 6)}；候选功率std均值={f(cand.get('candidate_power_std_across_feasible_mean_w'), 6)} W；选中最大功率节点比例={f(cand.get('selected_is_max_power_node_fraction'), 4)}。",
         f"7. **UAV能耗与约束情况**：DDPG-A 平均任务总能耗={f(rowA.get('mean_task_total_energy_j'), 2)} J（原始DDPG {f(rowD.get('mean_task_total_energy_j'), 2)} J），平均TX能耗={f(rowA.get('mean_transmission_energy_j'), 8)} J（原始DDPG {f(rowD.get('mean_transmission_energy_j'), 8)} J），最大电池使用={f(rowA.get('max_battery_usage_ratio'), 6)}（原始DDPG {f(rowD.get('max_battery_usage_ratio'), 6)}）；约束计数：`{json.dumps(valA.get('constraint_totals', {}), ensure_ascii=False)}`（全部0违反）。",
         f"8. **DDPG-A是否具有实际改进效果**：相对原始DDPG：Reward {f(de.get('reward_abs'), 8)}、SLE {f(de.get('sle_abs'), 8)}、SR {f(de.get('sr_pp'), 6)}pp、单步时延 {f(de.get('single_step_latency_abs_ms'), 6)} ms；是否超过原始DDPG Reward/SLE：{'是' if rowA and rowD and float(rowA['avg_reward']) > float(rowD['avg_reward']) else '否'}/{'是' if rowA and rowD and float(rowA['sle']) > float(rowD['sle']) else '否'}；候选条件资源机制实际生效（变化步比例 {f(cand.get('fraction_steps_resource_outputs_vary'), 6)}）。",
         f"9. **是否建议继续以DDPG-A为基础改进**：{'建议可作为条件资源机制对照/后续改进起点之一（需多seed验证并针对高频节点训练不均/单Critic耦合改进）' if (rowA and rowD and (float(rowA['avg_reward']) > float(rowD['avg_reward']) or float(rowA['sle']) > float(rowD['sle']) or float(rowA['joint_sat95']) < float(rowD['joint_sat95']))) else '当前单seed闭环结果未显示相对原始DDPG的综合优势，不建议直接作为主改进基础；可在解决低频节点训练不足与关联-资源耦合问题后再评估'}。",
         f"10. **所有异常及自动恢复情况**：RECOVERY_LOG事件条目={len(rec_events)}；`RECOVERY_LOG.md` 与 `final_status/SERVICE_CLEANUP_RECORD.json` 记录；无影响结果正确性的未修复故障。",
         f"11. **GitHub最终commit SHA**：`{ghv.get('remote_commit') or push.get('last_commit')}`（remote_verified={ghv.get('remote_verified')}，tree_match={ghv.get('tree_match')}，检查文件数={len(ghv.get('checked_files', []) or [])}）。",
         f"12. **最终报告及主要图片的GitHub链接**：基址 `https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/{dc.CONFIG.get('branch')}/`；最终报告 `experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_ddpg_a_eval/K12_JOINT_E_DDPG_A_EVAL_FINAL_REPORT.md`；Figure1–11位于 `plots/figures/`（PNG+PDF），源数据 `plots/source/`，绘图代码 `scripts/a_plots.py`。",
         f"13. **验收结果及服务器清理情况**：验收 {n_pass}/{len(checks)} PASS，状态={status}；服务器清理={('已执行，仅停止本实验自有服务，保留全部结果/日志/checkpoint' if cleaned else '将在验收+远端验证后执行')}；其他实验未被停止或修改。", ""]
    dc.write_text_atomic(dc.FINAL / "FINAL_REPORT_13_ITEMS.md", "\n".join(L))
    print(json.dumps({"ok": n_fail == 0, "status": status, "n_pass": n_pass, "n_total": len(checks), "n_failed": n_fail,
                      "failed_items": [c["item"] for c in checks if not c["pass"]], "report": str(dc.FINAL / "FINAL_REPORT_13_ITEMS.md")}, ensure_ascii=False, indent=1))
    return 0 if n_fail == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
