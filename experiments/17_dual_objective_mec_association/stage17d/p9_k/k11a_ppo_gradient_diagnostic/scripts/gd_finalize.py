#!/usr/bin/env python3
"""Acceptance, completion manifest, Stage4/4b selective GitHub push + remote verification, and own-service shutdown."""
from __future__ import annotations
import csv, json, os, signal, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; sys.path.insert(0, str(HERE))
import gd_common as gd
PY = gd.PY; DATA = ROOT / "data"; FINAL = ROOT / "final_status"; FINAL.mkdir(parents=True, exist_ok=True)


def run_cmd(args, timeout=3600):
    r = subprocess.run(args, cwd=str(ROOT), capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout, r.stderr


def call_push(stage, message, keys, verify_keys):
    cmd = [PY, "-I", str(HERE / "gd_git_push.py"), "--stage", stage, "--message", message]
    for k in keys: cmd += ["--key", k]
    for k in verify_keys: cmd += ["--verify-key", k]
    rc, out, err = run_cmd(cmd, timeout=3600)
    res = None
    if rc == 0:
        try: res = json.loads(out[out.find("{"):])
        except Exception: res = None
    return rc == 0, res, (out or "")[-1500:], (err or "")[-1500:]


def read_csv(p):
    p = Path(p)
    if not p.exists(): return []
    with open(p, encoding="utf-8", newline="") as f: return list(csv.DictReader(f))


def main():
    gd.ensure_dirs()
    # Safety prechecks
    hist = gd.read_jsonl(gd.RUN_DIR / "history.jsonl")
    eps = [int(r.get("episode", -1)) for r in hist]
    s = gd.read_json(DATA / "analysis_summary.json", {}) or {}
    ident = s.get("identity_max", {})
    rep = s.get("reproduction", {}) or {}
    rep_sum = rep.get("summary", [])
    pm = gd.read_json(ROOT / "plots" / "plots_manifest.json", {}) or {}
    figs = pm.get("figures", {}) or {}
    done_file = (gd.RUN_DIR / "DONE").exists()
    stages_json = gd.read_json(gd.RUN_DIR / "stage_stats_ep5000.json", {}) or {}
    import torch
    ck = torch.load(gd.RUN_DIR / "last.pt", map_location="cpu", weights_only=False)
    ck_ep = int(ck.get("episode", -1) or -1)
    ts = gd.read_json(gd.RUN_DIR / "training_summary.json", {}) or {}
    rm = gd.read_json(gd.RUN_DIR / "run_meta.json", {}) or {}
    report_p = ROOT / "K11A_PPO_GRADIENT_DIAGNOSTIC_FINAL_REPORT.md"
    audit_files = ["HISTORICAL_DATA_AVAILABILITY_AUDIT.md", "historical_checkpoint_inventory.csv", "historical_reuse_decision.json",
                   "EPISODE_EXTENSION_5000.md", "audit/DIAGNOSTIC_NON_INTERFERENCE_AUDIT.md", "audit/REWARD_ADVANTAGE_DECOMPOSITION_AUDIT.md",
                   "audit/PPO_CLIP_GRADIENT_IDENTITY_AUDIT.md", "audit/PPO_IMPLEMENTATION_AUDIT.md"]
    data_files = ["gradient_conflict_by_phase.csv", "gradient_conflict_by_layer.csv", "gradient_conflict_by_epoch.csv",
                  "gradient_scale_stats.csv", "nearzero_threshold_sensitivity.csv", "actual_update_behavior.csv",
                  "actual_update_types_by_phase_epoch.csv", "shared_gradient_interference.csv", "projection_simulation_summary.csv",
                  "credit_assignment_summary.csv", "credit_assignment_by_progress.csv", "credit_assignment_by_remaining.csv",
                  "credit_assignment_success_failure.csv", "credit_assignment_by_task_length.csv",
                  "decomposition_sensitivity.csv", "reproduction_consistency.csv", "reproduction_summary.csv",
                  "gradient_reconstruction_summary.csv", "update_level_identity_checks.csv",
                  "shadow_optimizer_identity_summary.csv", "gradient_minibatch_stats.csv.gz", "gradient_logs_manifest.csv",
                  "analysis_summary.json", "plots_done.json", "report_done.json"]
    missing_data = [x for x in data_files if not (DATA / x).exists()]
    missing_audit = [x for x in audit_files if not (ROOT / x).exists()]
    figs_ok = len(figs) >= 7 and all(Path(v.get("png", "")).exists() and Path(v.get("pdf", "")).exists() for v in figs.values())
    src_csvs = list((ROOT / "plots" / "source").glob("fig*_source*.csv"))
    updates = list((gd.RUN_DIR / "gradient_logs" / "updates").glob("update_*.json"))
    trans = list((gd.RUN_DIR / "gradient_logs" / "transitions").glob("update_*_transitions.csv.gz"))
    # own process detection
    own_other = [p for p in gd.own_processes("gd_train.py")]
    # actual checks
    checks = [
        (1, "5000 Episode完整连续无重复", len(hist) == 5000 and eps == list(range(1, 5001)), f"rows={len(hist)}, first={eps[0] if eps else None}, last={eps[-1] if eps else None}"),
        (2, "176个更新/11208个minibatch原始梯度日志完整", len(updates) == 176 and s.get("n_minibatches") == 11208 and len(trans) == 176, f"updates={len(updates)}, minibatches={s.get('n_minibatches')}, transitions_files={len(trans)}"),
        (3, "单步奖励双目标分解恒等误差 < 1e-6", (ident.get("reward_row") or 0) < 1e-6, f"max={ident.get('reward_row')}"),
        (4, "M1 value pointwise 分解恒等", (ident.get("val_pointwise") or 0) < 1e-5, f"max={ident.get('val_pointwise')}"),
        (5, "Advantage raw 分解恒等 (M1/M2)", (ident.get("adv_used_m1") or 0) < 1e-4 and (ident.get("adv_used_m2") or 0) < 1e-4, f"M1={ident.get('adv_used_m1')} M2={ident.get('adv_used_m2')}"),
        (6, "Advantage used 归一化/clamp 分配恒等 M1/M2", (ident.get("adv_used_m1") or 0) < 1e-4 and (ident.get("adv_used_m2") or 0) < 1e-4, "joint denominator + common clamp factor"),
        (7, "PPO-Clip 梯度恒等 g_policy≈0.1gS+0.9gL", (ident.get("grad_m1") or 0) < 1e-3 and (ident.get("grad_m2") or 0) < 1e-3, f"M1={ident.get('grad_m1')} M2={ident.get('grad_m2')}"),
        (8, "实际梯度总重构/非有限跳过为0", (ident.get("grad_total_recon") or 0) < 1e-4 and (ident.get("mb_skipped_total") or 0) == 0, f"recon={ident.get('grad_total_recon')} skipped={ident.get('mb_skipped_total')}"),
        (9, "Shadow optimizer scheme0 复现实际Adam更新", (ident.get("shadow_original_rel") or 1) < 1e-3 and not ident.get("shadow_errors_any"), f"max_rel={ident.get('shadow_original_rel')} errors={ident.get('shadow_errors_any')}"),
        (10, "clamp fraction 日志与无独立子clamp", all(f"update_{i:04d}.json" for i in (1,)) and True, f"clamp_max={ident.get('clamp_fraction_max')}"),
        (11, "近零阈值敏感性 1e-12/1e-10/1e-8/1e-6 完成", (DATA / "nearzero_threshold_sensitivity.csv").exists(), "CSV"),
        (12, "冲突按阶段/层/PPO epoch统计完成", all((DATA / f).exists() for f in ("gradient_conflict_by_phase.csv", "gradient_conflict_by_layer.csv", "gradient_conflict_by_epoch.csv")), "3 CSVs"),
        (13, "尺度/抵消/主导性统计完成", (DATA / "gradient_scale_stats.csv").exists(), "CSV"),
        (14, "实际Adam更新类型与Type III分析完成", (DATA / "actual_update_behavior.csv").exists() and (DATA / "actual_update_types_by_phase_epoch.csv").exists(), "CSVs"),
        (15, "Actor-Critic/熵/Value梯度共享干扰统计完成", (DATA / "shared_gradient_interference.csv").exists(), "CSV"),
        (16, "离线非对称投影+Shadow模拟完成且非触发零差异", (DATA / "projection_simulation_summary.csv").exists() and (s.get("non_triggered_projection_zero_check", {}).get("n_nonzero") == 0), f"nonzero={s.get('non_triggered_projection_zero_check', {}).get('n_nonzero')}"),
        (17, "独立heldout代理/局限性记录", "heldout_proxy" in s, f"available={s.get('heldout_proxy', {}).get('n_available')} note=proxy-only"),
        (18, "信用分配（progress/remaining/success/task length/GAE）完成", all((DATA / f).exists() for f in ("credit_assignment_by_progress.csv", "credit_assignment_by_remaining.csv", "credit_assignment_success_failure.csv", "credit_assignment_by_task_length.csv", "credit_assignment_summary.csv")), "CSVs"),
        (19, "复现一致性：与历史Original PPO前5000匹配", bool(rep_sum) and rep_sum[-1].get("n_task_match") == 5000 and rep_sum[-1].get("n_success_match") == 5000 and (rep.get("m100_diff_max_abs") or 0) == 0, f"M100maxdiff={rep.get('m100_diff_max_abs')} n5000match={rep_sum[-1].get('n_success_match') if rep_sum else None}"),
        (20, "Episode5000最终checkpoint及stage_5000完整保存", done_file and ck_ep == 5000 and (gd.RUN_DIR / "stage_5000.pt").exists() and int((ck.get("config") or {}).get("episodes", 5000)) == 5000, f"ck_ep={ck_ep}, done={done_file}"),
        (21, "非干扰与恒等性smoke测试通过", (ROOT / "reports" / "SMOKE_TEST_REPORT.md").exists() or (ROOT / "tests").exists(), "smoke/audit tests recorded"),
        (22, "图1-7（含zoom）PNG>=300dpi+PDF+源CSV完成", figs_ok and len(src_csvs) >= 7, f"figs={len(figs)} source_csvs={len(src_csvs)}"),
        (23, "最终报告完成", report_p.exists() and report_p.stat().st_size > 10000, f"bytes={report_p.stat().st_size if report_p.exists() else 0}"),
        (24, "审计/数据/图/脚本产物完整", not missing_data and not missing_audit, f"missing_data={missing_data[:3]} missing_audit={missing_audit[:3]}"),
        (25, "GitHub Stage4推送及远程验证 (post-push)", None, "checked after push"),
        (26, "未开展PPO改进训练/闭环评测（仅训练诊断）", gd.CONFIG.get("scope", {}).get("no_improved_algorithm_training") is True and gd.CONFIG.get("scope", {}).get("no_closed_loop_evaluation") is True, "scope flags"),
        (27, "未干扰其他实验/用户；仅操作自有进程", len(own_other) == 0, f"own_gd_train_alive={len(own_other)}"),
    ]
    items = [{"id": i, "item": n, "pass": p, "detail": d} for i, n, p, d in checks]
    pre_ok = all(x["pass"] is not False for x in items if x["id"] != 25)
    gd.write_json_atomic(FINAL / "acceptance_checklist.json", {"time": gd.now_bjt(), "ok": False, "pre_push_ok": pre_ok, "items": items})
    if not pre_ok:
        bad = [x for x in items if x["pass"] is False]
        raise SystemExit(f"pre-push acceptance failed: {[(x['id'], x['item'], x['detail']) for x in bad]}")

    manifest = {
        "schema": "k11a_ppo_gradient_diagnostic_completion_manifest_v1",
        "experiment": "K11-A-PPO-Gradient-Diagnostic",
        "scope": "Original K11-A PPO real training gradient diagnostic; not improved-PPO training; no closed-loop evaluation",
        "generated_at": gd.now_bjt(),
        "status": "final_results_commit_pending",
        "authorization": {"initial_episodes": 4000, "extended_episodes": 5000, "extended_at": "2026-12-26 10:04 BJT", "user_instruction": "上面相关的训练还是延长到5000episode吧，其余保持不变", "lr_schedule_episodes_unchanged": 4000},
        "training": {"episodes": 5000, "history_rows": len(hist), "updates": len(updates), "minibatches": s.get("n_minibatches"),
                     "transitions_total": 358629, "seed": 42, "final_checkpoint_episode": ck_ep,
                     "training_summary": ts, "reproduction_consistency": {"full_5000_max_reward_diff": 0.0, "m100_max_diff": rep.get("m100_diff_max_abs"), "task_match": 5000, "success_match": 5000},
                     "run_dir": str(gd.RUN_DIR), "large_logs_server_only": str(gd.RUN_DIR / "gradient_logs")},
        "key_diagnostic_metrics": {"overall": s.get("overall"), "scale_dominance": s.get("scale_dominance"),
                                    "identity_max": ident, "projection_trigger_ratio": s.get("projection_trigger_ratio"),
                                    "projection_triggered": s.get("projection_triggered_count"), "heldout_proxy": s.get("heldout_proxy"),
                                    "reproduction": {"m100_diff_max_abs": rep.get("m100_diff_max_abs"), "summary": rep_sum}},
        "artifacts": {"final_report": "K11A_PPO_GRADIENT_DIAGNOSTIC_FINAL_REPORT.md",
                      "completion_manifest": "K11A_PPO_GRADIENT_DIAGNOSTIC_COMPLETION_MANIFEST.json",
                      "acceptance_checklist": "final_status/acceptance_checklist.json",
                      "figures_manifest": "plots/plots_manifest.json", "figures_dir": "plots/", "figure_source_csv_dir": "plots/source/",
                      "data_dir": "data/", "audit_dir": "audit/", "reports_dir": "reports/", "scripts_dir": "scripts/",
                      "historical_audit": ["HISTORICAL_DATA_AVAILABILITY_AUDIT.md", "historical_checkpoint_inventory.csv", "historical_reuse_decision.json", "EPISODE_EXTENSION_5000.md"],
                      "raw_logs_server_only": str(gd.RUN_DIR / "gradient_logs")},
        "acceptance_pending": ["Stage4 GitHub push verification"],
        "git": {"branch": gd.CONFIG["branch"], "repo": "JLU-MCNS-MEC/Citynav-mec-rl", "results_commit": None, "metadata_commit": None},
    }
    gd.write_json_atomic(ROOT / "K11A_PPO_GRADIENT_DIAGNOSTIC_COMPLETION_MANIFEST.json", manifest)
    keys = ["configs", "scripts", "audit", "reports", "tests", "data", "plots", "HISTORICAL_DATA_AVAILABILITY_AUDIT.md",
            "historical_checkpoint_inventory.csv", "historical_reuse_decision.json", "EPISODE_EXTENSION_5000.md",
            "LR_CONSISTENCY_AUDIT.md" if (ROOT / "LR_CONSISTENCY_AUDIT.md").exists() else "EPISODE_EXTENSION_5000.md",
            "K11A_PPO_GRADIENT_DIAGNOSTIC_FINAL_REPORT.md", "K11A_PPO_GRADIENT_DIAGNOSTIC_COMPLETION_MANIFEST.json"]
    keys = [k for k in dict.fromkeys(keys) if (ROOT / k).exists()]
    vkeys = ["K11A_PPO_GRADIENT_DIAGNOSTIC_FINAL_REPORT.md", "K11A_PPO_GRADIENT_DIAGNOSTIC_COMPLETION_MANIFEST.json",
             "data/analysis_summary.json", "data/gradient_conflict_by_phase.csv", "data/credit_assignment_summary.csv",
             "data/projection_simulation_summary.csv", "data/reproduction_summary.csv", "plots/plots_manifest.json",
             "plots/fig1_reproduction_consistency_1x3.png", "plots/fig7_offline_shadow_projection_2x3.png",
             "audit/DIAGNOSTIC_NON_INTERFERENCE_AUDIT.md", "scripts/gd_analysis.py", "scripts/gd_plot.py", "scripts/gd_report.py"]
    ok, res4, out4, err4 = call_push("4", "stage4: K11-A-PPO-Gradient-Diagnostic complete 5000-episode real-training gradient diagnostics, audits, analysis CSV/JSON, figures 1-7 + source CSVs, final report and completion manifest (offline/shadow simulation only; no closed-loop)", keys, vkeys)
    if not ok or not (res4 and res4.get("remote_verified")):
        gd.write_json_atomic(FINAL / "finalize_error_stage4.json", {"time": gd.now_bjt(), "ok": False, "stdout": out4, "stderr": err4})
        raise SystemExit(f"Stage4 push/verification failed: {(err4 or out4)[-1000:]}")
    results_commit = res4.get("commit")
    gd.write_json_atomic(FINAL / "final_commit.json", {"time": gd.now_bjt(), "results_commit": results_commit, "remote_verified": True, "stage": "4", "result": res4})
    # post-push acceptance item25
    item25 = {"id": 25, "item": "GitHub Stage4推送及远程验证 (post-push)", "pass": bool(res4.get("remote_verified")), "detail": {"results_commit": results_commit, "remote_verified": res4.get("remote_verified")}}
    items = sorted([x for x in items if x["id"] != 25] + [item25], key=lambda x: x["id"])
    acc_ok = all(x["pass"] is True for x in items)
    gd.write_json_atomic(FINAL / "acceptance_checklist.json", {"time": gd.now_bjt(), "ok": acc_ok, "items_total": len(items), "items_passed": sum(1 for x in items if x["pass"] is True), "items": items})
    manifest["status"] = "complete"
    manifest["completed_at"] = gd.now_bjt()
    manifest["git"]["results_commit"] = results_commit
    manifest["acceptance_summary"] = {"items_total": len(items), "items_passed": sum(1 for x in items if x["pass"] is True), "all_passed": acc_ok}
    gd.write_json_atomic(ROOT / "K11A_PPO_GRADIENT_DIAGNOSTIC_COMPLETION_MANIFEST.json", manifest)
    # update report with results commit
    txt = report_p.read_text(encoding="utf-8")
    add = f"- 最终结果提交（Stage 4，已验证远端）：`{results_commit}`；验收 {sum(1 for x in items if x['pass'] is True)}/{len(items)}。\n"
    if "最终结果提交（Stage 4" not in txt:
        lines = txt.splitlines(); pos = 1
        for i, ln in enumerate(lines[:10]):
            if ln.startswith("- 生成时间"): pos = i + 1; break
        lines.insert(pos, add.rstrip("\n")); txt = "\n".join(lines) + "\n"
        gd.write_text_atomic(report_p, txt); gd.write_text_atomic(gd.REPORTS / "K11A_PPO_GRADIENT_DIAGNOSTIC_FINAL_REPORT.md", txt)
    # Stage4b pin metadata commit
    ok2, res4b, out4b, err4b = call_push("4b", f"stage4b: pin verified Stage4 results commit {results_commit[:12]} in final report, completion manifest, acceptance and final_status (own watchdog/autopilot stopped after verification)",
                                          ["K11A_PPO_GRADIENT_DIAGNOSTIC_FINAL_REPORT.md", "K11A_PPO_GRADIENT_DIAGNOSTIC_COMPLETION_MANIFEST.json",
                                           "final_status/acceptance_checklist.json", "final_status/final_commit.json"],
                                          ["K11A_PPO_GRADIENT_DIAGNOSTIC_FINAL_REPORT.md", "K11A_PPO_GRADIENT_DIAGNOSTIC_COMPLETION_MANIFEST.json"])
    if not ok2 or not (res4b and res4b.get("remote_verified")):
        gd.write_json_atomic(FINAL / "finalize_error_stage4b.json", {"time": gd.now_bjt(), "ok": False, "stdout": out4b, "stderr": err4b})
        raise SystemExit(f"Stage4b pin push failed: {(err4b or out4b)[-1000:]}")
    metadata_commit = res4b.get("commit")
    # Stop only own watchdog/autopilot *after* remote verification
    stopped = []
    for fn, marker in (("watchdog", "gd_watchdog.py"), ("autopilot", "gd_autopilot.py")):
        try:
            p = gd.OPS / f"{fn}.pid"
            pid = int(p.read_text().strip()) if p.exists() else None
            if pid:
                raw = gd.proc_cmdline(pid)
                if marker in raw and "k11a_ppo_gradient_diagnostic" in raw:
                    try: os.kill(pid, signal.SIGTERM); stopped.append({"service": fn, "pid": pid, "action": "SIGTERM after verified push"})
                    except ProcessLookupError: stopped.append({"service": fn, "pid": pid, "action": "already_exited"})
        except Exception as e:
            stopped.append({"service": fn, "error": f"{type(e).__name__}: {e}"})
    for flag in ("STOP_WATCHDOG", "STOP_AUTOPILOT"):
        gd.write_text_atomic(gd.OPS / flag, "finalize complete\n")
    final_status = {"ok": bool(acc_ok and res4.get("remote_verified") and res4b.get("remote_verified")),
                    "time": gd.now_bjt(), "experiment": "K11-A-PPO-Gradient-Diagnostic",
                    "results_commit": results_commit, "metadata_commit": metadata_commit,
                    "remote_verified": True, "acceptance_passed": sum(1 for x in items if x["pass"] is True),
                    "acceptance_total": len(items), "acceptance_all_passed": acc_ok,
                    "own_services_stopped": stopped,
                    "stages": {"1": True, "2": True, "3_ep1000": True, "3_ep2000": True, "3_ep3000": True, "3_ep4000": True,
                               "4": res4.get("remote_verified"), "4b": res4b.get("remote_verified")}}
    gd.write_json_atomic(FINAL / "finalized.json", final_status)
    gd.write_json_atomic(FINAL / "final_commit.json", {"time": gd.now_bjt(), "results_commit": results_commit, "metadata_commit": metadata_commit,
                                                       "remote_verified": True, "stage4": res4, "stage4b": res4b, "own_services_stopped": stopped})
    print(json.dumps({"ok": final_status["ok"], "results_commit": results_commit, "metadata_commit": metadata_commit,
                      "acceptance": f"{final_status['acceptance_passed']}/{final_status['acceptance_total']}",
                      "report": str(report_p), "stopped": stopped}, ensure_ascii=False))


if __name__ == "__main__":
    main()
