#!/usr/bin/env python3
"""Final acceptance, completion manifest, selective GitHub Stage3/3b/3c push, own-service stop."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pd_common as pd

PY = pd.PY
TARGET = 5000
TOTAL_TARGET = TARGET * len(pd.TASKS)
EXPORT_DIRS = ["ppo_netdepth_fixedlr", "ppo_d1", "ppo_d3"]


def call_push(stage, message, keys, verify_keys):
    cmd = [PY, "-I", str(HERE / "pd_git_push.py"), "--stage", stage, "--message", message]
    for k in keys:
        cmd += ["--key", k]
    for k in verify_keys:
        cmd += ["--verify-key", k]
    r = subprocess.run(cmd, cwd=str(pd.ROOT), capture_output=True, text=True, timeout=3600)
    res = None
    if r.returncode == 0:
        try:
            res = json.loads(r.stdout[r.stdout.find("{"):])
        except Exception:
            res = None
    return r.returncode == 0, res, r.stdout[-2000:], r.stderr[-2000:]


def main():
    pd.ensure_dirs()
    task_info = {}
    for t in pd.TASKS:
        v = t["variant"]; rd = Path(t["run_dir"]); ld = pd.ROOT / t["local_dir"]
        rows = pd.read_jsonl(rd / "history.jsonl") if (rd / "history.jsonl").exists() else []
        eps = [int(r.get("episode", -1) or -1) for r in rows]
        eff = pd.read_json(rd / "effective_config.json", {}) or {}
        fresh = pd.read_json(rd / "fresh_origin.json", {}) or {}
        audit = pd.read_json(ld / "training_audit.json", {}) or {}
        ck = None
        try:
            import torch
            ck = torch.load(rd / "last.pt", map_location="cpu", weights_only=False)
        except Exception as e:
            ck = None
        ck_ok = bool(ck and int(ck.get("episode", -1)) == TARGET and ck.get("variant") == v and
                     list(ck.get("hidden_dims", [])) == t["hidden_dims"] and
                     ck.get("ppo_buf") is not None and ck.get("optimizers") and ck.get("policy") and ck.get("rng"))
        if v in ("d1", "d3"):
            ck_ok = ck_ok and ck.get("diag_value_proxy") is not None
        stages_ok = all((rd / f"stage_{e}.pt").exists() for e in range(500, TARGET + 1, 500))
        hist_ok = len(rows) == TARGET and eps == list(range(1, TARGET + 1))
        lr_ok = bool(audit.get("pass")) and int(audit.get("lr_deviation_episodes", 999)) == 0
        log_ok = hist_ok and all(r.get("episode_reward") is not None and r.get("learning_rate") is not None for r in rows)
        task_info[v] = {"task": t, "rows": len(rows), "eps_contiguous": eps == list(range(1, TARGET + 1)),
                        "done": (rd / "DONE").exists(), "audit": audit, "fresh": fresh,
                        "eff_hidden": eff.get("hidden_dims"), "ck_ok": ck_ok, "stages_ok": stages_ok,
                        "hist_ok": hist_ok, "lr_ok": lr_ok, "log_ok": log_ok,
                        "run_dir": str(rd), "local_dir": str(ld),
                        "history_sha256": pd.sha256_file(rd / "history.jsonl") if (rd / "history.jsonl").exists() else None}
    all_rows = all(task_info[v]["rows"] == TARGET and task_info[v]["eps_contiguous"] and task_info[v]["done"] for v in ("netdepth_fixedlr", "d1", "d3"))
    all_fresh = all(task_info[v]["fresh"].get("task_name") == task_info[v]["task"]["task_name"] and
                    int(task_info[v]["fresh"].get("episodes", -1)) == TARGET and
                    task_info[v]["fresh"].get("hidden_dims") == task_info[v]["task"]["hidden_dims"] for v in task_info)
    all_ck = all(task_info[v]["ck_ok"] and task_info[v]["stages_ok"] for v in task_info)
    all_audit = all(task_info[v]["audit"].get("pass") and task_info[v]["lr_ok"] for v in task_info)
    pre = pd.read_json(pd.AUDIT / "preflight_audit.json", {}) or {}
    pre_checks = {c["check"]: c["pass"] for c in (pre.get("checks") or [])}
    d1_rec_ok = bool(pre_checks.get("D1_projection_off_recovers_original_PPO_update"))
    d1_proj_ok = bool(pre_checks.get("D1_real_projection_update_applied_and_verified"))
    d3_rec_ok = bool(pre_checks.get("D3_lambdaS099_lambdaL099_recovers_original_PPO_update_full")) and bool(
        pre_checks.get("D3_lambdaS099_lambdaL099_recovers_original_PPO_update_truncated_prefix"))
    d3_eff_ok = bool(pre_checks.get("D3_differential_GAE_actual_effect_and_critic_target_unchanged"))
    arch_ok = all(pre_checks.get(k) for k in ("netdepth_fixedlr_architecture", "d1_architecture", "d3_architecture",
                                              "state_dim_159", "action_dim_10", "ppo_hyperparams_original",
                                              "lr_schedule_4000_final_1e-4"))
    # analysis / diagnostics completeness
    data = pd.DATA
    diag_files = ["d1_gradient_stats_by_phase.csv", "fig5_source.csv", "d3_credit_by_remaining.csv",
                  "d3_credit_by_progress.csv", "d3_credit_by_success_failure.csv", "d3_credit_by_task_length.csv",
                  "d3_credit_summary.csv", "d3_advantage_variance_by_phase.csv", "d3_kl_clip_by_phase.csv",
                  "d3_advantage_histograms.csv"]
    stats_files = ["ppo_window_metrics.csv", "ppo_improvements_stability.csv", "ppo_four_group_window_comparison.csv",
                   "five_algorithms_netdepth_window_metrics.csv", "five_algorithms_netdepth_improvements.csv",
                   "five_algorithms_netdepth_curves.csv", "ppo_curves_m100_m150_m200.csv",
                   "action_concentration.csv", "action_heatmap_mec_nodes.csv", "action_heatmap_experts.csv",
                   "analysis_summary.json"]
    diag_ok = all((data / f).exists() and (data / f).stat().st_size > 0 for f in diag_files)
    stats_ok = all((data / f).exists() and (data / f).stat().st_size > 0 for f in stats_files)
    d1_log_ok = len(list(Path([t for t in pd.TASKS if t["variant"] == "d1"][0]["run_dir"], "gradient_logs", "updates").glob("update_*.json"))) > 0
    d3_log_ok = len(list(Path([t for t in pd.TASKS if t["variant"] == "d3"][0]["run_dir"], "gradient_logs", "updates").glob("update_*.json"))) > 0 and \
        len(list(Path([t for t in pd.TASKS if t["variant"] == "d3"][0]["run_dir"], "gradient_logs", "transitions").glob("update_*_transitions.csv.gz"))) > 0
    na_log_ok = len(list(Path([t for t in pd.TASKS if t["variant"] == "netdepth_fixedlr"][0]["run_dir"], "gradient_logs", "updates").glob("update_*.json"))) > 0
    logs_ok = bool(d1_log_ok and d3_log_ok and na_log_ok and all(task_info[v]["log_ok"] for v in task_info))
    original_hist = pd.HIST["original_ppo_history"]
    orig_ok = Path(original_hist).exists() and pd.count_lines(original_hist) == 5000
    nd_base_ok = all(Path(p).exists() for p in pd.HIST["netdepth_histories"].values())
    comparison_ok = orig_ok and nd_base_ok and stats_ok
    pm = pd.read_json(pd.PLOTS / "plots_manifest.json", {}) or {}
    figs = pm.get("figures") or {}
    plots_ok = len(figs) >= 12 and all(Path(v.get("png", "")).exists() and Path(v.get("pdf", "")).exists() and
                                       Path(v.get("png", "")).stat().st_size > 10000 and Path(v.get("pdf", "")).stat().st_size > 10000
                                       for v in figs.values()) and len(list((pd.PLOTS / "source").glob("fig*_source.csv"))) >= 8
    report_p = pd.ROOT / "K11A_PPO_D_FINAL_REPORT.md"
    report_ok = report_p.exists() and report_p.stat().st_size > 10000
    exports_ok = all((pd.ROOT / d / "history.jsonl.gz").exists() and (pd.ROOT / d / "training_audit.json").exists() for d in EXPORT_DIRS)
    scope = pd.CONFIG.get("scope", {})
    no_closed = all(bool(scope.get(k)) for k in ("no_dev300", "no_c1", "no_val_seen", "no_val_unseen", "no_test",
                                                 "no_non_ppo_retraining", "no_original_ppo_retraining", "no_ppo_e",
                                                 "no_reward_change", "no_state_change", "no_action_space_change",
                                                 "no_expert_predictor_change", "no_historical_overwrite"))
    anomalies = pd.read_json(pd.OPS / "watchdog_status.json", {}) or {}
    # own training processes should be none (all done)
    own_training = pd.own_training_processes()
    acceptance = [
        {"id": 1, "item": "PPO-NetDepth-FixedLR完成5000 Episode", "pass": task_info["netdepth_fixedlr"]["rows"] == TARGET and task_info["netdepth_fixedlr"]["eps_contiguous"], "detail": task_info["netdepth_fixedlr"]["rows"]},
        {"id": 2, "item": "PPO-D1完成5000 Episode", "pass": task_info["d1"]["rows"] == TARGET and task_info["d1"]["eps_contiguous"], "detail": task_info["d1"]["rows"]},
        {"id": 3, "item": "PPO-D3完成5000 Episode", "pass": task_info["d3"]["rows"] == TARGET and task_info["d3"]["eps_contiguous"], "detail": task_info["d3"]["rows"]},
        {"id": 4, "item": "三组均从Episode 0独立初始化训练", "pass": all_fresh, "detail": all_fresh},
        {"id": 5, "item": "网络结构及学习率实际核验通过", "pass": bool(arch_ok and all_audit), "detail": {"arch_ok": arch_ok, "audit": all_audit}},
        {"id": 6, "item": "D1原始梯度恢复测试通过", "pass": d1_rec_ok, "detail": pre.get("d1_recovery_projection_off")},
        {"id": 7, "item": "D1真实投影更新验证通过", "pass": d1_proj_ok, "detail": pre.get("d1_real_projection_update")},
        {"id": 8, "item": "D3相同lambda优势恢复测试通过", "pass": d3_rec_ok, "detail": pre.get("d3_recovery_lambda_099")},
        {"id": 9, "item": "D3真实差异化GAE验证通过", "pass": d3_eff_ok, "detail": pre.get("d3_differential_gae_effect")},
        {"id": 10, "item": "159维状态和10维动作保持不变", "pass": bool(pre_checks.get("state_dim_159") and pre_checks.get("action_dim_10")), "detail": [159, 10]},
        {"id": 11, "item": "原始奖励函数保持不变", "pass": all(task_info[v]["audit"].get("pass") for v in task_info), "detail": "K10-A unchanged; trainer reward identity checks passed"},
        {"id": 12, "item": "三组连续完整5000条Episode记录", "pass": all_rows and all(task_info[v]["hist_ok"] for v in task_info), "detail": {v: task_info[v]["rows"] for v in task_info}},
        {"id": 13, "item": "Checkpoint完整保存", "pass": all_ck, "detail": {v: {"ck_ok": task_info[v]["ck_ok"], "stages_ok": task_info[v]["stages_ok"]} for v in task_info}},
        {"id": 14, "item": "三组训练日志通过完整性检查", "pass": logs_ok, "detail": {"d1": d1_log_ok, "d3": d3_log_ok, "netdepth": na_log_ok}},
        {"id": 15, "item": "完成与原始PPO的对照统计", "pass": bool(orig_ok and stats_ok), "detail": orig_ok},
        {"id": 16, "item": "完成与三层256四算法的对照统计", "pass": bool(nd_base_ok and stats_ok), "detail": nd_base_ok},
        {"id": 17, "item": "完成全部专项诊断分析", "pass": diag_ok, "detail": diag_ok},
        {"id": 18, "item": "完成全部CSV统计", "pass": stats_ok and diag_ok, "detail": {"stats": stats_ok, "diag": diag_ok}},
        {"id": 19, "item": "完成全部PNG、PDF及绘图源数据", "pass": plots_ok, "detail": {"n_figs": len(figs), "n_source_csv": len(list((pd.PLOTS / "source").glob("fig*_source.csv")))}},
        {"id": 20, "item": "完成最终实验报告", "pass": report_ok, "detail": str(report_p)},
        {"id": 21, "item": "完成实验验收清单", "pass": None, "detail": "written after prechecks/push"},
        {"id": 22, "item": "GitHub推送成功", "pass": None, "detail": "checked after Stage3 push"},
        {"id": 23, "item": "远程commit及关键产物核对成功", "pass": None, "detail": "checked after Stage3 push"},
    ]
    pre_ok = all(x["pass"] is not False for x in acceptance if x["id"] not in (22, 23))
    if not all_rows or not all_ck or not all_audit or not diag_ok or not stats_ok or not plots_ok or not report_ok or not exports_ok or not logs_ok or not no_closed:
        pre_ok = False
    if not pre_ok:
        pd.write_json_atomic(pd.FINAL / "acceptance_checklist.json", {"time": pd.now_bjt(), "ok": False, "items": acceptance})
        bad = [(x["id"], x["item"], x["pass"]) for x in acceptance if x["pass"] is False]
        raise SystemExit(f"pre-push acceptance failed: {bad}; all_rows={all_rows} ck={all_ck} audit={all_audit} diag={diag_ok} stats={stats_ok} plots={plots_ok} report={report_ok} exports={exports_ok} logs={logs_ok}")

    # ---------- build manifest ----------
    summary = pd.read_json(pd.DATA / "analysis_summary.json", {}) or {}
    manifest = {
        "schema": "k11a_ppo_d_completion_manifest_v1",
        "experiment": "K11-A-PPO-D",
        "generated_at": pd.now_bjt(),
        "status": "final_results_commit_pending",
        "scope": scope,
        "training": {
            "formal_tasks": [t["task_name"] for t in pd.TASKS],
            "episodes_per_task": TARGET, "total_episodes": TOTAL_TARGET, "seed": 42,
            "state_dim": 159, "action_dim": 10, "reward": "K10-A G_i=0.1*S_i+0.9*(1-L_i/400), unchanged",
            "variant_config": {t["variant"]: {"task_name": t["task_name"], "hidden_dims": t["hidden_dims"],
                                              "lr_mode": t["lr_mode"], "run_dir": t["run_dir"],
                                              "history_rows": task_info[t["variant"]]["rows"],
                                              "history_sha256": task_info[t["variant"]]["history_sha256"],
                                              "ck_ok": task_info[t["variant"]]["ck_ok"],
                                              "stages_ok": task_info[t["variant"]]["stages_ok"]} for t in pd.TASKS},
            "d1": pd.CONFIG.get("d1"), "d3": pd.CONFIG.get("d3"),
            "comparison_baselines": {"original_ppo_history": original_hist, "original_ppo_rows": 5000,
                                     "original_ppo_note": "Reused K11-A-PPO-Gradient-Diagnostic verified 5000-episode real history; no retraining.",
                                     "netdepth_nonppo_histories": pd.HIST["netdepth_histories"],
                                     "netdepth_nonppo_note": "Reused K11-A-NetDepth-FixedLR 5000-episode histories; no retraining."},
        },
        "metrics": {"ppo_window_metrics": "data/ppo_window_metrics.csv",
                    "ppo_improvements": "data/ppo_improvements_stability.csv",
                    "five_algorithms": "data/five_algorithms_netdepth_window_metrics.csv",
                    "action_concentration": "data/action_concentration.csv",
                    "analysis_summary": "data/analysis_summary.json"},
        "diagnostics": {"d1": "data/d1_gradient_stats_by_phase.csv", "d3": "data/d3_credit_summary.csv",
                        "figures_source": "plots/source"},
        "artifacts": {
            "final_report": "K11A_PPO_D_FINAL_REPORT.md",
            "completion_manifest": "K11A_PPO_D_COMPLETION_MANIFEST.json",
            "audit_dir": "audit",
            "reports_dir": "reports",
            "data_dir": "data",
            "plots_dir": "plots",
            "plots_source_dir": "plots/source",
            "plots_manifest": "plots/plots_manifest.json",
            "exported_task_dirs": {t["variant"]: t["local_dir"] for t in pd.TASKS},
            "large_checkpoints_server_only": {t["variant"]: t["run_dir"] for t in pd.TASKS},
            "server_ops": str(pd.OPS), "server_logs": str(pd.LOGS),
        },
        "acceptance_checklist": "final_status/acceptance_checklist.json",
        "acceptance_summary": {"items_total": len(acceptance), "items_passed_before_push": sum(1 for x in acceptance if x["pass"] is True)},
        "git": {"branch": pd.CONFIG["branch"], "repo": "JLU-MCNS-MEC/Citynav-mec-rl",
                "results_commit": None, "metadata_commit": None},
    }
    pd.write_json_atomic(pd.ROOT / "K11A_PPO_D_COMPLETION_MANIFEST.json", manifest)

    # ---------- Stage3 push ----------
    keys = ["configs", "scripts", "audit", "reports", "ppo_netdepth_fixedlr", "ppo_d1", "ppo_d3",
            "data", "plots", "README.md", "K11A_PPO_D_FINAL_REPORT.md", "K11A_PPO_D_COMPLETION_MANIFEST.json"]
    verify_keys = ["README.md", "K11A_PPO_D_FINAL_REPORT.md", "K11A_PPO_D_COMPLETION_MANIFEST.json",
                   "configs/config.json", "scripts/pd_train.py", "scripts/pd_core.py",
                   "audit/preflight_audit.json", "reports/SMOKE_TEST_REPORT.md",
                   "ppo_netdepth_fixedlr/history.jsonl.gz", "ppo_d1/history.jsonl.gz", "ppo_d3/history.jsonl.gz",
                   "ppo_d1/training_audit.json", "ppo_d3/training_audit.json",
                   "data/ppo_window_metrics.csv", "data/d1_gradient_stats_by_phase.csv",
                   "data/d3_credit_summary.csv", "data/analysis_summary.json",
                   "plots/plots_manifest.json", "plots/fig1_four_ppos_m100_1x3.png",
                   "plots/fig5_gradient_conflict_actual_update.png", "plots/fig6_credit_assignment_original_vs_d3.png",
                   "plots/fig7_four_ppos_mec_node_action_heatmap.png"]
    ok, res3, out3, err3 = call_push(
        "3", f"stage3: K11-A-PPO-D complete 3x5000 PPO training (NetDepth-FixedLR/D1/D3), exports, analyses, D1/D3 diagnostics, figures 1-7 + sources, final report and completion manifest",
        keys, verify_keys)
    if not ok or not (res3 and res3.get("remote_verified")):
        pd.write_json_atomic(pd.FINAL / "finalize_error_stage3.json", {"time": pd.now_bjt(), "ok": False, "stdout": out3, "stderr": err3})
        raise SystemExit(f"Stage3 push/verification failed: {(err3 or out3)[-1500:]}")
    results_commit = res3.get("commit")
    pd.write_json_atomic(pd.FINAL / "final_commit.json",
                         {"time": pd.now_bjt(), "results_commit": results_commit, "remote_verified": True,
                          "stage": "3", "result": res3})
    push_all = pd.read_json(pd.OPS / "push_status.json", {}) or {}
    stages = push_all.get("stages") or {}
    stages_prev_ok = all(str((stages.get(s) or {}).get("remote_verified", "")).lower() == "true"
                         for s in ("1",) + tuple(f"2_ep{e}" for e in (1000, 2000, 3000, 4000)))
    item22 = {"id": 22, "item": "GitHub推送成功", "pass": bool(res3.get("remote_verified")), "detail": {"results_commit": results_commit}}
    item23 = {"id": 23, "item": "远程commit及关键产物核对成功", "pass": bool(res3.get("remote_verified") and res3.get("tree_match")),
              "detail": {"results_commit": results_commit, "remote_head": res3.get("remote_commit"),
                         "tree_match": res3.get("tree_match"), "checked_files": len(res3.get("checked_files") or []),
                         "prior_stage_remote_verified": stages_prev_ok}}
    item21 = {"id": 21, "item": "完成实验验收清单", "pass": True, "detail": "all pre-push items passed; final checklist written"}
    acceptance = [x for x in acceptance if x["id"] not in (21, 22, 23)] + [item21, item22, item23]
    acceptance = sorted(acceptance, key=lambda x: x["id"])
    acc_ok = all(x["pass"] is True for x in acceptance)
    pd.write_json_atomic(pd.FINAL / "acceptance_checklist.json",
                         {"time": pd.now_bjt(), "ok": acc_ok, "items_total": len(acceptance),
                          "items_passed": sum(1 for x in acceptance if x["pass"] is True), "items": acceptance})
    manifest["status"] = "complete"
    manifest["completed_at"] = pd.now_bjt()
    manifest["git"]["results_commit"] = results_commit
    manifest["acceptance_summary"] = {"items_total": len(acceptance), "items_passed": sum(1 for x in acceptance if x["pass"] is True),
                                      "all_passed": acc_ok}
    pd.write_json_atomic(pd.ROOT / "K11A_PPO_D_COMPLETION_MANIFEST.json", manifest)
    # report pin lines
    txt = report_p.read_text(encoding="utf-8")
    marker = (f"- 最终结果提交（Stage 3，已验证远程）：`{results_commit}`\n"
              f"- 完成清单：`K11A_PPO_D_COMPLETION_MANIFEST.json`（验收通过 {sum(1 for x in acceptance if x['pass'] is True)}/{len(acceptance)}）\n")
    if "最终结果提交（Stage 3" not in txt:
        lines = txt.splitlines()
        insert_at = 1
        for i, ln in enumerate(lines[:12]):
            if ln.startswith("- 生成时间"):
                insert_at = i + 1; break
        lines.insert(insert_at, marker.rstrip("\n"))
        txt = "\n".join(lines) + "\n"
        pd.write_text_atomic(report_p, txt)
        pd.write_text_atomic(pd.REPORTS / "K11A_PPO_D_FINAL_REPORT.md", txt)
    # ---------- Stage3b pin ----------
    meta_files = ["K11A_PPO_D_FINAL_REPORT.md", "reports/K11A_PPO_D_FINAL_REPORT.md",
                  "K11A_PPO_D_COMPLETION_MANIFEST.json", "final_status/acceptance_checklist.json",
                  "final_status/final_commit.json"]
    ok2, res3b, out3b, err3b = call_push(
        "3b", f"stage3b: pin verified Stage3 results commit {results_commit[:12]} in K11-A-PPO-D final report, completion manifest, acceptance checklist and final_status",
        meta_files, verify_keys=["K11A_PPO_D_FINAL_REPORT.md", "reports/K11A_PPO_D_FINAL_REPORT.md",
                                 "K11A_PPO_D_COMPLETION_MANIFEST.json",
                                 "final_status/acceptance_checklist.json", "final_status/final_commit.json"])
    if not ok2 or not (res3b and res3b.get("remote_verified")):
        pd.write_json_atomic(pd.FINAL / "finalize_error_stage3b.json", {"time": pd.now_bjt(), "ok": False, "stdout": out3b, "stderr": err3b})
        raise SystemExit(f"Stage3b push/verification failed: {(err3b or out3b)[-1500:]}")
    metadata_commit = res3b.get("commit")
    final_status = {"ok": bool(acc_ok and res3.get("remote_verified") and res3b.get("remote_verified")),
                    "time": pd.now_bjt(), "experiment": "K11-A-PPO-D",
                    "results_commit": results_commit, "metadata_commit": metadata_commit,
                    "remote_verified": True, "acceptance_passed": sum(1 for x in acceptance if x["pass"] is True),
                    "acceptance_total": len(acceptance), "acceptance_all_passed": acc_ok,
                    "stages": {"1": (stages.get("1") or {}).get("remote_verified"),
                               "2": {f"ep{e}": (stages.get(f"2_ep{e}") or {}).get("remote_verified") for e in (1000, 2000, 3000, 4000)},
                               "3": res3.get("remote_verified"), "3b": res3b.get("remote_verified")}}
    pd.write_json_atomic(pd.FINAL / "finalized.json", final_status)
    pd.write_json_atomic(pd.FINAL / "final_commit.json",
                         {"time": pd.now_bjt(), "results_commit": results_commit, "metadata_commit": metadata_commit,
                          "remote_verified": True, "stage3_result": res3, "stage3b_result": res3b})
    # ---------- Stage3c publish final_status records ----------
    ok3, res3c, out3c, err3c = call_push(
        "3c", f"stage3c: publish final_status finalized/final_commit records for verified results commit {results_commit[:12]} (metadata pin {metadata_commit[:12]})",
        ["final_status/finalized.json", "final_status/final_commit.json"],
        verify_keys=["final_status/finalized.json", "final_status/final_commit.json"])
    final_status["stages"]["3c"] = bool(res3c and res3c.get("remote_verified"))
    final_status["final_status_commit"] = res3c.get("commit") if res3c else None
    pd.write_json_atomic(pd.FINAL / "finalized.json", final_status)
    # ---------- stop own services after verified ----------
    for name, text in (("STOP_OPS", "finalize complete\n"), ("STOP_WATCHDOG", "finalize complete\n"),
                       ("STOP_AUTOPILOT", "finalize complete\n")):
        pd.write_text_atomic(pd.OPS / name, text)
    # gracefully terminate own ops/watchdog only (not other experiments/users)
    for pidfile, marker in ((pd.OPS / "ops.pid", "pd_ops.py"), (pd.OPS / "watchdog.pid", "pd_watchdog.py")):
        try:
            pid = int(pidfile.read_text().strip())
            if pd.pid_alive(pid, marker):
                os.kill(pid, signal.SIGTERM)
        except Exception:
            pass
    print(json.dumps({"ok": final_status["ok"], "results_commit": results_commit,
                      "metadata_commit": metadata_commit,
                      "final_status_commit": final_status.get("final_status_commit"),
                      "acceptance": f"{final_status['acceptance_passed']}/{final_status['acceptance_total']}",
                      "final_report": str(report_p)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
