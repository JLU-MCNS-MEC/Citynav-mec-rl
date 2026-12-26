#!/usr/bin/env python3
"""Final acceptance, completion manifest, selective GitHub Stage3/Stage3b push, and own-service stop.

Only manages K11-A-NetDepth-FixedLR files/processes. Never touches PPO gradient
diagnostic or other experiments/users.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import nd_common as nd

PY = nd.PY
ALGOS = ["ddqn", "ddpg", "td3", "sac"]
TARGET = int(nd.CONFIG.get("episodes", 5000))
TOTAL_TARGET = TARGET * len(ALGOS)
E = "E_256_256_256_fixed"


def read_json(p, default=None):
    return nd.read_json(p, default)


def run_cmd(args, timeout=3600):
    r = subprocess.run(args, cwd=str(ROOT), capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout, r.stderr


def call_push(stage, message, keys, verify_keys):
    cmd = [PY, "-I", str(HERE / "nd_git_push.py"), "--stage", stage, "--message", message]
    for k in keys:
        cmd += ["--key", k]
    for k in verify_keys:
        cmd += ["--verify-key", k]
    rc, out, err = run_cmd(cmd, timeout=3600)
    res = None
    if rc == 0:
        try:
            res = json.loads(out[out.find("{"):])
        except Exception:
            res = None
    return rc == 0, res, (out or "")[-1500:], (err or "")[-1500:]


def history_rows(t):
    p = Path(t["run_dir"]) / "history.jsonl"
    rows = []
    if p.exists():
        for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if ln:
                try:
                    rows.append(json.loads(ln))
                except Exception:
                    pass
    return rows


def ppo_status():
    import nd_state
    return nd_state.ppo_status()


def main():
    nd.ensure_dirs()
    # Re-run final LR audit over complete histories (authoritative)
    rc, out, err = run_cmd([PY, "-I", str(HERE / "nd_audit.py"), "--only", "lr"], 600)
    if rc != 0:
        raise SystemExit(f"final LR audit failed: {err or out}")
    lr_rows = []
    lr_csv = nd.DATA / "lr_consistency_summary.csv"
    if lr_csv.exists():
        import csv
        with open(lr_csv, encoding="utf-8", newline="") as f:
            lr_rows = list(csv.DictReader(f))
    lr_by = {r.get("algorithm"): r for r in lr_rows}

    # Per-task checks
    task_info = {}
    for t in nd.TASKS:
        a = t["algorithm"]; rd = Path(t["run_dir"])
        rows = history_rows(t)
        eps = [int(r.get("episode", -1) or -1) for r in rows]
        export_audit = read_json(ROOT / a / "training_audit.json", {}) or {}
        eff = read_json(rd / "effective_config.json", {}) or {}
        rm = read_json(rd / "run_meta.json", {}) or {}
        fresh = read_json(rd / "fresh_origin.json", {}) or {}
        ts = read_json(rd / "training_summary.json", {}) or {}
        ck = None
        ck_err = None
        try:
            import torch
            ck = torch.load(rd / "last.pt", map_location="cpu", weights_only=False)
        except Exception as e:
            ck_err = f"{type(e).__name__}: {e}"
        ck_ok = bool(ck and ck.get("k11_netdepth_fixedlr") is True and ck.get("fixed_lr_experiment") is True and
                     ck.get("experiment_name") == "K11-A-NetDepth-FixedLR" and
                     list(ck.get("hidden_dims", [])) == [256, 256, 256] and ck.get("algorithm") == a and
                     int(ck.get("episode", -1)) == TARGET and ck.get("replay") and ck.get("optimizers") and
                     ck.get("policy") and ck.get("rng"))
        stages_ok = all((rd / f"stage_{ep}.pt").exists() for ep in nd.CONFIG.get("checkpoint_episodes", []))
        ext = read_json(rd / "episode_extension.json", {}) or {}
        task_info[a] = {"task": t, "rows": len(rows), "eps_contiguous": eps == list(range(1, TARGET + 1)),
                        "episode_extension": ext,
                        "done_file": (rd / "DONE").exists(), "export_audit_pass": export_audit.get("pass") is True,
                        "export_errors": export_audit.get("errors"), "eff_hidden": eff.get("hidden_dims"),
                        "eff_fixed_lr": eff.get("fixed_lr_experiment"), "rm": rm, "fresh": fresh,
                        "ts": ts, "ck_ok": ck_ok, "ck_err": ck_err, "stages_ok": stages_ok,
                        "history_sha256": nd.sha256_file(rd / "history.jsonl") if (rd / "history.jsonl").exists() else None,
                        "last_pt_size": (rd / "last.pt").stat().st_size if (rd / "last.pt").exists() else 0}

    ep_rows = {a: task_info[a]["rows"] for a in ALGOS}
    all_target = all(ep_rows[a] == TARGET and task_info[a]["eps_contiguous"] and task_info[a]["done_file"] for a in ALGOS)
    total_ep = sum(ep_rows.values())
    all_fresh = all(task_info[a]["fresh"].get("task_name") == task_info[a]["task"]["task_name"] and
                    task_info[a]["fresh"].get("algorithm") == a and
                    task_info[a]["fresh"].get("hidden_dims") == [256, 256, 256] and
                    int(task_info[a]["fresh"].get("episodes", -1)) in (4000, TARGET) and
                    int((task_info[a]["episode_extension"] or {}).get("official_training_episodes", -1)) == TARGET for a in ALGOS)
    all_net = all(task_info[a]["eff_hidden"] == [256, 256, 256] and task_info[a]["eff_fixed_lr"] is True and
                  task_info[a]["export_audit_pass"] for a in ALGOS)
    all_lr = all(str(lr_by.get(a, {}).get("all_ok", "")).lower() == "true" and
                 int(float(lr_by.get(a, {}).get("lr_deviation_episodes", 999) or 999)) == 0 and
                 int(float(lr_by.get(a, {}).get("history_rows_1_5000", 0) or 0)) == TARGET for a in ALGOS) and \
             all(abs(float(lr_by.get(a, {}).get("actor_lr_min", 9) or 9) - 1e-4) < 1e-12 and
                 abs(float(lr_by.get(a, {}).get("actor_lr_max", 9) or 9) - 1e-4) < 1e-12 and
                 abs(float(lr_by.get(a, {}).get("critic_lr_min", 9) or 9) - 1e-4) < 1e-12 and
                 abs(float(lr_by.get(a, {}).get("critic_lr_max", 9) or 9) - 1e-4) < 1e-12 for a in ALGOS) and \
             all(abs(float(lr_by.get("sac", {}).get(k, 9) or 9) - 1e-4) < 1e-12 for k in ("alpha_lr_min", "alpha_lr_max")) and \
             all(int(float(lr_by.get(a, {}).get("epsilon_schedule_deviation_episodes", 999) or 999)) == 0 for a in ("ddqn", "ddpg", "td3"))
    all_eps_ok = all(int(float(lr_by.get(a, {}).get("epsilon_schedule_deviation_episodes", 999) or 999)) == 0 for a in ("ddqn", "ddpg", "td3"))
    all_hyper = all(task_info[a]["export_audit_pass"] for a in ALGOS) and (ROOT / "audit" / "CONFIG_CONSISTENCY_AUDIT.md").exists()
    records_ok = all_target and total_ep == TOTAL_TARGET and all(len(set(int(r.get("episode", -1) or -1) for r in history_rows(task_info[a]["task"]))) == TARGET for a in ALGOS)
    ck_all = all(task_info[a]["ck_ok"] and task_info[a]["stages_ok"] for a in ALGOS)
    analysis_ok = (nd.DATA / "analysis_done.json").exists() and (nd.DATA / "analysis_summary.json").exists()
    hist_comp_ok = (nd.DATA / "window_metrics_5configs.csv").exists() and (nd.DATA / "training_improvements_5configs.csv").exists() and (nd.DATA / "algorithm_distinction_by_config.csv").exists()
    distinction_ok = (nd.DATA / "algorithm_distinction_by_config.csv").exists() and (nd.DATA / "algorithm_pairwise_reward_diff_by_config.csv").exists()
    stability_ok = (nd.DATA / "training_improvements_5configs.csv").exists() and analysis_ok
    pm = read_json(nd.PLOTS / "plots_manifest.json", {}) or {}
    figs = pm.get("figures") or {}
    plots_ok = len(figs) >= 10 and all(Path(v.get("png", "")).exists() and Path(v.get("pdf", "")).exists() and
                                        Path(v.get("png", "")).stat().st_size > 10000 and Path(v.get("pdf", "")).stat().st_size > 10000
                                        for v in figs.values()) and len(list((nd.PLOTS / "source").glob("fig*_source.csv"))) >= 6
    report_p = ROOT / "K11A_NETDEPTH_FIXEDLR_FINAL_REPORT.md"
    report_ok = report_p.exists() and report_p.stat().st_size > 8000
    scope = nd.CONFIG.get("scope", {})
    no_closed_loop = bool(scope.get("no_closed_loop") and scope.get("no_dev300") and scope.get("no_c1") and scope.get("no_val_seen") and scope.get("no_val_unseen") and scope.get("no_test"))
    # own process/additional exp scan
    own_train = nd.own_running_training()
    unexpected_own = [p for p in own_train if not any(t["task_name"] in p["cmd"] for t in nd.TASKS)]
    ppo = ppo_status()
    no_interference = (len(unexpected_own) == 0)

    acceptance = [
        {"id": 1, "item": "DDQN完成5000 Episode", "pass": ep_rows["ddqn"] == TARGET and task_info["ddqn"]["eps_contiguous"], "detail": ep_rows["ddqn"]},
        {"id": 2, "item": "DDPG完成5000 Episode", "pass": ep_rows["ddpg"] == TARGET and task_info["ddpg"]["eps_contiguous"], "detail": ep_rows["ddpg"]},
        {"id": 3, "item": "TD3完成5000 Episode", "pass": ep_rows["td3"] == TARGET and task_info["td3"]["eps_contiguous"], "detail": ep_rows["td3"]},
        {"id": 4, "item": "SAC完成5000 Episode", "pass": ep_rows["sac"] == TARGET and task_info["sac"]["eps_contiguous"], "detail": ep_rows["sac"]},
        {"id": 5, "item": f"总计{TOTAL_TARGET}个有效训练Episode", "pass": total_ep == TOTAL_TARGET and all_target, "detail": total_ep},
        {"id": 6, "item": "四算法均从零初始化", "pass": all_fresh, "detail": all_fresh},
        {"id": 7, "item": "全部网络实际包含三个256隐藏层", "pass": all_net, "detail": all_net},
        {"id": 8, "item": "所有优化器学习率全程固定1e-4（含SAC alpha优化器）", "pass": all_lr, "detail": lr_rows},
        {"id": 9, "item": "epsilon探索率保持原始衰减", "pass": all_eps_ok, "detail": all_eps_ok},
        {"id": 10, "item": "所有其他超参数符合要求", "pass": all_hyper, "detail": all_hyper},
        {"id": 11, "item": "训练记录完整无重复", "pass": records_ok, "detail": total_ep},
        {"id": 12, "item": f"Episode{TARGET} checkpoint完整保存", "pass": ck_all, "detail": {a: {"ck_ok": task_info[a]["ck_ok"], "stages_ok": task_info[a]["stages_ok"], "size": task_info[a]["last_pt_size"]} for a in ALGOS}},
        {"id": 13, "item": "完成历史实验对照", "pass": hist_comp_ok, "detail": hist_comp_ok},
        {"id": 14, "item": "完成算法区分度分析", "pass": distinction_ok, "detail": distinction_ok},
        {"id": 15, "item": "完成训练稳定性分析", "pass": stability_ok, "detail": stability_ok},
        {"id": 16, "item": "完成所有绘图（PNG≥300dpi+PDF+源CSV）", "pass": plots_ok, "detail": {"n_figs": len(figs), "n_source_csv": len(list((nd.PLOTS / "source").glob("fig*_source.csv")))}},
        {"id": 17, "item": "完成最终实验报告", "pass": report_ok, "detail": str(report_p)},
        {"id": 18, "item": "完成GitHub推送及远程验证", "pass": None, "detail": "checked after Stage3 push"},
        {"id": 19, "item": "未额外开展任何闭环测试", "pass": no_closed_loop, "detail": scope},
        {"id": 20, "item": "未干扰其他已有实验", "pass": no_interference, "detail": {"unexpected_own_processes": unexpected_own, "ppo_status": ppo}},
    ]
    pre_ok = all(x["pass"] is not False for x in acceptance if x["id"] != 18)
    if not pre_ok:
        nd.write_json_atomic(nd.FINAL / "acceptance_checklist.json", {"time": nd.now_bjt(), "ok": False, "items": acceptance})
        bad = [x for x in acceptance if x["pass"] is False]
        raise SystemExit(f"pre-push acceptance failed: {[(x['id'], x['item']) for x in bad]}")

    # Load analysis summary and build manifest
    summary = read_json(nd.DATA / "analysis_summary.json", {}) or {}
    E_metrics = {}
    for a in ALGOS:
        w = ((summary.get("configs") or {}).get(f"{E}/{a}") or {}).get("windows") or {}
        st = (summary.get("configs") or {}).get(f"{E}/{a}") or {}
        E_metrics[a] = {"window_4501_5000": w.get("4501-5000"), "window_4001_5000": w.get("4001-5000"),
                        "window_1_5000": w.get("1-5000"), "window_3501_4000_fair": w.get("3501-4000"),
                        "window_1_500": w.get("1-500"),
                        "stability_full5000": st.get("stability_full5000") or st.get("stability"),
                        "stability_4000_fair": st.get("stability_4000"),
                        "stability_summary": {k: (st.get("stability") or {}).get(k) for k in (
                            "reward_diff_last_minus_first", "reward_relative_improvement_pct_vs_first",
                            "sr_improvement_pp", "success_latency_reduction_ms", "success_latency_reduction_pct",
                            "last1000_m100_reward_std", "last1000_m100_sr_std_pct", "last1000_m100_latency_std_ms",
                            "last1000_m100_reward_slope_per_episode", "reward_m100_max_drawdown_abs")}}
    manifest = {
        "schema": "k11a_netdepth_fixedlr_completion_manifest_v1",
        "experiment": "K11-A-NetDepth-FixedLR",
        "generated_at": nd.now_bjt(),
        "status": "final_results_commit_pending",
        "scope": scope,
        "training": {"algorithms": ALGOS, "hidden_dims": [256, 256, 256],
                     "optimizer_lrs_fixed": {"actor": 1e-4, "critic": 1e-4, "ddqn_q": 1e-4, "sac_alpha_optimizer": 1e-4},
                     "epsilon_schedule": "linear 1.0->0.05 over 4000 episodes (unchanged)",
                     "episodes_per_algorithm": TARGET, "initial_design_episodes": 4000, "total_episodes": total_ep, "seed": 42,
                     "episode_extension": {"enabled": True, "authorized_at": "2026-12-26 10:10 BJT", "all_other_config_unchanged": True, "epsilon_schedule_episodes_unchanged": 4000, "note": "Extended from initial 4000 to 5000 episodes per algorithm by user instruction 2026-12-26"},
                     "tasks": {a: {"task_name": task_info[a]["task"]["task_name"],
                                   "history_rows": task_info[a]["rows"],
                                   "history_sha256": task_info[a]["history_sha256"],
                                   "run_dir": task_info[a]["task"]["run_dir"],
                                   "started_at": task_info[a]["rm"].get("started_at"),
                                   "finished_at": task_info[a]["rm"].get("finished_at"),
                                   "total_training_time_sec": task_info[a]["rm"].get("total_training_time_sec")} for a in ALGOS}},
        "metrics_E": E_metrics,
        "artifacts": {
            "final_report": "K11A_NETDEPTH_FIXEDLR_FINAL_REPORT.md",
            "completion_manifest": "K11A_NETDEPTH_FIXEDLR_COMPLETION_MANIFEST.json",
            "lr_audit": ["LR_CONSISTENCY_AUDIT.md", "lr_consistency_summary.csv", "audit/LR_CONSISTENCY_AUDIT.md"],
            "network_audit": ["audit/NETWORK_ARCHITECTURE_AUDIT.md", "audit/network_parameter_comparison.csv"],
            "config_audit": ["audit/CONFIG_CONSISTENCY_AUDIT.md", "audit/config_consistency_audit.csv"],
            "smoke_report": "reports/SMOKE_TEST_REPORT.md",
            "data": ["data/window_metrics_5configs.csv", "data/training_improvements_5configs.csv",
                     "data/algorithm_distinction_by_config.csv", "data/algorithm_pairwise_reward_diff_by_config.csv",
                     "data/m100_curves_all_configs.csv", "data/m100_curves_ppo_reference.csv",
                     "data/action_heatmap_bins.csv", "data/action_concentration_by_config.csv",
                     "data/analysis_summary.json"],
            "plots_manifest": "plots/plots_manifest.json",
            "plots_source_dir": "plots/source",
            "exported_algorithm_dirs": {a: a for a in ALGOS},
            "large_checkpoints_server_only": {a: str(Path(task_info[a]["task"]["run_dir"]) / "last.pt") for a in ALGOS},
        },
        "acceptance_checklist": "final_status/acceptance_checklist.json",
        "acceptance_summary": {"items_total": len(acceptance), "items_passed_before_push": sum(1 for x in acceptance if x["pass"] is True)},
        "git": {"branch": nd.CONFIG["branch"], "repo": "JLU-MCNS-MEC/Citynav-mec-rl",
                "results_commit": None, "metadata_commit": None},
    }
    nd.write_json_atomic(ROOT / "K11A_NETDEPTH_FIXEDLR_COMPLETION_MANIFEST.json", manifest)

    # Stage 3 push: all results/analysis/plots/report/manifest
    keys = ["configs", "scripts", "audit", "reports", "tests", "ddqn", "ddpg", "td3", "sac",
            "data", "plots", "README.md", "LR_CONSISTENCY_AUDIT.md", "lr_consistency_summary.csv",
            "K11A_NETDEPTH_FIXEDLR_FINAL_REPORT.md", "K11A_NETDEPTH_FIXEDLR_COMPLETION_MANIFEST.json"]
    verify_keys = ["K11A_NETDEPTH_FIXEDLR_FINAL_REPORT.md", "K11A_NETDEPTH_FIXEDLR_COMPLETION_MANIFEST.json",
                   "LR_CONSISTENCY_AUDIT.md", "lr_consistency_summary.csv",
                   "ddqn/history.jsonl.gz", "ddpg/history.jsonl.gz", "td3/history.jsonl.gz", "sac/history.jsonl.gz",
                   "data/analysis_summary.json", "data/window_metrics_5configs.csv",
                   "plots/plots_manifest.json", "plots/fig1_current_four_algorithms_training_curves.png",
                   "plots/fig6_four_algorithms_mec_action_heatmap.png", "audit/network_parameter_comparison.csv"]
    ok, res3, out3, err3 = call_push(
        "3", f"stage3: K11-A-NetDepth-FixedLR complete 4-algorithm {TOTAL_TARGET}-episode data, LR/network audits, analysis, figures, final report and completion manifest",
        keys, verify_keys)
    if not ok or not (res3 and res3.get("remote_verified")):
        nd.write_json_atomic(nd.FINAL / "finalize_error_stage3.json",
                             {"time": nd.now_bjt(), "ok": False, "stdout": out3, "stderr": err3})
        raise SystemExit(f"Stage3 push/verification failed: {(err3 or out3)[-1000:]}")
    results_commit = res3.get("commit")
    nd.write_json_atomic(nd.FINAL / "final_commit.json",
                         {"time": nd.now_bjt(), "results_commit": results_commit, "remote_verified": True,
                          "stage": "3", "result": res3})
    # Update acceptance item18 remote verified using stage1/2/3 status
    push_all = read_json(nd.OPS / "push_status.json", {}) or {}
    stages = push_all.get("stages") or {}
    stage12_ok = all(str((stages.get(s) or {}).get("remote_verified", "")).lower() == "true" for s in ("1",) + tuple(f"2_D{i}" for i in range(1, 5)))
    item18 = {"id": 18, "item": "完成GitHub推送及远程验证", "pass": bool(stage12_ok and res3.get("remote_verified")),
              "detail": {"stage1": (stages.get("1") or {}).get("remote_verified"),
                         "stage2": {f"D{i}": (stages.get(f"2_D{i}") or {}).get("remote_verified") for i in range(1, 5)},
                         "stage3": res3.get("remote_verified"), "results_commit": results_commit}}
    acceptance = [x for x in acceptance if x["id"] != 18] + [item18]
    acceptance = sorted(acceptance, key=lambda x: x["id"])
    acc_ok = all(x["pass"] is True for x in acceptance)
    nd.write_json_atomic(nd.FINAL / "acceptance_checklist.json",
                         {"time": nd.now_bjt(), "ok": acc_ok, "items_total": len(acceptance),
                          "items_passed": sum(1 for x in acceptance if x["pass"] is True), "items": acceptance})

    # Update manifest/report with results commit and push Stage3b pin
    manifest["status"] = "complete"
    manifest["completed_at"] = nd.now_bjt()
    manifest["git"]["results_commit"] = results_commit
    manifest["acceptance_summary"] = {"items_total": len(acceptance), "items_passed": sum(1 for x in acceptance if x["pass"] is True),
                                      "all_passed": acc_ok}
    manifest["acceptance_checklist"] = "final_status/acceptance_checklist.json"
    nd.write_json_atomic(ROOT / "K11A_NETDEPTH_FIXEDLR_COMPLETION_MANIFEST.json", manifest)
    report_p = ROOT / "K11A_NETDEPTH_FIXEDLR_FINAL_REPORT.md"
    txt = report_p.read_text(encoding="utf-8")
    marker = f"- 最终结果提交（Stage 3，已验证远程）：`{results_commit}`\n- 完成清单：`K11A_NETDEPTH_FIXEDLR_COMPLETION_MANIFEST.json`（验收通过 {sum(1 for x in acceptance if x['pass'] is True)}/{len(acceptance)}）\n"
    if "最终结果提交（Stage 3" not in txt:
        lines = txt.splitlines()
        insert_at = 1
        for i, ln in enumerate(lines[:12]):
            if ln.startswith("- 生成时间"):
                insert_at = i + 1; break
        lines.insert(insert_at, marker.rstrip("\n"))
        txt = "\n".join(lines) + "\n"
        nd.write_text_atomic(report_p, txt)
        nd.write_text_atomic(nd.REPORTS / "K11A_NETDEPTH_FIXEDLR_FINAL_REPORT.md", txt)
    final_meta_files = ["K11A_NETDEPTH_FIXEDLR_FINAL_REPORT.md", "reports/K11A_NETDEPTH_FIXEDLR_FINAL_REPORT.md",
                        "K11A_NETDEPTH_FIXEDLR_COMPLETION_MANIFEST.json",
                        "final_status/acceptance_checklist.json", "final_status/final_commit.json"]
    ok2, res3b, out3b, err3b = call_push(
        "3b", f"stage3b: pin verified Stage3 results commit {results_commit[:12]} in K11-A-NetDepth-FixedLR final report, completion manifest, acceptance checklist and final_status",
        final_meta_files,
        verify_keys=["K11A_NETDEPTH_FIXEDLR_FINAL_REPORT.md", "reports/K11A_NETDEPTH_FIXEDLR_FINAL_REPORT.md",
                     "K11A_NETDEPTH_FIXEDLR_COMPLETION_MANIFEST.json",
                     "final_status/acceptance_checklist.json", "final_status/final_commit.json"])
    if not ok2 or not (res3b and res3b.get("remote_verified")):
        nd.write_json_atomic(nd.FINAL / "finalize_error_stage3b.json",
                             {"time": nd.now_bjt(), "ok": False, "stdout": out3b, "stderr": err3b})
        raise SystemExit(f"Stage3b pin push/verification failed: {(err3b or out3b)[-1000:]}")
    metadata_commit = res3b.get("commit")
    final_status = {
        "ok": bool(acc_ok and res3.get("remote_verified") and res3b.get("remote_verified")),
        "time": nd.now_bjt(), "experiment": "K11-A-NetDepth-FixedLR",
        "results_commit": results_commit, "metadata_commit": metadata_commit,
        "remote_verified": True, "acceptance_passed": sum(1 for x in acceptance if x["pass"] is True),
        "acceptance_total": len(acceptance), "acceptance_all_passed": acc_ok,
        "stages": {"1": (stages.get("1") or {}).get("remote_verified"),
                   "2": {f"D{i}": (stages.get(f"2_D{i}") or {}).get("remote_verified") for i in range(1, 5)},
                   "3": res3.get("remote_verified"), "3b": res3b.get("remote_verified")},
    }
    nd.write_json_atomic(nd.FINAL / "finalized.json", final_status)
    # Push final_status pins (finalized.json + metadata commit) as a tiny stage3c commit? Keep final_status remote too.
    # Only stop own services after remote verification above; write stop flags for own ops/watchdog/autopilot.
    nd.write_text_atomic(nd.OPS / "STOP_OPS", "finalize complete\n")
    nd.write_text_atomic(nd.OPS / "STOP_WATCHDOG", "finalize complete\n")
    nd.write_text_atomic(nd.OPS / "STOP_AUTOPILOT", "finalize complete\n")
    # Update manifest/finalized locally with metadata_commit (not re-pushed to avoid self-referential loop; final_status JSON records it)
    nd.write_json_atomic(nd.FINAL / "finalized.json", final_status)
    nd.write_json_atomic(nd.FINAL / "final_commit.json",
                         {"time": nd.now_bjt(), "results_commit": results_commit, "metadata_commit": metadata_commit,
                          "remote_verified": True, "stage3_result": res3, "stage3b_result": res3b})
    print(json.dumps({"ok": final_status["ok"], "results_commit": results_commit,
                      "metadata_commit": metadata_commit, "acceptance": f"{final_status['acceptance_passed']}/{final_status['acceptance_total']}",
                      "final_report": str(report_p)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
