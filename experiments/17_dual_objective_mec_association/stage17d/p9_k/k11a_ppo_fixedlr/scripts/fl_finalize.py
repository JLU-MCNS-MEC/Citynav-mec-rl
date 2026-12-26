#!/usr/bin/env python3
"""Final acceptance, completion manifest, Stage3/3b/3c GitHub push and own-service stop for K11-A-PPO-FixedLR."""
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
import fl_common as fl

PY = fl.PY
TARGET = 6000
TOTAL_TARGET = TARGET * len(fl.TASKS)
EXPORT_DIRS = ["ppo_fixedlr_2", "ppo_fixedlr_3"]


def call_push(stage, message, keys, verify_keys):
    cmd = [PY, "-I", str(HERE / "fl_git_push.py"), "--stage", stage, "--message", message]
    for k in keys:
        cmd += ["--key", k]
    for k in verify_keys:
        cmd += ["--verify-key", k]
    r = subprocess.run(cmd, cwd=str(fl.ROOT), capture_output=True, text=True, timeout=3600)
    res = None
    if r.returncode == 0:
        try:
            res = json.loads(r.stdout[r.stdout.find("{"):])
        except Exception:
            res = None
    return r.returncode == 0, res, r.stdout[-2000:], r.stderr[-2000:]


def write_lr_audit():
    data = fl.read_csv if hasattr(fl, "read_csv") else None
    import csv
    rows = []
    p = fl.DATA / "lr_consistency_summary.csv"
    if p.exists():
        with open(p, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    if rows:
        fl.write_csv(fl.ROOT / "lr_consistency_summary.csv", rows)
    md = ["# LR Consistency Audit — K11-A-PPO-FixedLR", f"- Time: {fl.now_bjt()}",
          "- Fixed LR is set on every optimizer param_group at every episode start (episodes 1..6000); no scheduler/decay/warmup/cosine/OneCycle/ReduceLROnPlateau; original target-KL early stop preserved.",
          "- Checkpoints save actual optimizer LR and lr_meta (lr_schedule_disabled=True, scheduler=None); resume validates/restores fixed LR.",
          "", "| Task | Variant | Configured LR | Actual min LR | Actual max LR | Distinct LR values | LR deviation episodes | Abnormal episode positions | Update-level min/max LR | Update-level deviations | Resume events | All OK |",
          "|---|---|---:|---:|---:|---:|---:|---|---|---|---:|---|"]
    for r in rows:
        md.append(f"| {r.get('task_name')} | {r.get('variant')} | {r.get('configured_lr')} | {r.get('actual_min_lr')} | {r.get('actual_max_lr')} | "
                  f"{r.get('distinct_lr_values')} | {r.get('lr_deviation_episodes')} | {r.get('abnormal_episode_positions')} | "
                  f"{r.get('update_level_min_lr')} / {r.get('update_level_max_lr')} | {r.get('update_level_lr_deviations')} | "
                  f"{r.get('resume_events')} | {r.get('all_ok')} |")
    md += ["", "- Node checks (Episode 1,100,500,1000,2000,3000,4000,5000,6000 and every checkpoint/resume): trainer asserts target LR each episode before training; audit CSV `audit/lr_schedule_check.csv`; history per episode records actual learning_rate.",
           "- Temporary smoke resume from ep2->ep3 verified both variants kept fixed LR; checkpoint roundtrip preserved LR and ppo_buf/RNG/optimizer state."]
    fl.write_text_atomic(fl.ROOT / "LR_CONSISTENCY_AUDIT.md", "\n".join(md) + "\n")


def main():
    fl.ensure_dirs()
    write_lr_audit()
    task_info = {}
    for t in fl.TASKS:
        v = t["variant"]; rd = Path(t["run_dir"]); ld = fl.ROOT / t["local_dir"]
        rows = fl.read_jsonl(rd / "history.jsonl") if (rd / "history.jsonl").exists() else []
        eps = [int(r.get("episode", -1) or -1) for r in rows]
        eff = fl.read_json(rd / "effective_config.json", {}) or {}
        fresh = fl.read_json(rd / "fresh_origin.json", {}) or {}
        audit = fl.read_json(ld / "training_audit.json", {}) or {}
        ck = None
        try:
            import torch
            ck = torch.load(rd / "last.pt", map_location="cpu", weights_only=False)
        except Exception:
            ck = None
        target_lr = float(t["fixed_lr"])
        opt_lrs = [float(g.get("lr")) for g in ((ck or {}).get("optimizers", {}).get("opt", {}).get("param_groups", []) if ck else [])]
        ck_ok = bool(ck and int(ck.get("episode", -1)) == TARGET and ck.get("variant") == v and
                     list(ck.get("hidden_dims", [])) == [256, 256] and abs(float(ck.get("fixed_lr", -1)) - target_lr) <= 1e-15 and
                     all(abs(x - target_lr) <= 1e-15 for x in opt_lrs) and ck.get("ppo_buf") is not None and
                     ck.get("optimizers") and ck.get("policy") and ck.get("rng") and ck.get("lr_meta") and
                     ck["lr_meta"].get("scheduler") is None and ck["lr_meta"].get("lr_schedule_disabled") is True)
        stages_ok = all((rd / f"stage_{e}.pt").exists() for e in range(500, TARGET + 1, 500))
        hist_ok = len(rows) == TARGET and eps == list(range(1, TARGET + 1))
        lr_ok = bool(audit.get("pass")) and int(audit.get("lr_deviation_episodes", 999)) == 0
        task_info[v] = {"task": t, "rows": len(rows), "eps_contiguous": eps == list(range(1, TARGET + 1)),
                        "done": (rd / "DONE").exists(), "audit": audit, "fresh": fresh,
                        "eff_lr": eff.get("fixed_lr"), "eff_hidden": eff.get("hidden_dims"),
                        "ck_ok": ck_ok, "stages_ok": stages_ok, "hist_ok": hist_ok, "lr_ok": lr_ok,
                        "history_sha256": fl.sha256_file(rd / "history.jsonl") if (rd / "history.jsonl").exists() else None,
                        "run_dir": str(rd), "local_dir": str(ld)}
    all_rows = all(task_info[v]["rows"] == TARGET and task_info[v]["eps_contiguous"] and task_info[v]["done"] for v in task_info)
    all_fresh = all(task_info[v]["fresh"].get("task_name") == task_info[v]["task"]["task_name"] and
                    int(task_info[v]["fresh"].get("episodes", -1)) == TARGET and
                    task_info[v]["fresh"].get("hidden_dims") == [256, 256] and
                    abs(float(task_info[v]["fresh"].get("fixed_lr", -1)) - float(task_info[v]["task"]["fixed_lr"])) <= 1e-15 for v in task_info)
    all_ck = all(task_info[v]["ck_ok"] and task_info[v]["stages_ok"] for v in task_info)
    all_audit = all(task_info[v]["audit"].get("pass") and task_info[v]["lr_ok"] for v in task_info)
    pre = fl.read_json(fl.AUDIT / "preflight_audit.json", {}) or {}
    pchecks = {c["check"]: c["pass"] for c in (pre.get("checks") or [])}
    id_ok = all(pchecks.get(f"Original_vs_new_update_identity_lr_{lr:g}") for lr in (2e-4, 3e-4))
    arch_ok = all(pchecks.get(k) for k in ("fixedlr_2_Architecture_ActorCritic17_256_256", "fixedlr_3_Architecture_ActorCritic17_256_256",
                                           "fixedlr_2_Initial_Optimizer_LR_0.0002", "fixedlr_3_Initial_Optimizer_LR_0.0003",
                                           "Fixed_LR_6000_episode_simulation", "Config_and_scope_consistency"))
    hist_ref_ok = bool(pchecks.get("Historical_Original_PPO_6000_same_trajectory_contiguous")) and (fl.AUDIT / "HISTORICAL_PPO_REFERENCE_AUDIT.md").exists()
    stats_files = ["ppo_window_metrics.csv", "ppo_improvements_stability.csv", "ppo_curves_m100_m150_m200.csv",
                   "action_concentration.csv", "action_heatmap_mec_nodes.csv", "action_heatmap_experts.csv",
                   "update_stability_by_phase.csv", "lr_by_phase.csv", "seven_algorithms_curves_first5000.csv",
                   "seven_algorithms_last500_first5000.csv", "lr_consistency_summary.csv", "analysis_summary.json"]
    stats_ok = all((fl.DATA / f).exists() and (fl.DATA / f).stat().st_size > 0 for f in stats_files)
    lr_audit_ok = (fl.ROOT / "LR_CONSISTENCY_AUDIT.md").exists() and (fl.ROOT / "lr_consistency_summary.csv").exists()
    import csv
    lr_rows = []
    if (fl.DATA / "lr_consistency_summary.csv").exists():
        with open(fl.DATA / "lr_consistency_summary.csv", encoding="utf-8") as f:
            lr_rows = list(csv.DictReader(f))
    lr_all_ok = len(lr_rows) == 2 and all(str(r.get("all_ok")).lower() == "true" and int(float(r.get("lr_deviation_episodes", 999))) == 0 and
                                          int(float(r.get("update_level_lr_deviations", 999))) == 0 for r in lr_rows)
    upd_logs_ok = all(len(list(Path(t["run_dir"], "gradient_logs", "updates").glob("update_*.json"))) > 0 for t in fl.TASKS)
    pm = fl.read_json(fl.PLOTS / "plots_manifest.json", {}) or {}
    figs = pm.get("figures") or {}
    plots_ok = len(figs) >= 10 and all(Path(v.get("png", "")).exists() and Path(v.get("pdf", "")).exists() and
                                       Path(v.get("png", "")).stat().st_size > 10000 and Path(v.get("pdf", "")).stat().st_size > 10000
                                       for v in figs.values()) and len(list((fl.PLOTS / "source").glob("fig*_source.csv"))) >= 6
    report_p = fl.ROOT / "K11A_PPO_FIXEDLR_FINAL_REPORT.md"
    report_ok = report_p.exists() and report_p.stat().st_size > 10000
    exports_ok = all((fl.ROOT / d / "history.jsonl.gz").exists() and (fl.ROOT / d / "training_audit.json").exists() and
                     (fl.ROOT / d / "minibatches.csv.gz").exists() for d in EXPORT_DIRS)
    orig_ok = all(Path(fl.HIST[k]).exists() for k in ("original_ppo_5000_history", "original_ppo_7000_history", "gradient_diagnostic_history"))
    nd_ok = all(Path(p).exists() for p in fl.HIST["netdepth_histories"].values())
    ppo_d_ok = Path(fl.HIST["ppo_d_window_metrics"]).exists()
    scope = fl.CONFIG.get("scope", {})
    no_closed = all(bool(scope.get(k)) for k in ("training_only", "no_fixed_1e4_ppo", "no_original_ppo_retraining",
                                                 "no_non_ppo_retraining", "no_ppo_d1_d3", "no_ppo_e_f", "no_dev300", "no_c1",
                                                 "no_val_seen", "no_val_unseen", "no_test", "no_historical_overwrite",
                                                 "no_reward_change", "no_state_change", "no_action_space_change", "no_expert_predictor_change"))
    acceptance = [
        {"id": 1, "item": "PPO-FixedLR-2完成6000 Episode", "pass": task_info["fixedlr_2"]["rows"] == TARGET and task_info["fixedlr_2"]["eps_contiguous"], "detail": task_info["fixedlr_2"]["rows"]},
        {"id": 2, "item": "PPO-FixedLR-3完成6000 Episode", "pass": task_info["fixedlr_3"]["rows"] == TARGET and task_info["fixedlr_3"]["eps_contiguous"], "detail": task_info["fixedlr_3"]["rows"]},
        {"id": 3, "item": "两组均从Episode 0独立初始化", "pass": all_fresh, "detail": all_fresh},
        {"id": 4, "item": "两组均为256–256隐藏层", "pass": bool(arch_ok and all(task_info[v]["eff_hidden"] == [256, 256] for v in task_info)), "detail": {v: task_info[v]["eff_hidden"] for v in task_info}},
        {"id": 5, "item": "两组固定学习率全程审计通过", "pass": bool(lr_all_ok and all_audit and id_ok), "detail": {"lr_all_ok": lr_all_ok, "audit": all_audit, "identity": id_ok}},
        {"id": 6, "item": "159维状态空间保持不变", "pass": bool(pchecks.get("Config_and_scope_consistency")), "detail": 159},
        {"id": 7, "item": "10维MEC动作空间保持不变", "pass": bool(pchecks.get("Config_and_scope_consistency")), "detail": 10},
        {"id": 8, "item": "原始奖励函数保持不变", "pass": all(task_info[v]["audit"].get("pass") for v in task_info), "detail": "K10-A unchanged; trainer reward identity checks passed"},
        {"id": 9, "item": "其余PPO超参数保持一致", "pass": bool(id_ok and arch_ok), "detail": {"hyperparams": "rollout2048/minibatch128/epochs4/clip0.2/entropy0.001/value0.5/targetKL0.02/gradclip1.0/gamma1.0/GAE0.99/Adam"}},
        {"id": 10, "item": "两组分别存在完整连续6000条Episode记录", "pass": all_rows and all(task_info[v]["hist_ok"] for v in task_info), "detail": {v: task_info[v]["rows"] for v in task_info}},
        {"id": 11, "item": "无缺失Episode或重复Episode", "pass": all(task_info[v]["eps_contiguous"] for v in task_info), "detail": {v: task_info[v]["eps_contiguous"] for v in task_info}},
        {"id": 12, "item": "所有必要checkpoint完整保存", "pass": all_ck, "detail": {v: {"ck_ok": task_info[v]["ck_ok"], "stages_ok": task_info[v]["stages_ok"]} for v in task_info}},
        {"id": 13, "item": "原始PPO历史6000轮数据核验完成", "pass": hist_ref_ok, "detail": str(fl.AUDIT / "HISTORICAL_PPO_REFERENCE_AUDIT.md")},
        {"id": 14, "item": "三组学习率训练效果比较完成", "pass": bool(stats_ok and orig_ok and "ppo_vs_original_last500" in (fl.read_json(fl.DATA / "analysis_summary.json", {}) or {})), "detail": stats_ok},
        {"id": 15, "item": "与历史四种DRL对照完成", "pass": bool(nd_ok and (fl.DATA / "seven_algorithms_curves_first5000.csv").exists()), "detail": nd_ok},
        {"id": 16, "item": "奖励稳定性和动作集中分析完成", "pass": bool((fl.DATA / "action_concentration.csv").exists() and (fl.DATA / "ppo_improvements_stability.csv").exists()), "detail": True},
        {"id": 17, "item": "完成全部统计CSV", "pass": stats_ok and lr_audit_ok, "detail": stats_ok},
        {"id": 18, "item": "完成全部PNG、PDF及绘图源数据", "pass": plots_ok, "detail": {"n_figs": len(figs), "n_source_csv": len(list((fl.PLOTS / "source").glob("fig*_source.csv")))}},
        {"id": 19, "item": "完成最终中文实验报告", "pass": report_ok, "detail": str(report_p)},
        {"id": 20, "item": "完成实验验收清单", "pass": None, "detail": "written after prechecks/push"},
        {"id": 21, "item": "GitHub提交推送成功", "pass": None, "detail": "checked after Stage3 push"},
        {"id": 22, "item": "远程commit和关键产物核验成功", "pass": None, "detail": "checked after Stage3 push"},
    ]
    pre_ok = all(x["pass"] is not False for x in acceptance if x["id"] not in (21, 22))
    if not all_rows or not all_ck or not all_audit or not stats_ok or not plots_ok or not report_ok or not exports_ok or not lr_audit_ok or not upd_logs_ok or not no_closed:
        pre_ok = False
    if not pre_ok:
        fl.write_json_atomic(fl.FINAL / "acceptance_checklist.json", {"time": fl.now_bjt(), "ok": False, "items": acceptance})
        bad = [(x["id"], x["item"], x["pass"]) for x in acceptance if x["pass"] is False]
        raise SystemExit(f"pre-push acceptance failed: {bad}; rows={all_rows} ck={all_ck} audit={all_audit} stats={stats_ok} plots={plots_ok} report={report_ok} exports={exports_ok} lr={lr_audit_ok} upd={upd_logs_ok}")
    summary = fl.read_json(fl.DATA / "analysis_summary.json", {}) or {}
    manifest = {
        "schema": "k11a_ppo_fixedlr_completion_manifest_v1",
        "experiment": "K11-A-PPO-FixedLR",
        "generated_at": fl.now_bjt(),
        "status": "final_results_commit_pending",
        "scope": scope,
        "training": {
            "formal_tasks": [t["task_name"] for t in fl.TASKS],
            "episodes_per_task": TARGET, "total_episodes": TOTAL_TARGET, "seed": 42,
            "state_dim": 159, "action_dim": 10, "hidden_dims": [256, 256],
            "reward": "K10-A G_i=0.1*S_i+0.9*(1-L_i/400), unchanged",
            "variant_config": {t["variant"]: {"task_name": t["task_name"], "hidden_dims": t["hidden_dims"],
                                              "fixed_lr": t["fixed_lr"], "lr_mode": t["lr_mode"],
                                              "run_dir": t["run_dir"], "history_rows": task_info[t["variant"]]["rows"],
                                              "history_sha256": task_info[t["variant"]]["history_sha256"],
                                              "ck_ok": task_info[t["variant"]]["ck_ok"], "stages_ok": task_info[t["variant"]]["stages_ok"]} for t in fl.TASKS},
            "historical_original_ppo": {"source_history": fl.HIST["original_ppo_7000_history"],
                                        "rows_used": 6000,
                                        "note": "first 6000 rows of same seed=42 Original K11-A PPO trajectory; rows1-5000 verified vs D_ppo and GD reproduction; rows5001-6000 resumed from D_ppo last.pt ep5000; LR 3e-4->1e-4 over4000 then constant1e-4",
                                        "audit": "audit/HISTORICAL_PPO_REFERENCE_AUDIT.md"},
            "historical_netdepth_baselines": fl.HIST["netdepth_histories"],
        },
        "metrics": {"ppo_window_metrics": "data/ppo_window_metrics.csv",
                    "ppo_improvements_stability": "data/ppo_improvements_stability.csv",
                    "update_stability_by_phase": "data/update_stability_by_phase.csv",
                    "lr_consistency": "lr_consistency_summary.csv",
                    "seven_algorithms": "data/seven_algorithms_curves_first5000.csv",
                    "action_concentration": "data/action_concentration.csv",
                    "analysis_summary": "data/analysis_summary.json"},
        "artifacts": {"final_report": "K11A_PPO_FIXEDLR_FINAL_REPORT.md",
                      "completion_manifest": "K11A_PPO_FIXEDLR_COMPLETION_MANIFEST.json",
                      "lr_audit": ["LR_CONSISTENCY_AUDIT.md", "lr_consistency_summary.csv"],
                      "audit_dir": "audit", "reports_dir": "reports", "data_dir": "data",
                      "plots_dir": "plots", "plots_source_dir": "plots/source", "plots_manifest": "plots/plots_manifest.json",
                      "exported_task_dirs": {t["variant"]: t["local_dir"] for t in fl.TASKS},
                      "large_checkpoints_server_only": {t["variant"]: t["run_dir"] for t in fl.TASKS},
                      "server_ops": str(fl.OPS), "server_logs": str(fl.LOGS)},
        "acceptance_checklist": "final_status/acceptance_checklist.json",
        "acceptance_summary": {"items_total": len(acceptance), "items_passed_before_push": sum(1 for x in acceptance if x["pass"] is True)},
        "git": {"branch": fl.CONFIG["branch"], "repo": "JLU-MCNS-Citynav-mec-rl" if False else "JLU-MCNS-MEC/Citynav-mec-rl",
                "results_commit": None, "metadata_commit": None},
    }
    fl.write_json_atomic(fl.ROOT / "K11A_PPO_FIXEDLR_COMPLETION_MANIFEST.json", manifest)
    keys = ["configs", "scripts", "audit", "reports", "ppo_fixedlr_2", "ppo_fixedlr_3", "data", "plots",
            "README.md", "LR_CONSISTENCY_AUDIT.md", "lr_consistency_summary.csv",
            "K11A_PPO_FIXEDLR_FINAL_REPORT.md", "K11A_PPO_FIXEDLR_COMPLETION_MANIFEST.json"]
    verify_keys = ["README.md", "LR_CONSISTENCY_AUDIT.md", "lr_consistency_summary.csv",
                   "K11A_PPO_FIXEDLR_FINAL_REPORT.md", "K11A_PPO_FIXEDLR_COMPLETION_MANIFEST.json",
                   "configs/config.json", "scripts/fl_train.py", "scripts/fl_core.py",
                   "audit/preflight_audit.json", "audit/HISTORICAL_PPO_REFERENCE_AUDIT.md",
                   "reports/SMOKE_TEST_REPORT.md", "ppo_fixedlr_2/history.jsonl.gz", "ppo_fixedlr_3/history.jsonl.gz",
                   "ppo_fixedlr_2/training_audit.json", "ppo_fixedlr_3/training_audit.json",
                   "data/ppo_window_metrics.csv", "data/update_stability_by_phase.csv",
                   "data/analysis_summary.json", "plots/plots_manifest.json",
                   "plots/fig1_three_lr_core_m100_m200_zoom.png", "plots/fig3_lr_and_update_stability_2x3.png",
                   "plots/fig4_three_ppos_action_heatmaps.png", "plots/fig6_seven_algorithms_first5000_m100_m200_zoom.png"]
    ok, res3, out3, err3 = call_push(
        "3", f"stage3: K11-A-PPO-FixedLR complete 2x6000 fixed-LR PPO training (2e-4/3e-4), exports, LR audit, analyses, figures 1-6 + sources, final report and completion manifest",
        keys, verify_keys)
    if not ok or not (res3 and res3.get("remote_verified")):
        fl.write_json_atomic(fl.FINAL / "finalize_error_stage3.json", {"time": fl.now_bjt(), "ok": False, "stdout": out3, "stderr": err3})
        raise SystemExit(f"Stage3 push/verification failed: {(err3 or out3)[-1500:]}")
    results_commit = res3.get("commit")
    fl.write_json_atomic(fl.FINAL / "final_commit.json",
                         {"time": fl.now_bjt(), "results_commit": results_commit, "remote_verified": True,
                          "stage": "3", "result": res3})
    push_all = fl.read_json(fl.OPS / "push_status.json", {}) or {}
    stages = push_all.get("stages") or {}
    item20 = {"id": 20, "item": "完成实验验收清单", "pass": True, "detail": "all pre-push items passed"}
    item21 = {"id": 21, "item": "GitHub提交推送成功", "pass": bool(res3.get("remote_verified")), "detail": {"results_commit": results_commit}}
    item22 = {"id": 22, "item": "远程commit和关键产物核验成功", "pass": bool(res3.get("remote_verified") and res3.get("tree_match")),
              "detail": {"results_commit": results_commit, "remote_head": res3.get("remote_commit"),
                         "tree_match": res3.get("tree_match"), "checked_files": len(res3.get("checked_files") or [])}}
    acceptance = [x for x in acceptance if x["id"] not in (20, 21, 22)] + [item20, item21, item22]
    acceptance = sorted(acceptance, key=lambda x: x["id"])
    acc_ok = all(x["pass"] is True for x in acceptance)
    fl.write_json_atomic(fl.FINAL / "acceptance_checklist.json",
                         {"time": fl.now_bjt(), "ok": acc_ok, "items_total": len(acceptance),
                          "items_passed": sum(1 for x in acceptance if x["pass"] is True), "items": acceptance})
    manifest["status"] = "complete"; manifest["completed_at"] = fl.now_bjt()
    manifest["git"]["results_commit"] = results_commit
    manifest["acceptance_summary"] = {"items_total": len(acceptance), "items_passed": sum(1 for x in acceptance if x["pass"] is True),
                                      "all_passed": acc_ok}
    fl.write_json_atomic(fl.ROOT / "K11A_PPO_FIXEDLR_COMPLETION_MANIFEST.json", manifest)
    txt = report_p.read_text(encoding="utf-8")
    marker = (f"- 最终结果提交（Stage 3，已验证远程）：`{results_commit}`\n"
              f"- 完成清单：`K11A_PPO_FIXEDLR_COMPLETION_MANIFEST.json`（验收通过 {sum(1 for x in acceptance if x['pass'] is True)}/{len(acceptance)}）\n")
    if "最终结果提交（Stage 3" not in txt:
        lines = txt.splitlines(); insert_at = 1
        for i, ln in enumerate(lines[:12]):
            if ln.startswith("- 生成时间"):
                insert_at = i + 1; break
        lines.insert(insert_at, marker.rstrip("\n"))
        txt = "\n".join(lines) + "\n"
        fl.write_text_atomic(report_p, txt); fl.write_text_atomic(fl.REPORTS / "K11A_PPO_FIXEDLR_FINAL_REPORT.md", txt)
    meta_files = ["K11A_PPO_FIXEDLR_FINAL_REPORT.md", "reports/K11A_PPO_FIXEDLR_FINAL_REPORT.md",
                  "K11A_PPO_FIXEDLR_COMPLETION_MANIFEST.json", "final_status/acceptance_checklist.json",
                  "final_status/final_commit.json"]
    ok2, res3b, out3b, err3b = call_push(
        "3b", f"stage3b: pin verified Stage3 results commit {results_commit[:12]} in K11-A-PPO-FixedLR final report, completion manifest, acceptance checklist and final_status",
        meta_files, verify_keys=["K11A_PPO_FIXEDLR_FINAL_REPORT.md", "reports/K11A_PPO_FIXEDLR_FINAL_REPORT.md",
                                 "K11A_PPO_FIXEDLR_COMPLETION_MANIFEST.json",
                                 "final_status/acceptance_checklist.json", "final_status/final_commit.json"])
    if not ok2 or not (res3b and res3b.get("remote_verified")):
        fl.write_json_atomic(fl.FINAL / "finalize_error_stage3b.json", {"time": fl.now_bjt(), "ok": False, "stdout": out3b, "stderr": err3b})
        raise SystemExit(f"Stage3b push/verification failed: {(err3b or out3b)[-1500:]}")
    metadata_commit = res3b.get("commit")
    final_status = {"ok": bool(acc_ok and res3.get("remote_verified") and res3b.get("remote_verified")),
                    "time": fl.now_bjt(), "experiment": "K11-A-PPO-FixedLR",
                    "results_commit": results_commit, "metadata_commit": metadata_commit,
                    "remote_verified": True, "acceptance_passed": sum(1 for x in acceptance if x["pass"] is True),
                    "acceptance_total": len(acceptance), "acceptance_all_passed": acc_ok,
                    "stages": {"1": (stages.get("1") or {}).get("remote_verified"),
                               "2": {f"ep{e}": (stages.get(f"2_ep{e}") or {}).get("remote_verified") for e in (1000, 2000, 3000, 4000, 5000)},
                               "3": res3.get("remote_verified"), "3b": res3b.get("remote_verified")}}
    fl.write_json_atomic(fl.FINAL / "finalized.json", final_status)
    fl.write_json_atomic(fl.FINAL / "final_commit.json",
                         {"time": fl.now_bjt(), "results_commit": results_commit, "metadata_commit": metadata_commit,
                          "remote_verified": True, "stage3_result": res3, "stage3b_result": res3b})
    ok3, res3c, out3c, err3c = call_push(
        "3c", f"stage3c: publish final_status finalized/final_commit records for verified results commit {results_commit[:12]} (metadata pin {metadata_commit[:12]})",
        ["final_status/finalized.json", "final_status/final_commit.json"],
        verify_keys=["final_status/finalized.json", "final_status/final_commit.json"])
    final_status["stages"]["3c"] = bool(res3c and res3c.get("remote_verified"))
    final_status["final_status_commit"] = res3c.get("commit") if res3c else None
    fl.write_json_atomic(fl.FINAL / "finalized.json", final_status)
    for name, text in (("STOP_OPS", "finalize complete\n"), ("STOP_WATCHDOG", "finalize complete\n"),
                       ("STOP_AUTOPILOT", "finalize complete\n")):
        fl.write_text_atomic(fl.OPS / name, text)
    for pidfile, marker in ((fl.OPS / "ops.pid", "fl_ops.py"), (fl.OPS / "watchdog.pid", "fl_watchdog.py")):
        try:
            pid = int(pidfile.read_text().strip())
            if fl.pid_alive(pid, marker):
                os.kill(pid, signal.SIGTERM)
        except Exception:
            pass
    print(json.dumps({"ok": final_status["ok"], "results_commit": results_commit,
                      "metadata_commit": metadata_commit, "final_status_commit": final_status.get("final_status_commit"),
                      "acceptance": f"{final_status['acceptance_passed']}/{final_status['acceptance_total']}",
                      "final_report": str(report_p)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
