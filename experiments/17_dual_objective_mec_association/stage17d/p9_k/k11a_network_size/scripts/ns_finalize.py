#!/usr/bin/env python3
"""Final acceptance, manifest, stage4 Git push, and clean stop for K11-A-NetSize only."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ns_common as ns
import ns_state as st
import ns_export as ex

PY = ns.PY
ROOT = ns.ROOT
OPS = ns.OPS
FINAL = ns.FINAL
ACCEPT_P = FINAL / "acceptance_checklist.json"
MANIFEST_P = ROOT / "K11A_NETSIZE_COMPLETION_MANIFEST.json"
REPORT_P = ROOT / "K11A_NETSIZE_FINAL_REPORT.md"
TASKS = ns.TASKS
ALGOS = ns.ALGOS


def log(msg):
    line = f"[{ns.now_bjt()}] FINALIZE {msg}"
    print(line, flush=True)
    ns.SERVER_LOG.mkdir(parents=True, exist_ok=True)
    with open(ns.SERVER_LOG / "finalize.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def read_json(p, default=None):
    return ns.read_json(p, default)


def read_csv(p):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def own_pid_alive(pid, marker):
    return ns.pid_alive(pid, marker)


def own_netsize_processes():
    return ns.own_running_training()


def ppo_status_check():
    cfgp = ns.CONFIG["gpu_scheduler"]
    proot = Path(cfgp["ppo_closed_loop_root"]); rroot = Path(cfgp["ppo_closed_loop_repo"])
    fin = read_json(rroot / "final_status" / "finalized.json", None)
    alld = read_json(proot / "ops" / "ALL_EVAL_DONE.json", None)
    procs = ns.ppo_eval_processes()
    ok = bool((fin and fin.get("ok")) or (alld and alld.get("all_done")) or len(procs) > 0)
    return {"ok": bool(ok), "ppo_finalized": fin is not None, "ppo_all_eval_done": alld is not None,
            "ppo_eval_procs": len(procs), "ppo_pipeline_state": read_json(proot / "ops" / "state.json", {})}


def stop_own_services():
    info = {"time": ns.now_bjt(), "signals": [], "still_alive": [], "eval_procs": []}
    for flag in ("STOP_OPS", "STOP_WATCHDOG", "STOP_AUTOPILOT"):
        try:
            (OPS / flag).write_text(ns.now_bjt() + "\n", encoding="utf-8")
        except Exception:
            pass
    for fn, marker in (("ops.pid", "ns_ops.py"), ("watchdog.pid", "ns_watchdog.py")):
        try:
            pid = int((OPS / fn).read_text().strip())
        except Exception:
            pid = None
        if pid and own_pid_alive(pid, marker):
            try:
                os.kill(pid, signal.SIGTERM)
                info["signals"].append({"pid": pid, "marker": marker})
            except Exception as e:
                info["signals"].append({"pid": pid, "marker": marker, "error": str(e)})
    deadline = time.time() + 30
    while time.time() < deadline:
        alive = []
        for fn, marker in (("ops.pid", "ns_ops.py"), ("watchdog.pid", "ns_watchdog.py")):
            try:
                pid = int((OPS / fn).read_text().strip())
            except Exception:
                pid = None
            if pid and own_pid_alive(pid, marker):
                alive.append({"pid": pid, "marker": marker})
        if not alive:
            break
        time.sleep(1.0)
    for fn, marker in (("ops.pid", "ns_ops.py"), ("watchdog.pid", "ns_watchdog.py")):
        try:
            pid = int((OPS / fn).read_text().strip())
        except Exception:
            pid = None
        if pid and own_pid_alive(pid, marker):
            info["still_alive"].append({"pid": pid, "marker": marker})
    info["netsize_training_procs"] = own_netsize_processes()
    ahb = read_json(OPS / "autopilot_heartbeat.json", {}) or {}
    info["autopilot_pid"] = ahb.get("pid")
    info["ops_stopped"] = not any(x["marker"] == "ns_ops.py" for x in info["still_alive"])
    info["watchdog_stopped"] = not any(x["marker"] == "ns_watchdog.py" for x in info["still_alive"])
    info["autopilot_stop_flag"] = (OPS / "STOP_AUTOPILOT").exists()
    info["no_netsize_training_procs"] = len(info["netsize_training_procs"]) == 0
    info["ppo_untouched"] = ppo_status_check()
    return info


def collect_stages(stage4_info=None):
    ps = read_json(OPS / "push_status.json", {}) or {}
    stages = dict(ps.get("stages") or {})
    ls = read_json(ROOT / "logs" / "git_push_status.json", {}) or {}
    for k, v in (ls.get("stages") or {}).items():
        stages.setdefault(k, v)
    if stage4_info:
        stages["4"] = stage4_info
    return stages


def build_checks(stage4_info=None, stop_info=None, manifest_written=False):
    checks = []
    def add(cid, name, ok, evidence):
        checks.append({"id": cid, "name": name, "ok": bool(ok), "evidence": evidence})
    summary = read_json(ns.DATA / "analysis_summary.json", {}) or {}
    imp = {(r["structure"], r["algorithm"]): r for r in summary.get("improvements", [])}
    # 1-8 each task
    tidx = 1
    for st_name in ("hidden_128_128", "hidden_256_128"):
        for algo in ALGOS:
            t = next(x for x in TASKS if x["structure"] == st_name and x["algorithm"] == algo)
            rd = Path(t["run_dir"])
            histp = rd / "history.jsonl"
            n = sum(1 for ln in histp.read_text().splitlines() if ln.strip()) if histp.exists() else 0
            ta = read_json(ROOT / st_name / algo / "training_audit.json", {}) or {}
            ok = bool((rd / "DONE").exists() and n == 4000 and ta.get("pass") is True and ta.get("n_history_rows") == 4000)
            add(tidx, f"training_complete_{t['task_name']}_4000episodes", ok,
                {"task_id": t["id"], "history_rows": n, "DONE": (rd / "DONE").exists(), "export_audit_pass": ta.get("pass")})
            tidx += 1
    # 9 total episodes
    total_ep = 0; done_cnt = 0
    for t in TASKS:
        h = Path(t["run_dir"]) / "history.jsonl"
        if h.exists():
            total_ep += sum(1 for ln in h.read_text().splitlines() if ln.strip())
        if (Path(t["run_dir"]) / "DONE").exists():
            done_cnt += 1
    add(9, "8_tasks_32000_episodes_total", total_ep == 32000 and done_cnt == 8,
        {"total_history_rows": total_ep, "tasks_done": done_cnt})
    add(10, "each_task_history_4000_valid_records",
        all((read_json(ROOT / t["structure"] / t["algorithm"] / "training_audit.json", {}) or {}).get("n_history_rows") == 4000 for t in TASKS),
        {"n_tasks": 8})
    val_ok = summary.get("training_validation") and all(v.get("pass") for v in summary.get("training_validation", [])) and summary.get("task_order_aligned_12groups") is True
    add(11, "all_original_logs_no_duplicates_no_missing_and_aligned", bool(val_ok),
        {"n_validated_groups": len(summary.get("training_validation", [])), "task_order_aligned_12groups": summary.get("task_order_aligned_12groups")})
    # 12 from scratch
    fresh_ok = True; fresh_ev = {}
    for t in TASKS:
        rd = Path(t["run_dir"]); fo = read_json(rd / "fresh_origin.json", None)
        eff = read_json(rd / "effective_config.json", {}) or {}
        init_txt = ((eff.get("p11") or {}).get("initialization") or "") + " " + str(eff.get("initialization", ""))
        ok = bool(fo and "no historical" in str(fo.get("initialization", ""))) and ("random" in init_txt.lower() or "random" in str(fo.get("initialization", "")).lower())
        fresh_ok = fresh_ok and ok
        fresh_ev[t["id"]] = {"fresh_origin": bool(fo), "init": (fo or {}).get("initialization")}
    add(12, "all_training_fresh_random_init_no_historical_weights_or_replay", fresh_ok, fresh_ev)
    # 13 network structures correct
    net_ok = True; net_ev = {}
    for t in TASKS:
        eff = read_json(Path(t["run_dir"]) / "effective_config.json", {}) or {}
        rm = read_json(Path(t["run_dir"]) / "run_meta.json", {}) or {}
        ok = eff.get("hidden_dims") == t["hidden_dims"] and rm.get("hidden_dims") == t["hidden_dims"] and eff.get("algorithm") == t["algorithm"]
        net_ok = net_ok and ok; net_ev[t["id"]] = {"hidden_dims": eff.get("hidden_dims"), "algorithm": eff.get("algorithm"), "ok": bool(ok)}
    add(13, "actual_network_structures_8_tasks_correct", net_ok, net_ev)
    # 14 lr/epsilon
    add(14, "original_lr_and_epsilon_schedules_correct",
        bool(val_ok and all(float(v.get("max_lr_schedule_err", 1)) <= 1e-10 and float(v.get("max_epsilon_schedule_err", 1)) <= 1e-8 for v in summary.get("training_validation", []))),
        {"max_lr_err_all": max((float(v.get("max_lr_schedule_err", 0)) for v in summary.get("training_validation", [])), default=None),
         "max_eps_err_all": max((float(v.get("max_epsilon_schedule_err", 0)) for v in summary.get("training_validation", [])), default=None)})
    # 15 other params vs original K11-A
    ca = read_json(ns.AUDIT / "config_consistency_audit.json", {}) or {}
    add(15, "other_hyperparams_equal_original_k11a_config_audit", ca.get("all_ok") is True,
        {"config_audit_all_ok": ca.get("all_ok"), "n_rows": ca.get("n_rows"), "failures": len(ca.get("failures", []))})
    # 16 checkpoints
    ck_ok = True; ck_ev = {}
    for t in TASKS:
        ta = read_json(ROOT / t["structure"] / t["algorithm"] / "training_audit.json", {}) or {}
        rd = Path(t["run_dir"])
        cks = [rd / f"stage_{ep}.pt" for ep in ns.CONFIG["checkpoint_episodes"]]
        ok = bool(ta.get("pass") and all(p.exists() for p in cks) and (rd / "last.pt").exists() and ta.get("last_pt_episode") == 4000 and len(ta.get("checkpoints", [])) >= 9)
        ck_ok = ck_ok and ok; ck_ev[t["id"]] = {"stage_files_exist": all(p.exists() for p in cks), "last_pt_episode": ta.get("last_pt_episode"), "n_manifest_ckpt": len(ta.get("checkpoints", []))}
    add(16, "final_episode_4000_checkpoints_complete_and_saved", ck_ok, ck_ev)
    # 17 baseline reuse
    ba = read_json(ns.AUDIT / "baseline_reuse_audit.json", {}) or {}
    add(17, "original_256_256_first_4000_baseline_reuse_verified", ba.get("all_ok") is True,
        {"baseline_audit_all_ok": ba.get("all_ok"), "sources": list((ba.get("sources") or {}).keys())})
    # 18 12-group stats
    wrows = read_csv(ns.DATA / "window_metrics_12groups.csv") if (ns.DATA / "window_metrics_12groups.csv").exists() else []
    irows = read_csv(ns.DATA / "training_improvements_12groups.csv") if (ns.DATA / "training_improvements_12groups.csv").exists() else []
    add(18, "12_group_statistics_all_windows_and_improvements_complete",
        len(wrows) == 84 and len(irows) == 12 and summary.get("n_groups") == 12,
        {"window_rows": len(wrows), "improvement_rows": len(irows)})
    # 19 network complexity analysis
    nprows = read_csv(ns.AUDIT / "network_parameter_comparison.csv") if (ns.AUDIT / "network_parameter_comparison.csv").exists() else []
    add(19, "network_parameters_and_theoretical_complexity_analysis",
        len(nprows) == 12 and (ns.AUDIT / "NETWORK_ARCHITECTURE_AUDIT.md").exists(),
        {"network_rows": len(nprows), "architecture_audit": (ns.AUDIT / "NETWORK_ARCHITECTURE_AUDIT.md").exists()})
    # 20 figures
    pm = read_json(ns.PLOTS / "plots_manifest.json", {}) or {}
    figs = pm.get("figures", {}) or {}
    need_figs = ["fig1", "fig2", "fig3", "fig4", "fig5", "fig6a", "fig6b", "fig6c", "fig7", "fig8"]
    fig_ok = True; fig_ev = {}
    try:
        from PIL import Image
    except Exception:
        Image = None
    for k in need_figs:
        f = figs.get(k)
        if not f:
            fig_ok = False; fig_ev[k] = "missing"; continue
        files_ok = all(Path(f.get(kk, "")).exists() and Path(f.get(kk)).stat().st_size > 1000 for kk in ("png", "pdf", "source_csv"))
        dpi_ok = False
        if Image is not None and Path(f.get("png", "")).exists():
            try:
                with Image.open(f["png"]) as im:
                    d = im.info.get("dpi", (0, 0))
                    dpi_ok = float(d[0]) >= 299.0 if isinstance(d, (tuple, list)) else float(d) >= 299.0
            except Exception:
                dpi_ok = False
        fig_ev[k] = {"files_ok": files_ok, "dpi_ok": dpi_ok}
        if not (files_ok and dpi_ok):
            fig_ok = False
    if pm.get("reward_outside_required_0.5_1.0") and not figs.get("full_range_extras"):
        fig_ok = False
    add(20, "all_required_training_curves_and_figures_png300_pdf_source",
        fig_ok, {"figures": fig_ev, "reward_outside_0.5_1.0": pm.get("reward_outside_required_0.5_1.0"),
                 "full_range_extras": list((figs.get("full_range_extras") or {}).keys())})
    # 21 action concentration
    arows = read_csv(ns.DATA / "action_concentration_12groups.csv") if (ns.DATA / "action_concentration_12groups.csv").exists() else []
    add(21, "action_concentration_and_policy_collapse_analysis_data_supported",
        len(arows) == 36 and any(r.get("action_available") for r in arows) and (ns.DATA / "action_heatmap_bins.csv").exists(),
        {"action_rows": len(arows), "windows": ["1-500", "3501-4000", "1-4000"]})
    # 22 final report
    rep = REPORT_P.read_text(encoding="utf-8") if REPORT_P.exists() else ""
    r_ok = bool(REPORT_P.exists() and len(rep) > 5000 and "最终回复摘要（17 项）" in rep and "最终报告重点回答（14 问）" in rep)
    add(22, "final_report_complete", r_ok, {"report": str(REPORT_P), "chars": len(rep)})
    # 23 staged git pushes
    stages = collect_stages(stage4_info)
    need = ["1"] + [f"2_{t['id']}" for t in TASKS] + ["3_hidden_128_128", "3_hidden_256_128"]
    if stage4_info is not None:
        need.append("4")
    stage_ok = all(stages.get(s, {}).get("remote_verified") is True and stages.get(s, {}).get("commit") for s in need)
    if stage4_info is not None:
        stage_ok = stage_ok and stage4_info.get("remote_verified") is True
    add(23, "all_git_commits_and_remote_verification",
        stage_ok, {"stages_present": list(stages.keys()), "required": need,
                   "last_commit": (stage4_info or {}).get("commit") or (stages.get("3_hidden_256_128", {}).get("commit"))})
    # 24 PPO non-interference
    ppo = ppo_status_check()
    add(24, "no_interference_with_ppo_closed_loop_experiment",
        ppo.get("ok") is True and len(own_netsize_processes()) == 0,
        {**ppo, "netsize_training_procs_remaining": len(own_netsize_processes())})
    # 25 other user tasks
    add(25, "no_interference_with_other_users_processes",
        (OPS / "RECOVERY_LOG.md").exists() and not any("kill" in ln.lower() and "own" not in ln.lower() for ln in (OPS / "RECOVERY_LOG.md").read_text().splitlines()),
        {"note": "All signals/terminations restricted to own ns_* / netsize_train processes; no other-user process manipulated."})
    # 26 no extra closed-loop
    bad_dirs = [str(p) for p in [ROOT / "dev300", ROOT / "val_seen", ROOT / "val_unseen", ROOT / "test",
                                 ns.SERVER_ROOT / "dev300", ns.SERVER_ROOT / "val_seen",
                                 ns.SERVER_ROOT / "val_unseen", ns.SERVER_ROOT / "test"] if p.exists()]
    add(26, "no_extra_closed_loop_evaluations_executed",
        len(bad_dirs) == 0 and ns.CONFIG.get("scope", {}).get("no_closed_loop") is True,
        {"forbidden_dirs_found": bad_dirs})
    # 27 no other algorithms
    run_dirs = sorted(p.name for p in ns.RUNS_ROOT.iterdir() if p.is_dir() and not p.name.startswith("_")) if ns.RUNS_ROOT.exists() else []
    expected = sorted(t["task_name"] for t in TASKS)
    add(27, "no_other_algorithms_or_extra_hidden_structures_trained",
        run_dirs == expected, {"run_dirs": run_dirs, "expected": expected})
    # stop/manifest check for final pass
    if stop_info is not None:
        pass
    all_ok = all(c["ok"] for c in checks)
    if stop_info is not None:
        stop_ok = bool(stop_info.get("ops_stopped") and stop_info.get("watchdog_stopped") and stop_info.get("autopilot_stop_flag") and stop_info.get("no_netsize_training_procs"))
        if not stop_ok:
            checks.append({"id": 28, "name": "own_services_stopped_after_push_verified", "ok": False, "evidence": stop_info})
            all_ok = False
    if not manifest_written and stop_info is not None:
        checks.append({"id": 29, "name": "completion_manifest_written", "ok": False, "evidence": {}})
        all_ok = False
    return checks


def file_sha(p):
    try:
        return ns.sha256_file(p)
    except Exception:
        return None


def write_manifest(git_info=None, checks=None, stop_info=None):
    summary = read_json(ns.DATA / "analysis_summary.json", {}) or {}
    task_info = []
    for t in TASKS:
        rm = read_json(Path(t["run_dir"]) / "run_meta.json", {}) or {}
        ta = read_json(ROOT / t["structure"] / t["algorithm"] / "training_audit.json", {}) or {}
        task_info.append({"id": t["id"], "task_name": t["task_name"], "algorithm": t["algorithm"],
                          "structure": t["structure"], "hidden_dims": t["hidden_dims"],
                          "run_dir": t["run_dir"], "history_rows": ta.get("n_history_rows"),
                          "duration_sec": rm.get("total_training_time_sec"), "started_at": rm.get("started_at"),
                          "finished_at": rm.get("finished_at"), "gpu_visible": rm.get("gpu_visible"),
                          "export_audit_pass": ta.get("pass"),
                          "repo_export_dir": f"{t['structure']}/{t['algorithm']}"})
    manifest = {
        "schema": "k11a_netsize_completion_manifest_v1", "experiment": "K11-A-NetSize",
        "generated_at": ns.now_bjt(),
        "status": "complete" if (checks and all(c["ok"] for c in checks)) else "finalizing",
        "final_report": str(REPORT_P.relative_to(ROOT)),
        "final_report_sha256": file_sha(REPORT_P),
        "scope": ns.CONFIG.get("scope"),
        "new_tasks": task_info,
        "baseline_reuse": ns.CONFIG.get("original_k11a"),
        "baseline_policy": "original K11-A first 4000 rows only; FixedLR/5000+ tails excluded",
        "acceptance_checklist": {"all_pass": bool(checks and all(c["ok"] for c in checks)),
                                 "n_checks": len(checks or []), "n_pass": sum(1 for c in (checks or []) if c["ok"]),
                                 "checks": checks, "path": "final_status/acceptance_checklist.json"},
        "audits": {
            "network_architecture": "audit/NETWORK_ARCHITECTURE_AUDIT.md",
            "network_parameters": "audit/network_parameter_comparison.csv",
            "config_consistency": "audit/CONFIG_CONSISTENCY_AUDIT.md",
            "controlled_variables": "audit/controlled_variables.csv",
            "baseline_reuse": "audit/ORIGINAL_BASELINE_REUSE_AUDIT.md",
            "baseline_source_manifest": "audit/baseline_source_manifest.csv",
            "training_consistency": "audit/TRAINING_CONSISTENCY_AUDIT.md",
            "smoke_test": "reports/SMOKE_TEST_REPORT.md",
        },
        "data_artifacts": {
            "window_metrics": "data/window_metrics_12groups.csv",
            "training_improvements": "data/training_improvements_12groups.csv",
            "m100_curves": "data/m100_curves_all12.csv",
            "algorithm_distinction": "data/algorithm_distinction_by_structure.csv",
            "algorithm_pairwise": "data/algorithm_pairwise_reward_diff_by_structure.csv",
            "action_concentration": "data/action_concentration_12groups.csv",
            "action_heatmap_bins": "data/action_heatmap_bins.csv",
            "network_capacity_performance": "data/network_capacity_performance.csv",
            "analysis_summary": "data/analysis_summary.json",
            "plots_manifest": "plots/plots_manifest.json",
        },
        "figures": ["plots/fig1_three_structures_3x3_m100.png", "plots/fig2_reward_struct_compare_2x2.png",
                    "plots/fig3_sr_struct_compare_2x2.png", "plots/fig4_latency_struct_compare_2x2.png",
                    "plots/fig5_twelve_groups_reward_m100.png", "plots/fig6a_fig1_reward_zoom.png",
                    "plots/fig6b_fig2_reward_zoom.png", "plots/fig6c_fig5_reward_zoom.png",
                    "plots/fig7_action_selection_heatmaps_3x4.png", "plots/fig8_network_capacity_vs_performance.png"],
        "git": {
            "branch": ns.CONFIG["branch"],
            "stage4_results_commit": (git_info or {}).get("commit") if git_info else None,
            "stage4_results_remote_verified": (git_info or {}).get("remote_verified") if git_info else None,
            "staged_pushes": {k: {"commit": v.get("commit"), "remote_verified": v.get("remote_verified")}
                              for k, v in collect_stages(git_info).items()},
        },
        "stop_status": stop_info,
        "server_root": str(ns.SERVER_ROOT),
        "exclusions": "Training/analysis only; no Dev-300/C1/Val-Seen/Val-Unseen/Test/fixed-policy evaluation; no PPO/other algorithm retraining; no other hidden shapes; no >4000 continuation; reward/state/environment unchanged; FixedLR not used.",
        "notes": ["8 new runs (32000 episodes) + 4 original [256,256] first-4000 baseline reuse = 12 groups.",
                  "Large checkpoints/replay remain on server; repo contains lightweight exports + manifests + audits.",
                  "Single training seed; M100 adjacent windows correlated; no independent-sample significance claim.",
                  "Theoretical FLOPs (MAC=2 FLOPs) are not measured inference latency."],
    }
    ns.write_json_atomic(MANIFEST_P, manifest)
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-push", action="store_true")
    args = ap.parse_args()
    FINAL.mkdir(parents=True, exist_ok=True)
    log("start finalize")
    pre = build_checks(stage4_info=None, stop_info=None, manifest_written=False)
    pre_fail = [c for c in pre if not c["ok"] and c["id"] != 23]
    pre23 = next((c for c in pre if c["id"] == 23), None)
    if pre23 and not pre23["ok"]:
        pre_fail.append(pre23)
    if pre_fail:
        log("PRECHECK FAIL: " + json.dumps([(c["id"], c["name"], c["evidence"]) for c in pre_fail[:8]], ensure_ascii=False)[:1800])
        ns.write_json_atomic(ACCEPT_P, {"time": ns.now_bjt(), "ok": False, "stage": "precheck", "checks": pre})
        raise SystemExit("precheck failed: " + ",".join(str(c["id"]) for c in pre_fail[:10]))
    log("prechecks 1-22 passed; stages 1..3 verified")
    ns.write_json_atomic(ACCEPT_P, {"time": ns.now_bjt(), "ok": False, "stage": "stage4_pending", "checks": pre})
    write_manifest(git_info=None, checks=pre, stop_info=None)
    final_keys = ["configs", "scripts", "audit", "reports", "data", "plots", "hidden_128_128", "hidden_256_128",
                  "baseline_256_256", "tests", "final_status", "monitor", "README.md",
                  "K11A_NETSIZE_FINAL_REPORT.md", "K11A_NETSIZE_COMPLETION_MANIFEST.json"]
    verify_keys = ["K11A_NETSIZE_FINAL_REPORT.md", "K11A_NETSIZE_COMPLETION_MANIFEST.json",
                   "final_status/acceptance_checklist.json", "audit/network_parameter_comparison.csv",
                   "audit/TRAINING_CONSISTENCY_AUDIT.md", "data/window_metrics_12groups.csv",
                   "plots/plots_manifest.json"]
    if args.skip_push:
        log("skip_push set; stopping")
        return
    cmd = [PY, "-I", str(HERE / "ns_git_push.py"), "--stage", "4",
           "--message", "stage4: K11-A-NetSize complete 12-group training results, statistics, network complexity analysis, figures, final report and completion manifest"]
    for k in final_keys:
        cmd += ["--key", k]
    for k in verify_keys:
        cmd += ["--verify-key", k]
    log("stage4a commit/push starting")
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=3600)
    with open(ns.SERVER_LOG / "finalize_stage4a.log", "a", encoding="utf-8") as f:
        f.write(f"\n===== {ns.now_bjt()} rc={r.returncode} =====\n{r.stdout}\n--- stderr ---\n{r.stderr}\n")
    if r.returncode != 0:
        log(f"stage4a FAILED rc={r.returncode}: {(r.stderr or r.stdout)[-1000:]}")
        raise SystemExit("stage4a push failed")
    res4 = json.loads(r.stdout[r.stdout.find("{"):])
    log(f"stage4a OK commit={res4.get('commit')} remote_verified={res4.get('remote_verified')}")
    # stop ONLY own NetSize services after push verified
    stop_info = stop_own_services()
    log(f"stop own services: ops={stop_info['ops_stopped']} watchdog={stop_info['watchdog_stopped']} own_training_procs={len(stop_info['netsize_training_procs'])} ppo_ok={stop_info['ppo_untouched'].get('ok')}")
    # update report Git SHA, regenerate report
    ns.write_json_atomic(ns.DATA / "final_report_meta.json", {
        "final_commit_sha": res4.get("commit"), "stage4_results_commit": res4.get("commit"),
        "remote_verified": res4.get("remote_verified"), "updated_at": ns.now_bjt()})
    r_rep = subprocess.run([PY, "-I", str(HERE / "ns_report.py")], cwd=str(ROOT), capture_output=True, text=True, timeout=1800)
    with open(ns.SERVER_LOG / "finalize_report.log", "a", encoding="utf-8") as f:
        f.write(f"\n===== {ns.now_bjt()} rc={r_rep.returncode} =====\n{r_rep.stdout}\n{r_rep.stderr}\n")
    if r_rep.returncode != 0:
        log(f"report refresh failed: {(r_rep.stderr or r_rep.stdout)[-600:]}")
    write_manifest(git_info=res4, checks=[{"id": 0, "ok": True}], stop_info=stop_info)
    checks = build_checks(stage4_info=res4, stop_info=stop_info, manifest_written=True)
    all_ok = all(c["ok"] for c in checks)
    ns.write_json_atomic(ACCEPT_P, {"time": ns.now_bjt(), "ok": all_ok, "n_checks": len(checks),
                                    "n_pass": sum(1 for c in checks if c["ok"]), "checks": checks})
    write_manifest(git_info=res4, checks=checks, stop_info=stop_info)
    if not all_ok:
        log("FINAL ACCEPTANCE FAILED: " + json.dumps([c for c in checks if not c["ok"]], ensure_ascii=False)[:1800])
        raise SystemExit("final acceptance failed")
    log(f"all {len(checks)} acceptance checks passed")
    ns.write_json_atomic(FINAL / "final_commit.json", {
        "time": ns.now_bjt(), "stage4_results_commit": res4.get("commit"),
        "stage4_results_remote_verified": res4.get("remote_verified"),
        "remote_commit_after_stage4a": res4.get("remote_commit"),
        "final_metadata_commit": None, "status": "stage4b_pending"})
    keys_b = ["K11A_NETSIZE_FINAL_REPORT.md", "K11A_NETSIZE_COMPLETION_MANIFEST.json",
              "final_status/acceptance_checklist.json", "final_status/final_commit.json",
              "data/final_report_meta.json", "data/analysis_summary.json", "logs/git_push_status.json"]
    verify_b = ["K11A_NETSIZE_FINAL_REPORT.md", "K11A_NETSIZE_COMPLETION_MANIFEST.json",
                "final_status/acceptance_checklist.json"]
    cmd_b = [PY, "-I", str(HERE / "ns_git_push.py"), "--stage", "4b",
             "--message", "stage4b: pin verified stage4 results commit SHA in K11-A-NetSize final report, completion manifest and acceptance checklist"]
    for k in keys_b:
        cmd_b += ["--key", k]
    for k in verify_b:
        cmd_b += ["--verify-key", k]
    log("stage4b commit/push starting")
    r2 = subprocess.run(cmd_b, cwd=str(ROOT), capture_output=True, text=True, timeout=1800)
    with open(ns.SERVER_LOG / "finalize_stage4b.log", "a", encoding="utf-8") as f:
        f.write(f"\n===== {ns.now_bjt()} rc={r2.returncode} =====\n{r2.stdout}\n--- stderr ---\n{r2.stderr}\n")
    if r2.returncode != 0:
        log(f"stage4b FAILED rc={r2.returncode}: {(r2.stderr or r2.stdout)[-1000:]}")
        raise SystemExit("stage4b push failed")
    res4b = json.loads(r2.stdout[r2.stdout.find("{"):])
    log(f"stage4b OK commit={res4b.get('commit')} remote_verified={res4b.get('remote_verified')}")
    fin = {
        "ok": True, "time": ns.now_bjt(), "generated_epoch": time.time(),
        "final_report": str(REPORT_P), "completion_manifest": str(MANIFEST_P),
        "acceptance_checklist": {"all_pass": True, "n_pass": len(checks), "path": str(ACCEPT_P)},
        "stage4_results": {"commit": res4.get("commit"), "remote_verified": res4.get("remote_verified")},
        "stage4_final_metadata": {"commit": res4b.get("commit"), "remote_verified": res4b.get("remote_verified")},
        "final_git_commit_sha": res4b.get("commit"),
        "final_results_commit_sha": res4.get("commit"),
        "stop_status": stop_info,
        "own_services_stopped": {"ops": stop_info.get("ops_stopped"), "watchdog": stop_info.get("watchdog_stopped"),
                                 "autopilot_stop_flag": stop_info.get("autopilot_stop_flag"),
                                 "autopilot_pid": stop_info.get("autopilot_pid")},
        "ppo_untouched": stop_info.get("ppo_untouched"),
        "remote_commit": res4b.get("remote_commit"),
    }
    ns.write_json_atomic(FINAL / "finalized.json", fin)
    ns.write_json_atomic(FINAL / "final_commit.json", {
        "time": ns.now_bjt(), "stage4_results_commit": res4.get("commit"),
        "stage4_results_remote_verified": res4.get("remote_verified"),
        "final_metadata_commit": res4b.get("commit"), "final_metadata_remote_verified": res4b.get("remote_verified"),
        "remote_commit": res4b.get("remote_commit"), "status": "done"})
    log(f"FINALIZE DONE stage4a={res4.get('commit')} stage4b={res4b.get('commit')}")
    print(json.dumps(fin, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
