#!/usr/bin/env python3
"""Training-only final acceptance, GitHub stage-6 push and own scheduler cleanup.

User instruction 2026-12-25: only training is required; Dev-300 C1 and
Val-Seen 2498 closed-loop validation are intentionally skipped. This finalizer
verifies training completeness and training artifacts only.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import imp_common as ic
import imp_git_push as gp

ROOT = ic.ROOT
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
PLOTS = ROOT / "plots"
FS = ROOT / "final_status"
FS.mkdir(parents=True, exist_ok=True)
OPS = ic.SERVER_ROOT / "ops"
LOGS = ic.SERVER_LOG


def read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return default


def read_csv(p):
    try:
        with open(p, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except Exception:
        return []


def count_jsonl(p):
    try:
        with open(p, encoding="utf-8") as f:
            return sum(1 for ln in f if ln.strip())
    except Exception:
        return 0


def check(name, ok, detail):
    return {"check": name, "ok": bool(ok), "detail": detail}


def _proc_is_our_script(pid, script_name):
    try:
        p = Path("/proc") / str(int(pid))
        if not p.exists() or (p / "cmdline").stat().st_uid != os.getuid():
            return False
        raw = (p / "cmdline").read_bytes().decode("utf-8", "replace").replace("\x00", " ")
        if script_name not in raw:
            return False
        if "k11a_ppo_improvement" in raw:
            return True
        try:
            cwd = os.readlink(str(p / "cwd"))
            return "k11a_ppo_improvement" in cwd
        except Exception:
            return False
    except Exception:
        return False


def _own_script_pids(script_name):
    out = []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit() or int(p.name) == os.getpid():
            continue
        if _proc_is_our_script(int(p.name), script_name):
            out.append(int(p.name))
    return out


def residual_own_training_processes():
    out = []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            if p.stat().st_uid != os.getuid() or int(p.name) == os.getpid():
                continue
            raw = (p / "cmdline").read_bytes().decode("utf-8", "replace").replace("\x00", " ")
            if not raw:
                continue
            for m in ("imp_train.py", "imp_dev300_screen.py", "imp_eval_worker.py", "imp_ops.py", "imp_watchdog.py"):
                if _proc_is_our_script(int(p.name), m):
                    out.append({"pid": int(p.name), "cmd": raw[:300], "script": m})
                    break
        except Exception:
            continue
    return out


def run_checks():
    checks = []
    # 1) server training
    for v in ("A", "B", "C"):
        hd = ic.SERVER_ROOT / "runs" / v
        done = (hd / "DONE").exists()
        nl = count_jsonl(hd / "history.jsonl")
        ts = read_json(hd / "training_state.json", {}) or {}
        ss = read_json(hd / "training_summary.json", {}) or {}
        ck = hd / "stage_6000.pt"
        checks.append(check(f"train_{v}_DONE", done, str(hd / "DONE")))
        checks.append(check(f"train_{v}_6000_episodes", nl == 6000, f"history lines={nl}"))
        checks.append(check(f"train_{v}_final_episode_6000",
                            ts.get("final_episode") == 6000 or ss.get("final_episode") == 6000,
                            f"training_state={ts.get('final_episode')} summary={ss.get('final_episode')}"))
        checks.append(check(f"train_{v}_stage6000_checkpoint", ck.exists() and ck.stat().st_size > 0,
                            f"{ck} bytes={ck.stat().st_size if ck.exists() else 0}"))
        checks.append(check(f"train_{v}_no_numeric_failure", not (hd / "NUMERIC_FAILURE.json").exists(),
                            f"NUMERIC_FAILURE exists={(hd / 'NUMERIC_FAILURE.json').exists()}"))
    checks.append(check("ops_ALL_TRAINING_DONE", (OPS / "ALL_TRAINING_DONE.json").exists(),
                        str(OPS / "ALL_TRAINING_DONE.json")))
    # 2) closed-loop intentionally skipped / not fabricated
    cl_hits = []
    for rel in ("data/val_seen_all_metrics.csv", "data/val_seen_task_rows.csv.gz", "data/dev300_all_candidates.csv",
                "data/dev300_selected_checkpoints.csv", "data/bootstrap_paired_vs_baseline.csv",
                "data/mechanism_diagnostics.json", "data/analysis_summary.json"):
        if (ROOT / rel).exists():
            cl_hits.append(rel)
    checks.append(check("closed_loop_artifacts_absent_by_instruction", not cl_hits, f"present={cl_hits}"))
    vhits = []
    for v in ("A", "B", "C"):
        for split in ("dev300", "val_seen"):
            if (ic.SERVER_ROOT / split / v / "DONE").exists():
                vhits.append(f"{split}/{v}/DONE")
            if (ic.SERVER_ROOT / split / v / "journal.jsonl").exists() and count_jsonl(ic.SERVER_ROOT / split / v / "journal.jsonl") > 0:
                vhits.append(f"{split}/{v}/journal.jsonl")
    checks.append(check("no_dev300_or_val_seen_eval_started", not vhits, f"hits={vhits}"))
    # 3) required training data
    req = ["training_full_summary.json", "training_full_stats.csv", "training_m100_curves.csv",
           "training_m10_curves.csv", "ppo_updates_a.jsonl.gz", "ppo_updates_b.jsonl.gz",
           "ppo_updates_c.jsonl.gz", "training_only_reports_summary.json",
           "training_only_report_done.json", "baseline_config_audit.json", "controlled_variables.csv"]
    miss = [f for f in req if not (DATA / f).exists() or (DATA / f).stat().st_size == 0]
    checks.append(check("repo_required_training_data_files", not miss, f"missing={miss}"))
    # 4) per-variant repo exports / checkpoints manifest
    for v in ("A", "B", "C"):
        pd = ROOT / f"ppo_{v.lower()}"
        man = read_csv(pd / "checkpoints_manifest.csv")
        has6000 = any(r.get("checkpoint") == "stage_6000.pt" and r.get("sha256") for r in man)
        checks.append(check(f"ppo_{v.lower()}_manifest_stage6000",
                            has6000 and (pd / "training_summary.json").exists() and (pd / "effective_config.json").exists(),
                            f"manifest rows={len(man)} stage6000={has6000} summary={(pd/'training_summary.json').exists()}"))
    # 5) plots (training-only 3 figures)
    man_p = read_json(PLOTS / "plots_manifest.json", {}) or {}
    figs = man_p.get("figures") or []
    checks.append(check("plots_training_only_manifest_mode", man_p.get("mode") == "training_only" and len(figs) == 3,
                        f"mode={man_p.get('mode')} n_figs={len(figs)}"))
    expected = ["fig1_four_ppo_training_curves", "fig2_four_ppo_grouped_training_curves", "fig6_method_specific_diagnostics"]
    pd_ok = True; pdet = []
    for stem in expected:
        png = PLOTS / f"{stem}.png"; pdf = PLOTS / f"{stem}.pdf"
        src = PLOTS / "source" / f"{stem}_source.csv"
        ok = png.exists() and pdf.exists() and src.exists() and png.stat().st_size > 1000
        pd_ok &= ok
        pdet.append({"stem": stem, "png": png.exists(), "pdf": pdf.exists(), "source": src.exists(), "ok": ok})
    checks.append(check("plots_3_training_figures_png_pdf_source", pd_ok, json.dumps(pdet, ensure_ascii=False)))
    checks.append(check("plots_script_exists", (HERE / "imp_plot.py").exists(), str(HERE / "imp_plot.py")))
    # 6) reports
    req_r = ["K11A_PPO_ABC_FINAL_REPORT.md", "reports/TRAINING_COMPLETE_REPORT.md",
             "reports/PPO_BASELINE_CONFIGURATION_AUDIT.md", "reports/IMPLEMENTATION_AND_CONTROL_AUDIT.md",
             "reports/SMOKE_AND_UNIT_TEST_REPORT.md", "reports/UNIT_TEST_OUTPUT.txt"]
    miss_r = [r for r in req_r if not (ROOT / r).exists() or (ROOT / r).stat().st_size == 0]
    checks.append(check("reports_required_training", not miss_r, f"missing={miss_r}"))
    frep = (ROOT / "K11A_PPO_ABC_FINAL_REPORT.md").read_text(encoding="utf-8") if (ROOT / "K11A_PPO_ABC_FINAL_REPORT.md").exists() else ""
    checks.append(check("final_report_scope_statement",
                        ("不开展 Dev-300" in frep and "Val-Seen" in frep and "训练" in frep),
                        "final report states training-only scope and skipped closed-loop validation"))
    ut = (REPORTS / "UNIT_TEST_OUTPUT.txt").read_text(encoding="utf-8", errors="replace") if (REPORTS / "UNIT_TEST_OUTPUT.txt").exists() else ""
    checks.append(check("unit_tests_7_passed", "7 passed" in ut, "UNIT_TEST_OUTPUT contains 7 passed"))
    # 7) scope/prohibited checks
    forbidden_hits = []
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        s = str(p).lower()
        if "val_unseen" in s or "val-unseen" in s or "swga" in s:
            forbidden_hits.append(str(p.relative_to(ROOT)))
    checks.append(check("no_val_unseen_or_swga_paths", not forbidden_hits, f"hits={forbidden_hits[:10]}"))
    big_bin = [str(p.relative_to(ROOT)) for p in ROOT.rglob("*") if p.is_file() and p.suffix in (".pt", ".pth", ".ckpt")]
    checks.append(check("no_checkpoint_binaries_in_repo_dir", not big_bin, f"hits={big_bin[:10]}"))
    rel_hist = "experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_diagnostic"
    r = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", rel_hist], cwd=str(ic.REPO),
                       capture_output=True, text=True, timeout=60)
    checks.append(check("historical_diagnostic_tracked_files_untouched", r.returncode == 0 and not r.stdout.strip(),
                        f"git tracked status output={r.stdout.strip()[:300]}"))
    r = subprocess.run(["git", "ls-files", str(ic.ROOT.relative_to(ic.REPO))], cwd=str(ic.REPO),
                       capture_output=True, text=True, timeout=60)
    tracked = [x for x in r.stdout.splitlines() if x.strip()]
    tracked_big = []
    if tracked:
        for x in tracked:
            try:
                if x.endswith((".pt", ".pth", ".ckpt")) or Path(ic.REPO / x).stat().st_size > 45 * 1024 * 1024:
                    tracked_big.append(x)
            except Exception:
                pass
    checks.append(check("tracked_no_heavy_binaries", not tracked_big, f"hits={tracked_big[:10]}"))
    return checks


def write_final_status(checks, elapsed, push_info=None):
    all_ok = all(c["ok"] for c in checks)
    trs = read_json(DATA / "training_only_reports_summary.json", {}) or {}
    runtime = {
        "schema": "k11a_ppo_improvement_training_only_final_status_v1", "generated_at": ic.now_bjt(),
        "scope": "training_only: A/B/C 6000-episode training complete; Dev-300 C1 and Val-Seen 2498 closed-loop validation skipped per user instruction 2026-12-25",
        "all_checks_passed": all_ok, "n_checks": len(checks),
        "n_failed": sum(1 for c in checks if not c["ok"]),
        "total_runtime_sec": elapsed, "total_runtime_hours": elapsed / 3600.0,
        "checks": checks, "push": push_info or {}, "training_summary": trs,
    }
    ic.write_json_atomic(FS / "acceptance_checklist.json", {
        "generated_at": ic.now_bjt(), "scope": runtime["scope"], "all_passed": all_ok, "checks": checks})
    ic.write_json_atomic(FS / "final_status.json", runtime)
    ic.write_json_atomic(FS / "completion_manifest.json", {
        "schema": "k11a_ppo_improvement_training_only_completion_manifest_v1",
        "generated_at": ic.now_bjt(), "scope": runtime["scope"], "experiment_root": str(ic.ROOT),
        "training": {v: {"server_dir": str(ic.SERVER_ROOT / "runs" / v),
                         "history": str(ic.SERVER_ROOT / "runs" / v / "history.jsonl"),
                         "checkpoints": [str(p) for p in sorted((ic.SERVER_ROOT / "runs" / v).glob("stage_*.pt"))]}
                     for v in ("A", "B", "C")},
        "training_data": {"summary": str(DATA / "training_full_summary.json"),
                          "stats": str(DATA / "training_full_stats.csv"),
                          "m100_curves": str(DATA / "training_m100_curves.csv"),
                          "m10_curves": str(DATA / "training_m10_curves.csv")},
        "plots_manifest": str(PLOTS / "plots_manifest.json"),
        "final_report": str(ROOT / "K11A_PPO_ABC_FINAL_REPORT.md"),
        "closed_loop_validation": "skipped per user instruction 2026-12-25 (no Dev-300 C1 / Val-Seen 2498; no PPO-SEML Val-Seen; no Val-Unseen)",
        "all_checks_passed": all_ok,
    })
    L = ["# K11-A PPO 改进实验最终状态（Training-Only）", "", f"- 生成时间：{ic.now_bjt()}",
         f"- 累计运行时间：{elapsed/3600.0:.3f} h ({elapsed:.0f} s)",
         "- **范围**：按用户 2026-12-25 指令，仅完成训练；Dev-300 C1 筛选与 Val-Seen 2498 闭环验证已跳过；不包含任何闭环性能声称。",
         f"- 验收检查：{sum(1 for c in checks if c['ok'])}/{len(checks)} 通过；all_passed={all_ok}", "",
         "## 验收清单", ""]
    for c in checks:
        L.append(f"- [{'x' if c['ok'] else ' '}] {c['check']}: {c['detail']}")
    if push_info:
        L += ["", "## GitHub 推送核验", "", "```json", json.dumps(push_info, ensure_ascii=False, indent=2)[:4000], "```"]
    groups = (trs.get("groups") or {})
    if groups:
        L += ["", "## 训练窗口摘要（last50 / last10）", "",
              "| variant | n_episodes | last50 Reward | last50 SR | last50 L_succ(ms) | last50 SLE/SWSE | last10 Reward | last10 SR |",
              "|---|---|---|---|---|---|---|---|"]
        for k, g in groups.items():
            w50 = g.get("last50") or {}; w10 = g.get("last10") or {}
            L.append(f"| {k} | {g.get('n_episodes')} | {w50.get('avg_reward')} | {w50.get('sr')} | "
                     f"{w50.get('success_single_step_latency_ms')} | {w50.get('sle_swse')} | "
                     f"{w10.get('avg_reward')} | {w10.get('sr')} |")
    ic.write_text_atomic(FS / "FINAL_STATUS.md", "\n".join(L) + "\n")
    return runtime


def stop_own_schedulers():
    try:
        (OPS / "STOP_WATCHDOG").write_text(ic.now_bjt() + "\n")
        (OPS / "STOP_OPS").write_text(ic.now_bjt() + "\n")
    except Exception:
        pass
    stopped = []
    targets = [("imp_ops.py", OPS / "ops.pid"), ("imp_watchdog.py", OPS / "watchdog.pid")]
    for wait in (0, 5, 10):
        if wait:
            time.sleep(wait)
        alive_any = False
        for name, pidfile in targets:
            pids = set(_own_script_pids(name))
            try:
                if pidfile.exists():
                    pid = int(pidfile.read_text().strip())
                    if _proc_is_our_script(pid, name):
                        pids.add(pid)
            except Exception:
                pass
            for pid in pids:
                alive_any = True
                try:
                    os.kill(pid, signal.SIGTERM)
                    stopped.append({"script": name, "pid": pid, "signal": "SIGTERM_after_stop_flag"})
                except Exception:
                    pass
        if not alive_any:
            break
    time.sleep(1)
    return stopped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-push", action="store_true")
    ap.add_argument("--stop", action="store_true")
    args = ap.parse_args()
    start = read_json(OPS / "start.json", {}) or {}
    start_epoch = float(start.get("started_epoch", time.time()))
    checks = run_checks()
    elapsed = time.time() - start_epoch
    runtime = write_final_status(checks, elapsed)
    all_ok = runtime["all_checks_passed"]
    if not all_ok:
        print(json.dumps({"ok": False, "failed": [c for c in checks if not c["ok"]]}, ensure_ascii=False, indent=2))
        if not args.skip_push:
            sys.exit(2)
    push_info = {}
    if not args.skip_push:
        # record stage 4/5 skipped in push status
        p = OPS / "push_status.json"
        cur = read_json(p, {}) or {}
        stages = cur.setdefault("stages", {})
        for stg in ("4", "5"):
            stages.setdefault(stg, {"skipped": True, "reason": "user instruction 2026-12-25: training only; closed-loop validation skipped",
                                    "time": ic.now_bjt()})
        ic.write_json_atomic(p, cur)
        res = gp.commit_and_push(
            ["configs", "scripts", "tests", "ppo_a", "ppo_b", "ppo_c", "data", "plots", "reports",
             "final_status", "K11A_PPO_ABC_FINAL_REPORT.md", "README.md", "STATUS.md", "progress.json"],
            "stage6: K11-A PPO improvement training-complete final report, curves and acceptance (training-only per user instruction; closed-loop validation skipped)",
            [f"{gp.REL}/K11A_PPO_ABC_FINAL_REPORT.md", f"{gp.REL}/data/training_full_summary.json",
             f"{gp.REL}/plots/fig1_four_ppo_training_curves.png",
             f"{gp.REL}/plots/fig2_four_ppo_grouped_training_curves.png",
             f"{gp.REL}/plots/fig6_method_specific_diagnostics.png",
             f"{gp.REL}/final_status/FINAL_STATUS.md"])
        push_info = {"result_commit": res.get("commit"), "result_pushed": res.get("pushed", False),
                     "result_remote_verified": res.get("remote_verified", False), "time": ic.now_bjt()}
        cur = read_json(p, {}) or {}
        cur.update({"last_stage": 6, "last_commit": res.get("commit"), "remote_verified": res.get("remote_verified"),
                    "time": ic.now_bjt()})
        cur.setdefault("stages", {})["6"] = res
        ic.write_json_atomic(p, cur)
        ic.write_json_atomic(FS / "post_push_verification.json", {
            "time": ic.now_bjt(), "result_commit": res.get("commit"),
            "remote_verified": res.get("remote_verified"), "remote_commit": res.get("remote_commit"),
            "checked_files": res.get("checked_files")})
        try:
            res2 = gp.commit_and_push(["final_status/post_push_verification.json", "final_status/FINAL_STATUS.md",
                                       "final_status/final_status.json", "README.md", "STATUS.md", "progress.json"],
                                      "stage6b: record K11-A PPO improvement training-only GitHub verification",
                                      [f"{gp.REL}/final_status/post_push_verification.json",
                                       f"{gp.REL}/K11A_PPO_ABC_FINAL_REPORT.md"])
            push_info["final_commit"] = res2.get("commit")
            push_info["final_remote_verified"] = res2.get("remote_verified", False)
            cur = read_json(p, {}) or {}
            cur.update({"last_stage": 6, "last_commit": res2.get("commit"),
                        "remote_verified": res2.get("remote_verified"), "time": ic.now_bjt()})
            cur.setdefault("stages", {})["6b"] = res2
            ic.write_json_atomic(p, cur)
        except Exception as e:
            push_info["stage6b_error"] = f"{type(e).__name__}: {e}"
        fc = push_info.get("final_commit") or push_info.get("result_commit")
        ic.write_json_atomic(FS / "FINAL_ALL_DONE.json", {
            "time": ic.now_bjt(), "scope": "training_only", "all_experiments_done": True,
            "all_training_done": True, "closed_loop_validation_skipped": True,
            "all_checks_passed": all_ok, "result_commit": push_info.get("result_commit"),
            "final_commit": fc, "remote_verified": push_info.get("final_remote_verified",
                                                                  push_info.get("result_remote_verified")),
            "total_runtime_sec": elapsed, "total_runtime_hours": elapsed / 3600.0})
        try:
            res3 = gp.commit_and_push(["final_status/FINAL_ALL_DONE.json", "final_status/final_status.json",
                                       "final_status/completion_manifest.json", "final_status/FINAL_STATUS.md",
                                       "STATUS.md", "progress.json"],
                                      "stage6c: K11-A PPO improvement training-only final completion marker",
                                      [f"{gp.REL}/final_status/FINAL_ALL_DONE.json",
                                       f"{gp.REL}/K11A_PPO_ABC_FINAL_REPORT.md"])
            if res3.get("commit"):
                push_info["marker_commit"] = res3.get("commit")
                push_info["marker_remote_verified"] = res3.get("remote_verified")
        except Exception as e:
            push_info["stage6c_error"] = f"{type(e).__name__}: {e}"
        runtime = write_final_status(checks, elapsed, push_info=push_info)
    # stop ops/watchdog only after verified push
    stopped = []
    if all_ok and (args.stop or not args.skip_push) and (args.skip_push or push_info.get("final_remote_verified") or push_info.get("result_remote_verified")):
        stopped = stop_own_schedulers()
        time.sleep(2)
        resid = residual_own_training_processes()
        cleanup = {"time": ic.now_bjt(), "scope": "training_only", "stopped": stopped,
                   "residual_own_processes": resid,
                   "stop_flags": [str(OPS / "STOP_OPS"), str(OPS / "STOP_WATCHDOG")],
                   "note": "Training processes finished naturally; ops/watchdog stopped after GitHub push verification. GPU released."}
        ic.write_json_atomic(FS / "cleanup_status.json", cleanup)
        try:
            import imp_state as st
            ic.write_json_atomic(FS / "gpu_after_cleanup.json", st.gpu_snapshot())
        except Exception as e:
            cleanup["gpu_snapshot_error"] = str(e)
        runtime = write_final_status(checks, elapsed, push_info=push_info)
        if not args.skip_push:
            try:
                res4 = gp.commit_and_push(["final_status/cleanup_status.json", "final_status/gpu_after_cleanup.json",
                                           "final_status/FINAL_STATUS.md", "final_status/final_status.json",
                                           "STATUS.md", "progress.json"],
                                          "stage6d: record training-only final cleanup and GPU release status",
                                          [f"{gp.REL}/final_status/cleanup_status.json",
                                           f"{gp.REL}/final_status/FINAL_STATUS.md"])
                if res4.get("commit"):
                    push_info["cleanup_commit"] = res4.get("commit")
                    push_info["cleanup_remote_verified"] = res4.get("remote_verified")
                    runtime = write_final_status(checks, elapsed, push_info=push_info)
            except Exception as e:
                push_info["stage6d_error"] = f"{type(e).__name__}: {e}"
    print(json.dumps({"ok": all_ok, "n_checks": len(checks), "n_failed": sum(1 for c in checks if not c["ok"]),
                      "failed": [c for c in checks if not c["ok"]], "push": push_info,
                      "stopped": stopped, "runtime_hours": elapsed / 3600.0,
                      "closed_loop_validation": "skipped per user instruction 2026-12-25"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
