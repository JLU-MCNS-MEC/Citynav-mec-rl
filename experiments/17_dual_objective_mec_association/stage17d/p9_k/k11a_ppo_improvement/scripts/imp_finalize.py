#!/usr/bin/env python3
"""Final acceptance verification, GitHub stage-6 push, cleanup of own ops/watchdog."""
from __future__ import annotations

import argparse
import csv
import gzip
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


def run_checks():
    checks = []
    # server training
    for v in ("A", "B", "C"):
        hd = ic.SERVER_ROOT / "runs" / v
        done = (hd / "DONE").exists()
        nl = count_jsonl(hd / "history.jsonl")
        ts = read_json(hd / "training_state.json", {}) or {}
        ss = read_json(hd / "training_summary.json", {}) or {}
        ck = hd / "stage_6000.pt"
        checks.append(check(f"train_{v}_DONE", done, str(hd / "DONE")))
        checks.append(check(f"train_{v}_6000_episodes", nl == 6000, f"history lines={nl}"))
        checks.append(check(f"train_{v}_final_episode_6000", ts.get("final_episode") == 6000 or ss.get("final_episode") == 6000,
                            f"training_state final_episode={ts.get('final_episode')} summary final_episode={ss.get('final_episode')}"))
        checks.append(check(f"train_{v}_stage6000_checkpoint", ck.exists() and ck.stat().st_size > 0,
                            f"{ck} bytes={ck.stat().st_size if ck.exists() else 0}"))
        checks.append(check(f"train_{v}_no_numeric_failure", not (hd / "NUMERIC_FAILURE.json").exists(),
                            f"NUMERIC_FAILURE exists={(hd / 'NUMERIC_FAILURE.json').exists()}"))
    # dev300 screening
    for v in ("A", "B", "C"):
        droot = ic.SERVER_ROOT / "dev300" / v
        eps = ic.CONFIG["evaluation"]["checkpoint_episodes"]
        complete = 0
        cand_ok = []
        for e in eps:
            c = read_json(droot / f"ep{e}" / "complete.json", None)
            ok = bool(c and c.get("metrics") and c.get("audit_pass"))
            complete += int(ok)
            cand_ok.append({"episode": e, "ok": ok})
        checks.append(check(f"dev300_{v}_11_candidates", complete == 11 and (droot / "SCREEN_DONE").exists(),
                            f"complete+audit={complete}/11 SCREEN_DONE={(droot / 'SCREEN_DONE').exists()}"))
        sel = read_json(ROOT / "dev300" / f"{ic.VARIANT_MAP[v]}_selected_checkpoint.json", None)
        checks.append(check(f"dev300_{v}_selected_json", bool(sel and sel.get("episode") and sel.get("checkpoint_sha256")),
                            json.dumps(sel, ensure_ascii=False)[:300] if sel else "missing"))
        checks.append(check(f"dev300_{v}_selected_checkpoint_file",
                            bool(sel and Path(sel.get("checkpoint_path", "")).exists()),
                            str(sel.get("checkpoint_path") if sel else None)))
    # val_seen
    for v in ("A", "B", "C"):
        vd = ic.SERVER_ROOT / "val_seen" / v
        comp = read_json(vd / "complete.json", None) or {}
        nl = count_jsonl(vd / "journal.jsonl")
        checks.append(check(f"val_seen_{v}_DONE", (vd / "DONE").exists(), str(vd / "DONE")))
        checks.append(check(f"val_seen_{v}_2498_tasks", nl == 2498 and comp.get("audit_pass") is True and bool(comp.get("metrics")),
                            f"journal lines={nl} audit_pass={comp.get('audit_pass')} has_metrics={bool(comp.get('metrics'))}"))
    checks.append(check("ops_ALL_EVAL_DONE", (OPS / "ALL_EVAL_DONE.json").exists(),
                        str(OPS / "ALL_EVAL_DONE.json")))
    # repo data
    req_data = ["training_full_summary.json", "training_full_stats.csv", "training_m100_curves.csv",
                "training_m10_curves.csv", "ppo_updates_a.jsonl.gz", "ppo_updates_b.jsonl.gz",
                "ppo_updates_c.jsonl.gz", "dev300_all_candidates.csv", "dev300_selected_checkpoints.csv",
                "dev300_checkpoint_audit.json", "val_seen_all_metrics.csv", "val_seen_task_rows.csv.gz",
                "val_seen_metrics.json", "bootstrap_paired_vs_baseline.csv", "bootstrap_pairwise_improved.csv",
                "mechanism_diagnostics.json", "analysis_summary.json", "reports_summary.json"]
    missing = [f for f in req_data if not (DATA / f).exists() or (DATA / f).stat().st_size == 0]
    checks.append(check("repo_required_data_files", not missing, f"missing={missing}"))
    dev_all = read_csv(DATA / "dev300_all_candidates.csv")
    dev_sel = read_csv(DATA / "dev300_selected_checkpoints.csv")
    checks.append(check("repo_dev300_all_44_rows", len(dev_all) == 44, f"rows={len(dev_all)}"))
    checks.append(check("repo_dev300_selected_4_rows", len(dev_sel) == 4, f"rows={len(dev_sel)}"))
    v13 = read_csv(DATA / "val_seen_all_metrics.csv")
    keys = [r.get("strategy_key") for r in v13]
    checks.append(check("repo_val_seen_13_strategies", len(v13) == 13 and len(set(keys)) == 13,
                        f"rows={len(v13)} keys={keys}"))
    for k in ("orig_ppo", "A", "B", "C", "dqn", "ddqn", "dueling_dqn", "sac", "td3", "ddpg",
              "min_latency", "max_quality_sr", "raga_sr"):
        checks.append(check(f"strategy_{k}_present", k in keys, f"present={k in keys}"))
    # bootstrap reps/seed
    boot_meta = read_json(DATA / "bootstrap_meta.json", None) or read_json(DATA / "analysis_summary.json", {}) or {}
    ana = read_json(DATA / "analysis_summary.json", {}) or {}
    btxt = json.dumps(ana, ensure_ascii=False)[:100000]
    checks.append(check("bootstrap_10000_seed_20261222", ("10000" in btxt and "20261222" in btxt),
                        "analysis_summary contains bootstrap settings"))
    # plots
    man = read_json(PLOTS / "plots_manifest.json", {}) or {}
    figs = man.get("figures", man if isinstance(man, list) else [])
    if isinstance(figs, dict):
        figs = list(figs.values())
    checks.append(check("plots_8_figures_manifest", len(figs) == 8, f"n={len(figs)}"))
    plot_ok = True; pdetails = []
    for i in range(1, 9):
        png = list(PLOTS.glob(f"fig{i}_*.png"))
        pdf = list(PLOTS.glob(f"fig{i}_*.pdf"))
        src = list((PLOTS / "source").glob(f"fig{i}_*.csv")) if (PLOTS / "source").exists() else []
        ok = bool(png and pdf and src)
        plot_ok &= ok
        pdetails.append({"fig": i, "png": [str(p.name) for p in png], "pdf": [str(p.name) for p in pdf],
                         "source": [str(p.name) for p in src], "ok": ok})
    checks.append(check("plots_8_png_pdf_source_csv", plot_ok, json.dumps(pdetails, ensure_ascii=False)))
    checks.append(check("plots_script_exists", (HERE / "imp_plot.py").exists(), str(HERE / "imp_plot.py")))
    # reports
    req_reports = ["K11A_PPO_ABC_FINAL_REPORT.md", "reports/TRAINING_COMPLETE_REPORT.md",
                   "reports/DEV300_C1_SELECTION_REPORT.md", "reports/VALSEEN_CLOSED_LOOP_REPORT.md",
                   "reports/PPO_BASELINE_CONFIGURATION_AUDIT.md", "reports/IMPLEMENTATION_AND_CONTROL_AUDIT.md",
                   "reports/SMOKE_AND_UNIT_TEST_REPORT.md", "reports/UNIT_TEST_OUTPUT.txt"]
    miss_r = [r for r in req_reports if not (ROOT / r).exists() or (ROOT / r).stat().st_size == 0]
    checks.append(check("reports_required", not miss_r, f"missing={miss_r}"))
    frep = (ROOT / "K11A_PPO_ABC_FINAL_REPORT.md").read_text(encoding="utf-8") if (ROOT / "K11A_PPO_ABC_FINAL_REPORT.md").exists() else ""
    secs = [i for i in range(1, 16) if re.search(rf"^## {i}\.", frep, re.M)]
    qs = [f"Q{i}" for i in range(1, 12) if f"**Q{i}**" in frep]
    checks.append(check("final_report_15_sections", len(secs) == 15, f"sections={secs}"))
    checks.append(check("final_report_Q1_Q11", len(qs) == 11, f"questions={qs}"))
    ut = (REPORTS / "UNIT_TEST_OUTPUT.txt").read_text(encoding="utf-8", errors="replace") if (REPORTS / "UNIT_TEST_OUTPUT.txt").exists() else ""
    checks.append(check("unit_tests_7_passed", "7 passed" in ut, "UNIT_TEST_OUTPUT contains 7 passed"))
    # prohibited / scope checks
    forbidden_hits = []
    for p in ROOT.rglob("*"):
        s = str(p).lower()
        if not p.is_file():
            continue
        if "val_unseen" in s or "val-unseen" in s:
            forbidden_hits.append(str(p))
        if "ppo_seml" in s and "val_seen" in s:
            forbidden_hits.append(str(p))
        if "swga" in s:
            forbidden_hits.append(str(p))
    checks.append(check("no_val_unseen_ppo_seml_swga", not forbidden_hits, f"hits={forbidden_hits[:10]}"))
    # no large weight binaries in repo
    big_bin = []
    for p in ROOT.rglob("*"):
        if p.is_file() and p.suffix in (".pt", ".pth", ".ckpt"):
            big_bin.append(str(p.relative_to(ROOT)))
    checks.append(check("no_checkpoint_binaries_in_repo_dir", not big_bin, f"hits={big_bin[:10]}"))
    # historical diag untouched (git status specific path)
    hist = "experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_diagnostic"
    # paths relative to repo:
    rel_hist = "experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_diagnostic"
    r = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", rel_hist], cwd=str(ic.REPO),
                       capture_output=True, text=True, timeout=60)
    checks.append(check("historical_diagnostic_tracked_files_untouched", r.returncode == 0 and not r.stdout.strip(),
                        f"git tracked status output={r.stdout.strip()[:300]}"))
    # git staged safety: no checkpoints tracked
    r = subprocess.run(["git", "ls-files", str(ic.ROOT.relative_to(ic.REPO))], cwd=str(ic.REPO),
                       capture_output=True, text=True, timeout=60)
    tracked = [x for x in r.stdout.splitlines() if x.strip()]
    tracked_big = [x for x in tracked if x.endswith((".pt", ".pth", ".ckpt")) or Path(ic.REPO / x).stat().st_size > 45 * 1024 * 1024] if tracked else []
    checks.append(check("tracked_no_heavy_binaries", not tracked_big, f"hits={tracked_big[:10]}"))
    return checks


def write_final_status(checks, elapsed, push_info=None):
    all_ok = all(c["ok"] for c in checks)
    fs = read_json(ROOT / "data" / "reports_summary.json", {}) or {}
    runtime = {
        "schema": "k11a_ppo_improvement_final_status_v1", "generated_at": ic.now_bjt(),
        "total_runtime_sec": elapsed, "total_runtime_hours": elapsed / 3600.0,
        "all_checks_passed": all_ok, "n_checks": len(checks), "n_failed": sum(1 for c in checks if not c["ok"]),
        "checks": checks, "push": push_info or {}, "reports_summary": fs,
    }
    ic.write_json_atomic(FS / "acceptance_checklist.json", {"generated_at": ic.now_bjt(), "all_passed": all_ok,
                                                             "checks": checks})
    ic.write_json_atomic(FS / "final_status.json", runtime)
    ic.write_json_atomic(FS / "completion_manifest.json", {
        "schema": "k11a_ppo_improvement_completion_manifest_v1", "generated_at": ic.now_bjt(),
        "experiment_root": str(ic.ROOT),
        "artifacts": {
            "training": {v: {"server_dir": str(ic.SERVER_ROOT / "runs" / v),
                             "checkpoints": [str(p) for p in sorted((ic.SERVER_ROOT / "runs" / v).glob("stage_*.pt"))],
                             "history": str(ic.SERVER_ROOT / "runs" / v / "history.jsonl")} for v in ("A", "B", "C")},
            "dev300": {"server_dir": str(ic.SERVER_ROOT / "dev300"),
                       "selection_dir": str(ROOT / "dev300"),
                       "combined_candidates": str(DATA / "dev300_all_candidates.csv")},
            "val_seen": {"server_dir": str(ic.SERVER_ROOT / "val_seen"),
                         "combined_metrics": str(DATA / "val_seen_all_metrics.csv"),
                         "task_rows_gz": str(DATA / "val_seen_task_rows.csv.gz")},
            "plots": str(PLOTS / "plots_manifest.json"),
            "final_report": str(ROOT / "K11A_PPO_ABC_FINAL_REPORT.md"),
            "bootstrap": {"paired_vs_baseline": str(DATA / "bootstrap_paired_vs_baseline.csv"),
                          "pairwise_improved": str(DATA / "bootstrap_pairwise_improved.csv"),
                          "reps": 10000, "seed": 20261222},
        },
        "all_checks_passed": all_ok,
    })
    lines = ["# K11-A PPO 改进实验最终状态", "", f"- 生成时间：{ic.now_bjt()}",
             f"- 累计运行时间：{elapsed/3600.0:.3f} h ({elapsed:.0f} s)",
             f"- 验收检查：{sum(1 for c in checks if c['ok'])}/{len(checks)} 通过；all_passed={all_ok}", "",
             "## 验收清单", ""]
    for c in checks:
        lines.append(f"- [{'x' if c['ok'] else ' '}] {c['check']}: {c['detail']}")
    if push_info:
        lines += ["", "## GitHub 推送核验", "", "```json", json.dumps(push_info, ensure_ascii=False, indent=2)[:4000], "```"]
    items = (fs.get("all_13_sle_ranking") or [])
    if items:
        lines += ["", "## 13 策略 SLE 排名", "", "| rank | strategy | SLE/SWSE | R_avg | SR | L_succ(ms) |",
                  "|---|---|---|---|---|---|"]
        for it in items:
            lines.append(f"| {it['rank']} | {it['display_name']} | {it['sle_swse']:.6f} | {it['avg_reward']:.5f} | {it['sr']*100:.2f}% | {it['l_succ_ms']:.2f} |")
    ic.write_text_atomic(FS / "FINAL_STATUS.md", "\n".join(lines) + "\n")
    return runtime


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
        if not p.name.isdigit():
            continue
        if int(p.name) == os.getpid():
            continue
        if _proc_is_our_script(int(p.name), script_name):
            out.append(int(p.name))
    return out


def stop_own_schedulers():
    # create stop flags first; wait briefly for graceful exit, then SIGTERM own pids
    try:
        (OPS / "STOP_WATCHDOG").write_text(ic.now_bjt() + "\n")
        (OPS / "STOP_OPS").write_text(ic.now_bjt() + "\n")
    except Exception:
        pass
    stopped = []
    targets = [("imp_ops.py", OPS / "ops.pid"), ("imp_watchdog.py", OPS / "watchdog.pid")]
    for deadline_wait in (0, 5, 10):
        if deadline_wait:
            time.sleep(deadline_wait)
        any_alive = False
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
                any_alive = True
                try:
                    os.kill(pid, signal.SIGTERM)
                    stopped.append({"script": name, "pid": pid, "signal": "SIGTERM_after_stop_flag"})
                except Exception:
                    pass
        if not any_alive:
            break
    time.sleep(1)
    return stopped


def residual_own_processes():
    out = []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            if p.stat().st_uid != os.getuid():
                continue
            raw = (p / "cmdline").read_bytes().decode("utf-8", "replace").replace("\x00", " ")
            if not raw:
                continue
            if int(p.name) == os.getpid():
                continue
            is_match = False
            for m in ("imp_ops.py", "imp_watchdog.py", "imp_train.py", "imp_dev300_screen.py",
                      "imp_eval_worker.py", "imp_analysis.py", "imp_plot.py", "imp_report.py"):
                if _proc_is_our_script(int(p.name), m):
                    is_match = True
                    break
            if is_match:
                out.append({"pid": int(p.name), "cmd": raw[:300]})
        except Exception:
            continue
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-push", action="store_true")
    ap.add_argument("--stop", action="store_true", help="stop ops/watchdog after verification (default when push ok)")
    ap.add_argument("--wait-all-done", type=int, default=0, help="wait seconds for ops ALL_EVAL_DONE")
    args = ap.parse_args()
    start = read_json(OPS / "start.json", {}) or {}
    start_epoch = float(start.get("started_epoch", time.time()))
    waited = 0
    while args.wait_all_done and not (OPS / "ALL_EVAL_DONE.json").exists() and waited < args.wait_all_done:
        time.sleep(10); waited += 10
    checks = run_checks()
    elapsed = time.time() - start_epoch
    push_info = {}
    runtime = write_final_status(checks, elapsed)
    all_ok = runtime["all_checks_passed"]
    if not all_ok:
        print(json.dumps({"ok": False, "failed": [c for c in checks if not c["ok"]]}, ensure_ascii=False, indent=2))
        if not args.skip_push:
            sys.exit(2)
    # push stage6 (pre-final, includes final_status CURRENT files)
    if not args.skip_push:
        paths, msg, keys = gp.stage_plan(6)
        res = gp.commit_and_push(paths, msg, keys)
        push_info = {
            "result_commit": res.get("commit"), "result_pushed": res.get("pushed", False),
            "result_remote_verified": res.get("remote_verified", False),
            "result_message": msg, "time": ic.now_bjt(),
        }
        # update push status
        p = OPS / "push_status.json"
        cur = read_json(p, {}) or {}
        cur.update({"last_stage": 6, "last_commit": res.get("commit"), "remote_verified": res.get("remote_verified"),
                    "time": ic.now_bjt()})
        cur.setdefault("stages", {})["6"] = res
        ic.write_json_atomic(p, cur)
        # post-push verification record
        pv = {"time": ic.now_bjt(), "result_commit": res.get("commit"), "remote_verified": res.get("remote_verified"),
              "checked_files": res.get("checked_files"), "remote_commit": res.get("remote_commit")}
        ic.write_json_atomic(FS / "post_push_verification.json", pv)
        # second small commit for post-push record
        try:
            res2 = gp.commit_and_push(["final_status/post_push_verification.json", "final_status/FINAL_STATUS.md",
                                       "progress.json", "STATUS.md", "README.md"],
                                      "stage6b: record K11-A PPO improvement GitHub verification and final status",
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
        # write final all done with final commit id
        final_commit = push_info.get("final_commit") or push_info.get("result_commit")
        ic.write_json_atomic(FS / "FINAL_ALL_DONE.json", {
            "time": ic.now_bjt(), "all_experiments_done": True, "all_checks_passed": all_ok,
            "result_commit": push_info.get("result_commit"), "final_commit": final_commit,
            "remote_verified": push_info.get("final_remote_verified", push_info.get("result_remote_verified")),
            "total_runtime_sec": elapsed, "total_runtime_hours": elapsed / 3600.0,
        })
        # commit final marker (if this adds a commit, report it; no need to loop)
        try:
            res3 = gp.commit_and_push(["final_status/FINAL_ALL_DONE.json", "final_status/final_status.json",
                                       "final_status/completion_manifest.json", "final_status/FINAL_STATUS.md",
                                       "README.md", "STATUS.md", "progress.json"],
                                      "stage6c: K11-A PPO improvement final completion marker",
                                      [f"{gp.REL}/final_status/FINAL_ALL_DONE.json",
                                       f"{gp.REL}/final_status/FINAL_STATUS.md",
                                       f"{gp.REL}/plots/fig1_four_ppo_training_curves.png"])
            if res3.get("commit"):
                push_info["marker_commit"] = res3.get("commit")
                push_info["marker_remote_verified"] = res3.get("remote_verified")
                if res3.get("commit") != final_commit:
                    # update FINAL_ALL_DONE? leave consistent: marker commit is final HEAD
                    pass
        except Exception as e:
            push_info["stage6c_error"] = f"{type(e).__name__}: {e}"
        # update status runtime push info (local only; not committed after marker)
        runtime = write_final_status(checks, elapsed, push_info=push_info)
    # stop ops/watchdog AFTER successful push verification
    stopped = []
    if (args.stop or not args.skip_push) and all_ok and (args.skip_push or push_info.get("final_remote_verified") or push_info.get("result_remote_verified")):
        stopped = stop_own_schedulers()
        time.sleep(2)
        resid = residual_own_processes()
        cleanup = {"time": ic.now_bjt(), "stopped": stopped, "residual_own_processes": resid,
                   "stop_flags": [str(OPS / "STOP_OPS"), str(OPS / "STOP_WATCHDOG")]}
        ic.write_json_atomic(FS / "cleanup_status.json", cleanup)
        # write GPU snapshot at release
        try:
            import imp_state as st
            ic.write_json_atomic(FS / "gpu_after_cleanup.json", st.gpu_snapshot())
        except Exception as e:
            cleanup["gpu_snapshot_error"] = str(e)
        runtime = write_final_status(checks, elapsed, push_info=push_info)
        # final commit for cleanup status? If push succeeded, commit marker status too.
        if not args.skip_push and all_ok:
            try:
                res4 = gp.commit_and_push(["final_status/cleanup_status.json", "final_status/FINAL_STATUS.md",
                                           "final_status/final_status.json"],
                                          "stage6d: record scheduler/watchdog stop and GPU release status",
                                          [f"{gp.REL}/final_status/cleanup_status.json"])
                if res4.get("commit"):
                    push_info["cleanup_commit"] = res4.get("commit")
                    push_info["cleanup_remote_verified"] = res4.get("remote_verified")
                    runtime = write_final_status(checks, elapsed, push_info=push_info)
            except Exception as e:
                push_info["stage6d_error"] = f"{type(e).__name__}: {e}"
    print(json.dumps({"ok": all_ok, "n_checks": len(checks), "n_failed": sum(1 for c in checks if not c["ok"]),
                      "failed": [c for c in checks if not c["ok"]], "push": push_info,
                      "stopped": stopped, "runtime_hours": elapsed / 3600.0}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
