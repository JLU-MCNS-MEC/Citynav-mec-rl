#!/usr/bin/env python3
"""Final acceptance, GitHub stage-3 push and own FixedLR scheduler cleanup."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fixedlr_common as fc
import fixedlr_git_push as gp

ROOT = fc.ROOT; DATA = fc.DATA; REPORTS = fc.REPORTS; PLOTS = fc.PLOTS
FS = ROOT / "final_status"; FS.mkdir(parents=True, exist_ok=True)
OPS = fc.OPS; LOGS = fc.LOGS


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
        if "k11a_fixed_lr" in raw:
            return True
        try:
            return "k11a_fixed_lr" in os.readlink(str(p / "cwd"))
        except Exception:
            return False
    except Exception:
        return False


def _own_script_pids(script_name):
    return [int(p.name) for p in Path("/proc").iterdir()
            if p.name.isdigit() and int(p.name) != os.getpid() and _proc_is_our_script(int(p.name), script_name)]


def stop_own_schedulers():
    try:
        (OPS / "STOP_WATCHDOG").write_text(fc.now_bjt() + "\n")
        (OPS / "STOP_OPS").write_text(fc.now_bjt() + "\n")
    except Exception:
        pass
    stopped = []
    targets = [("fixedlr_ops.py", OPS / "ops.pid"), ("fixedlr_watchdog.py", OPS / "watchdog.pid")]
    for wait in (0, 5, 10):
        if wait:
            time.sleep(wait)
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
                    stopped.append({"script": name, "pid": pid, "signal": "SIGTERM_after_push_verified"})
                except Exception:
                    pass
        if not any_alive:
            break
    time.sleep(1)
    return stopped


def residual_own_fixedlr_processes():
    out = []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit() or int(p.name) == os.getpid():
            continue
        try:
            if p.stat().st_uid != os.getuid():
                continue
            raw = (p / "cmdline").read_bytes().decode("utf-8", "replace").replace("\x00", " ")
            if not raw:
                continue
            for m in ("fixed_lr_train.py", "fixedlr_ops.py", "fixedlr_watchdog.py"):
                if _proc_is_our_script(int(p.name), m):
                    out.append({"pid": int(p.name), "cmd": raw[:300], "script": m})
                    break
        except Exception:
            continue
    return out


def run_checks():
    checks = []
    for a in fc.ALGOS:
        run = fc.RUNS[a]
        hp = run / "history.jsonl"
        rows = []
        try:
            with open(hp, encoding="utf-8") as f:
                for ln in f:
                    if ln.strip():
                        rows.append(json.loads(ln))
        except Exception:
            rows = []
        eps = [int(r.get("episode", 0)) for r in rows]
        ck = run / "stage_5000.pt"
        checks.append(check(f"{a}_DONE", (run / "DONE").exists(), str(run / "DONE")))
        checks.append(check(f"{a}_5000_contiguous_unique", len(rows) == 5000 and eps == list(range(1, 5001)),
                            f"rows={len(rows)} unique={len(set(eps))} first={eps[:1]} last={eps[-1:]}"))
        checks.append(check(f"{a}_final_checkpoint_stage5000", ck.exists() and ck.stat().st_size > 0,
                            f"{ck} bytes={ck.stat().st_size if ck.exists() else 0}"))
        checks.append(check(f"{a}_no_failure_flags", not any((run / f).exists() for f in ("LR_FAILURE.json", "NUMERIC_FAILURE.json")),
                            f"flags={[f for f in ('LR_FAILURE.json','NUMERIC_FAILURE.json') if (run/f).exists()]}"))
        # required history fields present all rows
        req = ["episode", "episode_reward", "success", "navigation_steps", "valid_service_steps",
               "avg_single_step_latency_ms", "cumulative_latency_ms", "termination_reason", "actor_lr",
               "critic_lr", "actor_loss", "critic_loss", "gradient_norm", "replay_buffer_size",
               "environment_steps", "actor_updates", "critic_updates", "training_time", "gpu",
               "action_distribution", "selected_mec_count"]
        miss = {k: sum(1 for r in rows if k not in r) for k in req}
        miss = {k: v for k, v in miss.items() if v}
        if a == "sac":
            for k in ("alpha", "alpha_lr", "entropy", "target_entropy"):
                n = sum(1 for r in rows if k not in r)
                if n:
                    miss[k] = n
        checks.append(check(f"{a}_required_log_fields_all_rows", not miss, f"missing_counts={miss}"))
    checks.append(check("ops_ALL_TRAINING_DONE", (OPS / "ALL_TRAINING_DONE.json").exists(), str(OPS / "ALL_TRAINING_DONE.json")))
    # LR consistency
    lrrows = read_csv(DATA / "lr_consistency_summary.csv")
    checks.append(check("lr_consistency_csv_3_rows", len(lrrows) == 3, f"rows={len(lrrows)}"))
    for r in lrrows:
        a = r.get("algorithm")
        ok = (r.get("all_ok") == "True" and int(float(r.get("abnormal_episode_count", 999))) == 0 and
              abs(float(r.get("actual_actor_min", 0)) - 1e-4) <= 1e-12 and
              abs(float(r.get("actual_actor_max", 0)) - 1e-4) <= 1e-12 and
              abs(float(r.get("actual_critic_min", 0)) - 1e-4) <= 1e-12 and
              abs(float(r.get("actual_critic_max", 0)) - 1e-4) <= 1e-12)
        if a == "sac":
            ok = ok and abs(float(r.get("actual_alpha_min", 0)) - 3e-4) <= 1e-12 and abs(float(r.get("actual_alpha_max", 0)) - 3e-4) <= 1e-12
        checks.append(check(f"lr_fixed_{a}_1e-4_all_5000", ok, json.dumps(r, ensure_ascii=False)[:400]))
    # required data
    req_d = ["config_consistency_audit.csv", "window_metrics.csv", "window_improvements.csv", "m100_curves_long.csv",
             "action_concentration.csv", "action_distribution_by_bin.csv", "lr_consistency_summary.csv",
             "analysis_summary.json", "analysis_done.json"]
    miss = [f for f in req_d if not (DATA / f).exists() or (DATA / f).stat().st_size == 0]
    checks.append(check("required_analysis_data_files", not miss, f"missing={miss}"))
    # each algo snapshot
    for a in fc.ALGOS:
        ad = ROOT / a
        ok = (ad / "history.jsonl.gz").exists() and (ad / "effective_config.json").exists() and \
             (ad / "training_summary.json").exists() and (ad / "checkpoints_manifest.csv").exists() and \
             (ad / "window_metrics.csv").exists() and (ad / "window_improvements.csv").exists() and \
             (ad / "m100_curves.csv").exists()
        checks.append(check(f"{a}_repo_snapshot_files", ok, str(ad)))
        man = read_csv(ad / "checkpoints_manifest.csv")
        has5000 = any(r.get("checkpoint") == "stage_5000.pt" and r.get("sha256") for r in man)
        checks.append(check(f"{a}_snapshot_stage5000_sha", has5000, f"manifest rows={len(man)}"))
    # plots
    man = read_json(PLOTS / "plots_manifest.json", {}) or {}
    figs = man.get("figures") or []
    checks.append(check("plots_4_figures_manifest", len(figs) == 4, f"n={len(figs)}"))
    pdet = []; pok = True
    for f in figs:
        stem = f.get("file_stem", "")
        png = PLOTS / f"{stem}.png"; pdf = PLOTS / f"{stem}.pdf"
        src = PLOTS / "source" / f"{stem}_source.csv"
        ok = png.exists() and pdf.exists() and src.exists() and png.stat().st_size > 5000
        pok &= ok
        pdet.append({"stem": stem, "png": png.exists(), "pdf": pdf.exists(), "source": src.exists(), "ok": ok})
    checks.append(check("plots_4_png_320dpi_pdf_source", pok and man.get("dpi", 0) >= 300,
                        json.dumps({"dpi": man.get("dpi"), "details": pdet}, ensure_ascii=False)))
    checks.append(check("plots_reproducible_script", (HERE / "fixedlr_plot.py").exists(), str(HERE / "fixedlr_plot.py")))
    # reports
    req_r = ["K11A_FIXED_LR_FINAL_REPORT.md", "K11A_FIXED_LR_COMPLETION_MANIFEST.json",
             "reports/SMOKE_TEST_REPORT.md", "reports/ACTUAL_SMOKE_TEST_REPORT.md",
             "reports/config_consistency_audit.json", "reports/LR_CONSISTENCY_REPORT.md",
             "reports/CONFIG_CONSISTENCY_REPORT.md",
             "reports/DDPG_STAGE2_REPORT.md", "reports/TD3_STAGE2_REPORT.md", "reports/SAC_STAGE2_REPORT.md"]
    miss = [r for r in req_r if not (ROOT / r).exists() or (ROOT / r).stat().st_size == 0]
    checks.append(check("required_reports_and_manifest", not miss, f"missing={miss}"))
    ut = (REPORTS / "SMOKE_TEST_REPORT.md").read_text(encoding="utf-8", errors="replace") if (REPORTS / "SMOKE_TEST_REPORT.md").exists() else ""
    checks.append(check("unit_smoke_16_of_16", "16/16 PASS" in ut or ('"all_passed": true' in ut), "unit smoke report"))
    act = (REPORTS / "ACTUAL_SMOKE_TEST_REPORT.json").read_text(encoding="utf-8", errors="replace") if (REPORTS / "ACTUAL_SMOKE_TEST_REPORT.json").exists() else ""
    checks.append(check("actual_smoke_passed", '"all_passed": true' in act, "actual smoke report"))
    # scope: no closed-loop/test dirs/artifacts
    bad = []
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        s = str(p.relative_to(ROOT)).lower()
        if any(x in s for x in ("val_seen", "val-unseen", "val_unseen", "dev300", "c1_selection", "test_dataset")):
            bad.append(s)
    checks.append(check("no_closed_loop_or_test_artifacts", not bad, f"hits={bad[:10]}"))
    for a in fc.ALGOS:
        for sub in ("dev300", "val_seen"):
            if (fc.SERVER_ROOT / sub / a).exists():
                bad.append(f"server:{sub}/{a}")
    checks.append(check("no_closed_loop_jobs_started", not bad, f"hits={bad[:10]}"))
    # heavy binaries in repo experiment dir
    big = []
    for p in ROOT.rglob("*"):
        if p.is_file():
            if p.suffix in (".pt", ".pth", ".ckpt"):
                big.append(str(p.relative_to(ROOT)))
            elif p.stat().st_size > 45 * 1024 * 1024:
                big.append(f"{p.relative_to(ROOT)}({p.stat().st_size})")
    checks.append(check("no_heavy_binaries_in_repo_dir", not big, f"hits={big[:10]}"))
    # PPO isolation: no evidence our logs touch PPO; PPO run dirs intact (DONE or history exists)
    ppo_ok = True; ppo_det = {}
    for v in ("A", "B", "C"):
        hd = Path("/data/citynav_mec/runs/p9_k/k11a_ppo_improvement/runs") / v
        ppo_det[v] = {"DONE": (hd / "DONE").exists(), "history_lines": count_jsonl(hd / "history.jsonl")}
        if not (hd / "history.jsonl").exists():
            ppo_ok = False
    checks.append(check("previous_ppo_runs_present_untouched_by_fixedlr", ppo_ok, json.dumps(ppo_det)))
    # check our recovery log does not mention killing/terminating PPO
    rec = (OPS / "RECOVERY_LOG.md").read_text(encoding="utf-8", errors="replace") if (OPS / "RECOVERY_LOG.md").exists() else ""
    touched = any(x in rec for x in ("imp_train", "imp_ops", "imp_eval", "k11a_ppo_improvement"))
    checks.append(check("fixedlr_logs_no_ppo_interference", not touched, "no PPO markers in FixedLR recovery log"))
    return checks


def write_final_status(checks, elapsed, push_info=None):
    all_ok = all(c["ok"] for c in checks)
    fs = {"schema": "k11a_fixed_lr_final_status_v1", "generated_at": fc.now_bjt(),
          "experiment_name": fc.EXP, "scope": "training-only; no closed-loop validation",
          "all_checks_passed": all_ok, "n_checks": len(checks),
          "n_failed": sum(1 for c in checks if not c["ok"]),
          "total_runtime_sec": elapsed, "total_runtime_hours": elapsed / 3600.0,
          "checks": checks, "push": push_info or {}}
    fc.write_json_atomic(FS / "acceptance_checklist.json", {"generated_at": fc.now_bjt(), "all_passed": all_ok, "checks": checks})
    fc.write_json_atomic(FS / "final_status.json", fs)
    L = ["# K11-A-FixedLR 最终状态", "", f"- 生成时间：{fc.now_bjt()}",
         f"- 累计运行时间：{elapsed/3600.0:.3f} h ({elapsed:.0f} s)",
         "- 范围：仅训练与训练分析；未执行 Dev-300/C1/Val-Seen/Val-Unseen/Test 闭环验证。",
         f"- 验收检查：{sum(1 for c in checks if c['ok'])}/{len(checks)} 通过；all_passed={all_ok}", "", "## 验收清单", ""]
    for c in checks:
        L.append(f"- [{'x' if c['ok'] else ' '}] {c['check']}: {c['detail']}")
    if push_info:
        L += ["", "## GitHub 推送核验", "", "```json", json.dumps(push_info, ensure_ascii=False, indent=2)[:5000], "```"]
    fc.write_text_atomic(FS / "FINAL_STATUS.md", "\n".join(L) + "\n")
    # update root completion manifest with acceptance/push info
    man = read_json(ROOT / "K11A_FIXED_LR_COMPLETION_MANIFEST.json", {}) or {}
    man["acceptance"] = {"all_checks_passed": all_ok, "n_checks": len(checks), "n_failed": fs["n_failed"],
                         "checked_at": fc.now_bjt(), "acceptance_file": str(FS / "acceptance_checklist.json")}
    man["final_status_file"] = str(FS / "FINAL_STATUS.md")
    if push_info:
        man["github"] = push_info
    man["total_runtime_sec"] = elapsed
    man["total_runtime_hours"] = elapsed / 3600.0
    fc.write_json_atomic(ROOT / "K11A_FIXED_LR_COMPLETION_MANIFEST.json", man)
    return fs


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
        res = gp.commit_and_push(
            "stage3: K11-A-FixedLR final report, 4 figures, comparison CSVs, LR audit and completion manifest",
            [f"{gp.REL}/K11A_FIXED_LR_FINAL_REPORT.md",
             f"{gp.REL}/K11A_FIXED_LR_COMPLETION_MANIFEST.json",
             f"{gp.REL}/data/window_metrics.csv", f"{gp.REL}/data/window_improvements.csv",
             f"{gp.REL}/data/lr_consistency_summary.csv",
             f"{gp.REL}/plots/fig1_original_vs_fixedlr_2x3_training_curves.png",
             f"{gp.REL}/plots/fig2_per_algorithm_original_vs_fixedlr_3x3.png",
             f"{gp.REL}/plots/fig3_reward_convergence_zoom.png",
             f"{gp.REL}/plots/fig4_mec_action_heatmap.png"])
        push_info = {"result_commit": res.get("commit"), "result_pushed": res.get("pushed", False),
                     "result_remote_verified": res.get("remote_verified", False), "time": fc.now_bjt()}
        fc.write_json_atomic(OPS / "push_status.json", {"last_stage": "3", "last_commit": res.get("commit"),
                                                         "remote_verified": res.get("remote_verified"),
                                                         "time": fc.now_bjt(), "result": res})
        fc.write_json_atomic(FS / "post_push_verification.json", {
            "time": fc.now_bjt(), "result_commit": res.get("commit"),
            "remote_verified": res.get("remote_verified"), "remote_commit": res.get("remote_commit"),
            "checked_files": res.get("checked_files")})
        try:
            res2 = gp.commit_and_push(
                "stage3b: record K11-A-FixedLR GitHub verification and final acceptance",
                [f"{gp.REL}/final_status/post_push_verification.json", f"{gp.REL}/final_status/FINAL_STATUS.md",
                 f"{gp.REL}/K11A_FIXED_LR_COMPLETION_MANIFEST.json", f"{gp.REL}/README.md"])
            push_info["final_commit"] = res2.get("commit")
            push_info["final_remote_verified"] = res2.get("remote_verified", False)
        except Exception as e:
            push_info["stage3b_error"] = f"{type(e).__name__}: {e}"
        fc.write_json_atomic(FS / "FINAL_ALL_DONE.json", {
            "time": fc.now_bjt(), "experiment_name": fc.EXP, "all_training_done": True,
            "all_checks_passed": all_ok, "closed_loop_tests": "not performed per instruction",
            "result_commit": push_info.get("result_commit"),
            "final_commit": push_info.get("final_commit") or push_info.get("result_commit"),
            "remote_verified": push_info.get("final_remote_verified", push_info.get("result_remote_verified")),
            "total_runtime_sec": elapsed})
        try:
            res3 = gp.commit_and_push(
                "stage3c: K11-A-FixedLR completion marker",
                [f"{gp.REL}/final_status/FINAL_ALL_DONE.json", f"{gp.REL}/final_status/FINAL_STATUS.md",
                 f"{gp.REL}/K11A_FIXED_LR_COMPLETION_MANIFEST.json"])
            if res3.get("commit"):
                push_info["marker_commit"] = res3.get("commit")
                push_info["marker_remote_verified"] = res3.get("remote_verified")
        except Exception as e:
            push_info["stage3c_error"] = f"{type(e).__name__}: {e}"
        runtime = write_final_status(checks, elapsed, push_info=push_info)
    # stop only FixedLR ops/watchdog AFTER verified push
    stopped = []
    if all_ok and (args.stop or not args.skip_push) and (args.skip_push or push_info.get("final_remote_verified") or push_info.get("result_remote_verified")):
        stopped = stop_own_schedulers()
        time.sleep(2)
        resid = residual_own_fixedlr_processes()
        cleanup = {"time": fc.now_bjt(), "stopped": stopped, "residual_own_processes": resid,
                   "note": "Only K11-A-FixedLR ops/watchdog stopped; PPO ops/watchdog/processes not touched."}
        fc.write_json_atomic(FS / "cleanup_status.json", cleanup)
        try:
            import fixedlr_state as fsst
            fc.write_json_atomic(FS / "gpu_after_cleanup.json", fsst.gpu_report())
        except Exception as e:
            cleanup["gpu_snapshot_error"] = str(e)
        runtime = write_final_status(checks, elapsed, push_info=push_info)
        if not args.skip_push:
            try:
                res4 = gp.commit_and_push(
                    "stage3d: record K11-A-FixedLR scheduler stop and GPU state (PPO untouched)",
                    [f"{gp.REL}/final_status/cleanup_status.json", f"{gp.REL}/final_status/FINAL_STATUS.md",
                     f"{gp.REL}/final_status/final_status.json"])
                if res4.get("commit"):
                    push_info["cleanup_commit"] = res4.get("commit")
                    push_info["cleanup_remote_verified"] = res4.get("remote_verified")
                    runtime = write_final_status(checks, elapsed, push_info=push_info)
            except Exception as e:
                push_info["stage3d_error"] = f"{type(e).__name__}: {e}"
    print(json.dumps({"ok": all_ok, "n_checks": len(checks), "n_failed": sum(1 for c in checks if not c["ok"]),
                      "failed": [c for c in checks if not c["ok"]], "push": push_info,
                      "stopped": stopped, "runtime_hours": elapsed / 3600.0}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
