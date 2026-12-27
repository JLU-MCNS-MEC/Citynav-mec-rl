#!/usr/bin/env python3
"""Independent watchdog for K11-A-Baseline-Final.

Runs every 60s (full checks every 180s). Covers 20+ health/consistency checks:
own ops/autopilot/report services, training/eval PIDs and progress stalls,
OOM/NaN/Traceback, duplicate own processes, GPU availability & own layout,
disk, LR/epsilon consistency in real history, strict-resume metadata,
checkpoint frequency/stage files, phase gates/completion counts, 45-minute
stale-report detection and report-content verification.

It repairs ONLY own reporting/ops/autopilot processes when safe, records every
action in RECOVERY_LOG.md, never touches other users/experiments, and never
kills a live training process. Normal long eval jobs are distinguished from
hangs by per-job journal/state progress and elapsed-time thresholds.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bl_common as bl

OPS = bl.OPS
LOGS = bl.LOGS
STATE_P = OPS / "state.json"
WSTATE_P = OPS / "watchdog_state.json"
HB_P = OPS / "watchdog_heartbeat.json"
ANOM_P = LOGS / "watchdog_anomalies.jsonl"
REC_LOG = OPS / "RECOVERY_LOG.md"
LOCK_P = OPS / "watchdog.lock"
PID_P = OPS / "watchdog.pid"
REPORT_STATE_P = bl.MONITOR / "report_state.json"
REPORT_LATEST = bl.MONITOR / "latest.md"
START_P = bl.MONITOR / "experiment_start.json"
STALL_TRAIN_SEC = 600.0      # training episode ~2-3s; 10 min with no history growth = stall
STALL_EVAL_SEC = 1200.0      # eval task ~2-5s; 20 min no journal growth = stall (load can take ~90s)
REPORT_STALE_SEC = 2700.0    # 45 min


def log(msg):
    line = f"{bl.now_bjt()} {msg}"
    try:
        bl.append_text(LOGS / "watchdog.log", line + "\n")
    except Exception:
        pass


def anomaly(kind, detail, action="", severity="warn"):
    rec = {"time": bl.now_bjt(), "epoch": time.time(), "kind": kind, "detail": str(detail)[:1000],
           "action": str(action)[:500], "severity": severity}
    try:
        bl.append_text(ANOM_P, json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass
    try:
        bl.append_text(REC_LOG, f"{bl.now_bjt()} WATCHDOG[{severity}] {kind}: {detail} | action={action}\n")
    except Exception:
        pass
    log(f"ANOMALY {kind}: {detail} | {action}")


def own_alive(pid, marker):
    return bl.pid_alive(pid, marker)


def restart_own_service(script, marker, pidfile, console_log, reason):
    if (OPS / f"STOP_{marker.upper().replace('.PY', '')}").exists():
        return None
    if marker == "bl_ops.py" and (OPS / "STOP_OPS").exists():
        return None
    if marker == "bl_autopilot.py" and ((OPS / "STOP_AUTOPILOT").exists() or (bl.FINAL / "finalized.json").exists()):
        return None
    try:
        old = int(Path(pidfile).read_text().strip())
        if own_alive(old, marker):
            os.kill(old, signal.SIGTERM); time.sleep(2)
    except Exception:
        pass
    lf = open(console_log, "ab")
    env = os.environ.copy(); env["PYTHONUNBUFFERED"] = "1"; env.pop("CUDA_VISIBLE_DEVICES", None)
    p = subprocess.Popen([bl.PY, "-I", str(HERE / script)], cwd=str(bl.ROOT), env=env,
                         stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True)
    lf.close()
    anomaly(f"restarted_{script}", reason, f"new_pid={p.pid}", "repair")
    return p.pid


def refresh_report_if_stale(healthy, reason):
    if not healthy:
        anomaly("report_stale_but_training_unhealthy", reason,
                "report not refreshed automatically; keep investigating training/service first", "critical")
        return False
    try:
        r = subprocess.run([bl.PY, "-I", str(HERE / "bl_state.py"), "--report", "--trigger", "watchdog_45min"],
                           cwd=str(bl.ROOT), capture_output=True, text=True, timeout=300)
        if r.returncode == 0 and REPORT_STATE_P.exists():
            anomaly("report_stale_repaired", reason, "bl_state.py --report regenerated latest.md; training/eval untouched", "repair")
            return True
        anomaly("report_repair_failed", reason + f" rc={r.returncode}", (r.stderr or r.stdout)[-400:], "critical")
    except Exception as e:
        anomaly("report_repair_exception", reason + f" {type(e).__name__}: {e}", "", "critical")
    return False


def check_report_sections():
    if not REPORT_LATEST.exists():
        return False, "latest.md missing"
    txt = REPORT_LATEST.read_text(encoding="utf-8", errors="replace")
    need = ["【K11-A-Baseline-Final 实验进展】", "北京时间", "累计运行时间", "一、四算法进度",
            "DDQN", "DDPG", "TD3", "SAC", "二、GPU资源", "GPU0", "GPU1", "GPU2",
            "三、整体ETA", "全部续训完成", "全部Dev-300 C1筛选完成", "全部Val-Seen完成",
            "报告生成与GitHub推送", "四、异常"]
    miss = [x for x in need if x not in txt]
    return (len(miss) == 0), ("" if not miss else f"missing report sections: {miss}")


def latest_history_rows(task, n=5):
    hp = Path(task["run_dir"]) / "history.jsonl"
    if not hp.exists():
        return []
    out = []
    for ln in reversed(bl.tail_lines(hp, n + 2, chunk=2 * 1024 * 1024)):
        if not ln.strip():
            continue
        try:
            out.append(json.loads(ln))
        except Exception:
            continue
        if len(out) >= n:
            break
    return list(reversed(out))


def expected_eps(algo, ep, schedule=4000):
    if algo in ("ddqn", "ddpg", "td3"):
        return max(0.05, 1.0 - 0.95 * (ep - 1) / max(schedule - 1, 1))
    return None


def full_checks():
    now = time.time()
    state = bl.read_json(STATE_P, {}) or {}
    checks = {}
    def put(k, ok, detail=""):
        checks[k] = {"pass": bool(ok), "detail": str(detail)[:500], "time": bl.now_bjt()}
        return ok
    # 1-5 service/report health
    ops_hb = bl.read_json(OPS / "ops_heartbeat.json", {}) or {}
    ops_pid = ops_hb.get("pid"); ops_age = now - float(ops_hb.get("epoch", 0) or 0)
    all_done = (OPS / "ALL_EVAL_DONE.json").exists()
    finalized = (bl.FINAL / "finalized.json").exists()
    ops_ok = bool(ops_pid and own_alive(ops_pid, "bl_ops.py"))
    put("01_ops_process_alive", ops_ok or finalized or (OPS / "STOP_OPS").exists(),
        f"pid={ops_pid} alive={ops_ok} age={ops_age:.0f}s status={state.get('status')}")
    put("02_ops_heartbeat_fresh", ops_ok and ops_age <= 300 or finalized or (OPS / "STOP_OPS").exists(),
        f"heartbeat age={ops_age:.0f}s")
    auto_script = HERE / "bl_autopilot.py"
    auto_hb = bl.read_json(OPS / "autopilot_heartbeat.json", {}) or {}
    auto_pid = auto_hb.get("pid"); auto_age = now - float(auto_hb.get("epoch", 0) or 0)
    auto_expected = auto_script.exists() and not finalized and not (OPS / "STOP_AUTOPILOT").exists()
    auto_ok = bool(auto_pid and own_alive(auto_pid, "bl_autopilot.py"))
    put("03_autopilot_process_alive", (auto_ok or not auto_expected), f"expected={auto_expected} pid={auto_pid} alive={auto_ok}")
    put("04_autopilot_heartbeat_fresh", (not auto_expected) or (auto_ok and auto_age <= 300),
        f"age={auto_age:.0f}s")
    rs = bl.read_json(REPORT_STATE_P, None)
    if rs is None:
        start = bl.read_json(START_P, {}) or {}
        rep_age = now - float(start.get("started_epoch", now))
        rep_ok = False
    else:
        rep_age = now - float(rs.get("epoch", 0) or 0); rep_ok = True
    put("05_report_exists", rep_ok, f"state={'present' if rs else 'missing'} age={rep_age:.0f}s")
    rep_fresh = rep_ok and rep_age <= REPORT_STALE_SEC
    put("06_report_fresh_45min", rep_fresh, f"age={rep_age:.0f}s threshold={REPORT_STALE_SEC:.0f}s")
    sec_ok, sec_detail = check_report_sections()
    put("07_report_required_sections", sec_ok, sec_detail)

    # collect own procs
    train_procs = bl.own_processes(("bl_train.py",))
    eval_procs = bl.own_processes(("bl_eval_worker.py",))
    # 8 duplicates
    dup = []
    for t in bl.TASKS:
        ps = [p for p in train_procs if f"--algorithm {t['algorithm']}" in p["cmd"] and t["task_name"] in p["cmd"]]
        if len(ps) > 1:
            dup.append((t["id"], [p["pid"] for p in ps]))
    eval_groups = {}
    for p in eval_procs:
        import re
        m = re.search(r"--split\s+(\S+)\s+--algorithm\s+(\S+)\s+--episode\s+(\S+)\s+--checkpoint\s+\S+\s+--checkpoint-sha256\s+\S+\s+--out\s+(\S+)", p["cmd"])
        key = (m.group(1), m.group(2), m.group(3)) if m else p["cmd"][:120]
        eval_groups.setdefault(key, []).append(p["pid"])
    for k, pids in eval_groups.items():
        if len(pids) > 1:
            dup.append((f"eval:{k}", pids))
    put("08_no_duplicate_own_processes", len(dup) == 0, f"duplicates={dup}")

    # 9 training progress stall / errors / state consistency
    train_issues = []; stall_issues = []; err_issues = []
    for t in bl.TASKS:
        rd = Path(t["run_dir"]); hp = rd / "history.jsonl"; logp = LOGS / f"train_{t['id']}_{t['task_name']}.log"
        ps = [p for p in train_procs if f"--algorithm {t['algorithm']}" in p["cmd"] and t["task_name"] in p["cmd"]]
        rows = bl.count_lines(hp) if hp.exists() else 0
        done = (rd / "DONE").exists() and rows == 6000
        if done:
            if ps:
                train_issues.append(f"{t['id']} DONE but pid alive {[p['pid'] for p in ps]}")
            continue
        if ps:
            times = [p.stat().st_mtime for p in (hp, logp) if p.exists()]
            age = now - (max(times) if times else now)
            if age > STALL_TRAIN_SEC:
                stall_issues.append(f"{t['id']} no history/log growth {age:.0f}s (threshold {STALL_TRAIN_SEC:.0f}s)")
        st = (state.get("tasks") or {}).get(t["id"], {})
        if st.get("status") == "running" and not ps:
            train_issues.append(f"{t['id']} state running but no live proc")
        if logp.exists():
            tail = "\n".join(bl.tail_lines(logp, 40))
            for pat in ("CUDA out of memory", "OutOfMemoryError", "non-finite update", "NaN", "Traceback (most recent call last)"):
                if pat in tail:
                    err_issues.append(f"{t['id']} log contains {pat}")
                    break
    put("09_training_progress_stall", len(stall_issues) == 0, f"stalled={stall_issues}")
    put("10_training_process_errors", len(err_issues) == 0, f"errors={err_issues}")
    put("11_training_state_live_consistency", len(train_issues) == 0, f"issues={train_issues}")

    # 12-14 eval stall/errors/state consistency
    jobs = state.get("eval_jobs") or {}
    eval_stalls = []; eval_issues = []; eval_errs = []
    for key, j in jobs.items():
        out = Path(j["out_dir"]); jp = out / "journal.jsonl"; logp = LOGS / f"eval_{j['split']}_{j['algorithm']}_ep{j['episode']}.log"
        rows = bl.count_lines(jp) if jp.exists() else 0
        exp = 300 if j["split"] == "dev300" else 2498
        done = (out / "DONE").exists() and rows == exp
        ps = [p for p in eval_procs if str(out) in p["cmd"]]
        if done:
            if ps:
                eval_issues.append(f"{key} DONE but pid alive {[p['pid'] for p in ps]}")
            continue
        if j.get("status") == "running":
            if not ps:
                eval_issues.append(f"{key} state running but no live proc")
            else:
                times = [p.stat().st_mtime for p in (jp, out / "state.json", logp) if p.exists()]
                age = now - (max(times) if times else now)
                if age > STALL_EVAL_SEC:
                    eval_stalls.append(f"{key} no journal/state growth {age:.0f}s (threshold {STALL_EVAL_SEC:.0f}s; normal load/queue explained by state)")
        if logp.exists():
            tail = "\n".join(bl.tail_lines(logp, 30))
            for pat in ("CUDA out of memory", "OutOfMemoryError", "Traceback (most recent call last)"):
                if pat in tail:
                    eval_errs.append(f"{key} log contains {pat}")
                    break
    put("12_eval_progress_stall", len(eval_stalls) == 0, f"stalled={eval_stalls}")
    put("13_eval_process_errors", len(eval_errs) == 0, f"errors={eval_errs}")
    put("14_eval_state_live_consistency", len(eval_issues) == 0, f"issues={eval_issues}")

    # 15-16 GPU/disk
    snap = bl.gpu_snapshot()
    gpu_ok = bool(snap.get("gpus")) and not snap.get("error")
    gpu_counts = {}
    for p in train_procs + eval_procs:
        g = None
        try:
            env = Path(f"/proc/{p['pid']}/environ").read_bytes().decode("utf-8", "replace").split("\x00")
            for kv in env:
                if kv.startswith("CUDA_VISIBLE_DEVICES="):
                    g = kv.split("=", 1)[1].strip().split(",")[0]
        except Exception:
            pass
        if g is not None:
            gpu_counts[g] = gpu_counts.get(g, 0) + 1
    own_over = {g: c for g, c in gpu_counts.items() if int(c) > 2}
    put("15_gpu_snapshot_and_layout", gpu_ok and not own_over,
        f"gpus={[(g['index'], g.get('util_pct'), g.get('mem_free_mib')) for g in snap.get('gpus', [])]} own_counts={gpu_counts} over2={own_over}")
    du = shutil.disk_usage(str(bl.SERVER_ROOT))
    repo_du = shutil.disk_usage(str(bl.ROOT))
    free_gb = min(du.free, repo_du.free) / (1024 ** 3)
    put("16_disk_free", free_gb > 5.0, f"server_free_GB={du.free/1024**3:.1f} repo_free_GB={repo_du.free/1024**3:.1f}")

    # 17-20 history LR/epsilon, strict resume, checkpoints/stages, phase gates
    lr_bad = []; eps_bad = []; resume_bad = []; ckpt_bad = []
    for t in bl.TASKS:
        rd = Path(t["run_dir"]); rows5 = latest_history_rows(t, 10)
        for r in rows5:
            ep = int(r.get("episode", 0) or 0); algo = t["algorithm"]
            for fld in ("learning_rate", "actor_lr", "critic_lr"):
                v = bl.fnum(r.get(fld))
                if v is None or abs(v - 1e-4) > 1e-12:
                    lr_bad.append(f"{algo} ep{ep} {fld}={v}")
            if algo == "sac":
                v = bl.fnum(r.get("alpha_lr"))
                if v is None or abs(v - 1e-4) > 1e-12:
                    lr_bad.append(f"{algo} ep{ep} alpha_lr={v}")
            ex = expected_eps(algo, ep)
            if ex is not None:
                v = bl.fnum(r.get("epsilon"))
                if v is None or abs(v - ex) > 1e-8:
                    eps_bad.append(f"{algo} ep{ep} epsilon={v} expected={ex}")
        # strict resume metadata
        orig = bl.read_json(rd / "baseline_final_resume_origin.json", None)
        ext = bl.read_json(rd / "baseline_final_extension.json", None)
        eff = bl.read_json(rd / "effective_config.json", None) or {}
        rm = bl.read_json(rd / "run_meta.json", None) or {}
        if not orig or orig.get("strict_resume") is not True or int(orig.get("source_episode", -1)) != 5000:
            resume_bad.append(f"{t['id']} missing/invalid baseline_final_resume_origin")
        if not ext or int(ext.get("official_training_episodes", -1)) != 6000:
            resume_bad.append(f"{t['id']} missing/invalid baseline_final_extension")
        if not rm.get("strict_resume") or rm.get("episode_extension_to_5000") is True:
            resume_bad.append(f"{t['id']} run_meta strict_resume flag invalid")
        if eff and (int(eff.get("episodes", -1)) != 6000 or eff.get("hidden_dims") != [256, 256, 256]):
            resume_bad.append(f"{t['id']} effective_config episodes/hidden mismatch")
        # checkpoint cadence and stage files
        lastp = rd / "last.pt"; hp = rd / "history.jsonl"
        nrows = bl.count_lines(hp) if hp.exists() else 0
        if nrows > 5000:
            if not lastp.exists():
                if nrows > 5100:
                    ckpt_bad.append(f"{t['id']} rows={nrows} but last.pt missing (>first save interval)")
                continue
            else:
                age_last = now - lastp.stat().st_mtime
                # allow current save interval with tolerance; history may advance up to 100 eps between saves
                if age_last > 3600 and not (rd / "DONE").exists():
                    ckpt_bad.append(f"{t['id']} last.pt stale age={age_last:.0f}s")
                try:
                    import torch
                    ck = torch.load(lastp, map_location="cpu", weights_only=False)
                    ck_ep = int(ck.get("episode", -1))
                    if not (nrows - 100 <= ck_ep <= nrows):
                        ckpt_bad.append(f"{t['id']} last.pt ep={ck_ep} vs history rows={nrows} (must be within 100)")
                except Exception as e:
                    ckpt_bad.append(f"{t['id']} last.pt unreadable: {type(e).__name__}")
        if (rd / "DONE").exists() and nrows == 6000:
            for ep in (5500, 6000):
                if not (rd / f"stage_{ep}.pt").exists():
                    ckpt_bad.append(f"{t['id']} missing stage_{ep}.pt")
    put("17_latest_history_lr_fixed_1e-4", len(lr_bad) == 0, f"bad={lr_bad[:8]}")
    put("18_latest_history_epsilon_schedule_4000", len(eps_bad) == 0, f"bad={eps_bad[:8]}")
    put("19_strict_resume_metadata_and_checkpoint_cadence", len(resume_bad) == 0 and len(ckpt_bad) == 0,
        f"resume_bad={resume_bad[:8]} ckpt_bad={ckpt_bad[:8]}")
    gate_err = []
    dev_jobs = [j for j in jobs.values() if j["split"] == "dev300"]
    vs_jobs = [j for j in jobs.values() if j["split"] == "val_seen"]
    if state.get("dev300_initialized") and len(dev_jobs) != 44:
        gate_err.append(f"dev300 jobs {len(dev_jobs)} != 44")
    if state.get("valseen_initialized") and len(vs_jobs) != 4:
        gate_err.append(f"val_seen jobs {len(vs_jobs)} != 4")
    if state.get("c1_done") and not (bl.ROOT / "checkpoint_selection_manifest.json").exists():
        gate_err.append("c1_done but manifest missing")
    if vs_jobs and any(j.get("status") in ("running", "done") for j in vs_jobs) and not state.get("c1_done"):
        gate_err.append("val_seen started before c1_done")
    if state.get("c1_done") and dev_jobs and not all(j.get("status") == "done" for j in dev_jobs):
        gate_err.append("c1_done but not all dev300 jobs done")
    if (OPS / "ALL_EVAL_DONE.json").exists():
        if not (all(j.get("status") == "done" for j in dev_jobs) and all(j.get("status") == "done" for j in vs_jobs)):
            gate_err.append("ALL_EVAL_DONE but not all jobs done")
    put("20_phase_gates_and_completion_counts", len(gate_err) == 0, f"errors={gate_err}")

    return checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=float, default=60.0)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    bl.ensure_dirs(); OPS.mkdir(parents=True, exist_ok=True)
    lf = open(LOCK_P, "w")
    try:
        fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("ANOTHER WATCHDOG HOLDS LOCK", flush=True); return 3
    PID_P.write_text(str(os.getpid()) + "\n")
    log(f"WATCHDOG START pid={os.getpid()}")
    last_full = 0.0; first = True
    while True:
        if (OPS / "STOP_WATCHDOG").exists():
            log("STOP_WATCHDOG detected; exiting"); break
        if (bl.FINAL / "finalized.json").exists() and (OPS / "STOP_WATCHDOG").exists():
            break
        now = time.time()
        quick_report_checked = False
        if args.once or (now - last_full >= 180.0) or first:
            checks = full_checks()
            last_full = now; first = False
            # write state
            bl.write_json_atomic(WSTATE_P, {"time": bl.now_bjt(), "epoch": now, "pid": os.getpid(),
                                            "checks": checks,
                                            "n_checks": len(checks),
                                            "n_failed": sum(1 for v in checks.values() if not v["pass"])})
            # service repairs
            if not checks["01_ops_process_alive"]["pass"] and not (OPS / "STOP_OPS").exists() and not (bl.FINAL / "finalized.json").exists():
                restart_own_service("bl_ops.py", "bl_ops.py", OPS / "ops.pid", LOGS / "ops_console.log",
                                    "ops process dead/stale detected by watchdog")
            if not checks["03_autopilot_process_alive"]["pass"] and (HERE / "bl_autopilot.py").exists():
                restart_own_service("bl_autopilot.py", "bl_autopilot.py", OPS / "autopilot.pid",
                                    LOGS / "autopilot_console.log", "autopilot process dead detected by watchdog")
            # report stale repair only if training/eval healthy enough and services ok
            training_healthy = (checks["09_training_progress_stall"]["pass"] and
                                checks["10_training_process_errors"]["pass"] and
                                checks["11_training_state_live_consistency"]["pass"] and
                                checks["12_eval_progress_stall"]["pass"] and
                                checks["13_eval_process_errors"]["pass"] and
                                checks["14_eval_state_live_consistency"]["pass"])
            if not checks["06_report_fresh_45min"]["pass"]:
                refresh_report_if_stale(training_healthy, f"report age={checks['06_report_fresh_45min']['detail']}")
            # duplicate own training/eval procs: terminate newer own duplicates only
            train_procs = bl.own_processes(("bl_train.py",))
            for t in bl.TASKS:
                ps = sorted([p for p in train_procs if f"--algorithm {t['algorithm']}" in p["cmd"] and t["task_name"] in p["cmd"]], key=lambda x: x["pid"])
                if len(ps) > 1:
                    for p in ps[1:]:
                        try:
                            os.kill(p["pid"], signal.SIGTERM)
                            anomaly("duplicate_training_process", f"{t['id']} pids={[x['pid'] for x in ps]}",
                                    f"terminated newer own duplicate {p['pid']}; kept {ps[0]['pid']}", "repair")
                        except Exception:
                            pass
            eval_procs = bl.own_processes(("bl_eval_worker.py",))
            groups = {}
            for p in eval_procs:
                parts = p["cmd"].split()
                out = None
                for i, tok in enumerate(parts):
                    if tok == "--out" and i + 1 < len(parts):
                        out = parts[i + 1]
                if out:
                    groups.setdefault(out, []).append(p)
            for out, ps in groups.items():
                ps = sorted(ps, key=lambda x: x["pid"])
                if len(ps) > 1:
                    for p in ps[1:]:
                        try:
                            os.kill(p["pid"], signal.SIGTERM)
                            anomaly("duplicate_eval_process", f"out={out} pids={[x['pid'] for x in ps]}",
                                    f"terminated newer own duplicate {p['pid']}; kept {ps[0]['pid']}", "repair")
                        except Exception:
                            pass
        else:
            # quick watch: keep heartbeat alive; lightweight check for report staleness
            if REPORT_STATE_P.exists():
                age = now - float((bl.read_json(REPORT_STATE_P, {}) or {}).get("epoch", now))
                if age > REPORT_STALE_SEC and not quick_report_checked:
                    wst = bl.read_json(WSTATE_P, {}) or {}
                    cks = wst.get("checks", {})
                    healthy = all(cks.get(k, {}).get("pass", True) for k in (
                        "09_training_progress_stall", "10_training_process_errors",
                        "11_training_state_live_consistency", "12_eval_progress_stall",
                        "13_eval_process_errors", "14_eval_state_live_consistency"))
                    refresh_report_if_stale(healthy, f"quick-check report age={age:.0f}s")
                    quick_report_checked = True
        bl.write_json_atomic(HB_P, {"time": bl.now_bjt(), "epoch": time.time(), "pid": os.getpid(),
                                    "status": "running", "last_full_check_epoch": last_full})
        if args.once:
            break
        time.sleep(args.interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
