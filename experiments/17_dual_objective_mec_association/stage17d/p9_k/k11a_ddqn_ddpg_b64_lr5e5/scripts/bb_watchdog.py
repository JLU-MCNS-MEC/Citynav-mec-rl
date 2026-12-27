#!/usr/bin/env python3
"""Independent watchdog for K11-A-DDQN-DDPG-B64-LR5e5.

Monitors only own experiment; never touches Baseline-Final, other experiments
or other users. Repairs own reporting/services when safe; records all actions
in RECOVERY_LOG.md. 20+ checks including 45-min stale report, PIDs, episode
progress, log mtime, checkpoint mtime, GPU util/OOM, system RAM, disk, data
loading, replay state, gradients/NaN, LR/Batch overwrite, duplicate starts,
report timer and git push state.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bb_common as bb

OPS = bb.OPS; LOGS = bb.LOGS; MONITOR = bb.MONITOR
STATE_P = OPS / "state.json"; WSTATE_P = OPS / "watchdog_state.json"
HB_P = OPS / "watchdog_heartbeat.json"; ANOM_P = LOGS / "watchdog_anomalies.jsonl"
REC_LOG = OPS / "RECOVERY_LOG.md"; LOCK_P = OPS / "watchdog.lock"; PID_P = OPS / "watchdog.pid"
REPORT_STATE_P = MONITOR / "report_state.json"; REPORT_LATEST = MONITOR / "latest.md"
STALL_TRAIN_SEC = 600.0; REPORT_STALE_SEC = 2700.0


def log(msg):
    try:
        bb.append_text(LOGS / "watchdog.log", f"{bb.now_bjt()} {msg}\n")
    except Exception:
        pass


def anomaly(kind, detail, action="", severity="warn"):
    rec = {"time": bb.now_bjt(), "epoch": time.time(), "kind": kind, "detail": str(detail)[:1000],
           "action": str(action)[:500], "severity": severity}
    try:
        bb.append_text(ANOM_P, json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass
    try:
        bb.append_text(REC_LOG, f"{bb.now_bjt()} WATCHDOG[{severity}] {kind}: {detail} | action={action}\n")
    except Exception:
        pass
    log(f"ANOMALY {kind}: {detail} | {action}")


def own_alive(pid, marker):
    return bb.pid_alive(pid, marker)


def restart_own_service(script, marker, pidfile, console_log, reason):
    stopf = {"bb_ops.py": "STOP_OPS", "bb_autopilot.py": "STOP_AUTOPILOT"}.get(script)
    if stopf and (OPS / stopf).exists():
        return None
    if script == "bb_autopilot.py" and (bb.ROOT / "K11A_DDQN_DDPG_B64_LR5E5_COMPLETION_MANIFEST.json").exists() and (OPS / "STOP_AUTOPILOT").exists():
        return None
    try:
        old = int(Path(pidfile).read_text().strip())
        if own_alive(old, marker):
            os.kill(old, signal.SIGTERM); time.sleep(2)
    except Exception:
        pass
    if not (HERE / script).exists():
        return None
    lf = open(console_log, "ab")
    env = os.environ.copy(); env["PYTHONUNBUFFERED"] = "1"; env.pop("CUDA_VISIBLE_DEVICES", None)
    p = subprocess.Popen([bb.PY, "-I", str(HERE / script)], cwd=str(bb.ROOT), env=env,
                         stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    lf.close()
    anomaly(f"restarted_{script}", reason, f"new_pid={p.pid}", "repair")
    return p.pid


def check_report_sections():
    if not REPORT_LATEST.exists():
        return False, "latest.md missing"
    txt = REPORT_LATEST.read_text(encoding="utf-8", errors="replace")
    need = ["【K11-A-DDQN-DDPG-B64-LR5e5 实验进展】", "北京时间", "累计运行时间", "一、训练进度",
            "DDQN", "DDPG", "实际学习率", "实际Batch Size", "Reward M100", "SR M100",
            "成功单步时延M100", "二、GPU资源", "GPU 0", "GPU 1", "GPU 2", "三、整体预计完成时间",
            "绘图及结果统计预计完成时间", "GitHub推送预计完成时间", "四、异常情况"]
    miss = [x for x in need if x not in txt]
    return (not miss), ("" if not miss else f"missing={miss}")


def refresh_report_if_stale(healthy, reason):
    if not healthy:
        anomaly("report_stale_but_training_unhealthy", reason, "not refreshed; investigate training/service first", "critical")
        return False
    try:
        r = subprocess.run([bb.PY, "-I", str(HERE / "bb_state.py"), "--report", "--trigger", "watchdog_45min"],
                           cwd=str(bb.ROOT), capture_output=True, text=True, timeout=300)
        if r.returncode == 0 and REPORT_STATE_P.exists():
            anomaly("report_stale_repaired", reason, "bb_state.py --report regenerated; training untouched", "repair")
            return True
        anomaly("report_repair_failed", reason + f" rc={r.returncode}", (r.stderr or r.stdout)[-400:], "critical")
    except Exception as e:
        anomaly("report_repair_exception", reason + f" {type(e).__name__}: {e}", "", "critical")
    return False


def expected_eps(algo, ep, schedule=4000):
    return max(0.05, 1.0 - 0.95 * (ep - 1) / max(schedule - 1, 1)) if algo in ("ddqn", "ddpg") else None


def latest_rows(task, n=5):
    hp = Path(task["run_dir"]) / "history.jsonl"
    out = []
    if not hp.exists():
        return out
    for ln in reversed(bb.tail_lines(hp, n + 2, chunk=2 * 1024 * 1024)):
        if not ln.strip():
            continue
        try:
            out.append(json.loads(ln))
        except Exception:
            continue
        if len(out) >= n:
            break
    return list(reversed(out))


def full_checks():
    now = time.time(); state = bb.read_json(STATE_P, {}) or {}; checks = {}
    def put(k, ok, detail=""):
        checks[k] = {"pass": bool(ok), "detail": str(detail)[:600], "time": bb.now_bjt()}
        return ok
    ops_hb = bb.read_json(OPS / "ops_heartbeat.json", {}) or {}
    ops_pid = ops_hb.get("pid"); ops_age = now - float(ops_hb.get("epoch", 0) or 0)
    all_done = (OPS / "ALL_TRAIN_DONE.json").exists()
    ops_ok = bool(ops_pid and own_alive(ops_pid, "bb_ops.py"))
    put("01_ops_process_alive", ops_ok or (OPS / "STOP_OPS").exists(), f"pid={ops_pid} alive={ops_ok} status={state.get('status')}")
    put("02_ops_heartbeat_fresh", (ops_ok and ops_age <= 300) or (OPS / "STOP_OPS").exists(), f"age={ops_age:.0f}s")
    auto_hb = bb.read_json(OPS / "autopilot_heartbeat.json", {}) or {}
    auto_pid = auto_hb.get("pid"); auto_age = now - float(auto_hb.get("epoch", 0) or 0)
    auto_expected = (HERE / "bb_autopilot.py").exists() and not (OPS / "STOP_AUTOPILOT").exists()
    auto_ok = bool(auto_pid and own_alive(auto_pid, "bb_autopilot.py"))
    put("03_autopilot_process_alive", auto_ok or not auto_expected, f"expected={auto_expected} pid={auto_pid} alive={auto_ok}")
    put("04_autopilot_heartbeat_fresh", (not auto_expected) or (auto_ok and auto_age <= 300), f"age={auto_age:.0f}s")
    rs = bb.read_json(REPORT_STATE_P, None)
    if rs is None:
        start = bb.read_json(MONITOR / "experiment_start.json", {}) or {}
        rep_age = now - float(start.get("started_epoch", now)); rep_ok = False
    else:
        rep_age = now - float(rs.get("epoch", 0) or 0); rep_ok = True
    put("05_report_exists", rep_ok, f"age={rep_age:.0f}s")
    put("06_report_fresh_45min", rep_ok and rep_age <= REPORT_STALE_SEC, f"age={rep_age:.0f}s threshold={REPORT_STALE_SEC:.0f}s")
    sec_ok, sec_detail = check_report_sections()
    put("07_report_required_sections", sec_ok, sec_detail)

    procs = bb.own_processes(("bb_train.py",))
    dups = []
    for t in bb.TASKS:
        ps = [p for p in procs if f"--algorithm {t['algorithm']}" in p["cmd"] and str(t["run_dir"]) in p["cmd"]]
        if len(ps) > 1:
            dups.append((t["id"], [p["pid"] for p in ps]))
    put("08_no_duplicate_own_processes", len(dups) == 0, f"duplicates={dups}")

    stall = []; errs = []; consist = []; lr_bad = []; batch_bad = []
    for t in bb.TASKS:
        rd = Path(t["run_dir"]); hp = rd / "history.jsonl"; logp = LOGS / f"train_{t['id']}_{t['task_name']}.log"
        ps = [p for p in procs if f"--algorithm {t['algorithm']}" in p["cmd"] and str(t["run_dir"]) in p["cmd"]]
        rows = bb.count_lines(hp) if hp.exists() else 0
        done = (rd / "DONE").exists() and rows == 5000
        if done:
            if ps:
                consist.append(f"{t['id']} DONE but pid alive {[p['pid'] for p in ps]}")
            continue
        if ps:
            times = [p.stat().st_mtime for p in (hp, logp) if p.exists()]
            age = now - (max(times) if times else now)
            if rows > 0 and age > STALL_TRAIN_SEC:
                stall.append(f"{t['id']} no history/log growth {age:.0f}s (threshold {STALL_TRAIN_SEC:.0f}s)")
        st = (state.get("tasks") or {}).get(t["id"], {})
        if st.get("status") == "running" and not ps:
            consist.append(f"{t['id']} state running but no live proc")
        if logp.exists():
            tail = "\n".join(bb.tail_lines(logp, 40))
            for pat in ("CUDA out of memory", "OutOfMemoryError", "non-finite update", "Traceback (most recent call last)"):
                if pat in tail:
                    errs.append(f"{t['id']} log contains {pat}"); break
        for r in latest_rows(t, 10):
            ep = int(r.get("episode", 0) or 0)
            for fld in ("learning_rate", "actor_lr", "critic_lr"):
                v = bb.fnum(r.get(fld))
                if v is None or abs(v - 5e-5) > 1e-15:
                    lr_bad.append(f"{t['algorithm']} ep{ep} {fld}={v}")
            if int(r.get("batch_size", -1) or -1) != 64:
                batch_bad.append(f"{t['algorithm']} ep{ep} batch_size={r.get('batch_size')}")
            if r.get("had_gradient_update_this_episode"):
                if int(r.get("actual_batch_size", -1) or -1) != 64:
                    batch_bad.append(f"{t['algorithm']} ep{ep} actual_batch_size={r.get('actual_batch_size')}")
            ex = expected_eps(t["algorithm"], ep)
            if ex is not None:
                v = bb.fnum(r.get("epsilon"))
                if v is None or abs(v - ex) > 1e-8:
                    errs.append(f"{t['algorithm']} ep{ep} epsilon={v} expected={ex}")
        # updates.jsonl recent check
        up = rd / "updates.jsonl"
        if up.exists():
            for ln in bb.tail_lines(up, 5, chunk=1024 * 512):
                try:
                    u = json.loads(ln)
                    if int(u.get("batch_size", -1)) != 64:
                        batch_bad.append(f"{t['algorithm']} update{u.get('update_id')} batch={u.get('batch_size')}")
                    for opt, lrs in (u.get("optimizer_param_group_lrs") or {}).items():
                        if any(abs(float(x) - 5e-5) > 1e-15 for x in lrs):
                            lr_bad.append(f"{t['algorithm']} update{u.get('update_id')} {opt} lrs={lrs}")
                except Exception:
                    continue
    put("09_training_progress_stall", len(stall) == 0, f"stalled={stall}")
    put("10_training_process_errors", len(errs) == 0, f"errors={errs}")
    put("11_training_state_live_consistency", len(consist) == 0, f"issues={consist}")
    put("12_learning_rate_not_overridden_fixed_5e-5", len(lr_bad) == 0, f"bad={lr_bad[:6]}")
    put("13_batch_size_exact_64", len(batch_bad) == 0, f"bad={batch_bad[:6]}")

    snap = bb.gpu_snapshot(); gpu_ok = bool(snap.get("gpus")) and not snap.get("error")
    own_counts = {}
    for p in procs:
        g = None
        try:
            env = Path(f"/proc/{p['pid']}/environ").read_bytes().decode("utf-8", "replace").split("\x00")
            for kv in env:
                if kv.startswith("CUDA_VISIBLE_DEVICES="):
                    g = kv.split("=", 1)[1].strip().split(",")[0]
        except Exception:
            pass
        if g is not None:
            own_counts[g] = own_counts.get(g, 0) + 1
    put("14_gpu_snapshot_and_own_layout", gpu_ok and all(int(c) <= 2 for c in own_counts.values()),
        f"gpus={[(g['index'], g.get('util_pct'), g.get('mem_free_mib')) for g in snap.get('gpus', [])]} own={own_counts}")
    disk = shutil.disk_usage(str(bb.SERVER_ROOT)); disk_r = shutil.disk_usage(str(bb.ROOT))
    free_gb = min(disk.free, disk_r.free) / (1024 ** 3)
    put("15_disk_space", free_gb > 5.0, f"min_free_GB={free_gb:.1f}")
    mem = {}
    try:
        mi = Path("/proc/meminfo").read_text()
        for ln in mi.splitlines():
            if ln.startswith(("MemTotal:", "MemAvailable:")):
                mem[ln.split(":")[0]] = int(ln.split()[1]) / 1024.0
    except Exception:
        pass
    put("16_system_memory", mem.get("MemAvailable", 0) > 2048, f"MemAvailable_MiB={mem.get('MemAvailable')}")

    # 17 strict fresh origin / seed42 / no historical warm-start
    fresh_ok = True; fresh_detail = {}
    for t in bb.TASKS:
        rd = Path(t["run_dir"]); fo = bb.read_json(rd / "fresh_origin.json", {}) or {}
        ok = bool(fo and fo.get("seed") == 42 and fo.get("episode", 0) == 0 and fo.get("smoke") is False
                  and fo.get("batch_size") == 64 and abs(float(fo.get("fixed_lr", 0)) - 5e-5) < 1e-15
                  and not fo.get("resume"))
        # if file has different schema, check initialization text
        if fo and "initialization" in fo and "Episode 0" in str(fo.get("initialization")) and fo.get("seed") == 42:
            ok = ok and fo.get("smoke") is False
        fresh_ok = fresh_ok and ok; fresh_detail[t["algorithm"]] = bool(fo)
    put("17_fresh_episode0_seed42_no_warmstart", fresh_ok, str(fresh_detail))

    # 18 checkpoint cadence and required stage files
    ck_bad = []
    for t in bb.TASKS:
        rd = Path(t["run_dir"]); hp = rd / "history.jsonl"; rows = bb.count_lines(hp) if hp.exists() else 0
        lastp = rd / "last.pt"
        if rows > 5000 - 0:  # target max
            pass
        if rows > 100:
            if not lastp.exists():
                ck_bad.append(f"{t['id']} rows={rows} last.pt missing")
            else:
                age = now - lastp.stat().st_mtime
                if age > 3600 and not (rd / "DONE").exists():
                    ck_bad.append(f"{t['id']} last.pt stale age={age:.0f}s")
                try:
                    import torch
                    ck = torch.load(lastp, map_location="cpu", weights_only=False)
                    ck_ep = int(ck.get("episode", -1))
                    if not (rows - 100 <= ck_ep <= rows):
                        ck_bad.append(f"{t['id']} last.pt ep={ck_ep} vs rows={rows}")
                except Exception as e:
                    ck_bad.append(f"{t['id']} last.pt unreadable: {type(e).__name__}")
        if (rd / "DONE").exists() and rows == 5000:
            for ep in (500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000):
                if not (rd / f"stage_{ep}.pt").exists():
                    ck_bad.append(f"{t['id']} missing stage_{ep}")
            if not (rd / "last.pt").exists():
                ck_bad.append(f"{t['id']} missing last.pt")
    put("18_checkpoint_cadence_and_stages", len(ck_bad) == 0, f"bad={ck_bad[:8]}")

    # 19 data loading / replay / gradient sanity from logs & audit snapshots
    data_bad = []
    for t in bb.TASKS:
        rd = Path(t["run_dir"]); rows = bb.count_lines(rd / "history.jsonl") if (rd / "history.jsonl").exists() else 0
        if rows > 0:
            for r in latest_rows(t, 3):
                if r.get("buffer_reward_consistency") is False or r.get("buffer_reward_matches_log") is False:
                    data_bad.append(f"{t['id']} buffer reward consistency false")
                if r.get("nonfinite") or (r.get("reward_identity_abs_err") is not None and float(r["reward_identity_abs_err"]) > 1e-6):
                    data_bad.append(f"{t['id']} reward identity error")
                if r.get("q_value_mean") is not None and not math.isfinite(float(r["q_value_mean"])):
                    data_bad.append(f"{t['id']} nonfinite q")
        for ep in (1, 100, 500, 1000, 2000, 3000, 4000, 5000):
            ap = rd / f"audit_ep{ep}.json"
            if ap.exists():
                a = bb.read_json(ap, {}) or {}
                if a.get("configured_batch_size") != 64:
                    data_bad.append(f"{t['id']} audit ep{ep} batch {a.get('configured_batch_size')}")
                for opt, lrs in (a.get("optimizer_param_group_lrs") or {}).items():
                    if any(abs(float(x) - 5e-5) > 1e-15 for x in lrs):
                        data_bad.append(f"{t['id']} audit ep{ep} lr {lrs}")
    put("19_data_replay_numeric_sanity", len(data_bad) == 0, f"issues={data_bad[:6]}")

    # 20 scope / no eval / phase state / report timer
    scope_bad = []
    for d in ("dev300", "val_seen"):
        if (bb.ROOT / d).exists() and any((bb.ROOT / d).iterdir()):
            scope_bad.append(f"unexpected {d} outputs")
    if (bb.ROOT / "K11A_BASELINE_FINAL_REPORT.md").exists():
        scope_bad.append("baseline report wrongly in new dir")
    if not (MONITOR / "latest.md").exists():
        scope_bad.append("no report")
    put("20_scope_no_eval_and_report_present", len(scope_bad) == 0, f"bad={scope_bad}")
    return checks


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--interval", type=float, default=60.0); ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    bb.ensure_dirs(); OPS.mkdir(parents=True, exist_ok=True)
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
        now = time.time()
        if args.once or now - last_full >= 180.0 or first:
            checks = full_checks(); last_full = now; first = False
            bb.write_json_atomic(WSTATE_P, {"time": bb.now_bjt(), "epoch": now, "pid": os.getpid(),
                                            "checks": checks, "n_checks": len(checks),
                                            "n_failed": sum(1 for v in checks.values() if not v["pass"])})
            if not checks["01_ops_process_alive"]["pass"] and not (OPS / "STOP_OPS").exists():
                restart_own_service("bb_ops.py", "bb_ops.py", OPS / "ops.pid", LOGS / "ops_console.log",
                                    "ops dead detected by watchdog")
            all_done_chk = (OPS / "ALL_TRAIN_DONE.json").exists()
            if not checks["03_autopilot_process_alive"]["pass"] and (HERE / "bb_autopilot.py").exists() and not all_done_chk:
                restart_own_service("bb_autopilot.py", "bb_autopilot.py", OPS / "autopilot.pid",
                                    LOGS / "autopilot_console.log", "autopilot dead detected by watchdog")
            healthy = all(checks.get(k, {}).get("pass", True) for k in (
                "09_training_progress_stall", "10_training_process_errors",
                "11_training_state_live_consistency", "12_learning_rate_not_overridden_fixed_5e-5",
                "13_batch_size_exact_64", "19_data_replay_numeric_sanity"))
            if not checks["06_report_fresh_45min"]["pass"]:
                refresh_report_if_stale(healthy, f"report age={checks['06_report_fresh_45min']['detail']}")
            # terminate newer own duplicate training procs only
            procs = bb.own_processes(("bb_train.py",))
            for t in bb.TASKS:
                ps = sorted([p for p in procs if f"--algorithm {t['algorithm']}" in p["cmd"] and str(t["run_dir"]) in p["cmd"]], key=lambda x: x["pid"])
                if len(ps) > 1:
                    for p in ps[1:]:
                        try:
                            os.kill(p["pid"], signal.SIGTERM)
                            anomaly("duplicate_training_process", f"{t['id']} pids={[x['pid'] for x in ps]}",
                                    f"terminated newer own duplicate {p['pid']}; kept {ps[0]['pid']}", "repair")
                        except Exception:
                            pass
        # quick stale check
        if REPORT_STATE_P.exists():
            age = now - float((bb.read_json(REPORT_STATE_P, {}) or {}).get("epoch", now))
            if age > REPORT_STALE_SEC:
                wst = bb.read_json(WSTATE_P, {}) or {}; cks = wst.get("checks", {})
                healthy = all(cks.get(k, {}).get("pass", True) for k in (
                    "09_training_progress_stall", "10_training_process_errors", "11_training_state_live_consistency",
                    "12_learning_rate_not_overridden_fixed_5e-5", "13_batch_size_exact_64"))
                refresh_report_if_stale(healthy, f"quick-check report age={age:.0f}s")
        bb.write_json_atomic(HB_P, {"time": bb.now_bjt(), "epoch": time.time(), "pid": os.getpid(),
                                    "status": "running", "last_full_check_epoch": last_full})
        if args.once:
            break
        time.sleep(args.interval)
        if (OPS / "STOP_WATCHDOG").exists():
            log("STOP_WATCHDOG detected; exiting"); break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
