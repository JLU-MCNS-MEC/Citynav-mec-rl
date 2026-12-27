#!/usr/bin/env python3
"""Independent watchdog for K11-A-PPO-E-LR5 (checks every ~5 min, repairs own reporting/ops only)."""
from __future__ import annotations

import fcntl
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pe_common as pc

STATE_P = pc.OPS / "watchdog_state.json"
HB_P = pc.OPS / "watchdog_heartbeat.json"
LOCK_P = pc.OPS / "watchdog.lock"
PID_P = pc.OPS / "watchdog.pid"
ANOM_P = pc.LOGS / "watchdog_anomalies.jsonl"
REC_LOG = pc.LOGS / "RECOVERY_LOG.md"


def log(msg):
    try:
        with open(pc.LOGS / "watchdog.log", "a", encoding="utf-8") as f:
            f.write(f"{pc.now_bjt()} {msg}\n")
    except Exception:
        pass
    print(f"{pc.now_bjt()} {msg}", flush=True)


def rec(msg):
    try:
        with open(REC_LOG, "a", encoding="utf-8") as f:
            f.write(f"- {pc.now_bjt()} WATCHDOG {msg}\n")
    except Exception:
        pass
    log(msg)


def tail_text(path, n=100):
    p = Path(path)
    if not p.exists(): return ""
    try:
        with open(p, "rb") as f:
            f.seek(0, os.SEEK_END); size = f.tell(); f.seek(max(0, size - 200000))
            return f.read().decode("utf-8", "replace")[-200000:]
    except Exception:
        return ""


def log_since_last_launch(path, n=400):
    """Return only the current launch segment of an append-only training log.

    Historical OOM tracebacks from earlier failed launch attempts remain in the
    log file (audit trail) and must not be attributed to the current live run.
    """
    txt = tail_text(path, n)
    idx = txt.rfind("LAUNCH gpu=")
    if idx != -1:
        start = txt.rfind("===== [", 0, idx)
        if start != -1:
            return txt[start:]
    return txt


def run_state_report(trigger):
    r = subprocess.run([pc.PY, "-I", str(pc.ROOT / "scripts/pe_state.py"), "--report", "--trigger", trigger],
                       cwd=str(pc.ROOT), capture_output=True, text=True, timeout=120)
    return r.returncode == 0, (r.stderr or r.stdout)[-300:]


def main():
    pc.ensure_dirs()
    lf = open(LOCK_P, "w")
    try:
        fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("ANOTHER PE WATCHDOG HOLDS LOCK", flush=True); return 3
    PID_P.write_text(str(os.getpid()) + "\n")
    log(f"WATCHDOG START pid={os.getpid()}")
    full_n = 0
    while True:
        if (pc.OPS / "STOP_WATCHDOG").exists():
            log("STOP_WATCHDOG detected; exiting"); break
        try:
            t0 = time.time()
            checks = {}
            def put(name, ok, detail=""):
                checks[name] = {"pass": bool(ok), "detail": str(detail), "time": pc.now_bjt()}
            state = pc.read_json(pc.OPS / "state.json", {}) or {}
            ops_hb = pc.read_json(pc.OPS / "ops_heartbeat.json", {}) or {}
            ops_pid = pc.read_json(pc.OPS / "ops.pid", {})
            try: ops_pid = int((pc.OPS / "ops.pid").read_text().strip())
            except Exception: ops_pid = None
            ops_ok = pc.pid_alive(ops_pid, "pe_ops.py")
            ops_age = time.time() - float(ops_hb.get("epoch", 0) or 0) if ops_hb else 1e9
            stop_ops = (pc.OPS / "STOP_OPS").exists()
            put("01_ops_process_alive", ops_ok or stop_ops, f"pid={ops_pid} alive={ops_ok} status={state.get('status')}")
            put("02_ops_heartbeat_fresh", (ops_ok and ops_age <= 300) or stop_ops, f"age={ops_age:.0f}s")
            # own processes / duplicates
            tr = pc.own_training_processes(); ev = pc.own_eval_processes()
            seen_t = {}; dup_t = []
            for p in tr:
                toks = p["cmd"].split(); tid = None
                for i, t in enumerate(toks):
                    if t == "--task" and i + 1 < len(toks): tid = toks[i + 1]; break
                if tid in seen_t: dup_t.append(tid)
                seen_t[tid] = p["pid"]
            put("03_no_duplicate_own_training", len(dup_t) == 0, f"tasks={seen_t} duplicates={dup_t}")
            seen_e = {}; dup_e = []
            for p in ev:
                toks = p["cmd"].split()
                def av(flag):
                    for i, t in enumerate(toks):
                        if t == flag and i + 1 < len(toks): return toks[i + 1]
                    return None
                key = (av("--split"), av("--task"), av("--episode"))
                if key in seen_e: dup_e.append(key)
                seen_e[key] = p["pid"]
            put("04_no_duplicate_own_eval", len(dup_e) == 0, f"eval={seen_e} duplicates={dup_e}")
            # training progress / errors / lr / NaN
            stall = []; errs = []; lrbad = []; nanbad = []; ckbad = []
            for tid in pc.TASK_ID_ORDER:
                t = pc.task_by_id(tid); rd = Path(t["run_dir"]); d = state.get("tasks", {}).get(tid, {})
                hp = rd / "history.jsonl"
                st = d.get("status")
                if st == "running":
                    if not pc.pid_alive(d.get("pid"), "pe_train.py"):
                        errs.append(f"{tid}: process {d.get('pid')} dead")
                    if hp.exists():
                        age = time.time() - hp.stat().st_mtime
                        if age > 600 and not (rd / "DONE").exists():
                            stall.append(f"{tid}: history mtime age={age:.0f}s")
                    else:
                        stall.append(f"{tid}: history missing")
                    logtxt = log_since_last_launch(pc.LOGS / f"train_{tid}.log", 400)
                    for pat in ("CUDA out of memory", "Traceback (most recent call last)", "NUMERIC_FAILURE", "non-finite"):
                        if pat in logtxt: errs.append(f"{tid}: current-run log contains {pat}")
                    rows = tail_text(hp, 40).splitlines()[-20:]
                    for ln in rows:
                        try:
                            r = json.loads(ln)
                        except Exception:
                            continue
                        exp_lr = pc.lr_for_task(t, int(r.get("episode", 0)))
                        got = r.get("learning_rate")
                        if got is None or abs(float(got) - exp_lr) > 1e-12:
                            lrbad.append(f"{tid} ep{r.get('episode')}: {got} vs {exp_lr}")
                        for k in ("episode_reward", "avg_single_step_latency_ms", "learning_rate"):
                            v = r.get(k)
                            if isinstance(v, float) and not math.isfinite(v): nanbad.append(f"{tid} ep{r.get('episode')} {k}")
                        if bool(r.get("success")) and int(r.get("valid_mec_service_count", 0)) <= 0:
                            nanbad.append(f"{tid} ep{r.get('episode')} success T=0")
                        if bool(r.get("dominance_mask")) and int(r.get("update_count", 0)) >= 0:
                            pass
                    if hp.exists() and pc.count_lines(hp) > 0:
                        last_ck = rd / "last.pt"
                        launch_age = time.time() - float(d.get("last_launch_epoch") or 0)
                        if not last_ck.exists():
                            # allow grace period for first save_every=100 checkpoint after launch
                            if launch_age > 600:
                                ckbad.append(f"{tid}: last.pt missing (launch_age={launch_age:.0f}s)")
                        elif time.time() - last_ck.stat().st_mtime > 3600:
                            ckbad.append(f"{tid}: last.pt older than 3600s")
                if st == "smoke_running":
                    sp = d.get("smoke_pid")
                    if sp and not pc.pid_alive(sp, "pe_train.py"):
                        logtxt = log_since_last_launch(pc.LOGS / f"smoke_{tid}.log", 80)
                        for pat in ("CUDA out of memory", "Traceback (most recent call last)"):
                            if pat in logtxt: errs.append(f"{tid}: smoke log contains {pat}")
            put("05_training_no_stall", len(stall) == 0, f"stalled={stall}")
            put("06_training_no_errors", len(errs) == 0, f"errors={errs}")
            put("07_learning_rate_expected", len(lrbad) == 0, f"bad={lrbad[:5]}")
            put("08_no_nan_or_invalid_success", len(nanbad) == 0, f"bad={nanbad[:5]}")
            put("09_checkpoint_cadence", len(ckbad) == 0, f"bad={ckbad[:5]}")
            # eval checks
            eval_bad = []
            for key, j in (state.get("eval_jobs", {}) or {}).items():
                if j.get("status") == "running":
                    if not pc.pid_alive(j.get("pid"), "pe_eval_worker.py"):
                        eval_bad.append(f"{key}: pid {j.get('pid')} dead")
                    out = Path(j["out"])
                    if (out / "journal.jsonl").exists():
                        age = time.time() - (out / "journal.jsonl").stat().st_mtime
                        sj = pc.read_json(out / "state.json", {}) or {}
                        if age > 1200 and j.get("split") == "dev300" and sj.get("completed", 0) == 0:
                            eval_bad.append(f"{key}: no progress age={age:.0f}s")
            put("10_eval_processes_ok", len(eval_bad) == 0, f"bad={eval_bad[:5]}")
            # report freshness
            rp = pc.MONITOR / "latest.md"; rs = pc.read_json(pc.MONITOR / "report_state.json", {}) or {}
            r_age = time.time() - float(rs.get("epoch", 0) or 0) if rs else 1e9
            rep_exists = rp.exists()
            put("11_report_exists", rep_exists, f"path={rp} bytes={rp.stat().st_size if rep_exists else 0}")
            put("12_report_fresh_45min", r_age <= 2700, f"age={r_age:.0f}s threshold=2700s")
            rtext = tail_text(rp, 100) if rep_exists else ""
            req = ["【K11-A-PPO-E-LR5 实验进展】", "北京时间", "一、三组训练进度", "二、GPU资源", "三、此前实验", "四、本次准备状态", "五、闭环/评估进度", "六、整体预计完成时间", "七、异常情况"]
            put("13_report_required_sections", all(s in rtext for s in req), f"missing={[s for s in req if s not in rtext]}")
            # GPU snapshot/disk/mem
            snap = pc.gpu_snapshot(); free = pc.free_mib_map(snap)
            put("14_gpu_snapshot", snap.get("error") is None and len(snap.get("gpus", [])) >= 1,
                f"gpus={[(g['index'], g.get('util_pct'), g.get('mem_free_mib')) for g in snap.get('gpus', [])]} own_train={len(tr)} own_eval={len(ev)}")
            try:
                st = os.statvfs(str(pc.ROOT)); free_gb = st.f_bavail * st.f_frsize / 1e9
            except Exception:
                free_gb = -1
            put("15_disk_space", free_gb >= 5.0, f"repo_free_GB={free_gb:.1f}")
            try:
                meminfo = {ln.split(":")[0]: ln.split(":")[1].strip() for ln in Path("/proc/meminfo").read_text().splitlines() if ":" in ln}
                avail_gb = float(meminfo.get("MemAvailable", "0 kB").split()[0]) / 1024 / 1024
            except Exception:
                avail_gb = -1
            put("16_system_memory", avail_gb >= 2.0, f"MemAvailable_GB={avail_gb:.1f}")
            # state consistency / completion markers
            cons = []
            for tid in pc.TASK_ID_ORDER:
                t = pc.task_by_id(tid); rd = Path(t["run_dir"]); d = state.get("tasks", {}).get(tid, {})
                rows = pc.count_lines(rd / "history.jsonl") if (rd / "history.jsonl").exists() else 0
                if rows > 6000: cons.append(f"{tid}: rows {rows} > 6000")
                if d.get("status") == "done" and rows != 6000: cons.append(f"{tid}: done but rows {rows}")
            put("17_state_consistency", len(cons) == 0, f"issues={cons}")
            # scope: no forbidden eval outputs / no baseline modification
            scope_bad = []
            for p in (pc.ROOT / "ppo_e").glob("*.pt"): scope_bad.append(str(p))
            put("18_no_weights_in_repo", len(scope_bad) == 0, f"bad={scope_bad[:3]}")
            # baseline unchanged read-only check
            base_state = pc.read_json(pc.OPS.parent.parent / "k11a_baseline_final/ops/state.json", {}) or {}
            bb_state = pc.read_json(pc.OPS.parent.parent / "k11a_ddqn_ddpg_b64_lr5e5/ops/state.json", {}) or {}
            put("19_prior_experiments_present", bool(base_state) and bool(bb_state),
                f"baseline_status={base_state.get('status')} bb_status={bb_state.get('status')}")
            # recovery log exists
            put("20_recovery_log_exists", REC_LOG.exists(), f"path={REC_LOG}")
            n_fail = sum(1 for c in checks.values() if not c["pass"])
            full_n += 1
            pc.write_json_atomic(STATE_P, {"time": pc.now_bjt(), "epoch": time.time(), "pid": os.getpid(),
                                           "full_checks": full_n, "n_checks": len(checks), "n_failed": n_fail,
                                           "checks": checks, "own_train": [{"pid": p["pid"], "cmd": p["cmd"][:300]} for p in tr],
                                           "own_eval": [{"pid": p["pid"], "cmd": p["cmd"][:300]} for p in ev]})
            pc.write_json_atomic(HB_P, {"time": pc.now_bjt(), "epoch": time.time(), "pid": os.getpid(),
                                        "status": "running", "last_full_check_epoch": time.time()})
            # repairs: only own ops and reporting
            if not ops_ok and not stop_ops:
                rec("OPS dead; restarting own pe_ops.py")
                lp = pc.LOGS / "ops_console.log"
                with open(lp, "a", encoding="utf-8") as f:
                    subprocess.Popen([pc.PY, "-I", str(pc.ROOT / "scripts/pe_ops.py"), "--interval", "45"],
                                     cwd=str(pc.ROOT), stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            if (not rep_exists or r_age > 2700) and (ops_ok or stop_ops):
                ok, err = run_state_report("watchdog_stale_report_repair")
                rec(f"report stale/existence repaired={ok} err={err[:200]}")
                pc.write_json_atomic(pc.MONITOR / "report_state.json", {**(pc.read_json(pc.MONITOR / "report_state.json", {}) or {}),
                                                                         "repaired_by_watchdog_at": pc.now_bjt(), "repair_ok": ok})
            if n_fail:
                try:
                    with open(ANOM_P, "a", encoding="utf-8") as f:
                        f.write(json.dumps({"time": pc.now_bjt(), "n_failed": n_fail,
                                            "failed": {k: v["detail"] for k, v in checks.items() if not v["pass"]}}, ensure_ascii=False) + "\n")
                except Exception:
                    pass
                log(f"CHECK FAIL n_failed={n_fail} " + str({k: v["detail"] for k, v in checks.items() if not v["pass"]})[:800])
        except Exception as e:
            import traceback
            log(f"WATCHDOG LOOP EXCEPTION {type(e).__name__}: {e}\n{traceback.format_exc()[-1000:]}")
        time.sleep(300)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
