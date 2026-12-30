#!/usr/bin/env python3
"""K12-Joint-B watchdog every 300s: services, duplicates, current-launch errors, 45min no-progress, checkpoint/disk/GPU; never touches others."""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import j_common as jc

def now(): return jc.now_bjt()
def log(m):
    with open(jc.SERVER_LOG / "watchdog.log", "a", encoding="utf-8") as f: f.write(f"{now()} {m}\n")
def append_recovery(msg):
    p = ROOT / "RECOVERY_LOG.md"
    if not p.exists(): p.write_text("# K12-Joint-B Recovery Log\n\n", encoding="utf-8")
    with open(p, "a", encoding="utf-8") as f: f.write(f"- {now()}: {msg}\n")
def ps_lines(): return subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True).stdout.splitlines()
def own_service_pid(args_marker):
    me = os.getpid()
    for ln in ps_lines()[1:]:
        p = ln.strip().split(None, 1)
        if len(p) < 2: continue
        try: pid = int(p[0])
        except Exception: continue
        if pid == me: continue
        args = p[1]
        if args_marker in args and args.startswith(jc.PY) and jc.pid_alive(pid): return pid
    return None
def training_procs():
    out = {}
    for ln in ps_lines()[1:]:
        p = ln.strip().split(None, 1)
        if len(p) < 2: continue
        try: pid = int(p[0])
        except Exception: continue
        args = p[1]
        if str(ROOT / "scripts" / "j_train.py") in args and "python" in args:
            aid = None; toks = args.split()
            for i, t in enumerate(toks):
                if t == "--algorithm" and i + 1 < len(toks): aid = toks[i + 1]
            out.setdefault(aid, []).append(pid)
    return out
def restart(script, args=None):
    logp = jc.SERVER_LOG / (script.replace(".py", "") + "_watchdog_restart.log")
    with open(logp, "a", encoding="utf-8") as lf:
        p = subprocess.Popen([jc.PY, "-I", str(ROOT / "scripts" / script)] + (args or []), cwd=str(ROOT), stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    return p.pid
def main(interval=300):
    jc.ensure_dirs(); wd_prev = jc.read_json(jc.OPS / "watchdog_state.json", {}) or {}; prog_prev = wd_prev.get("job_progress", {}) or {}; pe_prev = wd_prev.get("progress_epoch", {}) or {}
    log(f"WATCHDOG_B_START pid={os.getpid()} interval={interval}")
    while True:
        if (jc.OPS / "STOP_OPS").exists() or (jc.OPS / "PIPELINE_DONE.json").exists(): log("STOP/DONE detected"); break
        anomalies = []; repairs = []; fixes = 0
        ops_pid = own_service_pid("scripts/j_ops_b.py"); ap_pid = own_service_pid("scripts/j_autopilot_b.py")
        if not ops_pid:
            pid = restart("j_ops_b.py", ["--interval", "10"]); repairs.append(f"restarted_ops pid={pid}"); fixes += 1; append_recovery(f"ops missed -> restarted pid={pid}")
        if not ap_pid:
            pid = restart("j_autopilot_b.py", ["--interval", "120"]); repairs.append(f"restarted_autopilot pid={pid}"); fixes += 1; append_recovery(f"autopilot missed -> restarted pid={pid}")
        rs = jc.read_json(jc.MONITOR / "report_state.json", {}) or {}
        age = time.time() - float(rs.get("epoch", 0)) if rs else None
        if not (jc.MONITOR / "latest.md").exists() or (age is not None and age > 2700):
            r = subprocess.run([jc.PY, "-I", str(ROOT / "scripts" / "j_state_b.py"), "--report", "--trigger", "watchdog_refresh"], cwd=str(ROOT), capture_output=True, text=True, timeout=300)
            repairs.append(f"report_refreshed rc={r.returncode}"); fixes += 1; append_recovery(f"report stale ({age}) -> refreshed rc={r.returncode}")
        tps = training_procs()
        for aid, pids in tps.items():
            if len(pids) > 1:
                anomalies.append(f"duplicate_workers:{aid}:{pids}"); keep = min(pids)
                for pid in sorted(pids):
                    if pid != keep:
                        try: os.kill(pid, 15); repairs.append(f"terminated_duplicate:{aid}:{pid}"); fixes += 1
                        except Exception: pass
                append_recovery(f"duplicate workers {aid} {pids} -> kept {keep} terminated newer")
        # current-launch log errors only for RUNNING jobs
        jobs = (jc.read_json(jc.OPS / "ops_state.json", {}) or {}).get("jobs", {}) or {}
        errs = []; jdir = jc.SERVER_LOG / "jobs"
        if jdir.exists():
            for aid, ent in jobs.items():
                if ent.get("status") != "RUNNING": continue
                lf = jdir / f"{aid}.log"
                if not lf.exists(): continue
                try:
                    sz = lf.stat().st_size
                    with open(lf, "rb") as f:
                        f.seek(max(0, sz - 16000)); txt = f.read().decode("utf-8", "replace")
                    idx = txt.rfind(" LAUNCH ")
                    if idx >= 0: txt = txt[idx:]
                    for key in ("Traceback (most recent call last)", "CUDA out of memory", "OutOfMemoryError", "NaN detected", "nan detected", "Segmentation fault"):
                        if key in txt: errs.append(f"{aid}.log:{key}")
                except Exception: pass
        job_prog = {}; stuck = []; pe = {}
        for aid in jc.ALGO_IDS:
            ent = jobs.get(aid, {}) or {}
            hp = Path(jc.TASK_BY_ID[jc.CONFIG["algorithms"][aid]["id"]]["run_dir"]) / "history.jsonl"
            n = jc.count_lines(hp) if hp.exists() else 0; job_prog[aid] = n
            if ent.get("status") == "RUNNING":
                if not ent.get("pid") or not jc.pid_alive(ent["pid"], marker="j_train.py"):
                    anomalies.append(f"running_pid_dead:{aid}:{ent.get('pid')}")
                old = prog_prev.get(aid)
                if old is None or n > int(old): pe[aid] = time.time()
                else: pe[aid] = float(pe_prev.get(aid, time.time()))
                if time.time() - pe[aid] > 2700:
                    stuck.append(aid); anomalies.append(f"stuck_45min:{aid}:ep={n}:pid={ent.get('pid')}:gpu={ent.get('gpu')}")
                    snap = jc.gpu_snapshot(); g = ent.get("gpu")
                    gpu_line = [f"{x['index']}:util={x.get('util_pct')}%,mem={x.get('mem_used_mib')}/{x.get('mem_total_mib')},free={x.get('mem_free_mib')}" for x in snap.get("gpus", [])]
                    append_recovery(f"45min no progress {aid}: ep={n} pid={ent.get('pid')} gpu={g}; GPU snapshot={gpu_line}; ops scheduler will auto-resume from latest checkpoint if process dies; current process not auto-killed while alive")
        # old 4000 stop condition / DONE sanity / checkpoint size / disk
        if (ROOT / "scripts" / "j_stop_at_target.py").exists(): anomalies.append("old_4000_stop_script_present")
        for aid in jc.ALGO_IDS:
            rd = Path(jc.TASK_BY_ID[jc.CONFIG["algorithms"][aid]["id"]]["run_dir"])
            end_ep = int(jc.ENDPOINTS[aid]); n = jc.count_lines(rd / "history.jsonl") if (rd / "history.jsonl").exists() else 0
            if (rd / "DONE").exists() and n < end_ep: anomalies.append(f"bad_done_marker:{aid}:n={n}<{end_ep}")
            lp = rd / "last.pt"
            if lp.exists() and lp.stat().st_size < 100000: anomalies.append(f"small_checkpoint:{aid}:{lp.stat().st_size}")
        du = __import__("shutil").disk_usage("/data"); disk_gb = du.free / 1e9
        if disk_gb < 100: anomalies.append(f"disk_free_low:{disk_gb:.1f}GB")
        snap = jc.gpu_snapshot(); gpu_desc = [f"{g['index']}:util={g.get('util_pct')}%,free={g.get('mem_free_mib')}" for g in snap.get("gpus", [])]
        n_failed = len(set(errs)) + len(anomalies) + len(stuck)
        state = {"time": now(), "epoch": time.time(), "pid": os.getpid(), "interval": interval, "ops_pid": ops_pid, "autopilot_pid": ap_pid,
                 "n_failed": n_failed, "anomalies": sorted(set(errs))[:20] + anomalies[:20], "stuck_jobs": stuck,
                 "repairs": repairs, "recovery_count": int(wd_prev.get("recovery_count", 0)) + fixes,
                 "job_progress": job_prog, "progress_epoch": pe, "gpu": gpu_desc, "disk_free_gb": disk_gb}
        jc.write_json_atomic(jc.OPS / "watchdog_state.json", state); jc.write_json_atomic(jc.MONITOR / "watchdog_state.json", state)
        jc.write_json_atomic(jc.OPS / "watchdog_heartbeat.json", {"time": now(), "epoch": time.time(), "pid": os.getpid()})
        log(f"WATCHDOG_CHECK n_failed={n_failed} errors={len(errs)} anomalies={anomalies} repairs={repairs} progress={job_prog}")
        wd_prev = state; prog_prev = job_prog; pe_prev = pe
        if (jc.OPS / "STOP_OPS").exists() or (jc.OPS / "PIPELINE_DONE.json").exists(): break
        time.sleep(interval)
    return 0
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--interval", type=int, default=300); args = ap.parse_args(); sys.exit(main(args.interval))
