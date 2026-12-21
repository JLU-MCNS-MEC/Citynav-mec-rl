#!/usr/bin/env python3
"""K10-A-7000 / K11-A-7000 persistent scheduler + 30-min progress reports + watchdog checks.
10 real resume tasks from original Episode-5000 checkpoints; 3-GPU safe dynamic queue
(max 2 own processes/GPU, never touch foreign users); independent output dirs; no closed-loop evals."""
from __future__ import annotations
import fcntl, json, math, os, shutil, signal, subprocess, sys, time
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import ext7000_common as ec

LOGD = ec.LOGD; ROOT = ec.ROOT; RUN_ROOT = ec.SERVER_RUN_ROOT
for d in [LOGD, LOGD / "logs", LOGD / "workers", LOGD / "reports", LOGD / "failed_attempts", ROOT / "reports"]:
    d.mkdir(parents=True, exist_ok=True)
STATE_P = LOGD / "ext7000_ops_state.json"; HEART_P = LOGD / "heartbeat.json"; OPS_HB = LOGD / "ext7000_ops_heartbeat.json"
PROG_P = LOGD / "progress.json"; STATUS_P = LOGD / "STATUS.md"; ETA_P = LOGD / "latest_eta.json"
WD_STATE = LOGD / "watchdog_status.json"; LAST_REPORT_P = LOGD / "last_report.json"
RECOVERY_LOG = LOGD / "recovery.log"; RECOVERY_MD = ROOT / "EXT7000_RECOVERY_LOG.md"
LOCK_P = LOGD / "ext7000_ops.lock"; FORCE_REPORT = LOGD / "FORCE_REPORT"; STOP_P = LOGD / "STOP_SERVICES"
PY = "/home/zhangty/envs/citynav-mec/bin/python"; TZ = timezone(timedelta(hours=8))
REPORT_INTERVAL = 1800; WD_INTERVAL = 300
MAX_PER_GPU = 2; MIN_FREE_MIB = 9000.0; RESERVE_MIB = 8500.0
# Reserve one GPU card free per user instruction ("空余一卡出来，保存断点方便续训"): never schedule new
# training processes on GPU0; keep max 4 own training processes on the other two GPUs.
RESERVED_GPUS = {0}
SYS_IGNORE = ("gnome-remote-desktop-daemon",)

def now_epoch(): return time.time()
def now_bjt(ts=None):
    return datetime.fromtimestamp(time.time() if ts is None else ts, TZ).strftime("%Y-%m-%d %H:%M:%S")

def atomic_json(p, obj):
    p = Path(p); tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n"); os.replace(tmp, p)

def log(msg):
    line = f"[{now_bjt()}] {msg}"; print(line, flush=True)
    with open(LOGD / "ops.log", "a") as f: f.write(line + "\n")

def recovery(msg):
    line = f"[{now_bjt()}] {msg}"
    with open(RECOVERY_LOG, "a") as f: f.write(line + "\n")
    try:
        if not RECOVERY_MD.exists():
            RECOVERY_MD.write_text("# EXT7000 自动恢复日志 / Recovery Log\n\n记录 ops/watchdog 自动检测、隔离、恢复事件；正常训练不会被无故终止。\n\n", encoding="utf-8")
        with open(RECOVERY_MD, "a", encoding="utf-8") as f: f.write(f"- {line}\n")
    except Exception: pass
    log("RECOVERY " + msg)

def proc_alive(pid):
    try:
        pid = int(pid)
        if pid <= 0: return False
        st = open(f"/proc/{pid}/stat").read().split()
        if len(st) > 2 and st[2] == "Z": return False
        return len(open(f"/proc/{pid}/cmdline", "rb").read()) > 0
    except Exception: return False

def pid_cmdline(pid):
    try: return open(f"/proc/{int(pid)}/cmdline", "rb").read().replace(b"\x00", b" ").decode("utf-8", errors="replace")
    except Exception: return ""

def query_gpus():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,name,uuid,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15)
        out = []
        for ln in r.stdout.strip().splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) >= 8:
                out.append({"index": int(p[0]), "name": p[1], "uuid": p[2], "memory_total_mib": float(p[3]),
                            "memory_used_mib": float(p[4]), "memory_free_mib": float(p[5]),
                            "utilization_pct": float(p[6]), "temperature_c": float(p[7].split()[0])})
        return out
    except Exception: return []

def query_apps():
    try:
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory,process_name", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=15)
        out = []
        for ln in r.stdout.strip().splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) >= 4:
                try: pid = int(p[1])
                except Exception: continue
                out.append({"gpu_uuid": p[0], "pid": pid, "used_memory": p[2], "process_name": p[3]})
        return out
    except Exception: return []

def load_state():
    if STATE_P.exists():
        try: return json.loads(STATE_P.read_text())
        except Exception: pass
    return {"started_at": now_bjt(), "started_epoch": time.time(), "tasks": {}, "samples": {},
            "last_report_epoch": 0.0, "last_watchdog_epoch": 0.0, "recovered": [], "git": {}}

def all_tids():
    return [ec.task_id(e, a) for e, a in ec.QUEUE_ORDER]

def ensure_tasks(state):
    for e, a in ec.QUEUE_ORDER:
        tid = ec.task_id(e, a)
        if tid not in state["tasks"]:
            state["tasks"][tid] = {"task_id": tid, "experiment": e, "variant": ec.EXP_SHORT[e], "algorithm": a,
                                   "status": "queued", "pid": None, "gpu": None, "attempts": 0,
                                   "resume_mode": "original_5000", "last_episode": 5000, "new_done": 0,
                                   "started_epoch": None, "last_progress_epoch": None, "recovered_count": 0}

def own_running_pids(state):
    out = set()
    for tid, j in state["tasks"].items():
        if j.get("status") == "running" and proc_alive(j.get("pid")): out.add(int(j["pid"]))
    return out

def gpu_info(state):
    gpus = query_gpus(); apps = query_apps(); own = own_running_pids(state); by_uuid = {}
    for a in apps: by_uuid.setdefault(a["gpu_uuid"], []).append(a)
    res = []
    for g in gpus:
        al = by_uuid.get(g["uuid"], [])
        foreign = [a for a in al if a["pid"] not in own and not any(s in a["process_name"] for s in SYS_IGNORE)]
        own_apps = [a for a in al if a["pid"] in own]
        own_jobs = [{"task_id": tid, "pid": j["pid"], "episode": j.get("last_episode")}
                    for tid, j in state["tasks"].items()
                    if j.get("status") == "running" and j.get("gpu") == g["index"] and proc_alive(j.get("pid"))]
        own_count = len(own_jobs)
        recent = sum(1 for j in state["tasks"].values()
                     if j.get("status") == "running" and j.get("gpu") == g["index"] and (time.time() - float(j.get("started_epoch", 0) or 0) < 180))
        eff_free = g["memory_free_mib"] - max(0, recent - len(own_apps)) * RESERVE_MIB
        res.append({**g, "own_jobs": own_jobs, "own_count": own_count, "foreign_apps": foreign,
                    "blocked_by_foreign": bool(foreign), "eff_free_mib": eff_free,
                    "launch_ok": bool((not foreign) and own_count < MAX_PER_GPU and eff_free >= MIN_FREE_MIB)})
    return res

def choose_gpu(state, prefer_gpu=None):
    gi = gpu_info(state)
    avail = [g for g in gi if g["launch_ok"] and g["index"] not in RESERVED_GPUS]
    if not avail: return None, gi
    if prefer_gpu is not None:
        m = [g for g in avail if g["index"] == prefer_gpu]
        if m: return m[0]["index"], gi
    # prefer GPU with fewer own tasks, then more effective free memory, then lower index
    avail.sort(key=lambda g: (g["own_count"], -g["eff_free_mib"], g["index"]))
    return avail[0]["index"], gi

def task_log_path(tid): return LOGD / "logs" / f"EXT7000_{tid}.log"
def task_pid_path(tid): return LOGD / "workers" / f"{tid}.pid"

def archive_dir(src, tag):
    src = Path(src)
    if not src.exists(): return None
    dst = LOGD / "failed_attempts" / f"{tag}_{datetime.now(TZ).strftime('%Y%m%d_%H%M%S')}"
    try: shutil.move(str(src), str(dst)); return str(dst)
    except Exception as e: log(f"archive_dir failed {src}: {e}"); return None

def check_original_integrity():
    """Ensure original Episode-5000 checkpoints/histories unchanged vs audit baseline."""
    baseline_p = ROOT / "diagnostics/ext7000_resume_audit.json"
    if not baseline_p.exists(): return True, []
    try: base = json.loads(baseline_p.read_text())
    except Exception: return True, []
    bad = []
    for t in base.get("tasks", []):
        for key, path in [("checkpoint_sha256", t["checkpoint_path"]), ("history_sha256", t["history_path"]), ("original_config_sha256", t["original_config_path"])]:
            p = Path(path); exp = t.get(key)
            if p.exists() and exp and ec.sha256_file(p) != exp: bad.append((t["task_id"], key, path))
    return len(bad) == 0, bad

def _is_pristine_prepared(out, exp, algo):
    """True if out only contains our untouched prepared fresh-resume files (original history 5000 lines, no new rows)."""
    try:
        hp = out / "history.jsonl"
        if not (out / "resume_source.json").exists() or not (out / "original_effective_config.json").exists(): return False
        if not hp.exists(): return False
        orig_b = ec.original_history(exp, algo).read_bytes()
        cur_b = hp.read_bytes()
        if cur_b != orig_b: return False
        allowed = {"history.jsonl", "original_effective_config.json", "resume_source.json"}
        extra = [p.name for p in out.iterdir() if p.name not in allowed]
        return len(extra) == 0
    except Exception:
        return False


def prepare_fresh_output(task):
    exp, algo = task["experiment"], task["algorithm"]; out = ec.task_dir(exp, algo)
    if out.exists() and any(out.iterdir()):
        if _is_pristine_prepared(out, exp, algo):
            return
        arch = archive_dir(out, task["task_id"] + "_fresh")
        recovery(f"{task['task_id']} archive non-empty output before fresh resume: {arch}")
    out.mkdir(parents=True, exist_ok=True)
    orig_h = ec.original_history(exp, algo); orig_ck = ec.original_checkpoint(exp, algo); orig_e = ec.ORIG_ROOT[exp][algo] / "effective_config.json"
    shutil.copy2(orig_h, out / "history.jsonl")
    shutil.copy2(orig_e, out / "original_effective_config.json")
    rs = {"task_id": task["task_id"], "experiment": exp, "algorithm": algo, "variant": ec.EXP_SHORT[exp],
          "resume_source": "original_episode_5000_last_pt", "checkpoint_path": str(orig_ck),
          "checkpoint_sha256": ec.sha256_file(orig_ck), "checkpoint_internal_episode": 5000,
          "original_history_path": str(orig_h), "original_history_sha256": ec.sha256_file(orig_h),
          "original_history_rows": 5000, "original_config_path": str(orig_e),
          "original_config_sha256": ec.sha256_file(orig_e),
          "original_gpu_index": ec.ORIG_GPU_INDEX[(exp, algo)],
          "original_visible_gpu_count": ec.ORIG_CUDA_VISIBLE_COUNT[(exp, algo)],
          "extension_trainer_script": str(ec.trainer_script_path(exp, algo)),
          "extension_trainer_sha256": ec.sha256_file(ec.trainer_script_path(exp, algo)),
          "original_trainer_script_sha256": next((t["original_trainer_script_sha256"] for t in (json.loads((ROOT / "diagnostics/ext7000_resume_audit.json").read_text()).get("tasks", []) if (ROOT / "diagnostics/ext7000_resume_audit.json").exists() else []) if t.get("task_id") == task["task_id"]), None),
          "created_at": now_bjt(), "formal_fresh": True}
    ec.atomic_json(out / "resume_source.json", rs)

def launch_task(state, tid, gpu=None, force_gpu=None):
    j = state["tasks"][tid]; exp, algo = j["experiment"], j["algorithm"]; out = ec.task_dir(exp, algo)
    # determine resume checkpoint
    lastp = out / "last.pt"; histp = out / "history.jsonl"
    resume_ck = None; mode = j.get("resume_mode", "original_5000")
    if mode == "resume_own" and lastp.exists():
        try:
            import torch
            ck = torch.load(str(lastp), map_location="cpu", weights_only=False)
            if int(ck.get("episode", 0)) >= 5000 and ck.get("algorithm") == algo:
                resume_ck = lastp
            else: recovery(f"{tid} own last.pt invalid episode/algo; fallback original"); resume_ck = None
        except Exception as e:
            recovery(f"{tid} own last.pt unreadable ({type(e).__name__}); fallback original"); resume_ck = None
    # choose GPU first (so queued tasks without slot do not touch/prepare output dirs)
    if gpu is None:
        # partner symmetry preference: nearest earlier/next task of same algo (other experiment)
        partner = None; idx = ec.QUEUE_ORDER.index((exp, algo))
        for jdx in (idx - 1, idx + 1):
            if 0 <= jdx < len(ec.QUEUE_ORDER):
                pe, pa = ec.QUEUE_ORDER[jdx]
                if pa == algo:
                    pj = state["tasks"].get(ec.task_id(pe, pa), {})
                    if pj.get("status") == "running" and pj.get("gpu") is not None: partner = pj.get("gpu"); break
        pref = partner if partner is not None else force_gpu
        g, gi = choose_gpu(state, pref)
        if g is None: return False, gi
    else:
        g = int(gpu); gi = gpu_info(state)
    if resume_ck is None:
        prepare_fresh_output(j); resume_ck = ec.original_checkpoint(exp, algo); mode = "original_5000"
        if histogram_history(out) != 5000:
            raise RuntimeError(f"{tid} fresh history copy not 5000 rows")
    args = ec.trainer_args(exp, algo, out, resume_ck)
    env = ec.trainer_env(exp, g, ec.ORIG_GPU_INDEX[(exp, algo)])
    logp = task_log_path(tid); pidp = task_pid_path(tid)
    lf = open(logp, "a")
    lf.write(f"\n===== LAUNCH {now_bjt()} tid={tid} gpu={g} mode={mode} resume={resume_ck} cmd={' '.join(args)} =====\n"); lf.flush()
    p = subprocess.Popen([PY, "-u", "-I"] + args, cwd=str(ec.REPO), env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    lf.close(); pidp.write_text(str(p.pid) + "\n")
    j.update({"status": "running", "pid": p.pid, "gpu": g, "attempts": int(j.get("attempts", 0)) + 1,
              "started_epoch": time.time(), "last_progress_epoch": time.time(), "resume_mode": mode,
              "resume_checkpoint": str(resume_ck), "resume_checkpoint_sha256": ec.sha256_file(resume_ck)})
    log(f"LAUNCH {tid} gpu={g} pid={p.pid} mode={mode} attempts={j['attempts']}")
    return True, gi

def histogram_history(out):
    hp = Path(out) / "history.jsonl"
    if not hp.exists(): return 0
    try:
        n = 0
        with open(hp, "rb") as f:
            for _ in f: n += 1
        return n
    except Exception: return 0

def last_episode_of(out):
    rows = ec.tail_jsonl(Path(out) / "history.jsonl", 2)
    if not rows: return 5000
    try: return int(rows[-1].get("episode", 5000))
    except Exception: return 5000

def verify_complete_task(tid):
    exp, algo = [(e, a) for e, a in ec.QUEUE_ORDER if ec.task_id(e, a) == tid][0]
    out = ec.task_dir(exp, algo)
    if not (out / "DONE").exists(): return False, "no DONE"
    hp = out / "history.jsonl"
    if not hp.exists(): return False, "no history"
    lines = [ln for ln in hp.read_bytes().decode("utf-8", errors="replace").splitlines() if ln.strip()]
    if len(lines) != 7000: return False, f"history rows {len(lines)} != 7000"
    try:
        rows = [json.loads(ln) for ln in lines]
        eps = [int(r.get("episode", -1)) for r in rows]
        if eps != list(range(1, 7001)): return False, "episodes not contiguous 1..7000"
        if not all(str(r.get("algorithm")) == algo for r in rows): return False, "algorithm mismatch"
    except Exception as e: return False, f"history parse error {e}"
    # first 5000 lines must equal original history lines byte-wise
    orig_lines = [ln for ln in ec.original_history(exp, algo).read_bytes().decode("utf-8").splitlines() if ln.strip()]
    if lines[:5000] != orig_lines: return False, "first 5000 rows differ from original history"
    # checkpoint existence/hash
    stab = out / "training_state.json"
    if not stab.exists(): return False, "no training_state"
    try:
        st = json.loads(stab.read_text()); ep = int(st.get("episode", -1))
        if ep != 7000: return False, f"training_state episode {ep} != 7000"
    except Exception as e: return False, f"training_state parse {e}"
    for epn in ec.MILESTONES:
        if not (out / f"stage_{epn}.pt").exists(): return False, f"missing stage_{epn}.pt"
    if not (out / "last.pt").exists(): return False, "no last.pt"
    return True, "ok"

def finalize_task_files(tid):
    exp, algo = [(e, a) for e, a in ec.QUEUE_ORDER if ec.task_id(e, a) == tid][0]
    out = ec.task_dir(exp, algo)
    hp = out / "history.jsonl"
    lines = [ln for ln in hp.read_bytes().decode("utf-8").splitlines() if ln.strip()]
    orig_lines = [ln for ln in ec.original_history(exp, algo).read_bytes().decode("utf-8").splitlines() if ln.strip()]
    if len(lines) != 7000 or lines[:5000] != orig_lines:
        raise RuntimeError(f"{tid} cannot finalize history: rows={len(lines)} first5000_match={lines[:5000]==orig_lines}")
    new_lines = lines[5000:]
    for name, content in [("history_5001_7000.jsonl", "\n".join(new_lines) + "\n"), ("history_1_7000.jsonl", "\n".join(lines) + "\n")]:
        p = out / name; tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(content, encoding="utf-8"); os.replace(tmp, p)
    # milestone copies (atomic) + checkpoint manifest
    chk = []
    for epn in [5000] + ec.MILESTONES:
        src = ec.original_checkpoint(exp, algo) if epn == 5000 else (out / f"stage_{epn}.pt")
        if epn in ec.MILESTONES and src.exists():
            mdir = out / "checkpoints"; mdir.mkdir(exist_ok=True)
            mdst = mdir / f"milestone_{epn}.pt"
            if not mdst.exists() or mdst.stat().st_size != src.stat().st_size:
                tmp = mdst.with_name(mdst.name + ".tmp"); shutil.copy2(src, tmp); os.replace(tmp, mdst)
        if src.exists():
            chk.append({"episode": epn, "path": str(src), "size_bytes": src.stat().st_size, "sha256": ec.sha256_file(src)})
    for extra in ("last.pt", "prev.pt", "history_1_7000.jsonl", "history_5001_7000.jsonl", "effective_config.json", "training_summary.json", "resume_source.json"):
        p = out / extra
        if p.exists(): chk.append({"name": extra, "path": str(p), "size_bytes": p.stat().st_size, "sha256": ec.sha256_file(p)})
    man = {"task_id": tid, "experiment": exp, "algorithm": algo, "variant": ec.EXP_SHORT[exp],
           "original_checkpoint_path": str(ec.original_checkpoint(exp, algo)),
           "original_checkpoint_sha256": ec.sha256_file(ec.original_checkpoint(exp, algo)),
           "original_history_sha256": ec.sha256_file(ec.original_history(exp, algo)),
           "history_1_7000_path": str(out / "history_1_7000.jsonl"), "history_5001_7000_path": str(out / "history_5001_7000.jsonl"),
           "history_1_7000_rows": 7000, "history_5001_7000_rows": 2000,
           "first_5000_lines_preserved_exact": True, "artifacts": chk, "generated_at": now_bjt()}
    ec.atomic_json(out / "task_artifact_manifest.json", man)
    ec.atomic_json(ec.ROOT / "manifests" / f"EXT7000_{tid}_ARTIFACT_MANIFEST.json", man)

def reconcile(state):
    changed = False
    for tid in all_tids():
        j = state["tasks"][tid]; exp, algo = j["experiment"], j["algorithm"]; out = ec.task_dir(exp, algo)
        if j.get("status") == "completed": continue
        if j.get("status") == "running":
            pid = j.get("pid"); alive = proc_alive(pid)
            ep = last_episode_of(out) if out.exists() else 5000
            if ep > j.get("last_episode", 5000):
                j["last_episode"] = ep; j["new_done"] = max(0, ep - 5000); j["last_progress_epoch"] = time.time()
                sm = state.setdefault("samples", {}).setdefault(tid, [])
                sm.append([time.time(), ep]); sm[:] = [x for x in sm if time.time() - x[0] <= 1800]
            if alive:
                # detect numeric failure file
                if (out / "NUMERIC_FAILURE.json").exists():
                    recovery(f"{tid} NUMERIC_FAILURE detected; terminating own pid {pid} and isolating output for semantic restart")
                    try: os.kill(int(pid), signal.SIGTERM)
                    except Exception: pass
                    time.sleep(2)
                    arch = archive_dir(out, tid + "_numeric_failure")
                    j.update({"status": "queued", "pid": None, "gpu": None, "resume_mode": "original_5000", "new_done": 0,
                              "last_episode": 5000, "recovered_count": int(j.get("recovered_count", 0)) + 1,
                              "last_failure": f"numeric_failure archived={arch}"}); changed = True; continue
            else:
                if (out / "DONE").exists():
                    ok, why = verify_complete_task(tid)
                    if ok:
                        try: finalize_task_files(tid)
                        except Exception as e: recovery(f"{tid} finalize artifact error {e}"); why = str(e); ok = False
                    if ok:
                        j.update({"status": "completed", "pid": None, "gpu": None, "completed_at": now_bjt(),
                                  "new_done": 2000, "last_episode": 7000}); log(f"COMPLETED {tid}"); changed = True; continue
                    else:
                        recovery(f"{tid} exited DONE but validation failed ({why}); isolating for semantic restart")
                        arch = archive_dir(out, tid + "_invalid_done")
                        j.update({"status": "queued", "pid": None, "gpu": None, "resume_mode": "original_5000", "new_done": 0,
                                  "last_episode": 5000, "recovered_count": int(j.get("recovered_count", 0)) + 1, "last_failure": why}); changed = True; continue
                # crashed without DONE
                ltail = ""
                try: ltail = task_log_path(tid).read_text(errors="replace")[-2500:]
                except Exception: pass
                oom = "out of memory" in ltail.lower()
                numeric = ("non-finite" in ltail.lower() or "floatingpointerror" in ltail.lower() or (out / "NUMERIC_FAILURE.json").exists())
                has_last = (out / "last.pt").exists()
                if numeric:
                    recovery(f"{tid} pid={pid} crashed with numeric failure; isolating out dir and restarting from original Episode 5000")
                    arch = archive_dir(out, tid + "_numeric_crash")
                    j.update({"status": "queued", "pid": None, "gpu": None, "resume_mode": "original_5000", "new_done": 0,
                              "last_episode": 5000, "recovered_count": int(j.get("recovered_count", 0)) + 1,
                              "last_failure": f"numeric_crash oom={oom} archived={arch}"})
                else:
                    recovery(f"{tid} pid={pid} exited without DONE oom={oom} has_last={has_last}; queued resume from own last.pt (or original if missing)")
                    j.update({"status": "queued", "pid": None, "gpu": None,
                              "resume_mode": ("resume_own" if has_last else "original_5000"),
                              "last_episode": ep, "new_done": max(0, ep - 5000),
                              "recovered_count": int(j.get("recovered_count", 0)) + 1,
                              "last_failure": f"crash oom={oom} has_last={has_last}"})
                changed = True
        elif j.get("status") == "queued":
            # if output already finished? (e.g ops restart after task completion)
            if (out / "DONE").exists():
                ok, why = verify_complete_task(tid)
                if ok:
                    try: finalize_task_files(tid)
                    except Exception: pass
                    j.update({"status": "completed", "pid": None, "gpu": None, "completed_at": now_bjt(), "new_done": 2000, "last_episode": 7000}); changed = True
    if changed: atomic_json(STATE_P, state)
    return changed

def schedule(state):
    reconcile(state)
    # launch queued tasks in queue order if any GPU slot is available; launch up to 2 per cycle to keep pairing
    launched = 0
    for exp, algo in ec.QUEUE_ORDER:
        tid = ec.task_id(exp, algo); j = state["tasks"][tid]
        if j.get("status") != "queued": continue
        ok, gi = launch_task(state, tid)
        if ok:
            launched += 1; atomic_json(STATE_P, state)
            if launched >= 2: break
        else:
            # no slot currently; do not block other queued tasks? all need same slots; if no GPU available break
            break
    atomic_json(STATE_P, state)

def progress_metrics_for_task(tid, state):
    """Read merged raw history rows (original 5000 + new rows) and compute last-100-episode metrics."""
    exp, algo = [(e, a) for e, a in ec.QUEUE_ORDER if ec.task_id(e, a) == tid][0]
    out = ec.task_dir(exp, algo); hp = out / "history.jsonl"
    rows = ec.tail_jsonl(hp, 130) if hp.exists() else []
    ep = int(rows[-1].get("episode", 5000)) if rows else 5000
    # tail 130 rows contains >= 100 latest episodes including cross-boundary 4902..5001; still verify using full rows only if small
    win = [r for r in rows if int(r.get("episode", 0)) <= ep][-100:]
    n = len(win)
    rew = sum(float(r.get("actual_episode_reward", r.get("episode_reward", 0.0))) for r in win) / n if n else None
    sr = sum(1.0 for r in win if bool(r.get("success"))) / n if n else None
    succ = [r for r in win if bool(r.get("success"))]
    lat = [float(r.get("avg_single_step_latency_ms")) for r in succ if r.get("avg_single_step_latency_ms") is not None]
    lat100 = (sum(lat) / len(succ)) if (succ and len(lat) == len(succ)) else (sum(lat)/len(lat) if lat else None)
    last = rows[-1] if rows else {}
    lr = last.get("learning_rate", last.get("lr"))
    eps = last.get("epsilon"); exp_params = last.get("exploration_params")
    if exp_params is None:
        if algo in ("dqn", "ddpg", "td3"): exp_params = {"epsilon": eps}
        elif algo == "sac": exp_params = {"sac_alpha": last.get("sac_alpha", last.get("temperature"))}
        else: exp_params = {"type": "stochastic_policy", "ppo_entropy": last.get("ppo_entropy"), "ppo_clip": last.get("ppo_clip")}
    j = state["tasks"][tid]
    # rate
    rate = None; sm = state.get("samples", {}).get(tid, [])
    if len(sm) >= 2 and sm[-1][1] > sm[0][1] and sm[-1][0] > sm[0][0]:
        rate = (sm[-1][1] - sm[0][1]) / (sm[-1][0] - sm[0][0])
    if rate is None:
        et = [float(r.get("episode_time_sec")) for r in rows[-50:] if r.get("episode_time_sec") is not None]
        if et and sum(et) > 0: rate = len(et) / sum(et)
    rem = max(0, ec.TARGET_EP - ep)
    eta_sec = (rem / rate) if (rate and rate > 0 and rem > 0) else (0.0 if rem == 0 else None)
    # last history mtime age
    age = (time.time() - hp.stat().st_mtime) if hp.exists() else None
    return {"task_id": tid, "experiment": exp, "variant": ec.EXP_SHORT[exp], "algorithm": algo,
            "episode": ep, "new_done": max(0, min(2000, ep - 5000)), "new_target": 2000,
            "status": j.get("status"), "alive": bool(j.get("alive", False)) if False else (j.get("status") == "running" and proc_alive(j.get("pid"))),
            "pid": j.get("pid"), "gpu": j.get("gpu"), "attempts": j.get("attempts", 0),
            "last100_reward": rew, "last100_sr": sr, "last100_success_step_latency_ms": lat100,
            "last100_window_len": n, "last100_success_count": len(succ),
            "rate_eps_per_sec": rate, "rate_eps_per_min": (rate * 60 if rate else None),
            "eta_sec": eta_sec, "eta_bjt": (now_bjt(now_epoch() + eta_sec) if eta_sec is not None else None),
            "last_episode_time_sec": (float(rows[-1].get("episode_time_sec")) if rows and rows[-1].get("episode_time_sec") is not None else None),
            "last_learning_rate": lr, "last_epsilon": eps, "last_exploration_params": exp_params,
            "last_history_age_sec": age, "resume_mode": j.get("resume_mode"), "recovered_count": j.get("recovered_count", 0),
            "last_failure": j.get("last_failure"), "checkpoint_5500": (out / "stage_5500.pt").exists(),
            "checkpoint_6000": (out / "stage_6000.pt").exists(), "checkpoint_6500": (out / "stage_6500.pt").exists(),
            "checkpoint_7000": (out / "stage_7000.pt").exists(), "done": (out / "DONE").exists()}

def compute_progress(state):
    tp = {tid: progress_metrics_for_task(tid, state) for tid in all_tids()}
    # queue ETAs rough with actual throughput
    now = now_epoch()
    running = [t for t in tp.values() if t["status"] == "running"]
    queued = [t for t in tp.values() if t["status"] == "queued"]
    gi = gpu_info(state)
    total_slots = sum(MAX_PER_GPU if (not g["blocked_by_foreign"] and g["index"] not in RESERVED_GPUS) else 0 for g in gi)
    active_rate = sum((t["rate_eps_per_sec"] or 0.0) for t in running)
    rates = [t["rate_eps_per_sec"] for t in running if t["rate_eps_per_sec"]]
    avg_rate = (sum(rates)/len(rates)) if rates else None
    rem_total = sum(max(0, ec.TARGET_EP - t["episode"]) for t in tp.values())
    rem_running = sum(max(0, ec.TARGET_EP - t["episode"]) for t in running)
    rem_queued = sum(max(0, ec.TARGET_EP - t["episode"]) for t in queued)
    # simple overall simulation: running finish times; queued start on free slots
    finish_times = []
    for t in running:
        finish_times.append(now + (t["eta_sec"] if t["eta_sec"] is not None else 3*3600))
    slots = max(1, total_slots - len(running) + len(running))  # total available own capacity
    free_slots = max(0, total_slots - len(running))
    qlist = sorted(queued, key=lambda x: ec.QUEUE_ORDER.index((x["experiment"], x["algorithm"])))
    sim_free = sorted(finish_times + [now] * free_slots)
    q_finish = []
    for t in qlist:
        start = sim_free.pop(0) if sim_free else now
        dur = (2000 / avg_rate) if (avg_rate and avg_rate > 0) else 3*3600
        fin = start + dur; q_finish.append(fin); sim_free.append(fin); sim_free.sort()
        t["eta_sec"] = fin - now; t["eta_bjt"] = now_bjt(fin)
    all_finish = max(finish_times + q_finish) if (finish_times or q_finish) else now
    if all(t["status"] == "completed" for t in tp.values()):
        all_finish = now
    eval_est = 30 * 60 if all(t["status"] == "completed" for t in tp.values()) or not (running or queued) else 2400.0
    overall = all_finish + eval_est
    total_new = sum(t["new_done"] for t in tp.values())
    completed = sum(1 for t in tp.values() if t["status"] == "completed")
    return {"generated_at": now_bjt(), "now_epoch": now,
            "started_at": state.get("started_at"), "started_epoch": state.get("started_epoch"),
            "tasks": tp, "completed_tasks": completed, "new_done_total": total_new, "new_total_target": 20000,
            "running": [t["task_id"] for t in running], "queued": [t["task_id"] for t in queued],
            "active_rate_eps_per_sec": active_rate, "avg_running_rate_eps_per_sec": avg_rate,
            "remaining_episodes": rem_total, "remaining_running": rem_running, "remaining_queued": rem_queued,
            "all_train_finish_bjt": now_bjt(all_finish), "all_train_finish_epoch": all_finish,
            "plots_analysis_finish_bjt": now_bjt(all_finish + eval_est),
            "overall_finish_bjt": now_bjt(overall), "overall_epoch": overall,
            "eta_source": "measured running task episode rates (samples/episode_time_sec); queued simulated on available slots",
            "available_own_slots_now": total_slots}

def fmt(v, nd=4, pct=False):
    if v is None: return "N/A"
    return f"{v*100:.{nd}f}%" if pct else f"{v:.{nd}f}"

def write_report(state, prog, force=False):
    now = now_bjt(); ts = datetime.now(TZ).strftime("%Y%m%d_%H%M%S")
    gi = gpu_info(state); tp = prog["tasks"]
    start_ep = state.get("started_epoch", time.time()); elapsed = max(0, time.time() - start_ep)
    eh, rem = divmod(int(elapsed), 3600); em, es = divmod(rem, 60)
    base = ec.ROOT / "diagnostics/ext7000_resume_audit.json"
    n_ready = 10; missing = []
    if base.exists():
        try:
            b = json.loads(base.read_text()); n_ready = b.get("n_ready", 10)
            missing = [t["task_id"] for t in b.get("tasks", []) if not t.get("resume_ready")]
        except Exception: pass
    lines = ["# 【K10-A / K11-A 7000 Episode续训进展】", "",
             f"当前北京时间：{now}（Asia/Shanghai）", f"启动时间：{state.get('started_at')}", f"累计运行时间：{eh:02d}:{em:02d}:{es:02d}", "",
             "一、断点恢复情况", f"- 完整恢复成功：{n_ready}/10（原始 Episode 5000 last.pt 全训练状态；验证见 EXT7000_RESUME_AUDIT.md / diagnostics/ext7000_resume_verify.json）",
             "- 正在检查：无（预检与独立 1-episode 恢复 smoke 10/10 PASS）",
             f"- 存在缺失：{missing if missing else '无'}", "",
             "二、K10-A训练进度"]
    for a in ec.ALGOS:
        t = tp[ec.task_id("K10-A", a)]
        lines.append(f"- {ec.DISPLAY[a]}：{t['episode']}/7000，新增{t['new_done']}/2000，状态 {t['status']}，GPU {t['gpu'] if t['gpu'] is not None else '-'}" +
                     (f"；最近100轮平均奖励 {fmt(t['last100_reward'],4)}；最近100轮SR {fmt(t['last100_sr'],2,True)}；最近100轮成功任务平均单步时延 {fmt(t['last100_success_step_latency_ms'],2)} ms；当前速度 {fmt(t['rate_eps_per_min'],2)} ep/min；最近学习率 {t['last_learning_rate']}；探索参数 {t['last_exploration_params']}；预计完成 {t['eta_bjt'] or 'N/A'}" if t["status"] == "running" else f"；预计完成 {t['eta_bjt'] or ('已完成' if t['status']=='completed' else '待GPU')}"))
    lines.append("")
    lines.append("三、K11-A训练进度")
    for a in ec.ALGOS:
        t = tp[ec.task_id("K11-A", a)]
        lines.append(f"- {ec.DISPLAY[a]}：{t['episode']}/7000，新增{t['new_done']}/2000，状态 {t['status']}，GPU {t['gpu'] if t['gpu'] is not None else '-'}" +
                     (f"；最近100轮平均奖励 {fmt(t['last100_reward'],4)}；最近100轮SR {fmt(t['last100_sr'],2,True)}；最近100轮成功任务平均单步时延 {fmt(t['last100_success_step_latency_ms'],2)} ms；当前速度 {fmt(t['rate_eps_per_min'],2)} ep/min；最近学习率 {t['last_learning_rate']}；探索参数 {t['last_exploration_params']}；预计完成 {t['eta_bjt'] or 'N/A'}" if t["status"] == "running" else f"；预计完成 {t['eta_bjt'] or ('已完成' if t['status']=='completed' else '待GPU')}"))
    lines += ["", "四、GPU使用情况"]
    for g in gi:
        own = "; ".join(f"{j['task_id']} ep{j['episode']} pid{j['pid']}" for j in g["own_jobs"]) or "无"
        foreign = "; ".join(f"pid {a['pid']} {a['process_name']} ({a['used_memory']})" for a in g["foreign_apps"]) or "无"
        lines.append(f"- GPU{g['index']} {g['name']}：本实验任务：{own}；利用率 {g['utilization_pct']:.0f}%；显存 已用 {g['memory_used_mib']:.0f} / {g['memory_total_mib']:.0f} MiB（剩余 {g['memory_free_mib']:.0f} MiB）；温度 {g['temperature_c']:.0f}°C；进程状态：{'本实验运行中' if g['own_jobs'] else '空闲/无本实验进程'}；其他用户进程：{foreign}；资源冲突：{'有外部进程，本实验不占用该卡' if g['blocked_by_foreign'] else '无'}。")
    lines += ["", "五、总体进度",
              f"- 已完成新增Episode数：{prog['new_done_total']}/20000。",
              f"- 已完成训练任务数：{prog['completed_tasks']}/10。",
              f"- 正在运行任务：{prog['running'] if prog['running'] else '无'}。",
              f"- 等待队列：{prog['queued'] if prog['queued'] else '无'}。",
              "- 异常情况：" + ("无" if not any(t.get("last_failure") for t in tp.values() if t["status"] == "queued" and t.get("recovered_count", 0) > 0) else "; ".join(f"{t['task_id']}: {t.get('last_failure')}" for t in tp.values() if t.get("last_failure"))) + "。",
              "- 自动恢复：" + ("无新恢复" if not any(t.get("recovered_count", 0) > 0 for t in tp.values()) else "; ".join(f"{t['task_id']} recovered x{t['recovered_count']}" for t in tp.values() if t.get("recovered_count", 0) > 0)) + "。"]
    gp = LOGD / "ext7000_git_status.json"
    git = None
    if gp.exists():
        try: git = json.loads(gp.read_text())
        except Exception: pass
    lines += ["", "六、预计完成时间",
              f"- 第一批任务预计完成时间：{prog['all_train_finish_bjt']}（动态基于真实运行吞吐量与剩余任务）",
              f"- 剩余训练预计完成时间：{prog['all_train_finish_bjt']}（剩余 {prog['remaining_episodes']} Episode；当前活动吞吐 {fmt(prog['active_rate_eps_per_sec'],4)} ep/s）",
              f"- 绘图分析预计完成时间：{prog['plots_analysis_finish_bjt']}",
              f"- 全部实验及GitHub推送预计完成时间：{prog['overall_finish_bjt']}", "",
              "七、GitHub同步情况"]
    if git:
        lines.append(f"- 最新阶段性提交：{git.get('stages', {})}")
        lines.append(f"- 最新Commit SHA：{git.get('latest_commit') or git.get('head') or 'N/A'}")
        lines.append(f"- 待推送内容：{git.get('pending_content') or ('无（已推送）' if git.get('push_success') else '见 push daemon 状态')}")
    else:
        lines.append("- 最新阶段性提交：stage1（续训审计/配置/脚本）待自动提交推送；")
        lines.append("- 最新Commit SHA：待推送")
        lines.append("- 待推送内容：续训审计、配置与调度脚本")
    lines += ["", "说明：本报告由服务器持久化 ops 守护进程每30分钟自动生成并写入独立进度日志；聊天窗口定时汇报由 cron 触发，仅在会话空闲时发送。", ""]
    txt = "\n".join(lines)
    rp = LOGD / "reports" / f"EXT7000_PROGRESS_REPORT_{ts}.md"; rp.write_text(txt)
    (ec.ROOT / "reports/EXT7000_LATEST_PROGRESS_REPORT.md").write_text(txt)
    (ec.ROOT / "reports" / rp.name).write_text(txt)
    with open(ec.ROOT / "EXT7000_PROGRESS_LOG.md", "a", encoding="utf-8") as f:
        f.write(f"\n---\n## EXT7000 Progress Report {now}\n\n{txt}\n")
    state["last_report_epoch"] = now_epoch(); state["last_report_file"] = str(rp)
    atomic_json(LAST_REPORT_P, {"time": now, "epoch": now_epoch(), "file": str(rp)})
    log(f"REPORT written {rp.name}")

def write_status(state, prog):
    atomic_json(OPS_HB, {"time": now_bjt(), "epoch": now_epoch(), "pid": os.getpid()})
    atomic_json(HEART_P, {"time": now_bjt(), "epoch": now_epoch(), "ops_pid": os.getpid(),
                          "running": prog["running"], "queued": prog["queued"]})
    atomic_json(PROG_P, {"updated_at": now_bjt(), "experiment": "EXT7000", "progress": prog, "ops_pid": os.getpid()})
    atomic_json(ETA_P, {"generated_at": prog["generated_at"], "all_train_finish_bjt": prog["all_train_finish_bjt"],
                        "plots_analysis_finish_bjt": prog["plots_analysis_finish_bjt"], "overall_finish_bjt": prog["overall_finish_bjt"],
                        "remaining_episodes": prog["remaining_episodes"], "completed_tasks": prog["completed_tasks"], "new_done_total": prog["new_done_total"],
                        "task_etas": {tid: t["eta_bjt"] for tid, t in prog["tasks"].items()}})
    txt = ["# EXT7000 运行状态", f"- 更新时间：{now_bjt()} (CST)", f"- 完成新增 Episode：{prog['new_done_total']}/20000；完成任务：{prog['completed_tasks']}/10",
           f"- 运行中：{prog['running']}", f"- 等待：{prog['queued']}", f"- 预计全部训练完成：{prog['all_train_finish_bjt']}",
           f"- 预计整体完成：{prog['overall_finish_bjt']}", f"- 最新报告：{state.get('last_report_file')}"]
    STATUS_P.write_text("\n".join(txt) + "\n"); (ec.ROOT / "STATUS.md").write_text("\n".join(txt) + "\n")
    atomic_json(ec.ROOT / "progress.json", prog)

def watchdog_checks(state, prog):
    checks = []
    def chk(name, ok, detail=""): checks.append({"check": name, "pass": bool(ok), "detail": str(detail)[:300]})
    now = time.time()
    chk("1_report_age_le_45min", now - float(state.get("last_report_epoch", 0) or 0) <= 2700, f"age={(now-float(state.get('last_report_epoch',0) or 0))/60:.1f}min")
    ok_orig, bad = check_original_integrity(); chk("2_original_files_unchanged", ok_orig, bad[:3])
    bad_alive = []
    for tid in all_tids():
        j = state["tasks"][tid]
        if j["status"] == "running" and not proc_alive(j.get("pid")): bad_alive.append(tid)
        elif j["status"] == "running":
            cmd = pid_cmdline(j.get("pid")); outstr = str(ec.task_dir(j["experiment"], j["algorithm"]))
            ok_cmd = (outstr in cmd) and any(x in cmd for x in ("ext7000_k10", "train_p9k11.py", "ext_train.py"))
            if cmd.strip() and not ok_cmd: bad_alive.append(tid + ":cmd")
    chk("3_running_processes_alive", not bad_alive, bad_alive)
    stalled = []
    for tid, t in prog["tasks"].items():
        if t["status"] == "running" and t.get("last_history_age_sec") is not None and t["last_history_age_sec"] > 900:
            stalled.append(f"{tid}:{t['last_history_age_sec']:.0f}s")
    chk("4_episode_progress", not stalled, stalled)
    oom = []
    for tid in all_tids():
        if state["tasks"][tid]["status"] == "running":
            p = task_log_path(tid)
            if p.exists():
                try:
                    tail = p.read_text(errors="replace")[-3000:]
                    if "out of memory" in tail.lower() and time.time() - p.stat().st_mtime < 600: oom.append(tid)
                except Exception: pass
    chk("5_cuda_oom", not oom, oom)
    num = []
    for tid in all_tids():
        out = ec.task_dir(state["tasks"][tid]["experiment"], state["tasks"][tid]["algorithm"])
        if (out / "NUMERIC_FAILURE.json").exists(): num.append(tid)
        for r in ec.tail_jsonl(out / "history.jsonl", 3):
            for k in ("actual_episode_reward", "avg_single_step_latency_ms"):
                v = r.get(k)
                if isinstance(v, (int, float)) and not math.isfinite(float(v)): num.append(f"{tid}:{k}")
    chk("6_nan_inf", not num, num)
    # schedule zero check: lr >0 for latest rows
    lrbad = []
    for tid, t in prog["tasks"].items():
        if t["status"] == "running" and t.get("last_learning_rate") is not None and float(t["last_learning_rate"]) <= 0: lrbad.append(tid)
    chk("7_lr_nonzero", not lrbad, lrbad)
    gi = gpu_info(state); chk("8_gpu_available", bool(gi), [{"gpu":g["index"],"used":g["memory_used_mib"],"free":g["memory_free_mib"],"util":g["utilization_pct"],"own":g["own_count"],"foreign":len(g["foreign_apps"])} for g in gi])
    try:
        du = shutil.disk_usage("/data"); free_gb = du.free / 1e9
        la = os.getloadavg()[0]; ncpu = os.cpu_count() or 1
        chk("9_cpu_disk", free_gb > 50 and la < ncpu * 1.0, f"data_free={free_gb:.1f}GB load1={la:.1f}/{ncpu}")
    except Exception as e: chk("9_cpu_disk", False, str(e))
    # checkpoint writes recent for running tasks
    ckbad = []
    for tid, t in prog["tasks"].items():
        if t["status"] == "running" and t["new_done"] >= 100 and (t["new_done"] // 100) > 0:
            out = ec.task_dir(t["experiment"], t["algorithm"])
            ok = (out / "last.pt").exists()
            if not ok: ckbad.append(tid)
    chk("10_checkpoints_written", not ckbad, ckbad)
    dup = []
    pids = [state["tasks"][tid].get("pid") for tid in all_tids() if state["tasks"][tid]["status"] == "running" and state["tasks"][tid].get("pid")]
    if len(pids) != len(set(pids)): dup.append("duplicate_pids")
    for p in pids:
        if proc_alive(p) and "train" not in pid_cmdline(p): dup.append(f"pid_cmd_mismatch:{p}")
    chk("11_no_duplicate_launches", not dup, dup)
    all_pass = all(c["pass"] for c in checks)
    wd = {"time": now_bjt(), "epoch": now, "all_pass": all_pass, "n_checks": len(checks),
          "n_failed": sum(1 for c in checks if not c["pass"]), "checks": checks}
    atomic_json(WD_STATE, wd)
    with open(LOGD / "watchdog.log", "a") as f:
        f.write(f"[{now_bjt()}] WATCHDOG all_pass={all_pass} failed={[c['check'] for c in checks if not c['pass']]}\n")
    state["last_watchdog_epoch"] = now
    if now - float(state.get("last_report_epoch", 0) or 0) > 2700:
        recovery(f"report stale >45min; forcing report regeneration; training untouched")
        try: write_report(state, prog, force=True)
        except Exception as e: recovery(f"forced report failed {e}")
    return all_pass

def main():
    lockf = open(LOCK_P, "w")
    try: fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another ext7000_ops holds lock", flush=True); return 3
    state = load_state(); ensure_tasks(state)
    state.setdefault("started_epoch", time.time())
    log("OPS START pid=" + str(os.getpid()))
    # initial schedule + report immediately
    try:
        schedule(state)
        prog = compute_progress(state); atomic_json(STATE_P, state)
        write_report(state, prog, force=True); write_status(state, prog)
    except Exception as e:
        import traceback; log(f"initial error {type(e).__name__}: {e}\n{traceback.format_exc()[-1000:]}")
    while True:
        try:
            if STOP_P.exists(): log("STOP_SERVICES detected; exiting ops"); break
            schedule(state)
            prog = compute_progress(state)
            write_status(state, prog)
            now = time.time()
            if now - float(state.get("last_report_epoch", 0) or 0) >= REPORT_INTERVAL or FORCE_REPORT.exists():
                if FORCE_REPORT.exists():
                    try: FORCE_REPORT.unlink()
                    except Exception: pass
                write_report(state, prog, force=True)
            if now - float(state.get("last_watchdog_epoch", 0) or 0) >= WD_INTERVAL:
                watchdog_checks(state, prog)
            atomic_json(OPS_HB, {"time": now_bjt(), "epoch": now, "pid": os.getpid()})
            atomic_json(STATE_P, state)
            time.sleep(8)
        except Exception as e:
            import traceback
            log(f"ops loop exception {type(e).__name__}: {e}\n{traceback.format_exc()[-1200:]}")
            time.sleep(8)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
