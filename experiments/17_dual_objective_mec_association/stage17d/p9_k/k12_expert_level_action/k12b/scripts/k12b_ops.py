#!/usr/bin/env python3
"""K12-B autonomous scheduler + persistent reporting + watchdog daemon.
Schedules five DRL trainings and K12-B Dev-300/Val-Seen eval jobs on safe GPUs only
(never touches other users' processes/GPU1 while occupied), recovers own crashes,
writes STATUS/progress/heartbeat/latest_eta/watchdog and Chinese 30-min reports."""
from __future__ import annotations
import fcntl, json, math, os, shutil, signal, subprocess, sys, time
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k12b_common as k12
ROOT = k12.K12B_ROOT; RUN_ROOT = k12.SERVER_RUN_ROOT; LOGD = k12.SERVER_LOG_DIR
for d in [LOGD, LOGD / "logs", LOGD / "workers", LOGD / "eval_logs", LOGD / "reports", LOGD / "failed_attempts", ROOT / "reports"]:
    d.mkdir(parents=True, exist_ok=True)
STATE_P = LOGD / "k12b_ops_state.json"
HEART_P = LOGD / "heartbeat.json"
OPS_HB = LOGD / "k12b_ops_heartbeat.json"
PROG_P = LOGD / "progress.json"
STATUS_P = LOGD / "STATUS.md"
ETA_P = LOGD / "latest_eta.json"
WD_LOG = LOGD / "watchdog.log"
WD_STATE = LOGD / "watchdog_status.json"
LAST_REPORT_P = LOGD / "last_report.json"
RECOVERY_LOG = LOGD / "recovery.log"
RECOVERY_MD = ROOT / "K12B_RECOVERY_LOG.md"
LOCK_P = LOGD / "k12b_ops.lock"
FORCE_REPORT = LOGD / "FORCE_REPORT"
PY = "/home/zhangty/envs/citynav-mec/bin/python"
TZ = timezone(timedelta(hours=8))
REPORT_INTERVAL = 1800
WD_INTERVAL = 300
TRAIN_ORDER = ["dqn", "ddpg", "td3", "sac", "ppo"]
PREF_GPU = {"dqn": 0, "ddpg": 0, "td3": 1, "sac": 1, "ppo": 2}
TARGET_EPS = 5000
SYS_IGNORE = ("gnome-remote-desktop-daemon",)
MIN_FREE_MIB = 9000.0
RESERVE_MIB = 3000.0


def now_epoch(): return time.time()
def now_bjt(ts=None):
    return datetime.fromtimestamp(time.time() if ts is None else ts, TZ).strftime("%Y-%m-%d %H:%M:%S")


def atomic_json(p, obj):
    p = Path(p); tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n"); os.replace(tmp, p)


def log(msg):
    line = f"[{now_bjt()}] {msg}"
    print(line, flush=True)
    with open(LOGD / "ops.log", "a") as f: f.write(line + "\n")


def recovery(msg):
    line = f"[{now_bjt()}] {msg}"
    with open(RECOVERY_LOG, "a") as f: f.write(line + "\n")
    try:
        if not RECOVERY_MD.exists():
            RECOVERY_MD.write_text("# K12-B 自动恢复日志 / Recovery Log\n\n"
                                   "记录 watchdog 与 ops 自动检测、隔离、恢复事件；正常训练不会被无故终止。\n\n", encoding="utf-8")
        with open(RECOVERY_MD, "a", encoding="utf-8") as f:
            f.write(f"- [{now_bjt()}] {msg}\n")
    except Exception:
        pass
    log("RECOVERY " + msg)


_SHA_CACHE = {}


def sha(p):
    p = Path(p)
    try:
        st = p.stat()
    except Exception:
        return None
    key = (str(p), int(st.st_size), int(st.st_mtime_ns))
    if key not in _SHA_CACHE:
        _SHA_CACHE.clear()
        _SHA_CACHE[key] = k12.sha256_file(p)
    return _SHA_CACHE[key]


def tail_jsonl(path, n=200):
    p = Path(path)
    if not p.exists(): return []
    try:
        data = p.read_bytes()
        if data and not data.endswith(b"\n"):
            cut = data.rfind(b"\n"); data = data[:cut + 1] if cut >= 0 else b""
        lines = data.decode("utf-8", errors="replace").splitlines()[-n:]
        out = []
        for ln in lines:
            if ln.strip():
                try: out.append(json.loads(ln))
                except Exception: pass
        return out
    except Exception:
        return []


def proc_alive(pid):
    try:
        pid = int(pid)
        if pid <= 0: return False
        st = open(f"/proc/{pid}/stat").read().split()
        if len(st) > 2 and st[2] == "Z": return False
        return len(open(f"/proc/{pid}/cmdline", "rb").read()) > 0
    except Exception:
        return False


def pid_cmdline(pid):
    try: return open(f"/proc/{int(pid)}/cmdline", "rb").read().replace(b"\x00", b" ").decode("utf-8", errors="replace")
    except Exception: return ""


def query_gpus():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,name,uuid,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        out = []
        for ln in r.stdout.strip().splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) >= 8:
                out.append({"index": int(p[0]), "name": p[1], "uuid": p[2], "memory_total_mib": float(p[3]),
                            "memory_used_mib": float(p[4]), "memory_free_mib": float(p[5]), "utilization_pct": float(p[6]),
                            "temperature_c": float(p[7].split()[0])})
        return out
    except Exception:
        return []


def query_apps():
    try:
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory,process_name",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        out = []
        for ln in r.stdout.strip().splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) >= 4:
                try: pid = int(p[1])
                except Exception: continue
                out.append({"gpu_uuid": p[0], "pid": pid, "used_memory": p[2], "process_name": p[3]})
        return out
    except Exception:
        return []


def load_state():
    if STATE_P.exists():
        try: return json.loads(STATE_P.read_text())
        except Exception: pass
    return {"started_at": now_bjt(), "started_epoch": time.time(), "train": {}, "eval": {}, "samples": {}, "eval_samples": {},
            "last_report_epoch": 0.0, "last_watchdog_epoch": 0.0, "milestones": {},
            "selections": {}, "stage_state": {}}


def own_running_pids(state):
    out = set()
    for a, j in state["train"].items():
        if j.get("status") == "running" and proc_alive(j.get("pid")): out.add(int(j["pid"]))
    for jid, j in state["eval"].items():
        if j.get("status") == "running" and proc_alive(j.get("pid")): out.add(int(j["pid"]))
    return out


def gpu_info(state, gpus=None, apps=None):
    gpus = query_gpus() if gpus is None else gpus
    apps = query_apps() if apps is None else apps
    own = own_running_pids(state)
    by_uuid = {}
    for a in apps: by_uuid.setdefault(a["gpu_uuid"], []).append(a)
    res = []
    for g in gpus:
        al = by_uuid.get(g["uuid"], [])
        foreign = [a for a in al if a["pid"] not in own and not any(s in a["process_name"] for s in SYS_IGNORE)]
        own_apps = [a for a in al if a["pid"] in own]
        own_jobs = []
        for a, j in state["train"].items():
            if j.get("status") == "running" and j.get("gpu") == g["index"] and proc_alive(j.get("pid")):
                own_jobs.append({"type": "train", "id": a, "pid": j["pid"]})
        for jid, j in state["eval"].items():
            if j.get("status") == "running" and j.get("gpu") == g["index"] and proc_alive(j.get("pid")):
                own_jobs.append({"type": "eval", "id": jid, "pid": j["pid"]})
        own_count = len(own_jobs)
        # reserved memory for very recently launched own jobs not yet visible
        recent = 0
        for j in list(state["train"].values()) + list(state["eval"].values()):
            if j.get("status") == "running" and j.get("gpu") == g["index"] and (time.time() - float(j.get("started_epoch", 0)) < 120):
                recent += 1
        eff_free = g["memory_free_mib"] - max(0, recent - len(own_apps)) * RESERVE_MIB
        res.append({**g, "own_jobs": own_jobs, "own_count": own_count, "foreign_apps": foreign,
                    "blocked_by_foreign": bool(foreign), "eff_free_mib": eff_free,
                    "launch_ok_count": bool((not foreign) and own_count < 2 and eff_free >= MIN_FREE_MIB)})
    return res


def choose_gpu(state, pref=None, gpus=None, apps=None):
    gi = gpu_info(state, gpus, apps)
    avail = [g for g in gi if g["launch_ok_count"]]
    if not avail: return None, gi
    if pref is not None:
        m = [g for g in avail if g["index"] == pref]
        if m: return m[0]["index"], gi
    # prefer least loaded own jobs, then most free memory
    avail.sort(key=lambda g: (g["own_count"], -g["eff_free_mib"], g["index"]))
    return avail[0]["index"], gi


def train_paths(algo):
    out = RUN_ROOT / f"D_{algo}"
    return out, LOGD / "logs" / f"K12B_train_{algo}.log", LOGD / "workers" / f"train_{algo}.pid"


def eval_paths(spec):
    out = Path(spec["out"])
    return out, LOGD / "eval_logs" / f"{spec['job_id']}.log", LOGD / "workers" / f"{spec['job_id']}.pid"


def archive_dir(src, tag):
    src = Path(src)
    if not src.exists(): return None
    dst = LOGD / "failed_attempts" / f"{tag}_{datetime.now(TZ).strftime('%Y%m%d_%H%M%S')}"
    try:
        shutil.move(str(src), str(dst)); return str(dst)
    except Exception as e:
        log(f"archive_dir failed {src}: {e}"); return None


def train_done(algo):
    out = RUN_ROOT / f"D_{algo}"
    if not (out / "DONE").exists(): return False
    rows = tail_jsonl(out / "history.jsonl", 2)
    if not rows: return False
    if int(rows[-1].get("episode", 0)) < TARGET_EPS: return False
    ts = out / "training_summary.json"
    if not ts.exists(): return False
    try:
        d = json.loads(ts.read_text())
        return int(d.get("episodes", 0)) == TARGET_EPS and int(d.get("final_episode", 0)) == TARGET_EPS
    except Exception:
        return False


def eval_complete(spec):
    out = Path(spec["out"]); cp = out / "complete.json"; dp = out / "DONE"; jp = out / "journal.jsonl"
    if not (dp.exists() and cp.exists()): return False, "incomplete"
    try:
        c = json.loads(cp.read_text())
    except Exception:
        return False, "corrupt_complete"
    if not c.get("audit_pass") or int(c.get("n_rows", 0)) != int(spec["n_tasks"]):
        return False, "audit_or_count_fail"
    cur_sha = sha(spec["checkpoint"])
    if c.get("checkpoint_sha256") != spec["sha"] or cur_sha != spec["sha"]:
        return False, "checkpoint_sha_changed"
    return True, "ok"


def make_train_specs():
    specs = {}
    for a in TRAIN_ORDER:
        out, logp, pidp = train_paths(a)
        specs[a] = {"kind": "train", "algo": a, "out": str(out), "log": str(logp), "pref_gpu": PREF_GPU.get(a)}
    return specs


def discover_eval_specs(state):
    specs = {}
    # Dev-300 candidate checkpoints
    for a in k12.ALGOS:
        for ep in k12.EPS:
            ck = k12.checkpoint_path(a, ep)
            if not ck.exists(): continue
            try:
                stt = ck.stat()
                if stt.st_size <= 0: continue
                if time.time() - stt.st_mtime < 20.0: continue
            except Exception:
                continue
            if a == "ppo" and ep == 5000 and not train_done("ppo"):
                continue
            jid = f"K12B_DEV300_{a}_ep{ep}"
            out = ROOT / "dev300" / a / f"ep{ep}"
            specs[jid] = {"job_id": jid, "kind": "dev300", "algorithm": a, "episode": ep, "priority": 30,
                          "checkpoint": str(ck), "sha": sha(ck), "out": str(out),
                          "log": str(LOGD / "eval_logs" / f"{jid}.log"), "n_tasks": k12.DEV_N,
                          "split": "dev300"}
    # Val-Seen selected checkpoints
    for a in k12.ALGOS:
        selp = ROOT / "data" / f"selection_{a}.json"
        if not selp.exists(): continue
        try: sel = json.loads(selp.read_text())
        except Exception: continue
        if not sel.get("ready"): continue
        ep = int(sel["selected_episode"]); ck = Path(sel["selected_checkpoint"])
        if not ck.exists(): continue
        jid = f"K12B_VAL_SEEN_{a}_ep{ep}"
        specs[jid] = {"job_id": jid, "kind": "val_seen", "algorithm": a, "episode": ep, "priority": 20,
                      "checkpoint": str(ck), "sha": sha(ck), "out": str(ROOT / "val_seen" / a),
                      "log": str(LOGD / "eval_logs" / f"{jid}.log"), "n_tasks": k12.VAL_N,
                      "split": "val_seen"}
    return specs


def launch_process(cmd, logp, pidp, env_extra):
    logp = Path(logp); logp.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy(); env.update(env_extra); env["PYTHONUNBUFFERED"] = "1"
    logf = open(logp, "a")
    logf.write(f"\n===== LAUNCH {now_bjt()} cmd={' '.join(cmd)} CUDA_VISIBLE_DEVICES={env_extra.get('CUDA_VISIBLE_DEVICES')} =====\n"); logf.flush()
    p = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
    Path(pidp).parent.mkdir(parents=True, exist_ok=True); Path(pidp).write_text(str(p.pid) + "\n")
    return p.pid


def launch_train(state, algo, spec):
    out = Path(spec["out"])
    j = state["train"].get(algo, {})
    resume = j.get("pending_resume") and (out / "last.pt").exists() and not j.get("pending_fresh")
    g, gi = choose_gpu(state, spec.get("pref_gpu"))
    if g is None: return False, gi
    if not resume:
        if out.exists() and any(out.iterdir()):
            arch = archive_dir(out, f"train_{algo}_fresh")
            recovery(f"train {algo}: archive non-empty pre-fresh dir to {arch}")
        out.mkdir(parents=True, exist_ok=True)
    cmd = [PY, "-u", "-I", str(HERE / "k12b_train.py"), "--algorithm", algo, "--episodes", str(TARGET_EPS),
           "--out", str(out), "--device", "cuda:0", "--save-every", "100"]
    if resume: cmd += ["--resume", str(out / "last.pt")]
    logp = LOGD / "logs" / f"K12B_train_{algo}.log"; pidp = LOGD / "workers" / f"train_{algo}.pid"
    pid = launch_process(cmd, logp, pidp, {"CUDA_VISIBLE_DEVICES": str(g), "S17C_THREADS": "2"})
    j.update({"status": "running", "pid": pid, "gpu": g, "started_epoch": time.time(),
              "attempts": int(j.get("attempts", 0)) + 1, "pending_resume": False, "pending_fresh": False,
              "last_episode": int(j.get("last_episode", 0)), "last_episode_check_epoch": time.time(),
              "resumed_from_last_pt": bool(resume)})
    state["train"][algo] = j
    log(f"LAUNCH TRAIN {algo} gpu={g} pid={pid} resume={resume} attempts={j['attempts']}")
    return True, gi


def launch_eval(state, spec):
    out = Path(spec["out"])
    if out.exists() and any(out.iterdir()):
        arch = archive_dir(out, spec["job_id"] + "_fresh")
        recovery(f"eval {spec['job_id']}: archive pre-existing dir to {arch} before fresh launch")
    out.mkdir(parents=True, exist_ok=True)
    g, gi = choose_gpu(state, None)
    if g is None: return False, gi
    cmd = [PY, "-u", "-I", str(HERE / "k12b_eval_worker.py"), "--split", spec["split"],
           "--algorithm", spec["algorithm"], "--episode", str(spec["episode"]),
           "--checkpoint", spec["checkpoint"], "--checkpoint-sha256", spec["sha"],
           "--device", "cuda:0", "--out", str(out), "--seed", "42"]
    logp = LOGD / "eval_logs" / f"{spec['job_id']}.log"; pidp = LOGD / "workers" / f"{spec['job_id']}.pid"
    pid = launch_process(cmd, logp, pidp, {"CUDA_VISIBLE_DEVICES": str(g), "S17C_THREADS": "2"})
    j = state["eval"].get(spec["job_id"], {})
    j.update({**{k: v for k, v in spec.items() if k != "log"}, "status": "running", "pid": pid, "gpu": g,
              "started_epoch": time.time(), "attempts": int(j.get("attempts", 0)) + 1,
              "last_completed": int(j.get("last_completed", 0)), "last_progress_epoch": time.time()})
    state["eval"][spec["job_id"]] = j
    log(f"LAUNCH EVAL {spec['job_id']} gpu={g} pid={pid} attempts={j['attempts']}")
    return True, gi


def reconcile(state):
    changed = False
    # training jobs
    for a in TRAIN_ORDER:
        out, logp, pidp = train_paths(a)
        j = state["train"].setdefault(a, {"status": "queued", "attempts": 0, "last_episode": 0})
        if train_done(a):
            if j.get("status") != "completed":
                j.update({"status": "completed", "completed_at": now_bjt(), "pid": None}); changed = True
            continue
        if j.get("status") == "running":
            if proc_alive(j.get("pid")):
                pass
            else:
                # crashed or exited without DONE
                ltail = ""
                try: ltail = (logp.read_text(errors="replace")[-1500:])
                except Exception: pass
                oom = "out of memory" in ltail.lower()
                has_last = (out / "last.pt").exists()
                recovery(f"train {a} pid={j.get('pid')} exited without DONE oom={oom} last_pt={has_last}; scheduling resume/fresh")
                j["status"] = "queued"; j["pid"] = None
                if has_last:
                    j["pending_resume"] = True; j["pending_fresh"] = False
                else:
                    j["pending_resume"] = False; j["pending_fresh"] = True
                j["last_failure_epoch"] = time.time(); j["last_failure_oom"] = bool(oom)
                changed = True
    # eval jobs reconciliation
    for jid, j in list(state["eval"].items()):
        if j.get("status") == "running":
            if proc_alive(j.get("pid")):
                pass
            else:
                out = Path(j["out"])
                cp = out / "complete.json"; dp = out / "DONE"
                ok = False
                if dp.exists() and cp.exists():
                    try:
                        c = json.loads(cp.read_text()); ok = bool(c.get("audit_pass") and int(c.get("n_rows", 0)) == int(j["n_tasks"]))
                    except Exception: ok = False
                if ok:
                    j["status"] = "completed"; j["pid"] = None; j["completed_at"] = now_bjt(); changed = True
                else:
                    ltail = ""
                    try: ltail = Path(j.get("log", LOGD / "eval_logs" / f"{jid}.log")).read_text(errors="replace")[-1500:]
                    except Exception: pass
                    oom = "out of memory" in ltail.lower()
                    arch = archive_dir(out, jid + "_crash")
                    recovery(f"eval {jid} pid={j.get('pid')} exited without DONE; archived {arch} to failed_attempts; will restart whole job from task1")
                    j["status"] = "pending"; j["pid"] = None; j["last_failure_epoch"] = time.time()
                    j["last_failure_oom"] = bool(oom); changed = True
    if changed: atomic_json(STATE_P, state)
    return changed


def sync_progress_and_selection(state):
    # selection when 9 dev candidates complete
    for a in k12.ALGOS:
        sel_p = ROOT / "data" / f"selection_{a}.json"
        if sel_p.exists():
            try:
                sl = json.loads(sel_p.read_text()); sc = Path(sl.get("selected_checkpoint", ""))
                if sl.get("ready") and sc.exists() and sha(sc) == sl.get("selected_checkpoint_sha256"):
                    continue
            except Exception:
                pass
        done_cnt = 0
        for ep in k12.EPS:
            spec = {"out": str(ROOT / "dev300" / a / f"ep{ep}"), "n_tasks": k12.DEV_N,
                    "checkpoint": str(k12.checkpoint_path(a, ep)), "sha": sha(k12.checkpoint_path(a, ep))}
            ok, _ = eval_complete(spec)
            if ok: done_cnt += 1
        if done_cnt == 9:
            r = subprocess.run([PY, "-I", str(HERE / "k12b_select.py"), "--algorithm", a], capture_output=True, text=True, timeout=600)
            log(f"SELECT {a} rc={r.returncode} out={r.stdout.strip()[-300:]} err={r.stderr[-200:]}")
            if r.returncode == 0:
                state["selections"][a] = {"time": now_bjt(), "selected": json.loads((ROOT / "data" / f"selection_{a}.json").read_text()).get("selected_episode")}
    # track eval job completion / progress
    for jid, j in state["eval"].items():
        out = Path(j["out"])
        spec = {"out": str(out), "n_tasks": int(j["n_tasks"]), "checkpoint": j["checkpoint"], "sha": j["sha"]}
        ok, why = eval_complete(spec)
        if ok and j.get("status") != "completed":
            j["status"] = "completed"; j["completed_at"] = now_bjt(); j["pid"] = None
        elif (not ok) and j.get("status") == "completed":
            # checkpoint changed after evaluation -> invalidate
            recovery(f"eval {jid} previously complete invalidated: {why}; archive/re-queue")
            archive_dir(out, jid + "_invalid"); j["status"] = "pending"; j["pid"] = None; j["last_failure_epoch"] = now_bjt()
        stp = out / "state.json"
        if stp.exists() and j.get("status") == "running":
            try:
                st = json.loads(stp.read_text()); j["completed_tasks"] = int(st.get("completed_tasks", 0))
                j["next_task_id"] = st.get("next_task_id")
            except Exception: pass


def schedule(state):
    reconcile(state)
    sync_progress_and_selection(state)
    gpus = query_gpus(); apps = query_apps()
    # 1) pending/queued training first
    for a in TRAIN_ORDER:
        if train_done(a): continue
        j = state["train"].get(a, {})
        if j.get("status") == "running": continue
        spec = make_train_specs()[a]
        ok, gi = launch_train(state, a, spec)
        if ok: atomic_json(STATE_P, state); gpus = query_gpus(); apps = query_apps()
        break  # one training launch per loop to update capacity; loop fast anyway
    # 2) eval pending specs
    specs = discover_eval_specs(state)
    # ensure state has entries for existing completed specs so reports know
    for jid, spec in specs.items():
        ok, why = eval_complete(spec)
        if ok:
            if jid not in state["eval"] or state["eval"][jid].get("status") != "completed":
                old = state["eval"].get(jid, {})
                state["eval"][jid] = {**old, **{k: v for k, v in spec.items() if k != "log"}, "status": "completed", "pid": None}
        else:
            j = state["eval"].get(jid)
            if j is None:
                state["eval"][jid] = {**{k: v for k, v in spec.items() if k != "log"}, "log": spec["log"], "status": "pending", "attempts": 0}
            elif j.get("status") == "completed":
                j["status"] = "pending"
            elif j.get("status") == "running":
                if j.get("sha") != spec["sha"] or j.get("checkpoint") != spec["checkpoint"]:
                    j["status"] = "pending"; j["sha"] = spec["sha"]; j["checkpoint"] = spec["checkpoint"]
    # choose one pending eval to launch per loop when slot free
    pending = []
    for jid, j in state["eval"].items():
        if j.get("status") == "pending":
            spec = specs.get(jid)
            if spec is None: continue
            # refresh sha/spec
            j.update({k: v for k, v in spec.items() if k != "log"}); j["log"] = spec["log"]
            fail_epoch = float(j.get("last_failure_epoch", 0) or 0) if isinstance(j.get("last_failure_epoch"), (int, float)) else 0.0
            if time.time() - fail_epoch < 30: continue
            pending.append((int(j.get("priority", 30)), jid, spec))
    algo_done = {}
    for a in k12.ALGOS:
        algo_done[a] = sum(1 for jj in state["eval"].values() if jj.get("kind") == "dev300" and jj.get("algorithm") == a and jj.get("status") == "completed")
    pending.sort(key=lambda x: (x[0], algo_done.get(x[2]["algorithm"], 0) if x[2].get("kind") == "dev300" else 0, int(x[2].get("episode") or 0), x[1]))
    if pending:
        # only launch if a GPU slot exists; choose_gpu handles foreign
        probe_gpu, gi = choose_gpu(state, None, gpus, apps)
        if probe_gpu is not None:
            _, jid, spec = pending[0]
            launch_eval(state, spec)
    atomic_json(STATE_P, state)


def training_progress(state, algo):
    out = RUN_ROOT / f"D_{algo}"
    histp = out / "history.jsonl"
    rows = tail_jsonl(histp, 200)
    last_ep = int(rows[-1]["episode"]) if rows else 0
    last100 = rows[-100:]
    def mean(xs):
        xs = [float(x) for x in xs if x is not None]
        return float(sum(xs) / len(xs)) if xs else None
    rew100 = mean([r.get("actual_episode_reward") for r in last100])
    sr100 = mean([1.0 if r.get("success") else 0.0 for r in last100])
    lat_s = [float(r["avg_single_step_latency_ms"]) for r in last100 if r.get("success") and r.get("avg_single_step_latency_ms") is not None]
    lat100 = mean(lat_s)
    j = state["train"].get(algo, {})
    pid = j.get("pid")
    alive = bool(j.get("status") == "running" and proc_alive(pid))
    done = train_done(algo)
    status = "completed" if done else ("running" if alive else j.get("status", "queued"))
    # rate from last 100 episode_time_sec
    et = [float(r.get("episode_time_sec")) for r in rows[-100:] if r.get("episode_time_sec") is not None]
    rate = (len(et) / sum(et)) if et and sum(et) > 0 else None
    sm = state.setdefault("samples", {}).setdefault(algo, [])
    if rows:
        sm.append([now_epoch(), last_ep]); sm[:] = [x for x in sm if now_epoch() - x[0] <= 2400]
    rate_recent = None
    if len(sm) >= 2 and sm[-1][1] > sm[0][1] and sm[-1][0] > sm[0][0]:
        rate_recent = (sm[-1][1] - sm[0][1]) / (sm[-1][0] - sm[0][0])
    if rate_recent is not None: rate = rate_recent
    rem = max(0, TARGET_EPS - last_ep)
    eta_sec = rem / rate if (rate and rate > 0 and rem > 0) else (0.0 if rem == 0 else None)
    # diagnostics from recent training logs
    diag_comp = sum(int(r.get("same_expert_comparable_steps", 0)) for r in last100)
    diag_min = sum(int(r.get("same_expert_min_latency_selections", 0)) for r in last100)
    diag_reg = sum(float(r.get("same_expert_regret_sum", 0.0)) for r in last100)
    id_max = max([float(r.get("state_latency_identity_max_error", 0.0)) for r in last100] + [0.0])
    node_counts = np.zeros(10, np.int64)
    for r in last100:
        ms = r.get("node_selection_counts") or r.get("model_selection") or []
        if len(ms) == 10: node_counts += np.asarray(ms, np.int64)
    tot = int(node_counts.sum()); shares = node_counts / tot if tot else np.zeros(10)
    top4 = float(np.sort(shares)[::-1][:4].sum()) if tot else None
    return {
        "algorithm": algo, "episodes": last_ep, "target": TARGET_EPS,
        "progress_pct": round(100.0 * last_ep / TARGET_EPS, 2),
        "status": status, "alive": alive, "pid": pid, "gpu": j.get("gpu"), "done": done,
        "reward_m100": rew100, "sr_m100": sr100, "success_latency_m100_ms": lat100,
        "rate_eps_per_sec": rate, "rate_eps_per_min": (rate * 60 if rate else None),
        "eta_sec": eta_sec, "eta_bjt": (now_bjt(now_epoch() + eta_sec) if eta_sec is not None else None),
        "last_episode_time_sec": (float(rows[-1].get("episode_time_sec")) if rows and rows[-1].get("episode_time_sec") is not None else None),
        "last_history_mtime_age_sec": ((now_epoch() - histp.stat().st_mtime) if histp.exists() else None),
        "diag_m100": {"same_expert_min_selection_rate": (diag_min / diag_comp if diag_comp else None),
                      "same_expert_regret_mean_ms": (diag_reg / diag_comp if diag_comp else None),
                      "state_latency_identity_max_error_ms": id_max,
                      "top4_action_share": top4},
        "attempts": int(j.get("attempts", 0)),
    }


def eval_progress(state):
    specs = discover_eval_specs(state)
    res = {"dev": {}, "val": {}, "pending_jobs": 0, "running_jobs": [],
           "all_candidates_done": 0, "all_val_done": 0, "total_tasks_done": 0, "total_tasks_planned": 13500 + 12490}
    for a in k12.ALGOS:
        done_eps = []; best = None; best_ep = None
        for ep in k12.EPS:
            out = ROOT / "dev300" / a / f"ep{ep}"
            spec = {"out": str(out), "n_tasks": k12.DEV_N, "checkpoint": str(k12.checkpoint_path(a, ep)), "sha": sha(k12.checkpoint_path(a, ep))}
            ok, _ = eval_complete(spec)
            if ok:
                done_eps.append(ep); res["all_candidates_done"] += 1
                try:
                    c = json.loads((out / "complete.json").read_text()); rw = float(c["metrics"]["avg_reward"])
                    if best is None or rw > best: best = rw; best_ep = ep
                except Exception: pass
        res["dev"][a] = {"completed": len(done_eps), "total": 9, "done_episodes": done_eps,
                         "best_avg_reward": best, "best_episode": best_ep}
        vout = ROOT / "val_seen" / a
        vdone = 2498 if (vout / "DONE").exists() and (vout / "complete.json").exists() else 0
        vc = 0
        vst = vout / "state.json"
        if vdone == 0 and vst.exists():
            try: vc = int(json.loads(vst.read_text()).get("completed_tasks", 0))
            except Exception: vc = 0
        if vdone == 0:
            jids = [jid for jid, j in state["eval"].items() if j.get("kind") == "val_seen" and j.get("algorithm") == a]
            for jid in jids:
                j = state["eval"][jid]
                if j.get("status") == "running":
                    try: vc = int(json.loads(vst.read_text()).get("completed_tasks", 0)) if vst.exists() else 0
                    except Exception: pass
        if vout.exists() and (vout / "complete.json").exists():
            try:
                cc = json.loads((vout / "complete.json").read_text())
                if cc.get("audit_pass") and int(cc.get("n_rows", 0)) == 2498: vdone = 2498
            except Exception: pass
        res["val"][a] = {"completed_tasks": int(vdone if vdone else vc), "target": 2498,
                         "done": bool(vdone == 2498)}
        res["all_val_done"] += int(vdone == 2498)
    active_jobs = []
    for jid, j in state["eval"].items():
        if j.get("status") == "running" and proc_alive(j.get("pid")):
            out = Path(j["out"]); comp = 0; total = int(j.get("n_tasks", 0))
            stp = out / "state.json"
            if stp.exists():
                try: comp = int(json.loads(stp.read_text()).get("completed_tasks", 0))
                except Exception: comp = 0
            if not comp:
                jp = out / "journal.jsonl"
                if jp.exists(): comp = len(tail_jsonl(jp, 100000))
            active_jobs.append({"job_id": jid, "kind": j.get("kind"), "algorithm": j.get("algorithm"),
                                "episode": j.get("episode"), "completed": comp, "n_tasks": total,
                                "gpu": j.get("gpu"), "pid": j.get("pid")})
        elif j.get("status") in ("pending",):
            res["pending_jobs"] += 1
    # completed tasks count
    for a in k12.ALGOS:
        res["total_tasks_done"] += res["dev"][a]["completed"] * 300
        if res["val"][a]["done"]: res["total_tasks_done"] += 2498
        else: res["total_tasks_done"] += res["val"][a]["completed_tasks"]
    res["running_jobs"] = active_jobs
    res["pending_jobs"] = max(0, 45 - res["all_candidates_done"]) + max(0, 5 - res["all_val_done"])
    return res


def compute_eta(state, tp, ep):
    now = now_epoch()
    etas = {}
    running_finish = []
    hist_dur_tmp = {"dqn": 3.5 * 3600, "ddpg": 3.6 * 3600, "ppo": 3.5 * 3600, "td3": 2.1 * 3600, "sac": 2.1 * 3600}
    for a in k12.ALGOS:
        p = tp[a]; eta_sec = p["eta_sec"]
        if p["done"]: etas[a] = {"eta_bjt": now_bjt(now), "eta_sec": 0.0, "method": "completed"}
        elif p["status"] == "running":
            if eta_sec is not None:
                etas[a] = {"eta_bjt": now_bjt(now + eta_sec), "eta_sec": eta_sec, "method": "recent_episode_rate"}
                running_finish.append(now + eta_sec)
            else:
                dur = float(hist_dur_tmp.get(a, 3.0 * 3600))
                st_ep = float(state["train"].get(a, {}).get("started_epoch", now) or now)
                rem_est = max(60.0, dur - max(0.0, now - st_ep))
                etas[a] = {"eta_bjt": now_bjt(now + rem_est), "eta_sec": rem_est, "method": "rough_historical_estimate_running_no_data"}
                running_finish.append(now + rem_est)
        else:
            etas[a] = {"eta_bjt": None, "eta_sec": None, "method": "queued_waiting_gpu"}
    # queued algos: assume start at earliest running finish + historical duration estimate
    hist_dur = {"dqn": 3.5 * 3600, "ddpg": 3.6 * 3600, "ppo": 3.5 * 3600, "td3": 2.1 * 3600, "sac": 2.1 * 3600}
    earliest_free = min(running_finish) if running_finish else now
    sim_free = sorted(running_finish)
    for a in k12.ALGOS:
        if tp[a]["done"] or tp[a]["status"] == "running": continue
        start = sim_free.pop(0) if sim_free else earliest_free
        dur = float(tp[a].get("rate_eps_per_sec") and 5000.0 / tp[a]["rate_eps_per_sec"] or hist_dur.get(a, 3.0 * 3600))
        fin = start + dur; sim_free.append(fin); sim_free.sort()
        etas[a] = {"eta_bjt": now_bjt(fin), "eta_sec": fin - now, "method": "rough_historical_estimate_queued"}
    all_train_finish = max([now + etas[a]["eta_sec"] for a in k12.ALGOS if etas[a]["eta_sec"] is not None] or [now])
    # eval ETA
    active = ep["running_jobs"]
    rem_tasks = max(0, ep["total_tasks_planned"] - ep["total_tasks_done"])
    rate_now = None
    if active:
        rj = ep.setdefault("_rates", {})
        samples = state.setdefault("eval_samples", {})
        rates = []
        for j in active:
            out = ROOT / ("dev300" if j["kind"] == "dev300" else "val_seen") / j["algorithm"] / (f"ep{j['episode']}" if j["kind"] == "dev300" else "")
            jid = j["job_id"]; sm = samples.setdefault(jid, [])
            sm.append([now, j["completed"]]); sm[:] = [x for x in sm if now - x[0] <= 1200]
            if len(sm) >= 2 and sm[-1][1] > sm[0][1] and sm[-1][0] > sm[0][0]:
                rates.append((sm[-1][1] - sm[0][1]) / (sm[-1][0] - sm[0][0]))
        if rates: rate_now = float(sum(rates))
    if rate_now is None:
        # use historical eval worker rate if available (~0.35 tasks/s per worker under contention), else None with note
        rate_now = None
    eval_eta_sec = (rem_tasks / rate_now) if (rate_now and rate_now > 0) else None
    # if no eval yet and training running, rough lower-bound start after all training? note method
    if eval_eta_sec is None:
        eval_eta_sec = None
    overall = all_train_finish + (eval_eta_sec or 0.0) + 1800.0  # plus analysis/plots/reports ~30min
    return {
        "generated_at": now_bjt(), "training_per_algorithm": etas,
        "all_training_finish_bjt": now_bjt(all_train_finish),
        "all_dev300_finish_bjt": (now_bjt(now + eval_eta_sec) if eval_eta_sec is not None else None),
        "all_val_seen_finish_bjt": (now_bjt(now + eval_eta_sec) if eval_eta_sec is not None else None),
        "plots_analysis_finish_bjt": (now_bjt(now + (eval_eta_sec or 0.0) + 1800.0) if eval_eta_sec is not None else None),
        "overall_final_finish_bjt": (now_bjt(overall) if eval_eta_sec is not None else None),
        "notes": {"queued": "rough_historical_estimate_queued; dynamic once running",
                  "eval": ("measured aggregate active-eval throughput" if rate_now else "awaiting eval workers/GPU availability; no fabricated exact ETA"),
                  "overall": "includes ~30min buffer for plots/reports/GitHub verification"},
        "remaining_eval_tasks": rem_tasks, "eval_rate_tasks_per_sec": rate_now}


def fmt_val(v, nd=4, pct=False):
    if v is None: return "N/A"
    return f"{v*100:.{nd}f}%" if pct else f"{v:.{nd}f}"


def write_report(state, tp, ep, eta, force=False):
    now = now_bjt()
    ts = datetime.now(TZ).strftime("%Y%m%d_%H%M%S")
    gis = gpu_info(state)
    start_epoch = float(state.get("started_epoch", state.get("last_report_epoch", time.time()) or time.time()))
    elapsed = max(0.0, time.time() - start_epoch)
    eh, rem = divmod(int(elapsed), 3600); em, es = divmod(rem, 60)
    lines = [f"# K12-B 自动实验进展报告 {now} (CST)\n", "【K12-B 自动实验进展】",
             f"- 当前北京时间：{now}（Asia/Shanghai）",
             f"- 实验开始时间：{state.get('ops_started_at') or state.get('started_at') or now}（首次托管启动）",
             f"- 已运行时长：{eh:02d}:{em:02d}:{es:02d}（约 {elapsed/3600:.2f} 小时）"]
    cur_anom = []
    for a in k12.ALGOS:
        p = tp[a]
        if p["diag_m100"]["state_latency_identity_max_error_ms"] > 1e-3: cur_anom.append(f"{a} state latency identity error")
        if p["status"] in ("crashed",): cur_anom.append(f"{a} crashed")
        if p["status"] == "running" and p.get("last_history_mtime_age_sec") is not None and p["last_history_mtime_age_sec"] > 900:
            cur_anom.append(f"{a} history stale {p['last_history_mtime_age_sec']:.0f}s")
    for j in ep.get("running_jobs", []):
        if j.get("completed_tasks_age_sec") is not None and j["completed_tasks_age_sec"] > 600:
            cur_anom.append(f"{j['job_id']} eval stale")
    lines.append("\n【训练进度】")
    for a in k12.ALGOS:
        p = tp[a]
        lines.append(f"- **{a.upper()}**：{p['episodes']}/{p['target']}（{p['progress_pct']:.2f}%），状态 {p['status']}，GPU {p['gpu'] if p['gpu'] is not None else '-'}；"
                     f"Reward M100={fmt_val(p['reward_m100'])}, SR M100={fmt_val(p['sr_m100'],2,True)}, 成功单步时延 M100={fmt_val(p['success_latency_m100_ms'],2)} ms。")
    lines.append("\n【Dev-300 与 C1 选择】")
    lines.append(f"- Dev-300 候选总完成：{ep['all_candidates_done']}/45（每候选300任务，共13500任务）。")
    for a in k12.ALGOS:
        d = ep["dev"][a]
        selp = ROOT / "data" / f"selection_{a}.json"
        c1 = "尚未完成9候选"
        if selp.exists():
            try:
                sl = json.loads(selp.read_text())
                if sl.get("ready"):
                    c1 = f"已完成 C1，选中 ep{sl.get('selected_episode')}（Dev-300 avg_reward={fmt_val((sl.get('selected_metrics') or {}).get('dev300_avg_reward'),6)}，SR={fmt_val((sl.get('selected_metrics') or {}).get('dev300_sr'),4,True)}）"
                else: c1 = f"待筛选（{len(sl.get('all_candidates', []))}/9）"
            except Exception: c1 = "selection文件读取失败"
        cur = [j for j in ep["running_jobs"] if j["kind"] == "dev300" and j["algorithm"] == a]
        curs = ("; ".join(f"{j['job_id']} {j['completed']}/{j['n_tasks']}" for j in cur) if cur else "无活动任务")
        lines.append(f"- **{a.upper()}**：完成候选 {d['completed']}/9；当前评估：{curs}；C1状态：{c1}；已完成候选中最高 Dev avg_reward={fmt_val(d['best_avg_reward'],6)}（ep{d['best_episode'] if d['best_episode'] else '-'}）。")
    lines.append("\n【Val-Seen 闭环】")
    lines.append(f"- 选中检查点 Val-Seen 完成：{ep['all_val_done']}/5（每个2498任务，共12490任务）。")
    for a in k12.ALGOS:
        v = ep["val"][a]
        selp = ROOT / "data" / f"selection_{a}.json"
        sep = "-"
        if selp.exists():
            try:
                sl = json.loads(selp.read_text()); sep = sl.get("selected_episode", "-") if sl.get("ready") else "-"
            except Exception: pass
        lines.append(f"- **{a.upper()}**：{v['completed_tasks']}/2498（选中 ep{sep}）。")
    lines.append("\n【GPU 使用情况】")
    oom_risk = []
    for g in gis:
        tasks = []
        for j in g["own_jobs"]:
            if j["type"] == "train":
                pp = tp.get(j["id"], {})
                tasks.append(f"TRAIN {j['id'].upper()} ep{pp.get('episodes','?')}/5000")
            else:
                stt = state["eval"].get(j["id"], {})
                tasks.append(f"EVAL {j['id']} {stt.get('completed_tasks',0)}/{stt.get('n_tasks','?')}")
        own = ", ".join(f"{t} (pid {j['pid']})" for t, j in zip(tasks, g["own_jobs"])) or "无"
        foreign = ", ".join(f"pid {a['pid']} {a['process_name']} ({a['used_memory']})" for a in g["foreign_apps"]) or "无"
        temp = g.get("temperature_c", None)
        risk = "低"
        if g["memory_free_mib"] < 3000: risk = "高（显存余量<3GB）"
        elif g.get("temperature_c") is not None and g["temperature_c"] >= 80: risk = "高（温度>=80C）"
        elif g["blocked_by_foreign"]: risk = "受限（存在非本实验进程）"
        elif g["own_count"] >= 2: risk = "中（本实验已占2个计算进程）"
        if risk.startswith("高"): oom_risk.append(f"GPU{g['index']}:{risk}")
        lines.append(f"- GPU{g['index']} {g['name']}：利用率 {g['utilization_pct']:.0f}%，温度 {temp if temp is not None else 'N/A'}°C，显存 已用 {g['memory_used_mib']:.0f} MiB / 总 {g['memory_total_mib']:.0f} MiB / 剩余 {g['memory_free_mib']:.0f} MiB；"
                     f"任务：{own}；非本实验进程：{foreign}；OOM风险：{risk}。")
    if not gis: lines.append("- GPU查询失败，无数据。")
    lines.append("\n【异常与自动修复】")
    lines.append("- 当前异常：" + ("；".join(cur_anom) if cur_anom else "无") + "。")
    if oom_risk: lines.append("- GPU高风险提示：" + "；".join(oom_risk) + "。")
    try:
        rlines = (RECOVERY_LOG.read_text().splitlines()[-8:] if RECOVERY_LOG.exists() else [])
    except Exception: rlines = []
    lines.append("- 最近自动修复记录：" + ("；".join(rlines) if rlines else "无") + "。")
    lines.append("\n【预计完成时间】")
    for a in k12.ALGOS:
        lines.append(f"- {a.upper()} 训练完成：{eta['training_per_algorithm'][a]['eta_bjt'] or '待GPU/排队'}（{eta['training_per_algorithm'][a]['method']}）")
    lines.append(f"- 全部训练完成：{eta['all_training_finish_bjt']}")
    lines.append(f"- 全部 Dev-300 完成：{eta['all_dev300_finish_bjt'] or '等待评估worker速率测量/队列'}")
    lines.append(f"- 全部 Val-Seen 完成：{eta['all_val_seen_finish_bjt'] or '等待评估worker速率测量/队列'}")
    lines.append(f"- 整体实验最终完成：{eta['overall_final_finish_bjt'] or 'N/A'}（动态更新；剩余评估任务 {eta.get('remaining_eval_tasks')}；{eta['notes']['eval']}）")
    if eta.get("remaining_eval_tasks") is not None:
        lines.append(f"- 当前剩余闭环任务数：{eta['remaining_eval_tasks']}（Dev-300 剩余 {max(0,45-ep['all_candidates_done'])*300 if False else max(0,13500 - sum(ep['dev'][a]['completed']*300 for a in k12.ALGOS))}；Val-Seen 剩余 {max(0,12490 - sum(ep['val'][a]['completed_tasks'] for a in k12.ALGOS))}）。")
    lines.append("\n【GitHub 同步】")
    gp = LOGD / "k12b_git_status.json"
    git_info = None
    if gp.exists():
        try: git_info = json.loads(gp.read_text())
        except Exception: git_info = None
    if git_info:
        push_live = None
        ps_p = LOGD / "git_push_status.json"
        if ps_p.exists():
            try: push_live = json.loads(ps_p.read_text())
            except Exception: push_live = None
        latest = (push_live or {}).get("last_success_commit") or git_info.get("latest_commit") or git_info.get("head") or "N/A"
        ptime = (push_live or {}).get("last_success_time") or git_info.get("last_push_time") or "N/A"
        lines.append(f"- 最新远端已核验 commit：{latest}（远端 SHA={(push_live or {}).get('remote_commit', 'N/A')}，成功={((push_live or {}).get('last_success', 'N/A'))}）")
        lines.append(f"- 最近推送时间：{ptime}")
        lines.append(f"- 已推送结果/阶段：{git_info.get('pushed_results') or git_info.get('stages') or 'N/A'}")
        lines.append(f"- 尚未完成阶段：{git_info.get('missing_stages') or 'N/A'}")
    else:
        try:
            r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(k12.REPO), capture_output=True, text=True, timeout=15)
            head = r.stdout.strip() or "N/A"
        except Exception: head = "N/A"
        lines.append(f"- 最新本地 commit：{head}；尚无阶段推送状态记录（最终阶段由自动 finalize/push 写入并核验）。")
        lines.append("- 已推送结果/阶段：待自动阶段提交（仅 K12-B 文件）。")
        lines.append("- 尚未完成阶段：阶段1-7自动提交与远端文件校验。")
    lines.append("\n【下一阶段任务】")
    lines.append("- 自动接续：调度器按安全GPU容量继续训练（每卡最多2个本实验计算进程，尊重其他用户GPU占用），候选 checkpoint 完成后自动进入 Dev-300 队列；9个候选完成自动 C1 选择并启动 Val-Seen；全部完成后自动统计、6张图、10份报告+manifest 与 GitHub 分阶段推送和远端校验。\n")
    lines.append("说明：本报告由持久化守护进程每30分钟写入服务器报告目录；本聊天窗口不保证主动推送消息，未虚假宣称已向聊天窗口发送。\n")
    txt = "\n".join(lines)
    rp = LOGD / "reports" / f"K12B_PROGRESS_REPORT_{ts}.md"
    rp.write_text(txt)
    (ROOT / "reports" / "K12B_LATEST_PROGRESS_REPORT.md").write_text(txt)
    (ROOT / "reports" / rp.name).write_text(txt)
    state["last_report_epoch"] = now_epoch(); state["last_report_file"] = str(rp)
    atomic_json(LAST_REPORT_P, {"time": now, "epoch": now_epoch(), "file": str(rp)})
    log(f"REPORT written {rp.name}")


def write_status_files(state, tp, ep, eta):
    atomic_json(OPS_HB, {"time": now_bjt(), "epoch": now_epoch(), "pid": os.getpid()})
    atomic_json(HEART_P, {"time": now_bjt(), "epoch": now_epoch(), "ops_pid": os.getpid(),
                          "training_running": [a for a in k12.ALGOS if tp[a]["status"] == "running"],
                          "eval_running": [j["job_id"] for j in ep["running_jobs"]]})
    atomic_json(PROG_P, {"updated_at": now_bjt(), "experiment": "K12-B", "state": "running" if any(tp[a]["status"] != "completed" for a in k12.ALGOS) or ep["all_val_done"] < 5 else "finalizing",
                         "training": tp, "eval": ep, "eta": eta, "lock_owner_pid": os.getpid()})
    atomic_json(ETA_P, eta)
    txt = [f"# K12-B 运行状态\n", f"- 更新时间：{now_bjt()} (CST)", f"- 状态：自动托管运行中", f"- 训练进度：" + "；".join(f"{a.upper()} {tp[a]['episodes']}/5000 ({tp[a]['progress_pct']:.1f}%)" for a in k12.ALGOS),
           f"- Dev-300 候选完成：{ep['all_candidates_done']}/45；Val-Seen 完成：{ep['all_val_done']}/5",
           f"- GPU 使用：三卡动态调度，每卡最多2个本实验计算进程，存在非本实验进程则不占用该卡",
           f"- 最新报告：{state.get('last_report_file')}", f"- 最近 watchdog：{now_bjt(state.get('last_watchdog_epoch', 0)) if state.get('last_watchdog_epoch') else 'pending'}"]
    STATUS_P.write_text("\n".join(txt) + "\n")
    (ROOT / "STATUS.md").write_text("\n".join(txt) + "\n")
    atomic_json(ROOT / "progress.json", {"updated_at": now_bjt(), "training": tp, "eval": ep, "eta": eta})
    atomic_json(ROOT / "latest_eta.json", eta)


def run_watchdog(state, tp, ep, eta):
    now = now_epoch(); checks = []
    def chk(name, ok, detail=""):
        checks.append({"check": name, "pass": bool(ok), "detail": str(detail)[:300]})
    last_rep_age = now - float(state.get("last_report_epoch", 0) or 0)
    chk("1_report_age_le_45min", last_rep_age <= 2700, f"age={last_rep_age/60:.1f}min")
    # training alive/queued
    bad_train = []
    for a in k12.ALGOS:
        if tp[a]["done"]: continue
        if tp[a]["status"] == "running" and not proc_alive(tp[a].get("pid")): bad_train.append(a)
        if tp[a]["status"] not in ("running", "completed", "queued", "pending", "pending_fresh"): bad_train.append(a + ":" + tp[a]["status"])
    chk("2_training_processes_alive", not bad_train, bad_train)
    stalled_tr = []
    for a in k12.ALGOS:
        if tp[a]["status"] == "running" and tp[a]["last_history_mtime_age_sec"] is not None and tp[a]["last_history_mtime_age_sec"] > 900:
            stalled_tr.append(f"{a}:{tp[a]['last_history_mtime_age_sec']:.0f}s")
    chk("3_episode_progress", not stalled_tr, stalled_tr)
    ck_bad = []
    for a in k12.ALGOS:
        epn = tp[a]["episodes"]
        for target in [1000,1500,2000,2500,3000,3500,4000,4500,5000]:
            if epn >= target and not k12.checkpoint_path(a, target).exists(): ck_bad.append(f"{a}:{target}")
    chk("4_checkpoints_planned", not ck_bad, ck_bad)
    stalled_ev = []
    for j in ep["running_jobs"]:
        jid = j["job_id"]
        st = state["eval"].get(jid, {})
        out = Path(st.get("out", "")); sp = out / "state.json"; jp = out / "journal.jsonl"
        age = min([now - p.stat().st_mtime for p in (sp, jp) if p.exists()] + [0])
        if age > 600: stalled_ev.append(f"{jid}:{age:.0f}s")
    dev_ev = [x for x in stalled_ev if x.startswith("K12B_DEV")]; val_ev = [x for x in stalled_ev if x.startswith("K12B_VAL")]
    chk("5_dev300_progress", not dev_ev, dev_ev)
    chk("6_val_seen_progress", not val_ev, val_ev)
    log_bad = []
    for a in k12.ALGOS:
        if tp[a]["status"] == "running":
            hp = RUN_ROOT / f"D_{a}" / "history.jsonl"
            lp = LOGD / "logs" / f"K12B_train_{a}.log"
            ages = [now - q.stat().st_mtime for q in (hp, lp) if q.exists()]
            if not ages or min(ages) > 600: log_bad.append(a)
    for j in ep["running_jobs"]:
        out = Path(state["eval"].get(j["job_id"], {}).get("out", ""))
        cand = [out / "state.json", out / "journal.jsonl", LOGD / "eval_logs" / f"{j['job_id']}.log"]
        ages = [now - q.stat().st_mtime for q in cand if q.exists()]
        if not ages or min(ages) > 600: log_bad.append(j["job_id"])
    chk("7_logs_growing", not log_bad, log_bad)
    oom_hits = []
    for a in k12.ALGOS:
        p = LOGD / "logs" / f"K12B_train_{a}.log"
        if p.exists():
            try:
                tail = p.read_text(errors="replace")[-3000:]
                if "out of memory" in tail.lower() and now - p.stat().st_mtime < 600: oom_hits.append(a)
            except Exception: pass
    chk("8_cuda_oom", not oom_hits, oom_hits)
    nan_bad = []
    for a in k12.ALGOS:
        out = RUN_ROOT / f"D_{a}"
        if (out / "NUMERIC_FAILURE.json").exists(): nan_bad.append(a)
        for r in tail_jsonl(out / "history.jsonl", 5):
            for k in ("actual_episode_reward", "reward_identity_error", "state_latency_identity_max_error"):
                v = r.get(k)
                if isinstance(v, (int, float)) and not math.isfinite(float(v)): nan_bad.append(f"{a}:{k}")
    chk("9_nan_inf", not nan_bad, nan_bad)
    gis = gpu_info(state)
    gpu_ok = bool(gis) and all(g["memory_total_mib"] > 0 for g in gis)
    chk("10_gpu_mem_util", gpu_ok, [{"gpu":g["index"],"used":g["memory_used_mib"],"free":g["memory_free_mib"],"util":g["utilization_pct"],"own":len(g["own_jobs"])} for g in gis])
    try:
        la = os.getloadavg()[0]; ncpu = os.cpu_count() or 1
        du = shutil.disk_usage("/data"); free_gb = du.free / 1e9
        cpu_ok = la < ncpu * 0.95 and free_gb > 50
        det = f"load1={la:.2f}/{ncpu} data_free={free_gb:.1f}GB"
    except Exception as e: cpu_ok = False; det = str(e)
    chk("11_cpu_disk", cpu_ok, det)
    load_err = []
    for a in k12.ALGOS:
        p = LOGD / "logs" / f"K12B_train_{a}.log"
        if p.exists():
            try:
                tail = p.read_text(errors="replace")[-2000:]
                if ("Error" in tail or "Traceback" in tail) and not train_done(a) and not (RUN_ROOT / f"D_{a}" / "DONE").exists():
                    # only flag if process not alive
                    if not proc_alive(state["train"].get(a, {}).get("pid")): load_err.append(a)
            except Exception: pass
    chk("12_model_load_error", not load_err, load_err)
    dim_bad = []
    for a in k12.ALGOS:
        for r in tail_jsonl(RUN_ROOT / f"D_{a}" / "history.jsonl", 5):
            if int(r.get("state_dim", 0)) != 159: dim_bad.append(a)
    chk("13_state_dim_159", not dim_bad, dim_bad)
    compat_ok = (ROOT / "K12B_ACTION_MAPPING_AUDIT.md").exists() and (ROOT / "diagnostics" / "k12b_pretrain_audit.json").exists()
    if compat_ok:
        try:
            sd = json.loads((ROOT / "diagnostics" / "k12b_pretrain_audit.json").read_text()); compat_ok = bool(sd.get("all_pass")) and all(
                r.get("state_exact_vs_k12a") and r.get("predictor_max_abs_diff_vs_k12a") == 0.0
                for sp in ("dev", "val") for r in sd.get("real_env_state_audit", {}).get(sp, []))
        except Exception: compat_ok = False
    chk("14_k12b_pretrain_state_predictor_audit", compat_ok, "diagnostics/k12b_pretrain_audit.json all_pass + state/predictor exact vs K12-A")
    lat_bad = []
    for a in k12.ALGOS:
        for r in tail_jsonl(RUN_ROOT / f"D_{a}" / "history.jsonl", 5):
            if r.get("state_latency_identity_max_error") is not None and float(r["state_latency_identity_max_error"]) > 1e-3: lat_bad.append(a)
            if int(r.get("state_latency_anomaly_steps", 0) or 0) > 0: lat_bad.append(a + "_anomaly")
    for a in k12.ALGOS:
        cp = ROOT / "dev300" / a
        for c in cp.glob("ep*/complete.json"):
            try:
                cc = json.loads(c.read_text()); sl = cc.get("diagnostics", {}).get("state_latency", {})
                if sl.get("identity_max_abs_error_ms", 0) > 1e-3 or sl.get("anomaly_steps_gt_1e-3ms", 0) > 0: lat_bad.append(str(c))
            except Exception: pass
    chk("15_latency_identity_assertions", not lat_bad, lat_bad)
    rew_bad = []
    for a in k12.ALGOS:
        for r in tail_jsonl(RUN_ROOT / f"D_{a}" / "history.jsonl", 5):
            if abs(float(r.get("reward_identity_error", 0))) > 1e-6: rew_bad.append(a)
        tp_sum = RUN_ROOT / f"D_{a}" / "training_summary.json"
        if tp_sum.exists():
            try:
                if float(json.loads(tp_sum.read_text()).get("max_reward_identity_diff", 0)) > 1e-4: rew_bad.append(a + "_summary")
            except Exception: pass
    for c in list((ROOT / "dev300").glob("*/*/complete.json")) + list((ROOT / "val_seen").glob("*/complete.json")):
        try:
            cc = json.loads(c.read_text())
            if float(cc.get("max_reward_error", 0)) > 1e-6: rew_bad.append(str(c))
        except Exception: pass
    chk("16_reward_identity", not rew_bad, rew_bad)
    ver_bad = []
    for a in k12.ALGOS:
        p = RUN_ROOT / f"D_{a}" / "training_summary.json"
        if p.exists():
            try:
                if json.loads(p.read_text()).get("state_space_version") != "K12-B": ver_bad.append(a)
            except Exception: ver_bad.append(a + "_summary_corrupt")
    for c in list((ROOT / "dev300").glob("*/*/complete.json")) + list((ROOT / "val_seen").glob("*/complete.json")):
        try:
            cc = json.loads(c.read_text())
            if cc.get("variant") != "K12-B": ver_bad.append(str(c))
        except Exception: ver_bad.append(str(c))
    chk("17_checkpoint_version_k12a", not ver_bad, ver_bad)
    data_ok = (ROOT / "diagnostics" / "k12b_pretrain_audit.json").exists()
    try:
        pa = json.loads((ROOT / "diagnostics" / "k12b_pretrain_audit.json").read_text())
        data_ok = bool(pa.get("all_pass") and int(pa.get("n_checks", 0)) >= 20)
    except Exception: data_ok = False
    chk("18_pretrain_audit_all_pass", data_ok, "diagnostics/k12b_pretrain_audit.json all_pass n_checks>=20")
    push_ok = True; push_det = "no push failure"
    gs_p = LOGD / "git_push_status.json"
    if gs_p.exists():
        try:
            gs = json.loads(gs_p.read_text())
            if gs.get("last_success") is False and (now - float(gs.get("last_attempt_epoch", 0) or 0)) > 1800:
                push_ok = False; push_det = gs.get("last_error", "push failing >30min")
            else: push_det = f"last_success={gs.get('last_success')} commit={gs.get('last_success_commit')}"
        except Exception as e: push_det = str(e)
    chk("19_github_push", push_ok, push_det)
    dup = []
    pids = []
    for a, j in state["train"].items():
        if j.get("status") == "running" and j.get("pid"): pids.append(int(j["pid"]))
    for jid, j in state["eval"].items():
        if j.get("status") == "running" and j.get("pid"): pids.append(int(j["pid"]))
    if len(pids) != len(set(pids)): dup.append("duplicate_pids")
    for p in pids:
        if proc_alive(p) and not ("k12b_train.py" in pid_cmdline(p) or "k12b_eval_worker.py" in pid_cmdline(p)):
            dup.append(f"pid_cmd_mismatch:{p}")
    # duplicate out paths running
    outs = [Path(j["out"]) for j in state["eval"].values() if j.get("status") == "running"]
    if len(outs) != len(set(map(str, outs))): dup.append("duplicate_eval_out")
    chk("20_no_duplicate_or_deadlock", not dup, dup)
    all_pass = all(c["pass"] for c in checks)
    wd = {"time": now_bjt(), "epoch": now, "all_pass": all_pass, "n_checks": len(checks),
          "n_failed": sum(1 for c in checks if not c["pass"]), "checks": checks}
    atomic_json(WD_STATE, wd)
    with open(WD_LOG, "a") as f:
        f.write(f"[{now_bjt()}] WATCHDOG all_pass={all_pass} failed={[c['check'] for c in checks if not c['pass']]}\n")
    state["last_watchdog_epoch"] = now
    if last_rep_age > 2700:
        recovery(f"report stale {last_rep_age/60:.1f}min >45min; forcing diagnostic report regeneration (normal training not stopped)")
        try: write_report(state, tp, ep, eta, force=True)
        except Exception as e: recovery(f"forced report failed: {e}")
    return all_pass


def main():
    lockf = open(LOCK_P, "w")
    try: fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another k12b_ops holds lock", flush=True); return 3
    state = load_state()
    state["ops_started_at"] = state.get("ops_started_at") or now_bjt()
    if not state.get("started_epoch"):
        state["started_epoch"] = time.time()
    log("OPS START pid=" + str(os.getpid()))
    last_report = float(state.get("last_report_epoch", 0) or 0)
    last_wd = float(state.get("last_watchdog_epoch", 0) or 0)
    # initial scheduling + report immediately
    try:
        schedule(state)
        tp = {a: training_progress(state, a) for a in k12.ALGOS}
        ep = eval_progress(state); eta = compute_eta(state, tp, ep)
        if time.time() - last_report > REPORT_INTERVAL or last_report == 0:
            write_report(state, tp, ep, eta, force=True); atomic_json(STATE_P, state)
        write_status_files(state, tp, ep, eta)
    except Exception as e:
        log(f"initial report error {type(e).__name__}: {e}")
    while True:
        try:
            if (LOGD / "STOP_SERVICES").exists():
                log("STOP_SERVICES detected; exiting ops gracefully"); break
            schedule(state)
            tp = {a: training_progress(state, a) for a in k12.ALGOS}
            ep = eval_progress(state); eta = compute_eta(state, tp, ep)
            write_status_files(state, tp, ep, eta)
            now = time.time()
            if now - float(state.get("last_report_epoch", 0) or 0) >= REPORT_INTERVAL or FORCE_REPORT.exists():
                if FORCE_REPORT.exists():
                    try: FORCE_REPORT.unlink()
                    except Exception: pass
                write_report(state, tp, ep, eta, force=True)
            if now - float(state.get("last_watchdog_epoch", 0) or 0) >= WD_INTERVAL:
                run_watchdog(state, tp, ep, eta)
            atomic_json(OPS_HB, {"time": now_bjt(), "epoch": now, "pid": os.getpid()})
            atomic_json(STATE_P, state)
            time.sleep(10)
        except Exception as e:
            import traceback
            log(f"ops loop exception {type(e).__name__}: {e}\n{traceback.format_exc()[-2000:]}")
            time.sleep(10)


if __name__ == "__main__":
    sys.exit(main())
