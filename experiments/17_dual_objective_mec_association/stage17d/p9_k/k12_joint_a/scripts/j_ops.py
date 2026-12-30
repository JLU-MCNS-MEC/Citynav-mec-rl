#!/usr/bin/env python3
"""K12-Joint-A independent scheduler: six algorithms, max 2 own workers/GPU, resource-aware launch."""
from __future__ import annotations
import argparse, fcntl, json, os, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import j_common as jc
OPS = jc.OPS; LOG = jc.SERVER_LOG; PY = jc.PY
ALGOS = jc.ALGO_IDS
TID = {aid: jc.CONFIG["algorithms"][aid]["id"] for aid in ALGOS}
NEG_INF = -1e18

def now(): return jc.now_bjt()
def log(m):
    with open(LOG / "ops.log", "a", encoding="utf-8") as f:
        f.write(f"{now()} {m}\n")

def last_history(path):
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END); sz = f.tell()
            if sz <= 0: return None
            back = min(sz, 65536); f.seek(sz - back); data = f.read().decode("utf-8", "replace")
        lines = [x for x in data.splitlines() if x.strip()]
        for ln in reversed(lines):
            try:
                r = json.loads(ln); return {"episode": int(r.get("episode", 0)), "reward": r.get("episode_reward", r.get("reward")),
                                            "success": r.get("success"), "task_id": r.get("task_id")}
            except Exception:
                continue
    except Exception:
        pass
    return None

def count_history(path):
    try: return sum(1 for ln in open(path, encoding="utf-8", errors="replace") if ln.strip())
    except Exception: return 0

def job_done(jid):
    meta = jc.TASK_BY_ID[TID[jid]]
    out = Path(meta["run_dir"])
    if not (out / "DONE").exists(): return False
    n = count_history(out / "history.jsonl")
    return n >= int(jc.TARGET_EPISODES)

def save_state(st, gpu_snap=None):
    payload = {"time": now(), "pid": os.getpid(), "jobs": st}
    if gpu_snap: payload["gpus"] = gpu_snap
    jc.write_json_atomic(OPS / "ops_state.json", payload)
    jc.write_json_atomic(OPS / "heartbeat.json", {"time": now(), "epoch": time.time(), "pid": os.getpid()})

def main_loop(interval=10):
    jc.ensure_dirs()
    lockf = open(OPS / "ops.lock", "w")
    try: fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError: print("ANOTHER OPS"); return 3
    old = jc.read_json(OPS / "ops_state.json", {}) or {}
    st = old.get("jobs", {}) or {}
    log(f"OPS_START pid={os.getpid()} interval={interval}")
    while True:
        if (OPS / "STOP_OPS").exists(): log("STOP_OPS"); break
        snap = jc.gpu_snapshot(); gmap = {g["index"]: g for g in snap.get("gpus", [])}
        # refresh running state
        active_by_gpu = {0: [], 1: [], 2: []}; active_total = 0
        for aid in ALGOS:
            jid = aid; out = Path(jc.TASK_BY_ID[TID[jid]]["run_dir"]); ent = st.get(jid, {}) or {}
            histp = out / "history.jsonl"
            done = job_done(jid)
            if done:
                if ent.get("status") != "COMPLETED":
                    ent.update({"status": "COMPLETED", "completed_at": now(), "updated": now()})
                    log(f"JOB_COMPLETED {jid} ep={int(jc.TARGET_EPISODES)}")
                st[jid] = ent; continue
            pid = ent.get("pid")
            if ent.get("status") == "RUNNING" and not jc.pid_alive(pid, marker="j_train.py"):
                att = int(ent.get("attempts", 0))
                log(f"JOB_FAILED {jid} pid={pid} attempts={att}")
                if att >= 4:
                    ent.update({"status": "FAILED_FINAL", "updated": now(), "pid": None}); st[jid] = ent; continue
                ent.update({"status": "PENDING", "pid": None, "gpu": None, "updated": now()}); st[jid] = ent
                pid = None
            if ent.get("status") == "RUNNING" and pid and jc.pid_alive(pid, marker="j_train.py"):
                g = ent.get("gpu"); active_total += 1
                if g is not None and int(g) in active_by_gpu: active_by_gpu[int(g)].append(jid)
                lh = last_history(histp)
                if lh:
                    ent["episode"] = lh["episode"]
                    ent["last_episode_time"] = now()
                    ent["history_rows"] = count_history(histp)
                ent["updated"] = now(); ent["updated_epoch"] = time.time(); st[jid] = ent
            elif ent.get("status") not in ("PENDING", "COMPLETED", "FAILED_FINAL"):
                ent.setdefault("status", "PENDING"); st[jid] = ent
        # launch pending
        pending = [aid for aid in ALGOS if st.get(aid, {}).get("status") in (None, "PENDING")]
        pending.sort(key=lambda a: ALGOS.index(a))
        for aid in pending:
            if active_total >= 6: break
            # find candidate GPU with <2 own workers and enough free memory
            cands = []
            for g in [0, 1, 2]:
                if g not in gmap: continue
                cnt = len(active_by_gpu[g])
                if cnt >= 2: continue
                free = float(gmap[g].get("mem_free_mib", 0.0) or 0.0)
                req = 12000.0 if cnt == 0 else 10000.0
                if free >= req: cands.append((cnt, -free, g))
            if not cands: continue
            cands.sort(); cnt, negfree, g = cands[0]
            out = Path(jc.TASK_BY_ID[TID[aid]]["run_dir"]); out.mkdir(parents=True, exist_ok=True)
            ent = st.get(aid, {}) or {}
            attempts = int(ent.get("attempts", 0))
            cmd = [PY, "-I", str(ROOT / "scripts" / "j_train.py"), "--algorithm", aid,
                   "--episodes", str(int(jc.TARGET_EPISODES)), "--seed", "42", "--device", "cuda", "--out", str(out)]
            if attempts > 0 and (out / "last.pt").exists():
                cmd += ["--resume", str(out / "last.pt")]
            elif attempts > 0:
                # no complete checkpoint yet: preserve partial attempt files and relaunch clean (never mix partial episodes)
                partial = [out / fn for fn in ("history.jsonl", "updates.jsonl", "steps.jsonl.gz", "offline_states.jsonl", "effective_config.json", "fresh_origin.json") if (out / fn).exists() and (out / fn).stat().st_size > 0]
                if partial:
                    arch = out / "partial_attempts" / f"attempt_{attempts}_{now().replace(' ', '_').replace(':', '')}"
                    arch.mkdir(parents=True, exist_ok=True)
                    for fp in partial:
                        os.replace(fp, arch / fp.name)
                    log(f"ARCHIVED_PARTIAL {aid} attempt={attempts} files={[p.name for p in partial]} -> {arch}")
            logp = LOG / "jobs" / f"{aid}.log"; logp.parent.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ); env["CUDA_VISIBLE_DEVICES"] = str(g)
            env.setdefault("S17C_THREADS", "4")
            with open(logp, "a", encoding="utf-8") as lf:
                lf.write(f"\n=== {now()} LAUNCH {aid} gpu={g} resume={attempts>0} cmd={' '.join(cmd)} ===\n")
                proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
            ent.update({"status": "RUNNING", "pid": proc.pid, "gpu": g, "started": ent.get("started") or now(),
                        "last_launch": now(), "updated": now(), "updated_epoch": time.time(),
                        "attempts": attempts + 1, "log_path": str(logp), "run_dir": str(out)})
            st[aid] = ent; active_by_gpu[g].append(aid); active_total += 1
            gmap[g]["mem_free_mib"] = max(0.0, float(gmap[g].get("mem_free_mib", 0.0)) - 9000.0)
            log(f"LAUNCH {aid} pid={proc.pid} gpu={g} free_before={float(gmap[g].get('mem_free_mib',0))+9000.0:.0f} attempts={attempts+1} resume={attempts>0}")
        save_state(st, snap.get("gpus", []))
        # report target-aware active counts
        # write heartbeat/pipeline-style status
        jc.write_json_atomic(OPS / "ops_heartbeat.json", {"time": now(), "epoch": time.time(), "pid": os.getpid(),
                                                          "active_total": active_total,
                                                          "states": {a: st.get(a, {}).get("status", "PENDING") for a in ALGOS}})
        if (OPS / "STOP_OPS").exists(): break
        time.sleep(interval)
    return 0

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--interval", type=int, default=10)
    args = ap.parse_args(); sys.exit(main_loop(args.interval))
