#!/usr/bin/env python3
"""K12-Joint-B independent resource-aware scheduler: Route A fresh4000 + Route B continue4000->6000.
Resource policy: max6 own total; per-GPU own count not hard-capped (per user directive 2026-12-30 ~17:52 BJT:
use more own processes on a GPU when free memory suffices); memory-aware admission keeps >=12000 MiB free before
additional launch and >=13000 MiB before first own launch; one launch per loop + 30s same-GPU cooling stagger."""
from __future__ import annotations
import argparse, fcntl, json, os, shutil, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import j_common as jc
OPS = jc.OPS; LOG = jc.SERVER_LOG; PY = jc.PY
ALGOS = jc.ALGO_IDS
TID = {a: jc.CONFIG["algorithms"][a]["id"] for a in ALGOS}
PREF_GPU = {"ppo": 0, "ddqn": 0, "ddpg": 1, "sac": 1, "td3": 2, "dqn": 2}
PRIORITY = ["ppo", "ddqn", "ddpg", "sac", "td3", "dqn"]

def now(): return jc.now_bjt()
def log(m):
    with open(LOG / "ops.log", "a", encoding="utf-8") as f: f.write(f"{now()} {m}\n")

def last_history(path):
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END); sz = f.tell()
            if sz <= 0: return None
            back = min(sz, 65536); f.seek(sz - back); data = f.read().decode("utf-8", "replace")
        for ln in reversed([x for x in data.splitlines() if x.strip()]):
            try:
                r = json.loads(ln); return {"episode": int(r.get("episode", 0)), "reward": r.get("episode_reward", r.get("reward")),
                                            "success": r.get("success"), "task_id": r.get("task_id"), "learning_rate": r.get("learning_rate")}
            except Exception: continue
    except Exception: pass
    return None

def count_history(path):
    try: return sum(1 for ln in open(path, encoding="utf-8", errors="replace") if ln.strip())
    except Exception: return 0

def job_done(aid):
    meta = jc.TASK_BY_ID[TID[aid]]; out = Path(meta["run_dir"])
    if not (out / "DONE").exists(): return False
    return count_history(out / "history.jsonl") >= int(meta["end_episode"])

def save_state(st, gpu_snap=None):
    payload = {"time": now(), "pid": os.getpid(), "jobs": st}
    if gpu_snap: payload["gpus"] = gpu_snap
    jc.write_json_atomic(OPS / "ops_state.json", payload)
    jc.write_json_atomic(OPS / "heartbeat.json", {"time": now(), "epoch": time.time(), "pid": os.getpid()})

def archive_partial(out, aid, attempts):
    partial = [out / fn for fn in ("history.jsonl", "updates.jsonl", "steps.jsonl.gz", "offline_states.jsonl", "effective_config.json", "resume_origin.json", "fresh_origin.json") if (out / fn).exists() and (out / fn).stat().st_size > 0]
    if partial:
        arch = out / "partial_attempts" / f"attempt_{attempts}_{now().replace(' ', '_').replace(':', '')}"
        arch.mkdir(parents=True, exist_ok=True)
        for fp in partial: os.replace(fp, arch / fp.name)
        log(f"ARCHIVED_PARTIAL {aid} attempt={attempts} files={[p.name for p in partial]} -> {arch}")

def main_loop(interval=10, max_attempts=8):
    jc.ensure_dirs()
    lockf = open(OPS / "ops.lock", "w")
    try: fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError: print("ANOTHER OPS"); return 3
    old = jc.read_json(OPS / "ops_state.json", {}) or {}
    st = old.get("jobs", {}) or {}
    log(f"OPS_B_START pid={os.getpid()} interval={interval} priority={PRIORITY} policy=memory_aware_multi_per_gpu max_total=6 req_first=13000 req_add=12000")
    while True:
        if (OPS / "STOP_OPS").exists() or (OPS / "PIPELINE_DONE.json").exists(): log("STOP/DONE detected"); break
        snap = jc.gpu_snapshot(); gmap = {g["index"]: g for g in snap.get("gpus", [])}
        active_by_gpu = {0: [], 1: [], 2: []}; active_total = 0
        for aid in ALGOS:
            meta = jc.TASK_BY_ID[TID[aid]]; out = Path(meta["run_dir"]); hp = out / "history.jsonl"; ent = st.get(aid, {}) or {}
            start_ep, end_ep = int(meta["start_episode"]), int(meta["end_episode"])
            done = job_done(aid)
            if done:
                if ent.get("status") != "COMPLETED":
                    ent.update({"status": "COMPLETED", "pid": None, "gpu": None, "completed_at": now(), "updated": now(), "episode": end_ep, "history_rows": count_history(hp)})
                    log(f"JOB_COMPLETED {aid} episode={end_ep} new={end_ep-start_ep}")
                st[aid] = ent; continue
            pid = ent.get("pid")
            if ent.get("status") == "RUNNING" and not jc.pid_alive(pid, marker="j_train.py"):
                att = int(ent.get("attempts", 0)); log(f"JOB_FAILED {aid} pid={pid} attempts={att}")
                ent.update({"status": "PENDING", "pid": None, "gpu": None, "updated": now(), "last_error": "process_exited_before_DONE",
                            "retry_after_epoch": time.time() + 45.0})
                st[aid] = ent; pid = None
            if ent.get("status") == "RUNNING" and pid and jc.pid_alive(pid, marker="j_train.py"):
                g = ent.get("gpu"); active_total += 1
                if g is not None and int(g) in active_by_gpu: active_by_gpu[int(g)].append(aid)
                lh = last_history(hp)
                if lh:
                    ent["episode"] = lh["episode"]; ent["new_episodes_completed"] = max(0, lh["episode"] - start_ep)
                    ent["last_episode_time"] = now(); ent["history_rows"] = count_history(hp)
                ent["updated"] = now(); ent["updated_epoch"] = time.time(); st[aid] = ent
            elif ent.get("status") not in ("PENDING", "COMPLETED", "FAILED_FINAL"):
                ent.setdefault("status", "PENDING"); st[aid] = ent
        # launch pending in priority order, one per loop iteration for staggered startup
        pending = [aid for aid in PRIORITY if st.get(aid, {}).get("status", "PENDING") in (None, "PENDING")]
        launched_this_loop = False
        for aid in pending:
            if launched_this_loop or active_total >= 6: break
            meta = jc.TASK_BY_ID[TID[aid]]; out = Path(meta["run_dir"]); ent = st.get(aid, {}) or {}
            if time.time() < float(ent.get("retry_after_epoch", 0.0) or 0.0): continue
            att = int(ent.get("attempts", 0))
            if att >= max_attempts:
                if ent.get("status") != "FAILED_FINAL":
                    ent.update({"status": "FAILED_FINAL", "updated": now()}); st[aid] = ent; log(f"FAILED_FINAL {aid} attempts={att}")
                continue
            # per-GPU cooling 30s after any own launch on that GPU
            cool_until = 0.0
            for a2 in ALGOS:
                e2 = st.get(a2, {}) or {}
                if e2.get("status") == "RUNNING" and e2.get("gpu") == PREF_GPU[aid] and e2.get("last_launch_epoch"):
                    cool_until = max(cool_until, float(e2.get("last_launch_epoch")) + 30.0)
            def gpu_ok(g, cnt=None):
                if g not in gmap: return False
                cnt = len(active_by_gpu[g]) if cnt is None else cnt
                free = float(gmap[g].get("mem_free_mib", 0.0) or 0.0)
                # resource-aware only: no hard per-GPU process cap; require headroom for one more ~8.2GB process + safety margin.
                req = 13000.0 if cnt == 0 else 12000.0
                return free >= req
            pref = PREF_GPU[aid]; g = None
            if pref in gmap and gpu_ok(pref):
                if time.time() < cool_until: continue  # preferred GPU cooling: stagger same-GPU loading
                g = pref
            else:
                cands = [gg for gg in (0, 1, 2) if gpu_ok(gg)]
                cands.sort(key=lambda gg: (-float(gmap[gg].get("mem_free_mib", 0.0)), len(active_by_gpu.get(gg, [])), gg))
                if cands: g = cands[0]
            if g is None: continue
            out.mkdir(parents=True, exist_ok=True)
            cmd = [PY, "-I", str(ROOT / "scripts" / "j_train.py"), "--algorithm", aid,
                   "--episodes", str(int(meta["end_episode"])), "--seed", "42", "--device", "cuda", "--out", str(out)]
            route = meta.get("route")
            if route == "B":
                src_ck = meta.get("source_checkpoint"); own_last = out / "last.pt"
                if own_last.exists() and (out / "resume_origin.json").exists():
                    cmd += ["--resume", str(own_last)]
                else:
                    if att > 0 and (out / "history.jsonl").exists():
                        archive_partial(out, aid, att); log(f"ROUTE_B_RESTART_FROM_SOURCE {aid} after partial attempt={att}")
                    cmd += ["--resume", str(src_ck)]
            else:
                own_last = out / "last.pt"
                if att > 0 and own_last.exists():
                    cmd += ["--resume", str(own_last)]
                elif att > 0:
                    archive_partial(out, aid, att); log(f"ROUTE_A_RESTART_FRESH {aid} after partial attempt={att}")
            logp = LOG / "jobs" / f"{aid}.log"; logp.parent.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ); env["CUDA_VISIBLE_DEVICES"] = str(g); env.setdefault("S17C_THREADS", "4")
            with open(logp, "a", encoding="utf-8") as lf:
                lf.write(f"\n=== {now()} LAUNCH {aid} gpu={g} route={route} episode={meta['start_episode']}->{meta['end_episode']} attempts={att+1} cmd={' '.join(cmd)} ===\n")
                proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
            ent.update({"status": "RUNNING", "pid": proc.pid, "gpu": g, "attempts": att + 1, "started": ent.get("started") or now(),
                        "last_launch": now(), "last_launch_epoch": time.time(), "updated": now(), "updated_epoch": time.time(),
                        "log_path": str(logp), "run_dir": str(out), "route": route,
                        "start_episode": int(meta["start_episode"]), "end_episode": int(meta["end_episode"]),
                        "new_episodes_target": int(meta["end_episode"]) - int(meta["start_episode"]), "last_error": None})
            st[aid] = ent; active_by_gpu[g].append(aid); active_total += 1; launched_this_loop = True
            gmap[g]["mem_free_mib"] = max(0.0, float(gmap[g].get("mem_free_mib", 0.0)) - 9000.0)
            log(f"LAUNCH {aid} pid={proc.pid} gpu={g} route={route} free_before={float(gmap[g].get('mem_free_mib',0))+9000.0:.0f} attempts={att+1} resume={('--resume' in cmd)}")
        save_state(st, snap.get("gpus", []))
        jc.write_json_atomic(OPS / "ops_heartbeat.json", {"time": now(), "epoch": time.time(), "pid": os.getpid(), "active_total": active_total,
                                                          "states": {a: st.get(a, {}).get("status", "PENDING") for a in ALGOS}})
        if (OPS / "STOP_OPS").exists() or (OPS / "PIPELINE_DONE.json").exists(): break
        time.sleep(interval)
    return 0

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--interval", type=int, default=10); ap.add_argument("--max-attempts", type=int, default=8)
    args = ap.parse_args(); sys.exit(main_loop(args.interval, args.max_attempts))
