#!/usr/bin/env python3
"""Persistent K7-D dynamic-SR evaluation orchestrator (Dev-300 + Val Seen/Unseen)."""
from __future__ import annotations
import json, os, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
K7D = HERE.parent
sys.path.insert(0, str(HERE))
import k7d_analysis as A  # noqa: E402
EVAL = HERE / "k7d_eval.py"
SELECT = HERE / "select_k7d.py"
PY = "/home/zhangty/envs/citynav-mec/bin/python"
RUNROOT = A.RUNROOT
LOGD = Path("/data/citynav_mec/logs/p9_k7d_eval")
LOGD.mkdir(parents=True, exist_ok=True)
STATE = LOGD / "eval_state.json"
NEED = 12000; BUFFER = 2500; MAX_PER_GPU = 2


def log(msg):
    with open(LOGD / "orchestrator.log", "a") as f:
        f.write(f"[{time.strftime('%F %T')}] {msg}\n")


def gpu_free():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
        return {i: int(x.strip()) for i, x in enumerate(out.strip().splitlines()) if x.strip()}
    except Exception:
        return {0: 0, 1: 0, 2: 0}


def foreign_mem():
    out = {0: 0, 1: 0, 2: 0}
    try:
        uuid_idx = {}
        o = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout
        for ln in o.strip().splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) == 2: uuid_idx[p[1]] = int(p[0])
        own = set()
        ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, timeout=20).stdout
        for ln in ps.splitlines():
            if "train_p9k7d.py" in ln or "k7d_eval.py" in ln:
                try: own.add(int(ln.split()[0]))
                except Exception: pass
        o2 = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory", "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout
        for ln in o2.strip().splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) >= 3:
                try:
                    pid = int(p[0]); g = uuid_idx.get(p[1], -1); mem = int(p[2].split()[0])
                    if g in out and pid not in own: out[g] += mem
                except Exception: pass
    except Exception:
        pass
    return out


def running_procs():
    out = {}
    try:
        ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, timeout=20).stdout
    except Exception:
        return out
    for line in ps.splitlines():
        if "k7d_eval.py" not in line or "--method " not in line:
            continue
        try:
            pid = int(line.split()[0])
            method = line.split("--method ")[1].split()[0]
            split = line.split("--split ")[1].split()[0]
            outroot = line.split("--out-root ")[1].split()[0]
            gpu = int(line.split("--device cuda:")[1].split()[0])
            out[(Path(outroot).name, split, method)] = (pid, gpu)
        except Exception:
            continue
    return out


def new_job(split, algo, ep, ckpt, priority, dep=None):
    method = A.method_name(algo, ep)
    return {"id": f"{split}|{method}", "split": split, "method": method,
            "algorithm": algo, "episode": ep, "checkpoint": str(ckpt),
            "reward_a": 0.3, "reward_b": 0.7, "priority": priority,
            "dep_file": str(dep) if dep else None, "status": "pending",
            "pid": None, "gpu": None, "attempts": 0, "failures": 0,
            "cooldown_until": 0, "done": False}


def save_state(st):
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1))
    tmp.replace(STATE)
    (LOGD / "eval_status.json").write_text(json.dumps(st, indent=1))


def main():
    if STATE.exists():
        try: st = json.loads(STATE.read_text())
        except Exception: st = None
    else: st = None
    if st is None:
        jobs = {}
        for algo in A.ALGOS:
            dep = A.TRAINROOT / f"D_{algo}" / "DONE"
            for ep in A.EPS:
                ck = A.TRAINROOT / f"D_{algo}" / f"stage_{ep}.pt"
                j = new_job("dev300", algo, ep, ck, 10, dep)
                jobs[j["id"]] = j
        st = {"jobs": jobs, "stages": {}, "created": time.time()}
        save_state(st)
        log(f"initialized eval queue with {len(jobs)} Dev-300 jobs")
    while True:
        jobs = st["jobs"]; stages = st["stages"]
        rj = running_procs()
        # adopt / reconcile
        for jid, j in jobs.items():
            if j.get("done"): continue
            key = ("k7d_eval", j["split"], j["method"])
            if key in rj:
                pid, gpu = rj[key]
                if j.get("pid") != pid:
                    j.update({"pid": pid, "gpu": gpu, "status": "running", "started": time.time()})
            elif j.get("pid"):
                old = j["pid"]; j["pid"] = None
                od = RUNROOT / j["split"] / j["method"]
                ok = (od / "complete.json").exists() and (od / "DONE").exists()
                if ok:
                    try: ok = bool(json.loads((od / "complete.json").read_text()).get("complete"))
                    except Exception: ok = False
                if ok:
                    j["status"] = "done"; j["done"] = True; j["done_at"] = time.time()
                    log(f"DONE {jid} pid={old}")
                else:
                    j["failures"] = j.get("failures", 0) + 1
                    logp = LOGD / f"eval_{j['split']}_{j['method']}.log"
                    tail = ""
                    try: tail = "\n".join(logp.read_text(errors="ignore").splitlines()[-120:])
                    except Exception: pass
                    oom = "out of memory" in tail.lower()
                    j["status"] = "blocked" if j["failures"] >= 8 else "pending"
                    j["cooldown_until"] = time.time() + (600 if oom else 300)
                    log(f"EXIT {jid} pid={old} oom={oom} fails={j['failures']}")
        # per-algorithm Dev-300 completion -> selection -> val jobs
        for algo in A.ALGOS:
            dev = [j for j in jobs.values() if j["split"] == "dev300" and j["algorithm"] == algo]
            if len(dev) == len(A.EPS) and all(j.get("done") for j in dev):
                if not stages.get(f"selected_{algo}"):
                    log(f"all dev300 {algo} done -> selection")
                    r = subprocess.run([PY, "-I", str(SELECT), "--algorithm", algo], capture_output=True, text=True)
                    (LOGD / f"select_{algo}.log").write_text((r.stdout or "") + "\n---\n" + (r.stderr or ""))
                    if r.returncode == 0:
                        stages[f"selected_{algo}"] = time.time()
                        log(f"selection {algo} done")
                    else:
                        log(f"selection {algo} failed: {r.stderr[-300:]}")
                if stages.get(f"selected_{algo}") and not stages.get(f"val_enqueued_{algo}"):
                    manp = K7D / "reports/K7D_SELECTED_CHECKPOINT_MANIFEST.json"
                    if manp.exists():
                        man = json.loads(manp.read_text())
                        if algo in man.get("selected", {}):
                            sel = man["selected"][algo]
                            added = 0
                            for split in ("val_seen", "val_unseen"):
                                j = new_job(split, algo, int(sel["episode"]), sel["checkpoint"], 30)
                                if j["id"] not in jobs:
                                    jobs[j["id"]] = j; added += 1
                            stages[f"val_enqueued_{algo}"] = time.time()
                            log(f"enqueued {added} val jobs for {algo} ep{sel['episode']}")
        # launch jobs
        free = gpu_free(); foreign = foreign_mem()
        active = {0: 0, 1: 0, 2: 0}
        for _, g in rj.values():
            if g in active: active[g] += 1
        pending_mib = {0: 0, 1: 0, 2: 0}
        pending = sorted([j for j in jobs.values()
                          if not j.get("done") and not j.get("pid")
                          and j.get("status") != "blocked"
                          and time.time() >= j.get("cooldown_until", 0)],
                         key=lambda x: (x["priority"], x["id"]))
        for j in pending:
            if j.get("dep_file") and not Path(j["dep_file"]).exists():
                j["status"] = "waiting_dep"; continue
            if not Path(j["checkpoint"]).exists():
                j["status"] = "waiting_ckpt"; continue
            order = sorted((0, 1, 2), key=lambda g: -(free.get(g, 0) - pending_mib[g]))
            placed = False
            for g in order:
                fg = foreign.get(g, 0) > 1000
                gmax = 1 if fg else MAX_PER_GPU
                if active[g] >= gmax: continue
                avail = free.get(g, 0) - pending_mib[g]
                buf = 8000 if fg else BUFFER
                if avail - NEED < buf: continue
                od = RUNROOT / j["split"] / j["method"]; od.mkdir(parents=True, exist_ok=True)
                logp = LOGD / f"eval_{j['split']}_{j['method']}.log"
                args = [PY, "-I", str(EVAL), "--split", j["split"], "--method", j["method"],
                        "--algorithm", j["algorithm"], "--ckpt", j["checkpoint"],
                        "--episode", str(j["episode"]), "--reward-a", "0.3",
                        "--reward-b", "0.7", "--device", f"cuda:{g}",
                        "--out-root", str(RUNROOT)]
                env = dict(os.environ); env["S17C_THREADS"] = "6"
                env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
                lf = open(logp, "a")
                p = subprocess.Popen(args, stdout=lf, stderr=lf, env=env, start_new_session=True)
                j.update({"pid": p.pid, "gpu": g, "status": "running",
                          "started": time.time(), "attempts": j.get("attempts", 0) + 1})
                active[g] += 1; pending_mib[g] += NEED; placed = True
                log(f"start {j['id']} gpu={g} pid={p.pid} free={free.get(g)}")
                break
            if not placed and j.get("status") not in ("waiting_dep", "waiting_ckpt"):
                j["status"] = "waiting_gpu"
        all_done = all(j.get("done") for j in jobs.values())
        st.update({"updated": time.time(), "gpu_free": free, "n_jobs": len(jobs),
                   "n_done": sum(1 for j in jobs.values() if j.get("done"))})
        save_state(st)
        if all_done:
            (LOGD / "ALL_EVAL_DONE").write_text(json.dumps({"finished_at": time.time(), "jobs": sorted(jobs)}, indent=1) + "\n")
            log("ALL_K7D_EVAL_DONE")
            return
        time.sleep(45)


if __name__ == "__main__":
    main()
