#!/usr/bin/env python3
"""Persistent K7-D-SR orchestrator: freeze SR prior after experts complete, then run 4 new-policy Val evaluations on 3 GPUs."""
from __future__ import annotations
import json, os, subprocess, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
SR = HERE.parent
PY = "/home/zhangty/envs/citynav-mec/bin/python"
EVAL = HERE / "k7d_sr_eval.py"
BUILD = HERE / "build_expert_sr_prior.py"
OUTROOT = Path("/data/citynav_mec/runs/p9_k/k7d_sr/eval")
LOGD = Path("/data/citynav_mec/logs/p9_k7d_sr")
LOGD.mkdir(parents=True, exist_ok=True)
STATE = LOGD / "sr_eval_state.json"
PRIOR = SR / "reports/K7D_EXPERT_SR_PRIOR.json"
PRIOR_MARK = LOGD / "PRIOR_FROZEN"
NEED = 12000; BUFFER = 2500; MAX_PER_GPU = 2
JOBS = [
    {"split": "val_seen", "policy": "max_quality_sr", "method": "fixed_max_quality_sr"},
    {"split": "val_unseen", "policy": "max_quality_sr", "method": "fixed_max_quality_sr"},
    {"split": "val_seen", "policy": "weighted05_sr", "method": "fixed_weighted05_sr"},
    {"split": "val_unseen", "policy": "weighted05_sr", "method": "fixed_weighted05_sr"},
]


def log(msg):
    with open(LOGD / "orchestrator.log", "a") as f:
        f.write(f"[{time.strftime('%F %T')}] {msg}\n")


def gpu_free():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20).stdout
        return {i: int(x.strip()) for i, x in enumerate(o.strip().splitlines()) if x.strip()}
    except Exception:
        return {0: 0, 1: 0, 2: 0}


def foreign_mem():
    out = {0: 0, 1: 0, 2: 0}
    try:
        uuid_idx = {}
        o = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=20).stdout
        for ln in o.strip().splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) == 2: uuid_idx[p[1]] = int(p[0])
        own = set()
        ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, timeout=20).stdout
        for ln in ps.splitlines():
            if "k7d_sr_eval.py" in ln or "expert_only_eval.py" in ln:
                try: own.add(int(ln.split()[0]))
                except Exception: pass
        o2 = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory",
                             "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout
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


def running():
    out = {}
    try:
        ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, timeout=20).stdout
    except Exception:
        return out
    for ln in ps.splitlines():
        if "k7d_sr_eval.py" not in ln or "--method " not in ln:
            continue
        try:
            pid = int(ln.split()[0]); method = ln.split("--method ")[1].split()[0]
            split = ln.split("--split ")[1].split()[0]
            gpu = int(ln.split("--device cuda:")[1].split()[0])
            out[f"{split}|{method}|{ln.split('--policy ')[1].split()[0]}"] = (pid, gpu)
        except Exception:
            pass
    return out


def main():
    if STATE.exists():
        try: st = json.loads(STATE.read_text())
        except Exception: st = None
    else:
        st = None
    if st is None:
        jobs = {}
        for j in JOBS:
            jid = f"{j['split']}|{j['method']}|{j['policy']}"
            jobs[jid] = {**j, "id": jid, "status": "pending", "pid": None, "gpu": None,
                         "attempts": 0, "failures": 0, "cooldown_until": 0, "done": False}
        st = {"jobs": jobs, "created": time.time(), "prior_ready": False}
        STATE.write_text(json.dumps(st, indent=1))
        log(f"initialized {len(jobs)} new-policy evaluation jobs")
    while True:
        jobs = st["jobs"]
        # Wait for expert evaluation -> build/freeze prior
        if not st.get("prior_ready"):
            if PRIOR.exists():
                try:
                    pr = json.loads(PRIOR.read_text())
                    if pr.get("frozen") and pr.get("no_val_seen_or_val_unseen_used") and len(pr.get("experts", {})) == 5:
                        PRIOR_MARK.write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
                        st["prior_ready"] = True
                except Exception:
                    pass
            elif (LOGD / "ALL_EXPERT_DONE").exists():
                log("ALL_EXPERT_DONE detected; building frozen SR prior")
                r = subprocess.run([PY, "-I", str(BUILD), "--require-complete"], capture_output=True, text=True)
                (LOGD / "build_prior.log").write_text((r.stdout or "") + "\n---\n" + (r.stderr or ""))
                if r.returncode == 0 and PRIOR.exists():
                    PRIOR_MARK.write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
                    st["prior_ready"] = True
                    (LOGD / "sr_eval_state.tmp")
                    log("PRIOR_FROZEN built")
                    st["jobs"] = jobs
                    STATE.write_text(json.dumps(st, indent=1))
                else:
                    log(f"build prior failed rc={r.returncode}: {r.stderr[-300:]}")
            STATE.write_text(json.dumps(st, indent=1))
            time.sleep(20); continue
        if st.get("prior_ready") and not st.get("baseline_docs_ready"):
            r = subprocess.run([PY, "-I", str(HERE / "make_sr_baseline_docs.py"), "--require-prior"],
                               capture_output=True, text=True)
            (LOGD / "baseline_docs.log").write_text((r.stdout or "") + "\n---\n" + (r.stderr or ""))
            if r.returncode == 0:
                st["baseline_docs_ready"] = True
                STATE.write_text(json.dumps(st, indent=1))
                log("baseline docs generated with prior")
            else:
                log(f"baseline docs failed rc={r.returncode}: {r.stderr[-200:]}")
        # adopt/reconcile running
        rj = running()
        for jid, j in jobs.items():
            if j.get("done"): continue
            od = OUTROOT / j["split"] / j["method"]
            if (od / "complete.json").exists() and (od / "DONE").exists():
                if not j.get("done"):
                    j.update({"done": True, "status": "done", "pid": None, "done_at": time.time()})
                    log(f"DONE {jid}")
                continue
            if jid in rj:
                pid, gpu = rj[jid]
                if j.get("pid") != pid:
                    j.update({"pid": pid, "gpu": gpu, "status": "running", "started": time.time()})
            elif j.get("pid"):
                old = j["pid"]; j["pid"] = None
                j["failures"] = j.get("failures", 0) + 1
                j["status"] = "blocked" if j["failures"] >= 8 else "pending"
                logp = LOGD / f"eval_{j['split']}_{j['method']}.log"
                tail = ""
                try: tail = "\n".join(logp.read_text(errors="ignore").splitlines()[-80:])
                except Exception: pass
                oom = "out of memory" in tail.lower()
                j["cooldown_until"] = time.time() + (600 if oom else 300)
                log(f"EXIT {jid} pid={old} oom={oom} fails={j['failures']} tail={tail[-200:]}")
        # launch
        free = gpu_free(); foreign = foreign_mem()
        active = {0: 0, 1: 0, 2: 0}
        for _, g in rj.values():
            if g in active: active[g] += 1
        pending_mib = {0: 0, 1: 0, 2: 0}
        pending = sorted([j for j in jobs.values()
                          if not j.get("done") and not j.get("pid")
                          and j.get("status") != "blocked"
                          and time.time() >= j.get("cooldown_until", 0)],
                         key=lambda x: x["id"])
        for j in pending:
            order = sorted((0, 1, 2), key=lambda g: -(free.get(g, 0) - pending_mib[g]))
            placed = False
            for g in order:
                fg = foreign.get(g, 0) > 1000
                gmax = 1 if fg else MAX_PER_GPU
                if active[g] >= gmax: continue
                avail = free.get(g, 0) - pending_mib[g]
                buf = 8000 if fg else BUFFER
                if avail - NEED < buf: continue
                od = OUTROOT / j["split"] / j["method"]; od.mkdir(parents=True, exist_ok=True)
                logp = LOGD / f"eval_{j['split']}_{j['method']}.log"
                args = [PY, "-I", str(EVAL), "--split", j["split"], "--method", j["method"],
                        "--policy", j["policy"], "--prior-json", str(PRIOR),
                        "--reward-a", "0.3", "--reward-b", "0.7",
                        "--device", f"cuda:{g}", "--out-root", str(OUTROOT)]
                env = dict(os.environ); env["S17C_THREADS"] = "6"
                env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
                lf = open(logp, "a")
                p = subprocess.Popen(args, stdout=lf, stderr=lf, env=env, start_new_session=True)
                j.update({"pid": p.pid, "gpu": g, "status": "running", "started": time.time(),
                          "attempts": j.get("attempts", 0) + 1})
                active[g] += 1; pending_mib[g] += NEED; placed = True
                log(f"start {j['id']} gpu={g} pid={p.pid} free={free.get(g)}")
                break
            if not placed and j.get("status") not in ("waiting_gpu",):
                j["status"] = "waiting_gpu"
        st.update({"updated": time.time(), "n_jobs": len(jobs),
                   "n_done": sum(1 for j in jobs.values() if j.get("done"))})
        STATE.write_text(json.dumps(st, indent=1))
        (LOGD / "eval_status.json").write_text(json.dumps(st, indent=1))
        if all(j.get("done") for j in jobs.values()):
            (LOGD / "ALL_SR_EVAL_DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
            log("ALL_SR_EVAL_DONE"); return
        time.sleep(45)


if __name__ == "__main__":
    main()
