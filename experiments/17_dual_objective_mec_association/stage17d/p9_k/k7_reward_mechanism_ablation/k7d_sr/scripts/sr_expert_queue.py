#!/usr/bin/env python3
"""Persistent 3-GPU queue for Phase 1 five-expert closed-loop evaluation."""
from __future__ import annotations
import json, os, subprocess, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
PY = "/home/zhangty/envs/citynav-mec/bin/python"
EXP = HERE / "expert_only_eval.py"
OUTROOT = Path("/data/citynav_mec/runs/p9_k/k7d_sr/expert_eval/dev300")
LOGD = Path("/data/citynav_mec/logs/p9_k7d_sr")
LOGD.mkdir(parents=True, exist_ok=True)
STATE = LOGD / "expert_queue_state.json"
EXPERTS = ["small", "medium", "ts", "tm", "large"]
NEED = 14500; BUFFER = 1500; MAX_PER_GPU = 2


def log(msg):
    with open(LOGD / "expert_queue.log", "a") as f:
        f.write(f"[{time.strftime('%F %T')}] {msg}\n")


def gpu_free():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20).stdout
        return {i: int(x.strip()) for i, x in enumerate(o.strip().splitlines()) if x.strip()}
    except Exception:
        return {0: 0, 1: 0, 2: 0}


def running():
    out = {}
    try:
        ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, timeout=20).stdout
    except Exception:
        return out
    for ln in ps.splitlines():
        if "expert_only_eval.py" in ln and "--expert " in ln:
            try:
                pid = int(ln.split()[0]); exp = ln.split("--expert ")[1].split()[0]
                gpu = int(ln.split("--device cuda:")[1].split()[0])
                out[exp] = (pid, gpu)
            except Exception:
                pass
    return out


def main():
    st = json.loads(STATE.read_text()) if STATE.exists() else {}
    for e in EXPERTS:
        st.setdefault(e, {"pid": None, "gpu": None, "attempts": 0, "failures": 0,
                          "status": "pending", "cooldown_until": 0})
    while True:
        rj = running()
        for e, s in st.items():
            od = OUTROOT / e
            if (od / "complete.json").exists() and (od / "DONE").exists():
                if not s.get("done"):
                    s.update({"status": "done", "done": True, "pid": None, "done_at": time.time()})
                    log(f"{e} DONE")
                continue
            if s.get("pid"):
                if s["pid"] in [v[0] for v in rj.values()]:
                    continue
                # process exited
                s["pid"] = None
                if (od / "complete.json").exists() and (od / "DONE").exists():
                    s.update({"status": "done", "done": True, "done_at": time.time()}); log(f"{e} DONE")
                else:
                    s["failures"] = s.get("failures", 0) + 1
                    s["status"] = "pending"
                    s["cooldown_until"] = time.time() + 300
                    log(f"{e} exited nonzero failures={s['failures']}; retry after cooldown")
            else:
                for ep, (pid, gpu) in rj.items():
                    if ep == e:
                        s.update({"pid": pid, "gpu": gpu, "status": "running"})
        pending = [e for e in EXPERTS if not st[e].get("done") and not st[e].get("pid")
                   and time.time() >= st[e].get("cooldown_until", 0)]
        free = gpu_free()
        active = {0: 0, 1: 0, 2: 0}
        for _, (_, g) in rj.items():
            if g in active: active[g] += 1
        pending_mib = {0: 0, 1: 0, 2: 0}
        for e in pending:
            order = sorted((0, 1, 2), key=lambda g: -(free.get(g, 0) - pending_mib[g]))
            placed = False
            for g in order:
                if active[g] >= MAX_PER_GPU:
                    continue
                avail = free.get(g, 0) - pending_mib[g]
                if avail - NEED < BUFFER:
                    continue
                od = OUTROOT / e; od.mkdir(parents=True, exist_ok=True)
                logp = LOGD / f"expert_{e}.log"
                args = [PY, "-I", str(EXP), "--expert", e, "--device", f"cuda:{g}",
                        "--out-root", str(OUTROOT)]
                env = dict(os.environ); env["S17C_THREADS"] = "6"
                env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
                lf = open(logp, "a")
                p = subprocess.Popen(args, stdout=lf, stderr=lf, env=env, start_new_session=True)
                st[e].update({"pid": p.pid, "gpu": g, "status": "running",
                              "attempts": st[e].get("attempts", 0) + 1, "started": time.time()})
                active[g] += 1; pending_mib[g] += NEED; placed = True
                log(f"start expert={e} gpu={g} pid={p.pid} free={free.get(g)}")
                break
            if not placed:
                st[e]["status"] = "waiting_gpu"
        STATE.write_text(json.dumps(st, indent=1))
        if all(st[e].get("done") for e in EXPERTS):
            (LOGD / "ALL_EXPERT_DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
            log("ALL_EXPERT_DONE"); return
        time.sleep(45)


if __name__ == "__main__":
    main()
