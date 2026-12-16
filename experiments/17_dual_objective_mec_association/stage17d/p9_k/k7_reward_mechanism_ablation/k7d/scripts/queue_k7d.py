#!/usr/bin/env python3
"""Persistent K7-D five-algorithm training queue (3 GPUs, dynamic, resume-safe)."""
from __future__ import annotations
import json, os, subprocess, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
K7D = HERE.parent
CFG = json.loads((K7D / "configs/k7d_runs.json").read_text())
RUNS = Path("/data/citynav_mec/runs/p9_k/k7d")
LOGD = Path("/data/citynav_mec/logs/p9_k7d")
STATE = LOGD / "queue_state.json"
TRAINER = HERE / "train_p9k7d.py"
PY = "/home/zhangty/envs/citynav-mec/bin/python"
NEED = 13000
MAX_TOTAL = 5
ALLOWED_GPUS = (0, 1, 2)


def free_mib(gpu):
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", str(gpu)], capture_output=True, text=True, timeout=20).stdout
        return int(out.strip().splitlines()[0])
    except Exception:
        return 0


def foreign_mem(gpu):
    try:
        uuid_idx = {}
        o = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout
        for ln in o.strip().splitlines():
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) == 2: uuid_idx[parts[1]] = int(parts[0])
        own = set()
        ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, timeout=20).stdout
        for ln in ps.splitlines():
            if "train_p9k7d.py" in ln or "k7d_eval.py" in ln:
                try: own.add(int(ln.split()[0]))
                except Exception: pass
        o2 = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory", "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout
        tot = 0
        for ln in o2.strip().splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) >= 3:
                try:
                    pid = int(p[0]); g = uuid_idx.get(p[1], -1); mem = int(p[2].split()[0])
                    if g == gpu and pid not in own: tot += mem
                except Exception: pass
        return tot
    except Exception:
        return 0


def running_jobs():
    out = {}
    try:
        ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, timeout=20).stdout
    except Exception:
        return out
    for line in ps.splitlines():
        if "train_p9k7d.py" not in line or "--out " not in line:
            continue
        try:
            pid = int(line.split()[0])
            od = line.split("--out ")[1].split()[0]
            gpu = int(line.split("--device cuda:")[1].split()[0])
        except Exception:
            continue
        out[pid] = (od, gpu)
    return out


def logline(msg):
    with open(LOGD / "queue.log", "a") as f:
        f.write(f"[{time.strftime('%F %T')}] {msg}\n")


def main():
    LOGD.mkdir(parents=True, exist_ok=True)
    specs = CFG["runs"]
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    for key, s in specs.items():
        state.setdefault(key, {
            "group": "K7-D", "algo": s["algo"], "pref_gpu": s["pref_gpu"],
            "out": s["out"], "status": "pending", "pid": None, "gpu": None,
            "attempts": 0, "failures": 0, "started": None, "done": False})
        state[key]["out"] = s["out"]; state[key]["pref_gpu"] = s["pref_gpu"]
    while True:
        rj = running_jobs()
        for key, s in state.items():
            if s.get("pid") or s.get("done"):
                continue
            out = str(Path(s["out"]))
            for pid, (od, gpu) in rj.items():
                if od == out:
                    s.update({"pid": pid, "last_pid": pid, "gpu": gpu,
                              "status": "running", "started": time.time()})
                    break
        for key, s in state.items():
            if s["pid"] and s["pid"] not in rj and not s["done"]:
                s["pid"] = None
                log = LOGD / f"k7d_{key}.log"
                tail = ""
                try: tail = "\n".join(log.read_text(errors="ignore").splitlines()[-120:])
                except Exception: pass
                if f"DONE {s['algo']}" in tail:
                    (Path(s["out"]) / "DONE").touch()
                    s["status"] = "done"; s["done"] = True; s["done_at"] = time.time()
                    logline(f"{key} DONE pid={s.get('last_pid')}")
                else:
                    oom = "out of memory" in tail.lower()
                    s["status"] = "pending"; s["failures"] = s.get("failures", 0) + 1
                    s["cooldown_until"] = time.time() + (600 if oom else 300)
                    logline(f"{key} exited pid={s.get('last_pid')} oom={oom}; retry")
        pending = [k for k, s in state.items()
                   if not s["done"] and not s["pid"]
                   and time.time() >= s.get("cooldown_until", 0)]
        per_gpu = {0: 0, 1: 0, 2: 0}
        for _, (_, gpu) in rj.items():
            per_gpu[gpu] = per_gpu.get(gpu, 0) + 1
        n_active = len(rj)
        for key in pending:
            if n_active >= MAX_TOTAL:
                break
            s = state[key]
            gpu = int(s["pref_gpu"])
            if gpu not in ALLOWED_GPUS:
                s["status"] = "waiting_gpu"; continue
            if per_gpu[gpu] >= 2:
                s["status"] = "waiting_gpu"; continue
            free = free_mib(gpu)
            fm = foreign_mem(gpu)
            need_gap = 13000 if fm > 1000 else 6000
            if free < need_gap:
                s["status"] = "waiting_gpu"; continue
            out = Path(s["out"]); out.mkdir(parents=True, exist_ok=True)
            log = LOGD / f"k7d_{key}.log"
            args = [PY, "-I", str(TRAINER), "--algorithm", s["algo"],
                    "--state-mode", "pred", "--mechanism", "D",
                    "--episodes", "5000", "--schedule", "4000",
                    "--mu-eta", "0", "--reward-a", "0.3", "--reward-b", "0.7",
                    "--save-every", "100", "--seed", "42",
                    "--device", f"cuda:{gpu}", "--out", str(out)]
            if (out / "last.pt").exists():
                args += ["--resume", str(out / "last.pt")]
            env = dict(os.environ)
            env["S17C_THREADS"] = "8" if per_gpu[gpu] == 0 else "6"
            env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
            lf = open(log, "a")
            p = subprocess.Popen(args, stdout=lf, stderr=lf, env=env, start_new_session=True)
            s.update({"pid": p.pid, "last_pid": p.pid, "gpu": gpu,
                      "status": "running", "started": time.time(),
                      "attempts": s.get("attempts", 0) + 1})
            per_gpu[gpu] += 1; n_active += 1
            logline(f"start {key} algo={s['algo']} gpu={gpu} pid={p.pid} free={free} foreign={fm}")
        blob = json.dumps(state, indent=1)
        STATE.write_text(blob); (LOGD / "queue_status.json").write_text(blob)
        if all(s["done"] for s in state.values()):
            (LOGD / "ALL_DONE_TRAIN").touch(); logline("K7D_ALL_TRAIN_DONE")
            print("K7D_ALL_TRAIN_DONE", flush=True); return
        time.sleep(90)


if __name__ == "__main__":
    main()
