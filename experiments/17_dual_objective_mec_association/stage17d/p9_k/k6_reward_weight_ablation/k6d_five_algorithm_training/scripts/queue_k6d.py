#!/usr/bin/env python3
"""K6-D remaining four DRL runs (SAC/TD3/DDPG/PPO), 5000 eps, GPUs 1/2 only.

GPU 0 is occupied by another user's processes; never schedule there.
"""
from __future__ import annotations
import json, os, subprocess, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
P9K = HERE.parents[2]
RUNS = Path("/data/citynav_mec/runs/p9_k/k6d_ext")
LOGD = Path("/data/citynav_mec/logs/p9_k6d")
STATE = LOGD / "queue_state.json"
TRAINER = P9K / "k6_reward_weight_ablation/scripts/train_p9k6.py"
SPECS = {
 "D_sac":  {"algo": "sac",  "a": 0.30, "b": 0.70, "pref_gpu": 1},
 "D_ppo":  {"algo": "ppo",  "a": 0.30, "b": 0.70, "pref_gpu": 1},
 "D_td3":  {"algo": "td3",  "a": 0.30, "b": 0.70, "pref_gpu": 2},
 "D_ddpg": {"algo": "ddpg", "a": 0.30, "b": 0.70, "pref_gpu": 2},
}
NEED = 13000; MAX_TOTAL = 4; ALLOWED_GPUS = (1, 2)

def free_mib(gpu):
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", str(gpu)], capture_output=True, text=True, timeout=20).stdout
        return int(out.strip().splitlines()[0])
    except Exception:
        return 0

def running_jobs():
    out = {}
    try:
        ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, timeout=20).stdout
    except Exception:
        return out
    for line in ps.splitlines():
        if "train_p9k6.py" not in line or "--out " not in line: continue
        try:
            pid = int(line.split()[0]); od = line.split("--out ")[1].split()[0]
            if "/runs/p9_k/k6d_ext/" not in od: continue
            gpu = int(line.split("--device cuda:")[1].split()[0])
        except Exception: continue
        out[pid] = (od, gpu)
    return out

def logline(msg):
    with open(LOGD / "queue.log", "a") as f:
        f.write(f"[{time.strftime('%F %T')}] {msg}\n")

def main():
    LOGD.mkdir(parents=True, exist_ok=True)
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    for key, s in SPECS.items():
        state.setdefault(key, {**s, "status": "pending", "pid": None, "gpu": None,
                               "attempts": 0, "failures": 0, "started": None, "done": False})
    while True:
        rj = running_jobs()
        for key, s in state.items():
            if s.get("pid"): continue
            out = str(RUNS / key)
            for pid, (od, gpu) in rj.items():
                if od == out:
                    s.update({"pid": pid, "last_pid": pid, "gpu": gpu, "status": "running", "started": time.time()})
                    break
        for key, s in state.items():
            if s["pid"] and s["pid"] not in rj and not s["done"]:
                s["pid"] = None
                log = LOGD / f"k6d_{key}.log"
                tail = ""
                try: tail = "\n".join(log.read_text().splitlines()[-150:])
                except Exception: pass
                if f"DONE {s['algo']}" in tail:
                    (RUNS / key / "DONE").touch(); s["status"] = "done"; s["done"] = True
                    logline(f"{key} DONE pid={s.get('last_pid')}")
                else:
                    oom = "out of memory" in tail.lower()
                    s["status"] = "pending"; s["failures"] += 1
                    s["cooldown_until"] = time.time() + (600 if oom else 300)
                    logline(f"{key} exited pid={s.get('last_pid')} oom={oom}; retry")
        pending = [k for k, s in state.items() if not s["done"] and not s["pid"] and time.time() >= s.get("cooldown_until", 0)]
        per_gpu = {1: 0, 2: 0}
        for _, (_, g) in rj.items():
            if g in per_gpu: per_gpu[g] += 1
        n_active = len(rj)
        for key in pending:
            if n_active >= MAX_TOTAL: break
            s = state[key]
            gpu = s["pref_gpu"]
            if gpu not in ALLOWED_GPUS:
                s["status"] = "waiting_gpu"; continue
            if per_gpu[gpu] >= 2:
                s["status"] = "waiting_gpu"; continue
            free = free_mib(gpu)
            if free < NEED + 2500:
                s["status"] = "waiting_gpu"; continue
            out = RUNS / key; out.mkdir(parents=True, exist_ok=True)
            log = LOGD / f"k6d_{key}.log"
            args = ["/home/zhangty/envs/citynav-mec/bin/python", "-I", str(TRAINER),
                    "--algorithm", s["algo"], "--state-mode", "pred",
                    "--episodes", "5000", "--schedule", "4000", "--mu-eta", "0",
                    "--reward-a", str(s["a"]), "--reward-b", str(s["b"]),
                    "--save-every", "100", "--device", f"cuda:{gpu}", "--out", str(out)]
            if (out / "last.pt").exists(): args += ["--resume", str(out / "last.pt")]
            env = dict(os.environ); env["S17C_THREADS"] = "12"; env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
            lf = open(log, "a")
            p = subprocess.Popen(args, stdout=lf, stderr=lf, env=env, start_new_session=True)
            s.update({"pid": p.pid, "last_pid": p.pid, "gpu": gpu, "status": "running",
                      "started": time.time(), "attempts": s["attempts"] + 1})
            per_gpu[gpu] += 1; n_active += 1
            logline(f"start {key} gpu={gpu} pid={p.pid} need={NEED} free={free}")
        blob = json.dumps(state, indent=1)
        STATE.write_text(blob); (LOGD / "queue_status.json").write_text(blob)
        if all(s["done"] for s in state.values()):
            (LOGD / "ALL_DONE_TRAIN").touch(); logline("K6D_ALL_TRAIN_DONE"); print("K6D_ALL_TRAIN_DONE", flush=True); return
        time.sleep(90)

if __name__ == "__main__":
    main()
