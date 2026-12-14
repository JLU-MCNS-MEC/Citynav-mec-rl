#!/usr/bin/env python3
"""P9-K7 queue: six DQN/SAC runs (three reward mechanisms) on three GPUs."""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
P9K = HERE.parents[1]
CFG = json.loads((P9K / "k7_reward_mechanism_ablation/configs/k7_runs.json").read_text())
RUNS = Path("/data/citynav_mec/runs/p9_k/k7")
LOGD = Path("/data/citynav_mec/logs/p9_k7")
STATE = LOGD / "queue_state.json"
NEED = 13000
MAX_TOTAL = 6


def free_mib(gpu):
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits",
             "-i", str(gpu)], capture_output=True, text=True, timeout=20).stdout
        return int(out.strip().splitlines()[0])
    except Exception:
        return 0


def running_jobs():
    out = {}
    try:
        ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True,
                            text=True, timeout=20).stdout
    except Exception:
        return out
    for line in ps.splitlines():
        if "train_p9k7.py" not in line or "--out " not in line:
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
            "group": s["group"], "mechanism": s["mechanism"],
            "algo": s["algo"], "a": s["a"], "b": s["b"], "pref_gpu": s["gpu"], "status": "pending",
            "pid": None, "gpu": None, "attempts": 0, "failures": 0,
            "started": None, "done": False})
    while True:
        rj = running_jobs()
        for key, s in state.items():
            if s.get("pid"):
                continue
            out = str(RUNS / key)
            for pid, (od, gpu) in rj.items():
                if od == out:
                    s.update({"pid": pid, "last_pid": pid, "gpu": gpu,
                              "status": "running", "started": time.time()})
                    break
        for key, s in state.items():
            if s["pid"] and s["pid"] not in rj and not s["done"]:
                s["pid"] = None
                log = LOGD / f"k7_{key}.log"
                tail = ""
                try:
                    tail = "\n".join(log.read_text().splitlines()[-80:])
                except Exception:
                    pass
                if f"DONE {s['algo']}" in tail:
                    (RUNS / key / "DONE").touch()
                    s["status"] = "done"; s["done"] = True
                    logline(f"{key} DONE pid={s.get('last_pid')}")
                else:
                    oom = "out of memory" in tail.lower()
                    s["status"] = "pending"; s["failures"] += 1
                    s["cooldown_until"] = time.time() + (600 if oom else 300)
                    logline(f"{key} exited pid={s.get('last_pid')} oom={oom}; retry")
        pending = [k for k, s in state.items()
                   if not s["done"] and not s["pid"]
                   and time.time() >= s.get("cooldown_until", 0)]
        per_gpu = {0: 0, 1: 0, 2: 0}
        for _, (_, gpu) in rj.items():
            per_gpu[gpu] = per_gpu.get(gpu, 0) + 1
        n_active = len(rj)
        placed = set()
        for key in pending:
            if n_active >= MAX_TOTAL:
                break
            s = state[key]
            order = [s["pref_gpu"]]
            for gpu in order:
                if per_gpu[gpu] >= 2 or gpu in placed:
                    continue
                if free_mib(gpu) < NEED + 2000:
                    continue
                out = RUNS / key
                out.mkdir(parents=True, exist_ok=True)
                log = LOGD / f"k7_{key}.log"
                args = [os.environ.get("PYTHON", "/home/zhangty/envs/citynav-mec/bin/python"),
                        "-I", str(P9K / "k7_reward_mechanism_ablation/scripts/train_p9k7.py"),
                        "--algorithm", s["algo"], "--state-mode", "pred",
                        "--mechanism", s["mechanism"],
                        "--episodes", "5000", "--schedule", "4000",
                        "--mu-eta", "0", "--reward-a", str(s["a"]),
                        "--reward-b", str(s["b"]), "--save-every", "100",
                        "--device", f"cuda:{gpu}", "--out", str(out)]
                if (out / "last.pt").exists():
                    args += ["--resume", str(out / "last.pt")]
                env = dict(os.environ)
                env["S17C_THREADS"] = "6"
                env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
                lf = open(log, "a")
                p = subprocess.Popen(args, stdout=lf, stderr=lf, env=env,
                                     start_new_session=True)
                s.update({"pid": p.pid, "last_pid": p.pid, "gpu": gpu,
                          "status": "running", "started": time.time(),
                          "attempts": s["attempts"] + 1})
                per_gpu[gpu] += 1; n_active += 1; placed.add(gpu)
                logline(f"start {key} gpu={gpu} pid={p.pid} "
                        f"need={NEED} free={free_mib(gpu)}")
                break
            else:
                s["status"] = "waiting_gpu"
        blob = json.dumps(state, indent=1)
        STATE.write_text(blob)
        (LOGD / "queue_status.json").write_text(blob)
        if all(s["done"] for s in state.values()):
            (LOGD / "ALL_DONE").touch()
            logline("K6_ALL_DONE")
            print("K6_ALL_DONE")
            return
        time.sleep(120)


if __name__ == "__main__":
    main()
