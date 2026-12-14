#!/usr/bin/env python3
"""P9-K dynamic GPU queue: K1 then K2, resume, OOM/crash retry."""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

P9K = Path(__file__).resolve().parents[1]
PY = "/home/zhangty/envs/citynav-mec/bin/python"
RUNS = Path("/data/citynav_mec/runs/p9_k/k5")
LOGD = Path("/data/citynav_mec/logs/p9_k5")
STATE = LOGD / "queue_state.json"
ALGOS = ("dqn", "sac", "ppo", "td3", "ddpg")
# Measured peak per train_p9k process on RTX 5090: ~11.94 GB (all algos).
NEED = {"dqn": 14500, "sac": 14500, "ppo": 14500, "td3": 14500,
        "ddpg": 14500}
GROUPS = (("k5", "suit164"),)
MAX_TOTAL = 5          # user-approved 2026-12-13; leaves GPU2 headroom


def trim_history(out):
    """Drop history rows beyond the checkpoint episode before resume."""
    hist, ck = out / "history.jsonl", out / "last.pt"
    if not hist.exists() or not ck.exists():
        return
    try:
        import torch
        ep = int(torch.load(ck, map_location="cpu",
                            weights_only=False)["episode"])
        lines = hist.read_text().splitlines()
        keep = [ln for ln in lines
                if json.loads(ln).get("episode", 0) <= ep]
    except Exception:
        return
    if len(keep) != len(lines):
        (out / "history.jsonl.bak").write_text("\n".join(lines) + "\n")
        hist.write_text("\n".join(keep) + "\n")


def free_mib(gpu):
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits",
             "-i", str(gpu)], capture_output=True, text=True, timeout=20).stdout
        return int(out.strip().splitlines()[0])
    except Exception:
        return 0


def running_jobs():
    """Map pid -> (out_dir, gpu) for train_p9k processes."""
    out = {}
    try:
        ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True,
                            text=True, timeout=20).stdout
    except Exception:
        return out
    for line in ps.splitlines():
        if "train_p9k5.py" not in line or "--out " not in line:
            continue
        parts = line.strip().split(None, 1)
        try:
            pid = int(parts[0]); args = parts[1]
            od = args.split("--out ")[1].split()[0]
            gpu = int(args.split("--device cuda:")[1].split()[0])
        except Exception:
            continue
        out[pid] = (od, gpu)
    return out


def main():
    LOGD.mkdir(parents=True, exist_ok=True)
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    for group, mode in GROUPS:
        for algo in ALGOS:
            key = f"{group}/{algo}"
            state.setdefault(key, {
                "group": group, "algo": algo, "mode": mode,
                "status": "pending", "pid": None, "gpu": None,
                "attempts": 0, "failures": 0, "started": None,
                "done": False})
    while True:
        rj = running_jobs()
        # adopt live processes that the state file lost track of
        for key, s in state.items():
            if s.get("pid"):
                continue
            out = str(RUNS / s["group"] / s["algo"])
            for pid, (od, gpu) in rj.items():
                if od == out:
                    s.update({"pid": pid, "last_pid": pid, "gpu": gpu,
                              "status": "running", "started": time.time()})
                    break
        # detect exits
        for key, s in state.items():
            if s["pid"] and s["pid"] not in rj and not s["done"]:
                s["pid"] = None
                out = RUNS / s["group"] / s["algo"]
                log = LOGD / f"{s['group']}_{s['algo']}.log"
                tail = ""
                try:
                    tail = "\n".join(log.read_text().splitlines()[-80:])
                except Exception:
                    pass
                ok = f"DONE {s['algo']}" in tail
                if ok:
                    (out / "DONE").touch()
                    s["status"] = "done"; s["done"] = True
                    with open(LOGD / "queue.log", "a") as f:
                        f.write(f"[{time.strftime('%F %T')}] {key} DONE "
                                f"pid={s.get('last_pid')}\n")
                else:
                    oom = "out of memory" in tail.lower()
                    s["status"] = "pending"
                    s["failures"] += 1
                    s["cooldown_until"] = time.time() + (600 if oom else 300)
                    with open(LOGD / "queue.log", "a") as f:
                        f.write(f"[{time.strftime('%F %T')}] {key} exited "
                                f"pid={s.get('last_pid')} oom={oom}; retry\n")
        # mark done jobs
        for key, s in state.items():
            out = RUNS / s["group"] / s["algo"]
            if not s["done"] and (out / "DONE").exists():
                if s["pid"] is None:
                    s["status"] = "done"; s["done"] = True
        # K1 jobs first, then K2 as soon as any GPU slot frees (parallel).
        pending = []
        for key, s in state.items():
            if s["done"] or s["pid"]:
                continue
            if time.time() < s.get("cooldown_until", 0):
                s["status"] = "cooldown"
                continue
            pending.append(key)
        pending.sort(key=lambda k: 0 if state[k]["group"] == "k1" else 1)
        # place pending jobs
        per_gpu = {0: 0, 1: 0, 2: 0}
        for pid, (od, gpu) in rj.items():
            per_gpu[gpu] = per_gpu.get(gpu, 0) + 1
        placed_this_round = set()
        n_active = len(rj)
        for key in pending:
            if n_active >= MAX_TOTAL:
                break
            s = state[key]
            need = NEED[s["algo"]] + (500 if s["group"] == "k2" else 0)
            placed = False
            for gpu in (0, 1, 2):
                if per_gpu[gpu] >= 2 or gpu in placed_this_round:
                    continue
                if free_mib(gpu) < need + 2000:
                    continue
                out = RUNS / s["group"] / s["algo"]
                out.mkdir(parents=True, exist_ok=True)
                log = LOGD / f"{s['group']}_{s['algo']}.log"
                args = [PY, "-I", str(P9K / "scripts/train_p9k5.py"),
                        "--algorithm", s["algo"], "--state-mode", s["mode"],
                        "--episodes", "6000", "--schedule", "4000", "--mu-eta", "0",
                        "--save-every", "100", "--device", f"cuda:{gpu}",
                        "--out", str(out)]
                if (out / "last.pt").exists():
                    trim_history(out)
                    args += ["--resume", str(out / "last.pt")]
                env = dict(os.environ)
                env["S17C_THREADS"] = "6"
                env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
                lf = open(log, "a")
                p = subprocess.Popen(args, stdout=lf, stderr=lf, env=env,
                                     start_new_session=True)
                s.update({"pid": p.pid, "last_pid": p.pid, "gpu": gpu,
                          "status": "running", "started": time.time(),
                          "attempts": s["attempts"] + 1, "log": str(log)})
                per_gpu[gpu] += 1
                n_active += 1
                placed_this_round.add(gpu)
                with open(LOGD / "queue.log", "a") as f:
                    f.write(f"[{time.strftime('%F %T')}] start {key} gpu={gpu} "
                            f"pid={p.pid} need={need} free={free_mib(gpu)}\n")
                placed = True
                break
            if not placed:
                s["status"] = "waiting_gpu"
        # status file
        blob = json.dumps(state, indent=1)
        (LOGD / "queue_status.json").write_text(blob)
        STATE.write_text(blob)
        # exit when all done
        if all(s["done"] for s in state.values()):
            (LOGD / "ALL_DONE").touch()
            with open(LOGD / "queue.log", "a") as f:
                f.write(f"[{time.strftime('%F %T')}] K_ALL_DONE\n")
            print("K_ALL_DONE")
            return
        time.sleep(120)


if __name__ == "__main__":
    main()
