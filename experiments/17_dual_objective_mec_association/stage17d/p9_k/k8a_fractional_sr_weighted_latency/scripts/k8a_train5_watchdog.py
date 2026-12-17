#!/usr/bin/env python3
"""K8-A five-algorithm training-only watchdog (single instance).
No eval/queue restart; only watches the 5 training processes, logs stale/NaN issues,
and restarts a dead non-DONE training from its own last.pt on its assigned GPU."""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
K8A = HERE.parent
LOGD = Path("/data/citynav_mec/logs/p9_k8a"); LOGD.mkdir(parents=True, exist_ok=True)
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k8a")
TRAIN = HERE / "train_p9k8a.py"
PY = "/home/zhangty/envs/citynav-mec/bin/python"
LOCK = LOGD / "train5_watchdog.lock"
LOG = LOGD / "train5_watchdog.log"
STATE = LOGD / "train5_watchdog_state.json"
FINAL = LOGD / "FINAL_K8A_PUBLISHED"
ALGOS = ["dqn", "sac", "td3", "ddpg", "ppo"]
GPU = {"dqn": 0, "sac": 1, "td3": 2, "ddpg": 1, "ppo": 2}


def nowstr():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    line = f"[{nowstr()}] {msg}"
    try:
        with open(LOG, "a") as f:
            f.write(line + "\n")
    except Exception:
        pass
    print(line, flush=True)


def ps_lines():
    try:
        return subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, timeout=15).stdout.splitlines()
    except Exception:
        return []


def find_train(algo, ps=None):
    ps = ps if ps is not None else ps_lines()
    out = []
    for ln in ps:
        if "train_p9k8a.py" in ln and f"--algorithm {algo}" in ln and "python" in ln:
            try:
                out.append(int(ln.strip().split()[0]))
            except Exception:
                pass
    return out


def history_rows(algo):
    p = RUNROOT / f"D_{algo}/history.jsonl"
    if not p.exists():
        return None
    n = 0; last_ep = 0; mtime = 0.0
    try:
        with open(p) as f:
            for ln in f:
                if ln.strip():
                    n += 1
                    try:
                        last_ep = int(json.loads(ln).get("episode", last_ep))
                    except Exception:
                        pass
        mtime = p.stat().st_mtime
    except Exception:
        pass
    return {"n": n, "last_ep": last_ep, "mtime": mtime}


def main():
    lockf = open(LOCK, "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("train5 watchdog already running"); return 3
    st = {"restarts": {a: 0 for a in ALGOS}, "last_restart": {a: 0.0 for a in ALGOS},
          "events": [], "pid": os.getpid()}
    if STATE.exists():
        try:
            old = json.loads(STATE.read_text())
            st["restarts"].update(old.get("restarts", {}))
            st["last_restart"].update(old.get("last_restart", {}))
            st["events"] = list(old.get("events", []))[-200:]
        except Exception:
            pass
    log(f"train5 watchdog started pid={os.getpid()}")
    while True:
        if FINAL.exists():
            log("FINAL_K8A_PUBLISHED exists; watchdog exiting")
            return 0
        issues = []
        ps = ps_lines()
        for a in ALGOS:
            out = RUNROOT / f"D_{a}"
            done = (out / "DONE").exists()
            live = find_train(a, ps)
            hr = history_rows(a)
            if done:
                continue
            if live:
                if (out / "NUMERIC_FAILURE.json").exists():
                    issues.append(f"{a}: NUMERIC_FAILURE present with live pid={live}")
                if hr and hr["mtime"] and time.time() - hr["mtime"] > 1200:
                    issues.append(f"{a}: history stale {((time.time()-hr['mtime'])/60):.1f} min pid={live}")
                continue
            # not live, not done
            if (out / "NUMERIC_FAILURE.json").exists():
                issues.append(f"{a}: dead with NUMERIC_FAILURE; not auto-restarting")
                continue
            last_ck = out / "last.pt"
            hr = hr or {"n": 0, "last_ep": 0, "mtime": 0.0}
            if (time.time() - st["last_restart"].get(a, 0)) < 90:
                continue
            if st["restarts"].get(a, 0) >= 5:
                issues.append(f"{a}: dead and restart limit reached")
                continue
            if last_ck.exists() and (out / "history.jsonl").exists():
                args = [PY, "-I", str(TRAIN), "--algorithm", a, "--episodes", "5000",
                        "--seed", "42", "--device", f"cuda:{GPU[a]}", "--out", str(out),
                        "--save-every", "100", "--resume", str(last_ck)]
                if a == "ppo":
                    args += ["--ppo-rollout", "2048"]
                lf = open(LOGD / f"train_{a}.log", "a")
                env = dict(os.environ); env["PYTHONDONTWRITEBYTECODE"] = "1"; env["S17C_THREADS"] = "4"
                p = subprocess.Popen(args, stdout=lf, stderr=lf, env=env,
                                     start_new_session=True, cwd=str(K8A))
                st["restarts"][a] = st["restarts"].get(a, 0) + 1
                st["last_restart"][a] = time.time()
                log(f"RESTART {a} pid={p.pid} resume={last_ck} attempt={st['restarts'][a]}")
                issues.append(f"{a}: restarted pid={p.pid} from last.pt")
            else:
                issues.append(f"{a}: dead before any checkpoint/history")
        if issues:
            log("ISSUES: " + "; ".join(issues))
            st["events"].append({"time": nowstr(), "issues": issues})
        st["last_check"] = nowstr()
        st["live"] = {a: find_train(a, ps) for a in ALGOS}
        tmp = STATE.with_suffix(".tmp")
        tmp.write_text(json.dumps(st, indent=1))
        tmp.replace(STATE)
        time.sleep(60)


if __name__ == "__main__":
    raise SystemExit(main())
