#!/usr/bin/env python3
"""Dynamic GPU scheduler for K6-B Dev-300 / Val-Seen evaluation jobs.

Reads /data/citynav_mec/logs/p9_k6ext/eval_jobs.json (list of checkpoint/fixed
jobs); each job is run as two shards (tasks[shard::2], historical P9-G
interleaved split).  At most two eval processes per GPU and only when free
memory allows.  Resumable: journals skip finished episode_ids.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPACE = HERE.parent
EVAL = HERE / "k6b_eval.py"
PY = "/home/zhangty/envs/citynav-mec/bin/python"
LOGD = Path("/data/citynav_mec/logs/p9_k6ext")
JOBS = LOGD / "eval_jobs.json"
LAST = LOGD / "eval_last_launch.json"
STATE = LOGD / "eval_state.json"
OUTROOT = Path("/data/citynav_mec/runs/p9_k/k6b_eval")
NEED_MIB = 14000
MAX_PER_GPU = 2
EXPECTED = {"dev300": 150, "val_seen": 1249, "val_unseen": 1413}


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True,
                              timeout=20).stdout
    except Exception:
        return ""


def free_mib(gpu):
    out = sh(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits",
              "-i", str(gpu)])
    try:
        return int(out.strip().splitlines()[0])
    except Exception:
        return 0


def running():
    out = {}
    ps = sh(["ps", "-eo", "pid,args"])
    for line in ps.splitlines():
        if "k6b_eval.py" not in line:
            continue
        try:
            pid = int(line.split()[0])
            dev = line.split("--device cuda:")[1].split()[0]
            split = line.split("--split ")[1].split()[0]
            method = line.split("--method ")[1].split()[0]
            shard = int(line.split("--shard ")[1].split()[0])
            out[(split, method, shard)] = (pid, int(dev))
        except Exception:
            continue
    return out


def journal_count(split, method, shard):
    p = OUTROOT / split / method / f"shard{shard}" / "journal.jsonl"
    if not p.exists():
        return 0, 0
    seen = set()
    for ln in p.read_text().splitlines():
        try:
            seen.add(json.loads(ln)["episode_id"])
        except Exception:
            pass
    return len(seen), p.stat().st_size


def logline(msg):
    with open(LOGD / "eval_runner.log", "a") as f:
        f.write(f"[{time.strftime('%F %T')}] {msg}\n")


def main():
    LOGD.mkdir(parents=True, exist_ok=True)
    while True:
        if not JOBS.exists():
            time.sleep(20); continue
        try:
            jobs = json.loads(JOBS.read_text())
        except Exception:
            time.sleep(20); continue
        rj = running()
        try:
            last_launch = json.loads(LAST.read_text()) if LAST.exists() else {}
        except Exception:
            last_launch = {}
        now_t = time.time()
        free = {g: free_mib(g) for g in (0, 1, 2)}
        reserve_gpu = None
        try:
            sp = LOGD / "selected_weight.json"
            if sp.exists() and not (LOGD / "SAC_DONE").exists() \
                    and not (LOGD / "SAC_SKIPPED").exists():
                sel = json.loads(sp.read_text())
                if sel.get("selected"):
                    rp = LOGD / "sac_reserve.json"
                    if rp.exists():
                        reserve_gpu = int(json.loads(rp.read_text())["gpu"])
        except Exception:
            reserve_gpu = None
        active = {0: 0, 1: 0, 2: 0}
        for key, (pid, g) in rj.items():
            active[g] += 1
        # pending allocation not yet visible in nvidia-smi
        pending = {0: 0, 1: 0, 2: 0}
        launched = []
        state = {}
        for job in jobs:
            split = job["split"]; method = job["method"]
            nsh = int(job.get("num_shards", 2))
            for sh in range(nsh):
                key = f"{split}|{method}|{sh}"
                done_n, size = journal_count(split, method, sh)
                exp = EXPECTED[split]
                is_done = done_n >= exp
                is_run = (split, method, sh) in rj
                state[key] = {"split": split, "method": method, "shard": sh,
                              "done": done_n, "expected": exp,
                              "running": is_run, "complete": is_done,
                              "pid": rj.get((split, method, sh), (None,))[0]}
                if is_done or is_run:
                    continue
                if job.get("ckpt") and not Path(job["ckpt"]).exists():
                    continue
                ck_key = f"{split}|{method}|{sh}"
                if ck_key in last_launch and now_t - last_launch[ck_key] < 600:
                    continue
                logp = LOGD / f"eval_{split}_{method}_s{sh}.log"
                if logp.exists():
                    try:
                        if "out of memory" in "\n".join(
                                logp.read_text().splitlines()[-200:]).lower():
                            if last_launch.get(ck_key + "_oom") != logp.stat().st_mtime:
                                logline(f"OOM_SEEN {ck_key}")
                                last_launch[ck_key + "_oom"] = logp.stat().st_mtime
                                LAST.write_text(json.dumps(last_launch, indent=1))
                    except Exception:
                        pass
                # choose GPU with capacity
                order = sorted((0, 1, 2), key=lambda g: (active[g], -free[g]))
                for g in order:
                    if g == reserve_gpu:
                        continue
                    if active[g] >= MAX_PER_GPU:
                        continue
                    if free[g] - pending[g] < NEED_MIB:
                        continue
                    out = OUTROOT / split / method
                    out.mkdir(parents=True, exist_ok=True)
                    log = LOGD / f"eval_{split}_{method}_s{sh}.log"
                    args = [PY, "-I", str(EVAL), "--split", split,
                            "--method", method, "--shard", str(sh),
                            "--num-shards", str(nsh), "--device", f"cuda:{g}",
                            "--out-root", str(OUTROOT)]
                    if job.get("policy"):
                        args += ["--policy", job["policy"]]
                    else:
                        args += ["--algorithm", job["algorithm"],
                                 "--ckpt", job["ckpt"],
                                 "--episode", str(job.get("episode", 0))]
                    env = dict(os.environ)
                    env["S17C_THREADS"] = "6"
                    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
                    lf = open(log, "a")
                    p = subprocess.Popen(args, stdout=lf, stderr=lf, env=env,
                                         start_new_session=True)
                    active[g] += 1; pending[g] += NEED_MIB
                    last_launch[ck_key] = time.time()
                    LAST.write_text(json.dumps(last_launch, indent=1))
                    launched.append((key, g, p.pid))
                    logline(f"start {key} gpu={g} pid={p.pid} free={free[g]}")
                    break
        STATE.write_text(json.dumps(state, indent=1))
        done_f = sum(1 for v in state.values() if v["complete"])
        all_done = bool(state) and done_f == len(state) and not any(
            v["running"] for v in state.values())
        (LOGD / "EVAL_ALL_DONE").unlink(missing_ok=True)
        if all_done:
            (LOGD / "EVAL_ALL_DONE").touch()
            logline(f"EVAL_ALL_DONE n={done_f}")
        print(f"[{time.strftime('%F %T')}] done={done_f}/{len(state)} "
              f"launched={len(launched)}", flush=True)
        if all_done and "--exit-on-done" in os.sys.argv:
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
