#!/usr/bin/env python3
"""Run the 2498-task Val-Seen evaluations for the G1-E DRL agents and the
three fixed policies, two shards per method, across the free GPUs.

Jobs are pulled from a shared queue by per-GPU workers (GPU0: 2, GPU1: 1,
GPU2: 2).  Each worker waits until its card has enough free memory before
launching.  Shards write to eval_2498/<method>/shard<k>/; merge separately.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
P9 = HERE.parent
PY = "/home/zhangty/envs/citynav-mec/bin/python"
DATA_ENV = {"CITYNAV_DATA": "/data/citynav_mec/datasets/citynav_data",
            "S17C_THREADS": "8"}
LOGDIR = Path("/data/citynav_mec/logs/p9g")
EVAL = P9 / "scripts/eval_p9g_revised.py"
OUT_ROOT = Path("/data/citynav_mec/runs/p9g_eval_2498")
SEL = Path("/data/citynav_mec/runs/p9g_dev_select/selection.json")
NEED_MIB = 14500
_PENDING = {}
_GATE = __import__("threading").Lock()
DRL = ("dqn", "sac", "ppo", "td3", "ddpg")
FIXED = ("min_latency", "max_quality", "weighted05")


def ckpt_for(method):
    """Dev-selected checkpoint if available, else the final ep6000 weights."""
    try:
        return json.loads(SEL.read_text())[method]["ckpt"]
    except Exception:
        return str(P9 / "runs/G1-E" / method / "last.pt")

_lock = threading.Lock()
_pending = []


def log(msg):
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


def free_mib(gpu):
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits",
             "-i", str(gpu)], text=True)
        return int(out.strip())
    except Exception:
        return -1


def wait_free(gpu, need=NEED_MIB, timeout=12 * 3600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        with _GATE:
            now = time.time()
            lst = [(t, m) for (t, m) in _PENDING.get(gpu, []) if now - t < 300]
            _PENDING[gpu] = lst
            pend = sum(m for _, m in lst)
            f = free_mib(gpu)
            if f - pend >= need:
                lst.append((now, need))
                return True
        log(f"GPU{gpu} free={f}MiB pending={pend}MiB < {need}MiB; waiting")
        time.sleep(30)
    return False


def make_cmd(method, shard, out):
    if method in DRL:
        return [PY, "-I", str(EVAL), "--force",
                "--ckpt", ckpt_for(method),
                "--algorithm", method,
                "--history", str(P9 / "runs/G1-E" / method / "history.jsonl"),
                "--device", "cuda:{gpu}", "--out-dir", str(out),
                "--shard", str(shard), "--num-shards", "2"]
    return [PY, "-I", str(EVAL), "--force", "--policy", method,
            "--device", "cuda:{gpu}", "--out-dir", str(out),
            "--shard", str(shard), "--num-shards", "2"]


def done(method, shard):
    return (OUT_ROOT / method / f"shard{shard}" / "summary.json").exists()


def worker(gpu):
    while True:
        with _lock:
            if not _pending:
                return
            method, shard = _pending.pop(0)
        if done(method, shard):
            log(f"skip {method}/shard{shard} (already done)")
            continue
        out = OUT_ROOT / method / f"shard{shard}"
        out.mkdir(parents=True, exist_ok=True)
        if not wait_free(gpu):
            with _lock:
                _pending.append((method, shard))
            return
        cmd = [c.replace("{gpu}", str(gpu)) for c in make_cmd(method, shard, out)]
        env = {"PATH": "/usr/bin:/bin", **DATA_ENV}
        logf = LOGDIR / f"eval_{method}_shard{shard}.log"
        log(f"GPU{gpu} start {method}/shard{shard} -> {out}")
        with logf.open("a") as fh:
            rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                 env={**__import__("os").environ, **env})
        ok = done(method, shard)
        log(f"GPU{gpu} {method}/shard{shard} rc={rc} ok={ok}")
        if not ok:
            with _lock:
                _pending.append((method, shard))
            time.sleep(60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0:2,1:1,2:2",
                    help="gpu:workers pairs, e.g. 0:2,2:2")
    args = ap.parse_args()
    LOGDIR.mkdir(parents=True, exist_ok=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for m in DRL + FIXED:
        for s in (0, 1):
            jobs.append((m, s))
    _pending.extend(jobs)
    log(f"{len(jobs)} jobs queued: {jobs}")
    threads = []
    for spec in args.gpus.split(","):
        gpu, n = spec.split(":")
        for _ in range(int(n)):
            th = threading.Thread(target=worker, args=(int(gpu),), daemon=True)
            th.start(); threads.append(th)
    for th in threads:
        th.join()
    log("eval queue finished")


if __name__ == "__main__":
    main()
