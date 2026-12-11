#!/usr/bin/env python3
"""Dev-300 checkpoint selection for the G1-E DRL agents.

Evaluates stage_4000..stage_6000 (every 500 episodes) on the held-out
Dev-300 set (disjoint from the 1000 training tasks and from Val-Seen),
then selects per algorithm the checkpoint with the best SR-gated delay
score g_eval (tie-break: higher SR, then lower delay per success).

Writes /data/citynav_mec/runs/p9g_dev_select/selection.json used by the
final 2498-task evaluation queue.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
P9 = HERE.parent
PY = "/home/zhangty/envs/citynav-mec/bin/python"
EVAL = P9 / "scripts/eval_p9g_revised.py"
DEV_JSON = (P9.parent / "p8/configs/dev300_tasks.json")
OUT_ROOT = Path("/data/citynav_mec/runs/p9g_dev_select")
LOGDIR = Path("/data/citynav_mec/logs/p9g")
ALGOS = ("dqn", "sac", "ppo", "td3", "ddpg")
STAGES = (4000, 4500, 5000, 5500, 6000)
NEED_MIB = 14500
_PENDING = {}
_GATE = __import__("threading").Lock()
DATA_ENV = {"CITYNAV_DATA": "/data/citynav_mec/datasets/citynav_data",
            "S17C_THREADS": "8"}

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


def out_dir(algo, stage):
    return OUT_ROOT / algo / f"ep{stage}"


def done(algo, stage):
    return (out_dir(algo, stage) / "summary.json").exists()


def worker(gpu):
    while True:
        with _lock:
            if not _pending:
                return
            algo, stage = _pending.pop(0)
        if done(algo, stage):
            log(f"skip {algo}/ep{stage}")
            continue
        out = out_dir(algo, stage)
        out.mkdir(parents=True, exist_ok=True)
        if not wait_free(gpu):
            with _lock:
                _pending.append((algo, stage))
            return
        cmd = [PY, "-I", str(EVAL), "--force",
               "--ckpt", str(P9 / "runs/G1-E" / algo / f"stage_{stage}.pt"),
               "--algorithm", algo,
               "--history", str(P9 / "runs/G1-E" / algo / "history.jsonl"),
               "--tasks-json", str(DEV_JSON),
               "--device", f"cuda:{gpu}", "--out-dir", str(out)]
        logf = LOGDIR / f"dev_{algo}_ep{stage}.log"
        log(f"GPU{gpu} start dev {algo}/ep{stage}")
        with logf.open("a") as fh:
            rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                 env={**__import__("os").environ, **DATA_ENV})
        log(f"GPU{gpu} dev {algo}/ep{stage} rc={rc} ok={done(algo, stage)}")
        if not done(algo, stage):
            with _lock:
                _pending.append((algo, stage))
            time.sleep(60)


def select():
    rows = []
    sel = {}
    for algo in ALGOS:
        cands = []
        for stage in STAGES:
            sp = out_dir(algo, stage) / "summary.json"
            if not sp.exists():
                continue
            d = json.loads(sp.read_text())
            cands.append({"algo": algo, "episode": stage,
                          "ckpt": str(P9 / "runs/G1-E" / algo / f"stage_{stage}.pt"),
                          "sr": d["sr"], "g_eval": d["g_eval"],
                          "d_per_success_ms": d["d_per_success_ms"],
                          "d_sum_ms": d["d_sum_ms"],
                          "d_sum_success_ms": d["d_sum_success_ms"]})
        if not cands:
            continue
        best = max(cands, key=lambda r: (r["g_eval"], r["sr"],
                                         -r["d_per_success_ms"]))
        sel[algo] = best
        rows.extend(cands)
        print(f"{algo}: select ep{best['episode']} "
              f"g_eval={best['g_eval']:.4f} sr={best['sr']:.3f} "
              f"d/succ={best['d_per_success_ms']:.0f}ms")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "selection.json").write_text(json.dumps(sel, indent=2) + "\n")
    if rows:
        with (OUT_ROOT / "dev_select_table.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
    print("selection written to", OUT_ROOT / "selection.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0:2,1:1,2:2")
    ap.add_argument("--select-only", action="store_true")
    args = ap.parse_args()
    LOGDIR.mkdir(parents=True, exist_ok=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    if args.select_only:
        select(); return
    jobs = [(a, s) for a in ALGOS for s in STAGES]
    _pending.extend(jobs)
    log(f"{len(jobs)} dev jobs queued")
    threads = []
    for spec in args.gpus.split(","):
        gpu, n = spec.split(":")
        for _ in range(int(n)):
            th = threading.Thread(target=worker, args=(int(gpu),), daemon=True)
            th.start(); threads.append(th)
    for th in threads:
        th.join()
    select()
    log("dev selection finished")


if __name__ == "__main__":
    main()
