#!/usr/bin/env python3
"""Run full Val-Seen and Val-Unseen evaluation of corrected Max-Quality-Pure."""
from __future__ import annotations
import json, os, subprocess, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
PY = "/home/zhangty/envs/citynav-mec/bin/python"
EVAL = HERE / "k7d_eval.py"
OUT = Path("/data/citynav_mec/runs/p9_k/k7d_eval")
LOGD = Path("/data/citynav_mec/logs/p9_k7d")
LOGD.mkdir(parents=True, exist_ok=True)
JOBS = [{"split": "val_seen", "method": "fixed_max_quality_pure"},
        {"split": "val_unseen", "method": "fixed_max_quality_pure"}]


def free(gpu):
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", str(gpu)], capture_output=True, text=True, timeout=20).stdout
        return int(o.strip().splitlines()[0])
    except Exception:
        return 0


def log(msg):
    with open(LOGD / "fixed_maxq.log", "a") as f:
        f.write(f"[{time.strftime('%F %T')}] {msg}\n")


def main():
    for job in JOBS:
        split, method = job["split"], job["method"]
        out_dir = OUT / split / method
        if (out_dir / "complete.json").exists() and (out_dir / "DONE").exists():
            log(f"{split} already complete"); continue
        failures = 0
        while True:
            # GPU2 preferred (leftover beside K7-D-PPO training); also allow GPU0/1 if enough free
            gpus = sorted((0, 1, 2), key=lambda g: -free(g))
            g = next((x for x in gpus if free(x) >= 14500), None)
            if g is None:
                time.sleep(60); continue
            logp = LOGD / f"k7d_eval_fixed_max_quality_pure_{split}.log"
            args = [PY, "-I", str(EVAL), "--split", split, "--method", method,
                    "--policy", "max_quality_pure", "--reward-a", "0.3",
                    "--reward-b", "0.7", "--device", f"cuda:{g}",
                    "--out-root", str(OUT)]
            env = dict(os.environ); env["S17C_THREADS"] = "6"
            env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
            lf = open(logp, "a")
            p = subprocess.Popen(args, stdout=lf, stderr=lf, env=env)
            log(f"start {split} gpu={g} pid={p.pid} free={free(g)}")
            rc = p.wait()
            if rc == 0 and (out_dir / "complete.json").exists() and (out_dir / "DONE").exists():
                log(f"DONE {split}"); break
            failures += 1
            log(f"exit {split} rc={rc} failures={failures}; retry with cooldown")
            time.sleep(300 if failures < 8 else 1800)
            if failures >= 20:
                log(f"BLOCKED {split}"); return


if __name__ == "__main__":
    main()
