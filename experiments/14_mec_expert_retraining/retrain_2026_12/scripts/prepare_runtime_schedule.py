#!/usr/bin/env python3
"""Reorder each GPU queue so the first model fits current free memory.

This changes only the queue order in a runtime copy of the schedule; model
definitions, epochs and hyperparameters are untouched.  If no model on a GPU
fits now, the original order is kept and queue_stage14.py waits for memory.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

HERE = Path("/home/zhangty/workspaces/Citynav-mec-rl/experiments/"
            "14_mec_expert_retraining/retrain_2026_12")
SCHEDULE = HERE / "configs/schedule.json"
OUT_DEFAULT = Path("/data/citynav_mec/runs/stage14/schedule_runtime.json")


def gpu_free_mib() -> dict[int, float]:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.free",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=15, check=True).stdout
    free = {}
    for line in out.splitlines():
        try:
            i, mib = [x.strip() for x in line.split(",")]
            free[int(i)] = float(mib)
        except Exception:
            pass
    return free


def need_mib(model: dict) -> float:
    return float(model["peak_mem_gb"]) * 953.674 + 2048.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--schedule", default=str(SCHEDULE))
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    args = ap.parse_args()

    sched = json.loads(Path(args.schedule).read_text(encoding="utf-8"))
    free = gpu_free_mib()
    queues = {str(g): list(keys) for g, keys in sched["queues"].items()}
    changes = []

    for g, keys in queues.items():
        try:
            avail = free.get(int(g), 0.0)
        except Exception:
            avail = 0.0
        fit = None
        for idx, key in enumerate(keys):
            model = sched["models"][key]
            if need_mib(model) <= avail:
                fit = idx
                break
        if fit is None:
            changes.append({"gpu": g, "free_mib": avail, "action": "wait",
                            "order": keys})
            continue
        if fit != 0:
            first = keys[fit]
            rest = [k for i, k in enumerate(keys) if i != fit]
            queues[g] = [first] + rest
            changes.append({"gpu": g, "free_mib": avail,
                            "action": f"promote {first}", "order": queues[g]})
        else:
            changes.append({"gpu": g, "free_mib": avail,
                            "action": "keep", "order": keys})

    sched["queues"] = queues
    sched["runtime"] = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "gpu_free_mib": free,
        "changes": changes,
        "note": "queue order only; model configs/hyperparameters unchanged",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(sched, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out)
    print(json.dumps({"out": str(out), "queues": queues, "changes": changes},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
