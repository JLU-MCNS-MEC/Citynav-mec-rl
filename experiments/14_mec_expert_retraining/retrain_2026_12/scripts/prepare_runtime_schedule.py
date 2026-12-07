#!/usr/bin/env python3
"""Choose a runtime GPU assignment from current free memory.

Primary goal: put a distinct model on as many GPUs as can start immediately.
The first model on each GPU is chosen to fit with a small safety margin; the
remaining models are appended to queues, preferring GPUs with the most
headroom.  Only queue order/placement changes; model configs and
hyperparameters are untouched.
"""
from __future__ import annotations

import argparse
import itertools
import json
import subprocess
from datetime import datetime
from pathlib import Path

HERE = Path("/home/zhangty/workspaces/Citynav-mec-rl/experiments/"
            "14_mec_expert_retraining/retrain_2026_12")
SCHEDULE = HERE / "configs/schedule.json"
OUT_DEFAULT = Path("/data/citynav_mec/runs/stage14/schedule_runtime.json")
MARGIN_MIB = 512.0
EVAL_SECONDS = 150 * 60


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


def est_seconds(model: dict) -> float:
    return (float(model["max_epochs"])
            * float(model["historical"]["mean_epoch_s"]) + EVAL_SECONDS)


def original_gpu(sched: dict, model: str) -> str | None:
    for g, keys in sched["queues"].items():
        if model in keys:
            return str(g)
    return None


def choose_first(sched: dict, gpus: list[int],
                 free: dict[int, float]) -> dict[int, str]:
    models = list(sched["models"])
    best = None
    for r in range(min(len(gpus), len(models)), 0, -1):
        for gs in itertools.permutations(gpus, r):
            for ms in itertools.permutations(models, r):
                if not all(need_mib(sched["models"][m]) + MARGIN_MIB
                           <= free.get(g, 0.0) for g, m in zip(gs, ms)):
                    continue
                margins = [free.get(g, 0.0) - need_mib(sched["models"][m])
                           for g, m in zip(gs, ms)]
                moves = sum(1 for g, m in zip(gs, ms)
                            if original_gpu(sched, m) != str(g))
                score = (r, sum(est_seconds(sched["models"][m]) for m in ms),
                         min(margins), -moves)
                if best is None or score > best[0]:
                    best = (score, dict(zip(gs, ms)))
        if best is not None:
            break
    return best[1] if best is not None else {}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--schedule", default=str(SCHEDULE))
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    args = ap.parse_args()

    sched = json.loads(Path(args.schedule).read_text(encoding="utf-8"))
    free = gpu_free_mib()
    gpus = sorted(int(g) for g in sched["queues"])
    models = list(sched["models"])
    need = {m: need_mib(sched["models"][m]) for m in models}
    first = choose_first(sched, gpus, free)

    queues = {str(g): [] for g in gpus}
    used = set()
    for g, m in first.items():
        queues[str(g)].append(m)
        used.add(m)

    remaining = [m for m in models if m not in used]
    # Small first: give each remaining model the earliest reachable slot.
    remaining.sort(key=lambda m: need[m])
    queue_est = {g: sum(est_seconds(sched["models"][k])
                        for k in queues[str(g)]) for g in gpus}
    with_extra = set()
    for m in remaining:
        fitting = [g for g in gpus
                   if need[m] + MARGIN_MIB <= free.get(g, 0.0)]
        if fitting:
            g = min(fitting, key=lambda x: (queue_est[x],
                                            -(free.get(x, 0.0) - need[m])))
        else:
            pool = [g for g in gpus if g not in with_extra] or gpus
            g = max(pool, key=lambda x: free.get(x, 0.0) - need[m])
        queues[str(g)].append(m)
        queue_est[g] += est_seconds(sched["models"][m])
        with_extra.add(g)
        used.add(m)

    if used != set(models):
        # Safety: never lose a model from the runtime schedule.
        for m in models:
            if m not in used:
                g = max(gpus, key=lambda x: free.get(x, 0.0))
                queues[str(g)].append(m)
                used.add(m)

    sched["queues"] = queues
    sched["runtime"] = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "gpu_free_mib": free,
        "need_mib": need,
        "first_models": {str(g): m for g, m in first.items()},
        "queues": queues,
        "note": "queue order/placement only; model configs/hyperparameters unchanged",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(sched, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out)
    print(json.dumps({"out": str(out), "queues": queues,
                      "first_models": sched["runtime"]["first_models"],
                      "free_mib": free}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
