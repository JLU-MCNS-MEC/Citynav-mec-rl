#!/usr/bin/env python3
"""Analyse the 15-minute Large-R4 + Small-R3 parallel probe.

Reads parallel_probe/probe_gpu.jsonl (5 s samples of nvidia-smi, compute-app
memory, and both trainers' log tails), computes Large-R4 throughput during
the probe, compares it with the 10-minute Large-alone baseline, and writes
parallel_probe/verdict.json.  Read-only.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROBE = HERE / "parallel_probe"
BASELINE = HERE.parent / "dual_training_monitor/baseline.json"
UPDATES_PER_EPOCH = 9804
LIMIT_PCT = 5.0

UP_RE = re.compile(
    r"epoch (\d+) update (\d+)/(\d+) loss=([\d.]+) acc=([\d.]+) (\d+)s"
    r"(?: lr=([\d.eE+\-]+))?")


def ts_of(s: str) -> datetime:
    return datetime.fromisoformat(s)


def update_points(rows: list[dict], key: str) -> list[dict]:
    pts: dict[tuple[int, int], int] = {}
    for r in rows:
        m = UP_RE.search(r.get(key) or "")
        if m:
            pts.setdefault((int(m.group(1)), int(m.group(2))),
                           int(m.group(6)))
    return [{"epoch": e, "update": u, "elapsed_s": s}
            for (e, u), s in sorted(pts.items(), key=lambda kv: kv[0][1])]


def rate(points: list[dict]) -> float | None:
    same = [p for p in points if p["epoch"] == points[-1]["epoch"]] \
        if points else []
    if len(same) < 2:
        return None
    du = same[-1]["update"] - same[0]["update"]
    ds = same[-1]["elapsed_s"] - same[0]["elapsed_s"]
    return (ds / du) if du > 0 and ds > 0 else None


def main() -> int:
    rows = [json.loads(l) for l in (PROBE / "probe_gpu.jsonl").read_text()
            .splitlines() if l.strip()]
    meta = {}
    for line in (PROBE / "probe_meta.txt").read_text().splitlines():
        if line.startswith("PROBE_START "):
            meta["PROBE_START"] = line.split(" ", 1)[1].strip()
        elif "=" in line:
            k, v = line.split("=", 1)
            meta[k.strip()] = v.strip()
    start = ts_of(meta["PROBE_START"])
    base = json.loads(BASELINE.read_text())
    base_spu = float(base["sec_per_update"])

    n = len(rows)
    util, used, free, temp, power = [], [], [], [], []
    large_mem, small_mem = [], []
    for r in rows:
        parts = [float(x) for x in r["gpu"].split(",")]
        util.append(parts[0]); used.append(parts[1]); free.append(parts[2])
        temp.append(parts[3]); power.append(parts[4])
        apps = {}
        for a in (r.get("apps") or "").split(";"):
            if ":" in a:
                pid, mem = a.split(":")
                if pid.isdigit():
                    apps[int(pid)] = float(mem)
        # Large is the 25+ GB process, Small the sub-2 GB python process
        for pid, mem in apps.items():
            if mem > 10000:
                large_mem.append(mem)
            elif mem < 4000:
                small_mem.append(mem)

    steady = [r for r in rows
              if (ts_of(r["ts"]) - start).total_seconds() >= 180]
    lpts = update_points(steady, "large_log")
    spts = update_points(steady, "small_log")
    lspu = rate(lpts)
    sspu = rate(spts)
    slowdown = ((lspu / base_spu - 1.0) * 100.0) if lspu else None
    probe_text = ""
    for p in (PROBE / "train.log",):
        if p.exists():
            probe_text += p.read_text(errors="replace")
    oom = any(k in probe_text for k in
              ("out of memory", "CUDA out of memory", "CUDA error", "Traceback"))
    nan = "nan_updates" in probe_text and '"nan_updates": 0' not in probe_text
    checks = {
        "samples_ge_100": n >= 100,
        "large_throughput_measured": lspu is not None,
        "large_slowdown_le_5pct": slowdown is not None and slowdown <= LIMIT_PCT,
        "gpu_free_min_gt_512mib": min(free) > 512,
        "no_oom_or_cuda_error": not oom,
        "no_nan": not nan,
    }
    out = {
        "probe_start": meta.get("PROBE_START"),
        "probe_end_sample": rows[-1]["ts"] if rows else None,
        "samples": n,
        "steady_window_samples": len(steady),
        "large": {
            "sec_per_update": lspu,
            "updates_per_s": (1 / lspu) if lspu else None,
            "epoch_est_min": (lspu * UPDATES_PER_EPOCH / 60) if lspu else None,
            "baseline_sec_per_update": base_spu,
            "baseline_epoch_min": base.get("epoch_min"),
            "slowdown_pct": slowdown,
            "mem_mib_max": max(large_mem) if large_mem else None,
            "update_points": lpts,
        },
        "small": {
            "sec_per_update": sspu,
            "updates_per_s": (1 / sspu) if sspu else None,
            "mem_mib_max": max(small_mem) if small_mem else None,
            "update_points": spts,
        },
        "gpu": {
            "mem_used_mib_max": max(used), "mem_free_mib_min": min(free),
            "util_pct_mean": sum(util) / len(util),
            "util_pct_min": min(util), "util_pct_max": max(util),
            "temp_c_mean": sum(temp) / len(temp),
            "power_w_mean": sum(power) / len(power),
        },
        "checks": checks,
        "PASS": all(checks.values()),
        "recommendation": ("CONTINUE PARALLEL" if all(checks.values())
                           else "SWITCH TO SERIAL"),
    }
    (PROBE / "verdict.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
