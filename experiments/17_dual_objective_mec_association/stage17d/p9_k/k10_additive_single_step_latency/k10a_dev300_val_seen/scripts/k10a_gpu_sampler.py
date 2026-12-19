#!/usr/bin/env python3
"""Sample GPU state to logs/gpu_samples.jsonl every 60s (read-only nvidia-smi)."""
from __future__ import annotations
import json, os, subprocess, time
from datetime import datetime, timezone, timedelta
from pathlib import Path
NEW = Path(__file__).resolve().parents[1]
LOGD = Path("/data/citynav_mec/logs/p9_k10a_dev300_val_seen")
OUT = NEW / "logs/gpu_samples.jsonl"
PIDF = LOGD / "gpu_sampler.pid"
STOP = LOGD / "STOP_SERVICES"

def now():
    return datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")

def main():
    PIDF.write_text(str(os.getpid()))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,memory.free,utilization.gpu,temperature.gpu",
                                "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15)
            gpus = []
            for ln in (r.stdout or "").splitlines():
                p = [x.strip() for x in ln.split(",")]
                if len(p) >= 7:
                    try:
                        gpus.append({"index": int(p[0]), "name": p[1], "used_mib": float(p[2]),
                                     "total_mib": float(p[3]), "free_mib": float(p[4]),
                                     "util_pct": float(p[5]), "temp_c": float(p[6])})
                    except Exception:
                        pass
            with open(OUT, "a", encoding="utf-8") as f:
                f.write(json.dumps({"time": now(), "ts": time.time(), "gpus": gpus}, ensure_ascii=False) + "\n")
        except Exception as e:
            try:
                with open(NEW / "logs/gpu_sampler_error.log", "a") as f:
                    f.write(f"{now()} {type(e).__name__}: {e}\n")
            except Exception:
                pass
        if STOP.exists():
            break
        time.sleep(60)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
