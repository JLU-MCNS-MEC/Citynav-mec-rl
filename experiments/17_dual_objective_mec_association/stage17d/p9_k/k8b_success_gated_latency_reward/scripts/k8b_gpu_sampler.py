#!/usr/bin/env python3
"""Read-only nvidia-smi sampler for K8-B GPU resource report."""
import csv, fcntl, subprocess, time
from pathlib import Path
from datetime import datetime
LOGD = Path("/data/citynav_mec/logs/p9_k8b"); LOGD.mkdir(parents=True, exist_ok=True)
OUT = LOGD / "gpu_history.csv"; LOCK = LOGD / "gpu_sampler.lock"
lockf = open(LOCK, "w")
try: fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    raise SystemExit("already running")
fields = ["timestamp", "gpu", "name", "mem_total_mib", "mem_used_mib", "mem_free_mib", "util_pct", "temp_c", "power_w"]
new = not OUT.exists()
while True:
    if (LOGD / "STOPGPU").exists(): break
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15).stdout.strip()
        rows = []
        for ln in o.splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) >= 8:
                rows.append({"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "gpu": p[0], "name": p[1],
                             "mem_total_mib": p[2], "mem_used_mib": p[3], "mem_free_mib": p[4],
                             "util_pct": p[5], "temp_c": p[6], "power_w": p[7]})
        with open(OUT, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            if new: w.writeheader(); new = False
            w.writerows(rows)
    except Exception:
        pass
    time.sleep(45)
