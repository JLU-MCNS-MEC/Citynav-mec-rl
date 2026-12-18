#!/usr/bin/env python3
"""Read-only K9-C GPU sampler; writes CSV every 45s; exits on STOPGPU/FINAL marker."""
from __future__ import annotations
import csv, subprocess, time
from datetime import datetime
from pathlib import Path
LOGD = Path("/data/citynav_mec/logs/p9_k9c"); LOGD.mkdir(parents=True, exist_ok=True)
OUT = LOGD / "gpu_history.csv"; STOP = LOGD / "STOPGPU"
def main():
    if not OUT.exists():
        with open(OUT, "w", newline="") as fh:
            csv.writer(fh).writerow(["time", "gpu", "name", "total_mib", "used_mib", "free_mib", "util_gpu", "temp_c", "power_w"])
    while True:
        if STOP.exists() or (LOGD / "FINAL_K9C_PUBLISHED").exists(): return 0
        try:
            o = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw",
                                "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15).stdout
            with open(OUT, "a", newline="") as fh:
                w = csv.writer(fh)
                for ln in o.splitlines():
                    if ln.strip(): w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S")] + [x.strip() for x in ln.split(",")])
        except Exception as e:
            try:
                with open(LOGD / "gpu_sampler_errors.log", "a") as fh: fh.write(f"{datetime.now()}: {e}\n")
            except Exception: pass
        time.sleep(45)
if __name__ == "__main__":
    raise SystemExit(main())
