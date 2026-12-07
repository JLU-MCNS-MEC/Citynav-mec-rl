#!/usr/bin/env python3
"""30-minute server + training health report for Stage 14.

Writes /data/citynav_mec/logs/health/health_YYYYMMDD_HHMMSS.md and latest.md.
Read-only: never starts, stops or restarts a job.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path("/home/zhangty/workspaces/Citynav-mec-rl")
HERE = REPO / "experiments/14_mec_expert_retraining/retrain_2026_12"
SCHEDULE = json.loads((HERE / "configs/schedule.json").read_text(encoding="utf-8"))
OUT = Path("/data/citynav_mec/logs/health")
STATE = Path("/data/citynav_mec/runs/stage14/scheduler_state.json")
LOG_DIR = Path("/data/citynav_mec/logs/stage14")


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sh(cmd: list[str], timeout: int = 15) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return (r.stdout + r.stderr).strip()
    except Exception as exc:
        return f"(error: {exc})"


def load_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def hist_last(model: dict):
    path = Path(model["run_dir"]) / "training_history.jsonl"
    last = None
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                last = json.loads(line)
            except Exception:
                pass
    return last


def ckpt_info(model: dict) -> str:
    best = Path(model["best_ckpt"])
    if best.exists():
        st = best.stat()
        return (f"{best.name} {st.st_size / 1e9:.2f} GB "
                f"mtime={datetime.fromtimestamp(st.st_mtime).astimezone().isoformat(timespec='seconds')}")
    last = Path(model["last_ckpt"])
    if last.exists():
        st = last.stat()
        return (f"last.pt {st.st_size / 1e9:.2f} GB "
                f"mtime={datetime.fromtimestamp(st.st_mtime).astimezone().isoformat(timespec='seconds')}")
    return "no checkpoint"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    state = load_json(STATE, {"models": {}})
    last_epoch = {}
    for key, model in SCHEDULE["models"].items():
        last_epoch[key] = hist_last(model)

    gpu = sh(["nvidia-smi", "--query-gpu=index,name,temperature.gpu,utilization.gpu,"
              "memory.used,memory.total,power.draw,power.limit",
              "--format=csv,noheader"])
    load = os.getloadavg() if hasattr(os, "getloadavg") else (None, None, None)
    mem = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            if k in ("MemTotal", "MemAvailable"):
                mem[k] = int(v.strip().split()[0]) / 1024 / 1024
    except Exception:
        pass
    du_data = shutil.disk_usage("/data")
    du_home = shutil.disk_usage("/home/zhangty")
    nas = shutil.disk_usage("/mnt/mcns-nas") if Path("/mnt/mcns-nas").exists() else None
    tmux = sh(["tmux", "ls"])
    procs = sh(["pgrep", "-u", "zhangty", "-af",
                "train_small_r3|train_expert.py|train_stable.py|eval_val_seen|eval_small_r3"])
    eta = ""
    eta_path = LOG_DIR / "ETA.md"
    if eta_path.exists():
        eta = eta_path.read_text(encoding="utf-8")

    lines = [
        "# CityNav Stage 14 health report",
        "",
        f"- time: {now()}",
        f"- stage: Stage 14 five-expert retraining"
        f"{' (training)' if procs and 'no such' not in procs else ' (preparation/offline)'}",
        "",
        "## GPU",
        "```",
        gpu or "(nvidia-smi unavailable)",
        "```",
        "",
        "## CPU / RAM",
        f"- loadavg 1/5/15: {load[0]:.2f} / {load[1]:.2f} / {load[2]:.2f}"
        if load[0] is not None else "- loadavg: N/A",
        f"- RAM: {mem.get('MemAvailable', 0):.1f} / {mem.get('MemTotal', 0):.1f} GiB available",
        "",
        "## Storage",
        f"- /data: {du_data.free / 1e12:.2f} TB free / {du_data.total / 1e12:.2f} TB",
        f"- /home: {du_home.free / 1e12:.2f} TB free / {du_home.total / 1e12:.2f} TB",
        f"- NAS /mnt/mcns-nas: "
        + (f"{nas.free / 1e12:.2f} TB free / {nas.total / 1e12:.2f} TB" if nas else "NOT MOUNTED"),
        "",
        "## tmux",
        "```",
        tmux or "(no server)",
        "```",
        "",
        "## Training / evaluation processes",
        "```",
        procs or "(none)",
        "```",
        "",
        "## Model progress",
        "",
        "| model | status | epoch | dev F1 (last) | best checkpoint |",
        "|---|---|---:|---:|---|",
    ]
    for key, model in SCHEDULE["models"].items():
        st = state.get("models", {}).get(key, {})
        r = last_epoch.get(key)
        f1 = (r or {}).get("dev", {}).get("macro_f1")
        lines.append(f"| {model['display']} | {st.get('status', 'pending')} | "
                     f"{(r or {}).get('epoch', 'N/A')} | "
                     f"{f'{f1:.4f}' if f1 is not None else 'N/A'} | {ckpt_info(model)} |")
    lines += ["", "## ETA", eta or "(ETA.md not generated yet)", ""]

    text = "\n".join(lines) + "\n"
    (OUT / f"health_{stamp}.md").write_text(text, encoding="utf-8")
    (OUT / "latest.md").write_text(text, encoding="utf-8")
    with (OUT / "health.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": now(), "gpu": gpu, "load": load,
                            "mem": mem, "data_free_tb": du_data.free / 1e12,
                            "nas_mounted": nas is not None,
                            "processes": procs}) + "\n")
    print(f"[{now()}] health report written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
