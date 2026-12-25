#!/usr/bin/env python3
"""Shared paths/utilities for K11-A-FixedLR experiment (independent of PPO)."""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parents[4]
CONFIG_PATH = ROOT / "configs" / "config.json"
CONFIG = json.loads(CONFIG_PATH.read_text())
SERVER_ROOT = Path(CONFIG["server_run_root"])
SERVER_LOG = Path(CONFIG["server_log_root"])
RUNS = {v: SERVER_ROOT / "runs" / v for v in CONFIG["algorithms"]}
SMOKE = SERVER_ROOT / "smoke"
OPS = SERVER_ROOT / "ops"
LOGS = SERVER_LOG
REPORTS = ROOT / "reports"
DATA = ROOT / "data"
PLOTS = ROOT / "plots"
TESTS = ROOT / "tests"
PY = "/home/zhangty/envs/citynav-mec/bin/python"
EXP = CONFIG["experiment_name"]
ALGOS = CONFIG["algorithms"]
LABEL = CONFIG["algorithm_labels"]
BJ = timezone(timedelta(hours=8))


def now_bjt() -> str:
    return datetime.now(BJ).strftime("%Y-%m-%d %H:%M:%S")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def write_json_atomic(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def write_text_atomic(path, text):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return default


def tail_lines(path, n=100, chunk=1024 * 1024 * 2):
    p = Path(path)
    if not p.exists():
        return []
    size = p.stat().st_size
    with open(p, "rb") as f:
        f.seek(max(0, size - chunk))
        data = f.read()
    return data.decode("utf-8", "replace").splitlines()[-n:]


def count_lines(path):
    try:
        with open(path, encoding="utf-8") as f:
            return sum(1 for ln in f if ln.strip())
    except Exception:
        return 0


def ensure_dirs():
    for d in (SERVER_ROOT, SERVER_LOG, OPS, SMOKE, ROOT / "reports", ROOT / "data", ROOT / "plots",
              ROOT / "logs", ROOT / "monitor", ROOT / "final_status",
              ROOT / "ddpg", ROOT / "td3", ROOT / "sac"):
        d.mkdir(parents=True, exist_ok=True)
    for v in ALGOS:
        (SERVER_ROOT / "runs" / v).mkdir(parents=True, exist_ok=True)
        LOGS.mkdir(parents=True, exist_ok=True)


def gpu_snapshot():
    out = {"time": now_bjt(), "gpus": [], "apps": [], "error": None}
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,name,uuid,utilization.gpu,memory.used,memory.total,memory.free,temperature.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15)
        uuid_to_idx = {}
        for ln in q.stdout.splitlines():
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) >= 8:
                g = {"index": int(parts[0]), "name": parts[1], "uuid": parts[2],
                     "util_pct": float(parts[3]), "mem_used_mib": float(parts[4]),
                     "mem_total_mib": float(parts[5]), "mem_free_mib": float(parts[6]),
                     "temp_c": float(parts[7])}
                out["gpus"].append(g); uuid_to_idx[parts[2]] = g["index"]
        a = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15)
        for ln in a.stdout.splitlines():
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) >= 4:
                pid = int(float(parts[1]))
                out["apps"].append({"gpu_index": uuid_to_idx.get(parts[0]), "pid": pid,
                                    "process_name": parts[2], "used_memory_mib": float(parts[3]),
                                    "cmdline": proc_cmdline(pid)})
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def proc_cmdline(pid):
    try:
        raw = Path(f"/proc/{int(pid)}/cmdline").read_bytes().decode("utf-8", "replace")
        return raw.replace("\x00", " ").strip()[:500]
    except Exception:
        return ""


def proc_uid(pid):
    try:
        return os.stat(f"/proc/{int(pid)}").st_uid
    except Exception:
        return None


def pid_alive(pid, marker=None):
    if not pid:
        return False
    try:
        p = Path(f"/proc/{int(pid)}")
        if not p.exists() or os.stat(p).st_uid != os.getuid():
            return False
        raw = proc_cmdline(pid)
        if marker and marker not in raw:
            return False
        return True
    except Exception:
        return False


def is_ppo_process(cmd):
    return "imp_train.py" in cmd or "imp_dev300_screen.py" in cmd or "imp_eval_worker.py" in cmd


def is_fixedlr_process(cmd):
    return ("fixed_lr_train.py" in cmd or "fixedlr_ops.py" in cmd or "fixedlr_watchdog.py" in cmd)


def own_proc_scan():
    out = []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            if p.stat().st_uid != os.getuid():
                continue
            raw = proc_cmdline(p.name)
            if not raw or p.name == str(os.getpid()):
                continue
            if raw.lstrip().startswith("/bin/bash") or "shell-snapshots" in raw:
                continue
            if "fixed_lr_train.py" in raw or "fixedlr_ops.py" in raw or "fixedlr_watchdog.py" in raw:
                out.append({"pid": int(p.name), "cmd": raw})
        except Exception:
            continue
    return out


def expected_config_spec():
    return CONFIG["fixed_lr"]


def classify_apps(snap):
    """Return per-GPU own PPO memory, fixedlr memory, other-user memory, and free."""
    info = {}
    for g in snap.get("gpus", []):
        info[int(g["index"])] = {"gpu": g, "free_mib": float(g["mem_free_mib"]),
                                 "fixedlr_mib": 0.0, "ppo_mib": 0.0, "other_mib": 0.0,
                                 "fixedlr_pids": [], "ppo_pids": [], "other_pids": []}
    for a in snap.get("apps", []):
        gi = a.get("gpu_index")
        if gi is None or int(gi) not in info:
            continue
        d = info[int(gi)]
        cmd = a.get("cmdline", "")
        uid = proc_uid(a["pid"])
        if uid == os.getuid() and "fixed_lr_train.py" in cmd:
            d["fixedlr_mib"] += a["used_memory_mib"]; d["fixedlr_pids"].append(a["pid"])
        elif uid == os.getuid() and is_ppo_process(cmd):
            d["ppo_mib"] += a["used_memory_mib"]; d["ppo_pids"].append(a["pid"])
        else:
            d["other_mib"] += a["used_memory_mib"]; d["other_pids"].append(a["pid"])
    return info


def training_time_estimate_minutes(algo):
    # Will be updated from smoke/real speed; conservative initial placeholders only used in logs.
    return {"ddpg": 180.0, "td3": 180.0, "sac": 180.0}.get(algo, 180.0)


if __name__ == "__main__":
    ensure_dirs()
    print(json.dumps({"root": str(ROOT), "repo": str(REPO), "server_root": str(SERVER_ROOT)}, ensure_ascii=False))
