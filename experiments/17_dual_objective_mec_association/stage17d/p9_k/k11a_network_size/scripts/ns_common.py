#!/usr/bin/env python3
"""Shared utilities for K11-A-NetSize (independent of all PPO closed-loop code)."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parents[4]
CONFIG_PATH = ROOT / "configs" / "config.json"
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
SERVER_ROOT = Path(CONFIG["server_run_root"])
SERVER_LOG = Path(CONFIG["server_log_root"])
RUNS_ROOT = SERVER_ROOT / "runs"
SMOKE_ROOT = SERVER_ROOT / "smoke"
OPS = SERVER_ROOT / "ops"
LOGS = SERVER_LOG
DATA = ROOT / "data"
PLOTS = ROOT / "plots"
REPORTS = ROOT / "reports"
AUDIT = ROOT / "audit"
TESTS = ROOT / "tests"
FINAL = ROOT / "final_status"
MONITOR = ROOT / "monitor"
PY = "/home/zhangty/envs/citynav-mec/bin/python"
EXP = CONFIG["experiment_name"]
ALGOS = CONFIG["algorithms"]
STRUCTURES = CONFIG["structures"]
TASKS = CONFIG["new_tasks"]
TASK_BY_ID = {t["id"]: t for t in TASKS}
TASK_BY_NAME = {t["task_name"]: t for t in TASKS}
BJ = timezone(timedelta(hours=8))


def now_bjt() -> str:
    return datetime.now(BJ).strftime("%Y-%m-%d %H:%M:%S")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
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


def write_csv(path, rows, fieldnames=None):
    import csv
    rows = list(rows)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(tmp, p)


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return default


def read_jsonl(path, start_line=0, limit=None):
    out = []
    with open(path, encoding="utf-8") as f:
        for i, ln in enumerate(f):
            if i < start_line:
                continue
            ln = ln.strip()
            if ln:
                out.append(json.loads(ln))
            if limit is not None and len(out) >= limit:
                break
    return out


def tail_lines(path, n=100, chunk=1024 * 1024 * 4):
    p = Path(path)
    if not p.exists():
        return []
    size = p.stat().st_size
    with open(p, "rb") as f:
        f.seek(max(0, size - chunk))
        data = f.read()
    return data.decode("utf-8", "replace").splitlines()[-n:]


def count_nonempty_lines(path):
    try:
        with open(path, encoding="utf-8") as f:
            return sum(1 for ln in f if ln.strip())
    except Exception:
        return 0


def ensure_dirs():
    for d in (SERVER_ROOT, SERVER_LOG, RUNS_ROOT, SMOKE_ROOT, OPS, DATA, PLOTS, REPORTS,
              AUDIT, TESTS, FINAL, MONITOR, ROOT / "logs"):
        d.mkdir(parents=True, exist_ok=True)
    for t in TASKS:
        Path(t["run_dir"]).mkdir(parents=True, exist_ok=True)


def proc_cmdline(pid):
    try:
        raw = Path(f"/proc/{int(pid)}/cmdline").read_bytes().decode("utf-8", "replace")
        return raw.replace("\x00", " ").strip()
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
        pid = int(pid)
        p = Path(f"/proc/{pid}")
        if not p.exists() or p.stat().st_uid != os.getuid():
            return False
        raw = proc_cmdline(pid)
        return True if marker is None else (marker in raw)
    except Exception:
        return False


def own_running_training():
    out = []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            if p.stat().st_uid != os.getuid():
                continue
            raw = proc_cmdline(int(p.name))
            if ("netsize_train.py" in raw) and (str(ROOT) in raw or str(SERVER_ROOT) in raw):
                out.append({"pid": int(p.name), "cmd": raw})
        except Exception:
            pass
    return out


def ppo_eval_processes():
    """Only inspect (never touch) PPO closed-loop eval processes for priority reserve."""
    out = []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            if p.stat().st_uid != os.getuid():
                continue
            raw = proc_cmdline(int(p.name))
            if ("k11a_ppo_abc_closed_loop" in raw) and (
                    "abc_dev300_screen.py" in raw or "abc_eval_worker.py" in raw):
                out.append({"pid": int(p.name), "cmd": raw[:500]})
        except Exception:
            pass
    return out


def gpu_snapshot():
    out = {"time": now_bjt(), "gpus": [], "apps": [], "error": None}
    try:
        q = subprocess.run([
            "nvidia-smi",
            "--query-gpu=index,name,uuid,utilization.gpu,memory.used,memory.total,memory.free,temperature.gpu",
            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
        uuid_to_idx = {}
        for ln in q.stdout.splitlines():
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) >= 8:
                g = {"index": int(parts[0]), "name": parts[1], "uuid": parts[2],
                     "util_pct": float(parts[3]), "mem_used_mib": float(parts[4]),
                     "mem_total_mib": float(parts[5]), "mem_free_mib": float(parts[6]),
                     "temp_c": float(parts[7])}
                out["gpus"].append(g)
                uuid_to_idx[parts[2]] = g["index"]
        a = subprocess.run([
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
        for ln in a.stdout.splitlines():
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) >= 4:
                try:
                    pid = int(float(parts[1]))
                except Exception:
                    continue
                gi = uuid_to_idx.get(parts[0])
                out["apps"].append({
                    "gpu_index": gi, "pid": pid, "process_name": parts[2],
                    "used_memory_mib": float(parts[3]), "uid": proc_uid(pid),
                    "cmdline": proc_cmdline(pid)[:500],
                })
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def gpu_name(index):
    snap = gpu_snapshot()
    for g in snap.get("gpus", []):
        if int(g["index"]) == int(index):
            return g["name"]
    return None
