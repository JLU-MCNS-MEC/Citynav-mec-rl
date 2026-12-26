#!/usr/bin/env python3
"""Shared utilities for K11-A-PPO-Gradient-Diagnostic (independent experiment)."""
from __future__ import annotations

import csv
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
RUN_DIR = SERVER_ROOT / "runs" / "K11-A-PPO-Gradient-Diagnostic"
GRAD_DIR = SERVER_ROOT / "gradient_logs"
SERVER_LOG = SERVER_ROOT / "logs"
OPS = SERVER_ROOT / "ops"
SMOKE_ROOT = SERVER_ROOT / "smoke"
LOGS = ROOT / "logs"
AUDIT = ROOT / "audit"
DATA = ROOT / "data"
PLOTS = ROOT / "plots"
REPORTS = ROOT / "reports"
MONITOR = ROOT / "monitor"
FINAL = ROOT / "final_status"
TESTS = ROOT / "tests"
PY = "/home/zhangty/envs/citynav-mec/bin/python"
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


def append_jsonl(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, default=str) + "\n")


def read_jsonl(path, limit=None):
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for i, ln in enumerate(f):
                ln = ln.strip()
                if ln:
                    out.append(json.loads(ln))
                if limit is not None and len(out) >= limit:
                    break
    except FileNotFoundError:
        pass
    return out


def count_lines(path):
    try:
        with open(path, encoding="utf-8") as f:
            return sum(1 for ln in f if ln.strip())
    except FileNotFoundError:
        return 0


def tail_lines(path, n=5, chunk=1024 * 256):
    p = Path(path)
    if not p.exists():
        return []
    size = p.stat().st_size
    with open(p, "rb") as f:
        f.seek(max(0, size - chunk))
        data = f.read()
    return data.decode("utf-8", "replace").splitlines()[-n:]


def proc_cmdline(pid):
    try:
        return Path(f"/proc/{int(pid)}/cmdline").read_bytes().decode("utf-8", "replace").replace("\x00", " ").strip()
    except Exception:
        return ""


def pid_alive(pid, marker=None):
    try:
        pid = int(pid)
        p = Path(f"/proc/{pid}")
        if not p.exists() or p.stat().st_uid != os.getuid():
            return False
        raw = proc_cmdline(pid)
        return True if marker is None else marker in raw
    except Exception:
        return False


def own_processes(marker="gd_train.py"):
    out = []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            if p.stat().st_uid != os.getuid():
                continue
            raw = proc_cmdline(int(p.name))
            if ("k11a_ppo_gradient_diagnostic" in raw) and (marker in raw):
                out.append({"pid": int(p.name), "cmd": raw[:400]})
        except Exception:
            pass
    return out


def gpu_snapshot():
    out = {"time": now_bjt(), "gpus": [], "apps": [], "error": None}
    try:
        q = subprocess.run([
            "nvidia-smi",
            "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,memory.free,temperature.gpu",
            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
        for ln in q.stdout.splitlines():
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) >= 7:
                out["gpus"].append({"index": int(parts[0]), "name": parts[1], "util_pct": float(parts[2]),
                                    "mem_used_mib": float(parts[3]), "mem_total_mib": float(parts[4]),
                                    "mem_free_mib": float(parts[5]), "temp_c": float(parts[6])})
        a = subprocess.run([
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
        # map uuid to index
        q2 = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, timeout=20)
        uuid_idx = {}
        for ln in q2.stdout.splitlines():
            pp = [x.strip() for x in ln.split(",")]
            if len(pp) >= 2:
                uuid_idx[pp[1]] = int(pp[0])
        for ln in a.stdout.splitlines():
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) >= 4:
                try:
                    pid = int(float(parts[1]))
                except Exception:
                    continue
                out["apps"].append({"gpu_index": uuid_idx.get(parts[0]), "pid": pid,
                                    "process_name": parts[2], "used_memory_mib": float(parts[3]),
                                    "cmdline": proc_cmdline(pid)[:300]})
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def ensure_dirs():
    for d in (SERVER_ROOT, RUN_DIR, GRAD_DIR, SERVER_LOG, OPS, SMOKE_ROOT, LOGS, AUDIT, DATA,
              PLOTS, PLOTS / "source", REPORTS, MONITOR, FINAL, TESTS, ROOT / "counterfactual",
              ROOT / "training", ROOT / "gradient_logs"):
        d.mkdir(parents=True, exist_ok=True)
