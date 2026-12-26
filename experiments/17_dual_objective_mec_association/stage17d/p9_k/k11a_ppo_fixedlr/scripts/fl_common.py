#!/usr/bin/env python3
"""Shared constants/utilities for K11-A-PPO-FixedLR (independent experiment)."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

os.environ.setdefault("CITYNAV_DATA", "/data/citynav_mec/datasets/citynav_data")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parents[4]
CONFIG_PATH = ROOT / "configs" / "config.json"
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
SERVER_ROOT = Path(CONFIG["server_run_root"])
SERVER_LOG = Path(CONFIG["server_log_root"])
RUNS_ROOT = SERVER_ROOT / "runs"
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
TASKS = CONFIG["tasks"]
TASK_BY_TAG = {t["tag"]: t for t in TASKS}
TASK_BY_ID = {t["id"]: t for t in TASKS}
HIST = CONFIG["historical"]
GD_SCRIPTS = Path(HIST["gradient_diagnostic_dir"]) / "scripts"
BJ = timezone(timedelta(hours=8))

for _p in [
    str(HERE),
    str(GD_SCRIPTS),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/scripts"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/scripts"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/scripts"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9/scripts"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p7"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p6"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17c"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d"),
]:
    if _p not in sys.path:
        sys.path.insert(0, _p)


def now_bjt() -> str:
    return datetime.now(BJ).strftime("%Y-%m-%d %H:%M:%S")


def now_bjt_compact() -> str:
    return datetime.now(BJ).strftime("%Y%m%d_%H%M%S")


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


def read_jsonl(path, limit=None):
    out = []
    p = Path(path)
    if not p.exists():
        return out
    with open(p, encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                out.append(json.loads(ln))
            if limit is not None and len(out) >= limit:
                break
    return out


def count_lines(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return sum(1 for ln in f if ln.strip())
    except Exception:
        return 0


def tail_lines(path, n=8, chunk=1024 * 256):
    p = Path(path)
    if not p.exists():
        return []
    size = p.stat().st_size
    with open(p, "rb") as f:
        f.seek(max(0, size - chunk))
        data = f.read()
    return data.decode("utf-8", "replace").splitlines()[-n:]


def append_text(path, text):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(text)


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


def own_training_processes():
    out = []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            if p.stat().st_uid != os.getuid():
                continue
            raw = proc_cmdline(int(p.name))
            if "fl_train.py" in raw and str(ROOT) in raw:
                out.append({"pid": int(p.name), "cmd": raw[:800]})
        except Exception:
            pass
    return out


def own_ops_processes(markers=("fl_ops.py", "fl_watchdog.py", "fl_autopilot.py", "fl_state.py")):
    out = []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            if p.stat().st_uid != os.getuid():
                continue
            raw = proc_cmdline(int(p.name))
            if any(m in raw for m in markers) and str(ROOT) in raw:
                out.append({"pid": int(p.name), "cmd": raw[:500]})
        except Exception:
            pass
    return out


def gpu_snapshot():
    out = {"time": now_bjt(), "gpus": [], "apps": [], "error": None}
    try:
        q = subprocess.run(["nvidia-smi",
                            "--query-gpu=index,name,uuid,utilization.gpu,memory.used,memory.total,memory.free,temperature.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
        for ln in q.stdout.splitlines():
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) >= 8:
                out["gpus"].append({
                    "index": int(parts[0]), "name": parts[1], "uuid": parts[2],
                    "utilization_gpu_pct": float(parts[3]) if parts[3] not in ("", "[N/A]") else None,
                    "memory_used_mib": float(parts[4]) if parts[4] not in ("", "[N/A]") else None,
                    "memory_total_mib": float(parts[5]) if parts[5] not in ("", "[N/A]") else None,
                    "memory_free_mib": float(parts[6]) if parts[6] not in ("", "[N/A]") else None,
                    "temperature_c": float(parts[7]) if parts[7] not in ("", "[N/A]") else None})
        q2 = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory,gpu_uuid",
                             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
        for ln in q2.stdout.splitlines():
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) >= 3:
                pid = int(parts[0]) if parts[0].isdigit() else None
                cmd = proc_cmdline(pid) if pid else ""
                out["apps"].append({"pid": pid, "process_name": parts[1],
                                    "used_memory_mib": float(parts[2]) if parts[2] not in ("", "[N/A]") else None,
                                    "gpu_uuid": parts[3] if len(parts) > 3 else "",
                                    "cmdline": cmd[:300], "owner_uid": proc_uid(pid) if pid else None})
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def disk_status(paths=("/data", "/home/zhangty")):
    out = {}
    for p in paths:
        try:
            st = os.statvfs(p)
            total = st.f_blocks * st.f_frsize
            free = st.f_bavail * st.f_frsize
            out[p] = {"total_gb": round(total / 1e9, 2), "free_gb": round(free / 1e9, 2),
                      "used_pct": round((1 - free / total) * 100, 2) if total else None}
        except Exception as e:
            out[p] = {"error": str(e)}
    return out


def ensure_dirs():
    for d in (SERVER_ROOT, SERVER_LOG, RUNS_ROOT, OPS, DATA, PLOTS, PLOTS / "source", REPORTS,
              AUDIT, TESTS, FINAL, MONITOR, ROOT / "logs", ROOT / "ops"):
        d.mkdir(parents=True, exist_ok=True)
    for t in TASKS:
        Path(t["run_dir"]).mkdir(parents=True, exist_ok=True)


def num_or_none(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None
