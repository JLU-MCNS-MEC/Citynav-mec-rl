#!/usr/bin/env python3
"""Shared constants/utilities for K11-A-DDQN-DDPG-B64-LR5e5 (independent experiment)."""
from __future__ import annotations

import csv
import gzip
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
CONFIG_PATH = ROOT / "configs" / "compare_config.json"
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
SERVER_ROOT = Path(CONFIG["server_run_root"])
SERVER_LOG = Path(CONFIG["server_log_root"])
RUNS_ROOT = SERVER_ROOT / "runs"
DEV300_ROOT = SERVER_ROOT / "dev300"
VAL_SEEN_ROOT = SERVER_ROOT / "val_seen"
OPS = SERVER_ROOT / "ops"
LOGS = SERVER_LOG
DATA = ROOT / "data"
TRAINING = ROOT / "training"
DEV300 = ROOT / "dev300"
VAL_SEEN = ROOT / "val_seen"
PLOTS = ROOT / "plots"
SRC = PLOTS / "source"
REPORTS = ROOT / "reports"
AUDIT = ROOT / "audit"
MONITOR = ROOT / "monitor"
FINAL = ROOT / "final_status"
PY = "/home/zhangty/envs/citynav-mec/bin/python"
EXP = CONFIG["experiment_name"]
ALGOS = ["ddqn", "ddpg"]
LABEL = {"ddqn": "DDQN", "ddpg": "DDPG", "td3": "TD3", "sac": "SAC"}
ALGO_ORDER = ["ddqn", "ddpg"]
TASKS = CONFIG["tasks"]
TASK_BY_ID = {t["id"]: t for t in TASKS}
TASK_BY_ALGO = {t["algorithm"]: t for t in TASKS}
TASK_BY_LABEL = {t["label"]: t for t in TASKS}
CANDIDATE_EPISODES = []
REQUIRED_HISTORY_FIELDS = [
    "episode", "task_id", "task_order", "global_step", "success", "episode_reward",
    "avg_single_step_latency_ms", "cumulative_latency_ms", "valid_mec_service_count",
    "navigation_steps", "termination_reason", "no_feasible_mec_count", "selected_mec_counts",
    "expert_selection_counts", "learning_rate", "actor_lr", "critic_lr", "batch_size",
    "actual_batch_size", "configured_batch_size", "epsilon", "episode_time_sec", "gpu_index",
    "update_count", "updates", "critic_updates", "actor_updates", "target_updates"]
BJ = timezone(timedelta(hours=8))

for _p in [
    str(HERE),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/scripts"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11a_extension/scripts"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/scripts"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/scripts"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9/scripts"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p7"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p6"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17c"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d"),
    str(REPO / "experiments/17_dual_objective_mec_association/src"),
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
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def write_text_atomic(path, text):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)


def write_csv(path, rows, fieldnames=None, gzip_out=False):
    rows = list(rows)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    if gzip_out or str(p).endswith(".gz"):
        with gzip.open(tmp, "wt", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow(r)
    else:
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow(r)
    os.replace(tmp, p)


def write_jsonl_atomic(path, rows):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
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
    with open(p, encoding="utf-8", errors="replace") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                try:
                    out.append(json.loads(ln))
                except Exception:
                    continue
            if limit is not None and len(out) >= limit:
                break
    return out


def read_history(path, limit=None):
    p = Path(path)
    if not p.exists():
        return []
    op = gzip.open if str(p).endswith(".gz") else open
    out = []
    with op(p, "rt", encoding="utf-8", errors="replace") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                try:
                    out.append(json.loads(ln))
                except Exception:
                    continue
            if limit is not None and len(out) >= limit:
                break
    return out


def compress_history(src, dst):
    src = Path(src); dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + f".tmp.{os.getpid()}")
    with open(src, "rb") as fin, gzip.open(tmp, "wb") as fout:
        for b in iter(lambda: fin.read(1 << 20), b""):
            fout.write(b)
    os.replace(tmp, dst)


def count_lines(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return sum(1 for ln in f if ln.strip())
    except Exception:
        return 0


def tail_lines(path, n=20, chunk=1024 * 512):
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


def append_jsonl(path, row, fsync=True):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(row, ensure_ascii=False, default=str) + "\n"
    with open(p, "a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        if fsync:
            os.fsync(f.fileno())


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


def own_processes(markers=()):
    out = []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            if p.stat().st_uid != os.getuid():
                continue
            raw = proc_cmdline(int(p.name))
            if str(ROOT) in raw and (not markers or any(m in raw for m in markers)):
                out.append({"pid": int(p.name), "cmd": raw[:2000], "uid": os.getuid()})
        except Exception:
            pass
    return out


def own_training_processes():
    return [p for p in own_processes(("bb_train.py",)) if "--variant" in p["cmd"] or "--algorithm" in p["cmd"]]


def own_eval_processes():
    return []


def gpu_snapshot():
    out = {"time": now_bjt(), "epoch": time.time(), "gpus": [], "apps": [], "error": None}
    try:
        q = subprocess.run(["nvidia-smi",
                            "--query-gpu=index,name,uuid,utilization.gpu,memory.used,memory.total,memory.free,temperature.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
        for ln in q.stdout.splitlines():
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) >= 8:
                def fl(x):
                    try:
                        return float(x)
                    except Exception:
                        return None
                out["gpus"].append({
                    "index": int(parts[0]), "name": parts[1], "uuid": parts[2],
                    "util_pct": fl(parts[3]), "mem_used_mib": fl(parts[4]),
                    "mem_total_mib": fl(parts[5]), "mem_free_mib": fl(parts[6]),
                    "temp_c": fl(parts[7])})
        q2 = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory,gpu_uuid",
                             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
        uuid_to_idx = {g["uuid"]: g["index"] for g in out["gpus"]}
        for ln in q2.stdout.splitlines():
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) >= 3:
                pid = int(parts[0]) if parts[0].isdigit() else None
                cmd = proc_cmdline(pid) if pid else ""
                try:
                    used = float(parts[2])
                except Exception:
                    used = None
                out["apps"].append({"pid": pid, "process_name": parts[1], "used_memory_mib": used,
                                    "gpu_uuid": parts[3] if len(parts) > 3 else "",
                                    "gpu_index": uuid_to_idx.get(parts[3] if len(parts) > 3 else ""),
                                    "cmdline": cmd, "uid": proc_uid(pid) if pid else None})
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def ensure_dirs():
    for d in (ROOT, SERVER_ROOT, SERVER_LOG, RUNS_ROOT, OPS, LOGS, DATA, PLOTS, SRC,
              REPORTS, AUDIT, MONITOR, FINAL, ROOT / "logs", ROOT / "ddqn", ROOT / "ddpg"):
        d.mkdir(parents=True, exist_ok=True)
    for t in TASKS:
        Path(t["run_dir"]).mkdir(parents=True, exist_ok=True)


def fnum(x, default=None):
    try:
        if x is None or str(x).strip() in ("", "None", "nan", "NaN"):
            return default
        v = float(x)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def mean(vals):
    vals = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return sum(vals) / len(vals) if vals else None


def median(vals):
    vals = sorted(float(v) for v in vals if v is not None and math.isfinite(float(v)))
    if not vals:
        return None
    n = len(vals)
    return vals[n // 2] if n % 2 else 0.5 * (vals[n // 2 - 1] + vals[n // 2])
