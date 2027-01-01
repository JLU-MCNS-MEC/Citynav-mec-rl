#!/usr/bin/env python3
"""Shared utilities for K12-Joint-DDPG-Hyperparam (2x2 Batch Size x Fixed LR on original DDPG-2x256)."""
from __future__ import annotations
import csv, gzip, hashlib, json, math, os, subprocess, sys, time
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parents[4]
CONFIG = json.loads((ROOT / "configs" / "config.json").read_text(encoding="utf-8"))
EXP = CONFIG["experiment_name"]
REPO_PY = "/home/zhangty/envs/citynav-mec/bin/python"
SERVER_ROOT = Path(CONFIG["server_run_root"])
SERVER_LOG = Path(CONFIG["server_log_root"])
OPS = SERVER_ROOT / "ops"
SMOKE = ROOT / "smoke"
DATA = ROOT / "data"; AUDIT = ROOT / "audit"; REPORTS = ROOT / "reports"; PLOTS = ROOT / "plots"; SRC = PLOTS / "source"
TRAINING = ROOT / "training"; FINAL = ROOT / "final_status"; LOGS = ROOT / "logs"
GROUPS = ["h1", "h2", "h3"]
ALL_GROUPS = ["h0", "h1", "h2", "h3"]
LABELS = {"h0": "H0 B64-LR5e-5", "h1": "H1 B128-LR5e-5", "h2": "H2 B64-LR1e-4", "h3": "H3 B128-LR1e-4"}
SHORT = {"h0": "H0", "h1": "H1", "h2": "H2", "h3": "H3"}
COLORS = {"h0": "#1F4E79", "h1": "#2E7D32", "h2": "#C62828", "h3": "#6A3D9A"}  # H0 deep blue, H1 green, H2 red, H3 purple
EPS = [int(x) for x in CONFIG["scope"]["checkpoints"]]
BJ = timezone(timedelta(hours=8))


def now_bjt(): return datetime.now(BJ).strftime("%Y-%m-%d %H:%M:%S")


def ensure_dirs():
    for p in [DATA, AUDIT, REPORTS, PLOTS, SRC, TRAINING, FINAL, LOGS, SERVER_ROOT, SERVER_LOG, OPS, SMOKE]:
        p.mkdir(parents=True, exist_ok=True)


def sha256_file(path):
    p = Path(path)
    if not p.exists() or not p.is_file(): return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def write_json_atomic(path, obj):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def write_text_atomic(path, text):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8"); os.replace(tmp, p)


def read_json(path, default=None):
    try: return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception: return default


def write_csv(path, rows, fieldnames=None, gzip_out=False):
    rows = list(rows); p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None: fieldnames = list(rows[0].keys()) if rows else []
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    if gzip_out or str(p).endswith(".gz"):
        with gzip.open(tmp, "wt", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore"); w.writeheader()
            for r in rows: w.writerow(r)
    else:
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore"); w.writeheader()
            for r in rows: w.writerow(r)
    os.replace(tmp, p)


def count_lines(path):
    try: return sum(1 for ln in open(path, encoding="utf-8", errors="replace") if ln.strip())
    except Exception: return 0


def tail_jsonl(path, n=500, max_bytes=8_000_000):
    p = Path(path)
    if not p.exists(): return []
    try:
        sz = p.stat().st_size
        with open(p, "rb") as f:
            f.seek(max(0, sz - max_bytes)); data = f.read().decode("utf-8", "replace").splitlines()
        out = []
        for ln in data[-max(n * 2, n):]:
            ln = ln.strip()
            if not ln: continue
            try: out.append(json.loads(ln))
            except Exception: continue
        return out[-n:]
    except Exception: return []


def load_history(path):
    rows = []
    p = Path(path)
    if not p.exists(): return rows
    with open(p, encoding="utf-8", errors="replace") as f:
        for ln in f:
            ln = ln.strip()
            if not ln: continue
            try: rows.append(json.loads(ln))
            except Exception: continue
    rows.sort(key=lambda r: int(r.get("episode", 0)))
    return rows


def group_cfg(g): return CONFIG["algorithms"][g]


def run_dir(g):
    if g == "h0": return Path(CONFIG["h0_reference"]["run_dir"])
    return Path(group_cfg(g)["run_dir"])


def history_path(g):
    if g == "h0": return Path(CONFIG["h0_reference"]["history"])
    return run_dir(g) / "history.jsonl"


def pid_alive(pid):
    try:
        if pid is None or int(pid) <= 0: return False
        sp = Path(f"/proc/{int(pid)}/stat")
        if not sp.exists(): return False
        if sp.stat().st_uid != os.getuid(): return False
        st = sp.read_text().split(")", 1)[1].strip().split()[0]
        return st not in ("Z", "X")
    except Exception: return False


def get_gpu_snapshot():
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,memory.free,temperature.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
        g = []
        for ln in q.splitlines():
            if not ln.strip(): continue
            p = [x.strip() for x in ln.split(",")]
            g.append({"index": int(p[0]), "name": p[1], "utilization_pct": float(p[2]), "memory_used_mib": float(p[3]),
                      "memory_total_mib": float(p[4]), "memory_free_mib": float(p[5]), "temperature_c": float(p[6])})
        return g
    except Exception: return []


def append_recovery(text):
    try:
        with open(ROOT / "RECOVERY_LOG.md", "a", encoding="utf-8") as f: f.write("\n" + text.rstrip() + "\n")
    except Exception: pass


def load_csv(path):
    try:
        with open(path, newline="", encoding="utf-8") as f: return list(csv.DictReader(f))
    except Exception: return []
