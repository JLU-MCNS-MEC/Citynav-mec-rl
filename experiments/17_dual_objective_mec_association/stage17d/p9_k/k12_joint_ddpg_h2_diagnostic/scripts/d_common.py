#!/usr/bin/env python3
"""Shared utilities for K12-Joint-DDPG-H2-Diagnostic (strictly offline diagnostics; read-only historical data)."""
from __future__ import annotations
import csv, gzip, hashlib, json, math, os, subprocess, sys, time
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np

os.environ.setdefault("MEC_POSITIONS_FILE", "/home/zhangty/workspaces/Citynav-mec-rl/experiments/mec_deployment_feasibility/results/mec_positions_k10.json")
os.environ.setdefault("CITYNAV_DATA", "/data/citynav_mec/datasets/citynav_data")
os.environ.setdefault("CITYNAV_DATA_ROOT", "/data/datasets/CityNav/data")
os.environ.setdefault("CITYNAV_CITYNAV_SUBDIR", "citynav")
os.environ.setdefault("CITYNAV_PLY_ROOT", "/data/datasets/CityNav/sensaturban/ply")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parents[4]
CONFIG_PATH = ROOT / "configs" / "config.json"
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
SERVER_ROOT = Path(CONFIG["server_run_root"])
SERVER_LOG = Path(CONFIG["server_log_root"])
CACHE = SERVER_ROOT / "cache"
OPS = SERVER_ROOT / "ops"
DATA = ROOT / "data"; PLOTS = ROOT / "plots"; SRC = PLOTS / "source"
REPORTS = ROOT / "reports"; AUDIT = ROOT / "audit"; DOCS = ROOT / "docs"
FINAL = ROOT / "final_status"; STAGES = ROOT / "stages"; LOGS = ROOT / "logs"
DIAG = ROOT / "diagnostics"; CACHE_LOCAL = ROOT / "cache"
PY = "/home/zhangty/envs/citynav-mec/bin/python"
EXP = CONFIG["experiment_name"]
BJ = timezone(timedelta(hours=8))
MODELS = CONFIG["models"]
GROUPS = ["h2", "ddpg_c", "ddpg_d"]
LABELS = {"h2": "DDPG-H2", "ddpg_c": "DDPG-C", "ddpg_d": "DDPG-D"}
COLORS = {"h2": "#1F4E79", "ddpg_c": "#2E7D32", "ddpg_d": "#C62828"}
CHECKPOINTS = list(CONFIG["checkpoints"])
STAGES_DEF = CONFIG["windows"]["stages"]
LAST500 = tuple(CONFIG["windows"]["last500"]); LAST1000 = tuple(CONFIG["windows"]["last1000"])
STAT = CONFIG["statistics"]
TOL_MS = float(STAT["numerical_tol_ms"]); LAT_TIE_MS = float(STAT["latency_tie_tol_ms"]); Q_TIE = float(STAT["q_tie_tol"])

for _p in [str(HERE),
           str(REPO / "experiments/17_dual_objective_mec_association/src"),
           str(REPO / "experiments/17_dual_objective_mec_association/stage17c"),
           str(REPO / "experiments/17_dual_objective_mec_association/stage17d"),
           str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/scripts"),
           str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/scripts"),
           str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/scripts"),
           str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11a_extension/scripts"),
           str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam/scripts")]:
    if _p not in sys.path: sys.path.insert(0, _p)


def now_bjt(): return datetime.now(BJ).strftime("%Y-%m-%d %H:%M:%S")
def now_epoch(): return time.time()
def ensure_dirs():
    for d in (DATA, PLOTS, SRC, REPORTS, AUDIT, DOCS, FINAL, STAGES, LOGS, DIAG, CACHE_LOCAL, SERVER_ROOT, SERVER_LOG, CACHE, OPS, SERVER_ROOT / "runs", SERVER_ROOT / "state"):
        d.mkdir(parents=True, exist_ok=True)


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
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=_default) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def write_text_atomic(path, text):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8"); os.replace(tmp, p)


def _default(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, (np.bool_,)): return bool(o)
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, Path): return str(o)
    if isinstance(o, set): return sorted(o)
    return str(o)


def write_csv(path, rows, fieldnames=None, gzip_out=False):
    rows = list(rows); p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for r in rows:
            for k in r.keys():
                if k not in fieldnames: fieldnames.append(k)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    if gzip_out or str(p).endswith(".gz"):
        with gzip.open(tmp, "wt", encoding="utf-8", newline="") as f:
            if fieldnames:
                w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore"); w.writeheader()
                for r in rows: w.writerow(r)
    else:
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            if fieldnames:
                w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore"); w.writeheader()
                for r in rows: w.writerow(r)
    os.replace(tmp, p)


def read_json(path, default=None):
    try: return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception: return default


def read_jsonl(path, limit=None):
    out = []; p = Path(path)
    if not p.exists(): return out
    op = gzip.open if str(p).endswith(".gz") else open
    with op(p, "rt", encoding="utf-8", errors="replace") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                try: out.append(json.loads(ln))
                except Exception: continue
            if limit and len(out) >= limit: break
    return out


def load_csv(path):
    p = Path(path)
    if not p.exists(): return []
    op = gzip.open if str(p).endswith(".gz") else open
    with op(p, "rt", encoding="utf-8", errors="replace", newline="") as f:
        return list(csv.DictReader(f))


def tolerant_gzip_lines(path):
    try:
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
            for ln in f: yield ln
    except EOFError:
        return


def log_line(path, msg):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f: f.write(f"[{now_bjt()}] {msg}\n")


def append_recovery(msg):
    p = ROOT / "RECOVERY_LOG.md"
    if not p.exists(): p.write_text("# K12-Joint-DDPG-H2-Diagnostic Recovery Log\n\n", encoding="utf-8")
    with open(p, "a", encoding="utf-8") as f: f.write(f"## {now_bjt()} {msg}\n\n")


def fnum(x, default=None):
    try:
        if x is None or (isinstance(x, str) and x.strip() in ("", "None", "nan", "NaN")): return default
        v = float(x); return v if math.isfinite(v) else default
    except Exception: return default


def proc_cmdline(pid):
    try: return Path(f"/proc/{int(pid)}/cmdline").read_bytes().decode("utf-8", "replace").replace("\x00", " ").strip()
    except Exception: return ""


def pid_alive(pid, marker=None):
    if not pid: return False
    try:
        pid = int(pid); p = Path(f"/proc/{pid}")
        if not p.exists() or p.stat().st_uid != os.getuid(): return False
        st = Path(f"/proc/{pid}/stat").read_text().split()
        if len(st) > 2 and st[2] == "Z": return False
        raw = proc_cmdline(pid)
        return True if marker is None else (marker in raw)
    except Exception: return False


def gpu_snapshot():
    out = {"time": now_bjt(), "epoch": time.time(), "gpus": [], "apps": [], "error": None}
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,name,uuid,utilization.gpu,memory.used,memory.total,memory.free,temperature.gpu,power.draw", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
        for ln in q.stdout.splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) >= 9:
                def fl(x):
                    try: return float(x)
                    except Exception: return None
                out["gpus"].append({"index": int(p[0]), "name": p[1], "uuid": p[2], "util_pct": fl(p[3]), "mem_used_mib": fl(p[4]),
                                    "mem_total_mib": fl(p[5]), "mem_free_mib": fl(p[6]), "temp_c": fl(p[7]), "power_w": fl(p[8])})
        q2 = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory,gpu_uuid", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
        u2i = {g["uuid"]: g["index"] for g in out["gpus"]}
        for ln in q2.stdout.splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) >= 3:
                pid = int(p[0]) if p[0].isdigit() else None
                try: used = float(p[2])
                except Exception: used = None
                out["apps"].append({"pid": pid, "process_name": p[1], "used_memory_mib": used,
                                    "gpu_uuid": p[3] if len(p) > 3 else "", "gpu_index": u2i.get(p[3] if len(p) > 3 else ""),
                                    "cmdline": proc_cmdline(pid) if pid else "",
                                    "uid": (Path(f"/proc/{pid}").stat().st_uid if pid and Path(f"/proc/{pid}").exists() else None)})
    except Exception as e: out["error"] = f"{type(e).__name__}: {e}"
    return out


def sys_mem_info():
    try:
        d = {}
        for ln in Path("/proc/meminfo").read_text().splitlines():
            k, v = ln.split(":", 1); d[k] = int(v.strip().split()[0]) / 1024.0 / 1024.0  # GiB
        la = os.getloadavg()
        return {"mem_total_gib": d.get("MemTotal"), "mem_available_gib": d.get("MemAvailable"), "mem_free_gib": d.get("MemFree"),
                "loadavg_1_5_15": list(la), "cpu_count": os.cpu_count()}
    except Exception as e: return {"error": str(e)}


def load_mapping():
    p = Path(CONFIG["training_data"]["mapping_file"])
    with open(p, encoding="utf-8") as f: rows = list(csv.DictReader(f))
    return {int(r["episode"]): r for r in rows}, rows


def load_tasks():
    raw = json.loads(Path(CONFIG["training_data"]["tasks_file"]).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "tasks" in raw: return raw["tasks"]
    return raw


def history_path(g): return Path(MODELS[g]["run_dir"]) / "history.jsonl"
def steps_path(g): return Path(MODELS[g]["run_dir"]) / "steps.jsonl.gz"
def ckpt_path(g, ep): return Path(MODELS[g]["run_dir"]) / f"stage_{ep}.pt"
def last_pt(g): return Path(MODELS[g]["run_dir"]) / "last.pt"


def load_history(g):
    out = []
    with open(history_path(g), encoding="utf-8", errors="replace") as f:
        for ln in f:
            ln = ln.strip()
            if not ln: continue
            try: out.append(json.loads(ln))
            except Exception: continue
    return out


def bootstrap_ci(values, groups=None, n_boot=None, seed=None, stat=np.mean, alpha=None):
    """Task-clustered bootstrap CI. values array-like; groups task_id array-like or None."""
    vals = np.asarray(values, dtype=float)
    ok = np.isfinite(vals)
    vals = vals[ok]
    if len(vals) == 0: return {"n": 0, "mean": None, "ci_low": None, "ci_high": None}
    nb = int(n_boot or STAT["bootstrap_n"]); sd = int(seed if seed is not None else STAT["bootstrap_seed"])
    rng = np.random.default_rng(sd)
    point = float(stat(vals))
    if groups is not None:
        g = np.asarray(groups)[ok]
        uniq, inv = np.unique(g, return_inverse=True)
        if getattr(stat, "__name__", "") == "mean":
            # exact task-cluster bootstrap for micro mean via cluster sums/counts
            sums = np.bincount(inv, weights=vals)
            cnts = np.bincount(inv).astype(np.float64)
            K = len(uniq)
            picks = rng.integers(0, K, size=(nb, K))
            bsum = sums[picks].sum(axis=1); bcnt = cnts[picks].sum(axis=1)
            boots = (bsum / np.maximum(bcnt, 1)).tolist()
        else:
            buckets = {u: np.flatnonzero(g == u) for u in uniq}
            boots = []
            K = len(uniq)
            for _ in range(nb):
                pick = rng.integers(0, K, size=K)
                idx = np.concatenate([buckets[uniq[k]] for k in pick])
                boots.append(float(stat(vals[idx])))
    else:
        boots = []
        n = len(vals)
        for _ in range(nb):
            boots.append(float(stat(vals[rng.integers(0, n, size=n)])))
    boots = np.asarray(boots)
    lo = float(np.percentile(boots, 2.5)); hi = float(np.percentile(boots, 97.5))
    return {"n": int(len(vals)), "n_groups": int(len(np.unique(groups))) if groups is not None else None, "mean": point,
            "std": float(np.std(vals)), "median": float(np.median(vals)),
            "ci_low": lo, "ci_high": hi, "bootstrap_n": nb, "bootstrap_seed": sd}


def progress_marker(stage, status="running", extra=None):
    rec = {"time": now_bjt(), "epoch": time.time(), "stage": stage, "status": status, **(extra or {})}
    write_json_atomic(OPS / f"progress_{stage}.json", rec)
    return rec
