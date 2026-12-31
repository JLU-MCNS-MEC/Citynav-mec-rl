#!/usr/bin/env python3
"""Shared utilities for K12-Joint-E: SAC-Hybrid, DDQN-Branch, DDPG-A, DDPG-B."""
from __future__ import annotations
import csv, gzip, hashlib, json, math, os, subprocess, sys, time
from datetime import datetime, timedelta, timezone
from pathlib import Path

os.environ.setdefault("MEC_POSITIONS_FILE", "/home/zhangty/workspaces/Citynav-mec-rl/experiments/mec_deployment_feasibility/results/mec_positions_k10.json")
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
SMOKE_ROOT = SERVER_ROOT / "smoke"
DATA = ROOT / "data"; PLOTS = ROOT / "plots"; SRC = PLOTS / "source"
REPORTS = ROOT / "reports"; AUDIT = ROOT / "audit"; DOCS = ROOT / "docs"
TESTS = ROOT / "tests"; FINAL = ROOT / "final_status"; MONITOR = ROOT / "monitor"
STAGES = ROOT / "stages"; TRAINING = ROOT / "training"; CHECKPOINTS = ROOT / "checkpoints"
PY = "/home/zhangty/envs/citynav-mec/bin/python"
EXP = CONFIG["experiment_name"]
ALGO_IDS = ["sac_hybrid", "ddqn_branch", "ddpg_a", "ddpg_b"]
ALGO_LABEL = {
    "sac_hybrid": "SAC-Hybrid", "ddqn_branch": "DDQN-Branch", "ddpg_a": "DDPG-A", "ddpg_b": "DDPG-B",
}
ROUTE = {"sac_hybrid": "E", "ddqn_branch": "E", "ddpg_a": "E", "ddpg_b": "E"}
HIST_LABEL = {"sac_hybrid": "SAC-Original", "ddqn_branch": "DDQN-Original", "ddpg_a": "DDPG-2x256", "ddpg_b": "DDPG-2x256"}
TASK_BY_ID = {t["id"]: t for t in CONFIG["training_tasks"]}
TRAINING_TASKS = CONFIG["training_tasks"]
def _task_entry(aid):
    return TASK_BY_ID[CONFIG["algorithms"][aid]["id"]]
ENDPOINTS = {a: int(_task_entry(a).get("end_episode", _task_entry(a).get("episodes", 4000))) for a in ALGO_IDS}
STARTS = {a: int(_task_entry(a).get("start_episode", 0)) for a in ALGO_IDS}
NEW_TARGET = {a: ENDPOINTS[a] - STARTS[a] for a in ALGO_IDS}
STATE_DIM = int(CONFIG["common"]["state_dim"])
N_MEC = int(CONFIG["joint_action"]["n_mec"])
N_JOINT = int(CONFIG["joint_action"]["n_joint_actions"])
SOURCE_K12A_ROOT = Path("/data/citynav_mec/runs/p9_k/k12_joint_a")
SOURCE_K12B_ROOT = Path("/data/citynav_mec/runs/p9_k/k12_joint_b")
SOURCE_K12C_ROOT = Path("/data/citynav_mec/runs/p9_k/k12_joint_c")
BJ = timezone(timedelta(hours=8))

for _p in [
    str(HERE),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/scripts"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11a_extension/scripts"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/scripts"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/scripts"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_6000_closed_loop_evaluation/scripts"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9/scripts"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p6"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p7"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17c"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d"),
    str(REPO / "experiments/17_dual_objective_mec_association/src"),
]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

def now_bjt(): return datetime.now(BJ).strftime("%Y-%m-%d %H:%M:%S")
def now_bjt_compact(): return datetime.now(BJ).strftime("%Y%m%d_%H%M%S")

def sha256_file(path):
    p = Path(path)
    if not p.exists() or not p.is_file(): return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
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

def count_lines(path):
    try: return sum(1 for ln in open(path, encoding="utf-8", errors="replace") if ln.strip())
    except Exception: return 0

def fnum(x, default=None):
    try:
        if x is None or str(x).strip() in ("", "None", "nan", "NaN"): return default
        v = float(x); return v if math.isfinite(v) else default
    except Exception: return default

def ensure_dirs():
    for d in (ROOT, SERVER_ROOT, SERVER_LOG, RUNS_ROOT, OPS, SMOKE_ROOT, DATA, PLOTS, SRC,
              REPORTS, AUDIT, DOCS, TESTS, FINAL, MONITOR, STAGES, TRAINING, CHECKPOINTS, ROOT / "logs"):
        d.mkdir(parents=True, exist_ok=True)
    for tid in TASK_BY_ID:
        (ROOT / tid).mkdir(exist_ok=True)
        Path(TASK_BY_ID[tid]["run_dir"]).mkdir(parents=True, exist_ok=True)

def proc_cmdline(pid):
    try: return Path(f"/proc/{int(pid)}/cmdline").read_bytes().decode("utf-8", "replace").replace("\x00", " ").strip()
    except Exception: return ""

def pid_alive(pid, marker=None):
    if not pid: return False
    try:
        pid = int(pid); p = Path(f"/proc/{pid}")
        if not p.exists() or p.stat().st_uid != os.getuid(): return False
        try:
            st = Path(f"/proc/{pid}/stat").read_text().split()
            if len(st) > 2 and st[2] == "Z": return False
        except Exception: pass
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
                out["gpus"].append({"index": int(p[0]), "name": p[1], "uuid": p[2], "util_pct": fl(p[3]),
                                    "mem_used_mib": fl(p[4]), "mem_total_mib": fl(p[5]), "mem_free_mib": fl(p[6]),
                                    "temp_c": fl(p[7]), "power_w": fl(p[8])})
        q2 = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory,gpu_uuid", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
        u2i = {g["uuid"]: g["index"] for g in out["gpus"]}
        for ln in q2.stdout.splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) >= 3:
                pid = int(p[0]) if p[0].isdigit() else None
                try: used = float(p[2])
                except Exception: used = None
                out["apps"].append({"pid": pid, "process_name": p[1], "used_memory_mib": used,
                                    "gpu_uuid": p[3] if len(p) > 3 else "",
                                    "gpu_index": u2i.get(p[3] if len(p) > 3 else ""),
                                    "cmdline": proc_cmdline(pid) if pid else "",
                                    "uid": (Path(f"/proc/{pid}").stat().st_uid if pid and Path(f"/proc/{pid}").exists() else None)})
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
    return out

def load_mapping(path=None):
    p = Path(path or CONFIG["training_data"]["mapping_file"])
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))

def load_tasks(path=None):
    p = Path(path or CONFIG["training_data"]["tasks_file"])
    return json.loads(p.read_text(encoding="utf-8"))

def mapping_for_episode(mapping):
    return {int(r["episode"]): r for r in mapping}


class TolerantGzipLines:
    """Read a gzip text file line-by-line; if the deflate stream lacks a final trailer
    (e.g., training stopped by SIGTERM at target checkpoint), yield all complete decoded
    lines and treat the missing end-of-stream marker as a clean end. Other errors still raise."""
    def __init__(self, path, encoding="utf-8", errors="replace"):
        self.path = path; self.encoding = encoding; self.errors = errors; self._f = None
    def __enter__(self):
        self._f = gzip.open(self.path, "rt", encoding=self.encoding, errors=self.errors)
        return self
    def __iter__(self): return self
    def __next__(self):
        try:
            return next(self._f)
        except EOFError:
            raise StopIteration
        except Exception as e:
            if isinstance(e, gzip.BadGzipFile) or "end-of-stream" in str(e).lower() or "unexpected end of file" in str(e).lower():
                raise StopIteration
            raise
    def __exit__(self, *a):
        try: self._f.close()
        except Exception: pass
        return False


def tolerant_gzip_lines(path, encoding="utf-8", errors="replace"):
    return TolerantGzipLines(path, encoding=encoding, errors=errors)
