#!/usr/bin/env python3
"""Shared utilities for K12-Joint-E-DDPG-A-Eval: Dev-300 C1 screening + Val-Seen full closed-loop evaluation + DDPG-A specialized / seven-algorithm analysis."""
from __future__ import annotations
import csv, gzip, hashlib, json, math, os, subprocess, sys, time
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parents[4]
CONFIG_PATH = ROOT / "configs" / "config.json"
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
EXP = CONFIG["experiment_name"]
REPO_PY = "/home/zhangty/envs/citynav-mec/bin/python"
SERVER_ROOT = Path(CONFIG["server_run_root"])
SERVER_LOG = Path(CONFIG["server_log_root"])
OPS = SERVER_ROOT / "ops"
DATA = ROOT / "data"; AUDIT = ROOT / "audit"; REPORTS = ROOT / "reports"; PLOTS = ROOT / "plots"; SRC = PLOTS / "source"
FINAL = ROOT / "final_status"; DEV = ROOT / "dev300"; VAL = ROOT / "val_seen"; LOGS = ROOT / "logs"
SMOKE = ROOT / "smoke"
ALGOS = ["ddpg_a"]
LABELS = {"ddpg_a": "DDPG-A", "ddpg": "DDPG-2×256", "ppo": "PPO-2×256", "td3": "TD3-2×256", "sac_hybrid": "SAC-Hybrid", "ddqn_branch": "DDQN-Branch", "dqn_branch": "DQN-Branch"}
ALGOS7 = ["ppo", "ddpg", "td3", "sac_hybrid", "ddqn_branch", "dqn_branch", "ddpg_a"]
EPS = [int(x) for x in CONFIG["candidate_episodes"]]
S17D = REPO / "experiments/17_dual_objective_mec_association/stage17d"
P9K = S17D / "p9_k"
for _p in [str(P9K / "k11_expert_quality_prior/scripts"),
           str(P9K / "k11_expert_quality_prior/k11a_extension/scripts"),
           str(P9K / "k10_additive_single_step_latency/scripts"),
           str(P9K / "scripts"),
           str(REPO / "experiments/17_dual_objective_mec_association/src"),
           str(S17D), str(S17D / "stage17c")]:
    if _p not in sys.path: sys.path.append(_p)
# Local frozen j_action/j_env/j_nets/j_train MUST have highest precedence.
if str(HERE) in sys.path: sys.path.remove(str(HERE))
sys.path.insert(0, str(HERE))
BJ = timezone(timedelta(hours=8))


def now_bjt(): return datetime.now(BJ).strftime("%Y-%m-%d %H:%M:%S")
def now_bjt_compact(): return datetime.now(BJ).strftime("%Y%m%d_%H%M%S")


def ensure_dirs():
    for p in [DATA, AUDIT, REPORTS, PLOTS, SRC, FINAL, DEV, VAL, LOGS, SERVER_ROOT, SERVER_LOG, OPS, SMOKE]:
        p.mkdir(parents=True, exist_ok=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()


def write_json_atomic(path, obj):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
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


def append_row_fsync(path, row):
    line = json.dumps(row, ensure_ascii=False) + "\n"
    with open(path, "a", encoding="utf-8") as f:
        f.write(line); f.flush(); os.fsync(f.fileno())


def read_journal(path, drop_partial=False):
    p = Path(path)
    if not p.exists(): return []
    data = p.read_bytes()
    if data and not data.endswith(b"\n"):
        if not drop_partial: raise ValueError(f"partial trailing line in {p}")
        cut = data.rfind(b"\n"); new_len = cut + 1 if cut >= 0 else 0
        with open(p, "r+b") as f: f.truncate(new_len)
        data = data[:new_len]
    rows = []
    for i, ln in enumerate(data.decode("utf-8").splitlines()):
        if not ln.strip(): continue
        try: rows.append(json.loads(ln))
        except Exception as e: raise ValueError(f"corrupt journal line {i+1} in {p}: {e}")
    return rows


def load_tasks(split):
    tm = CONFIG["task_manifests"][split]
    p = Path(tm["path"])
    got_sha = sha256_file(p)
    if got_sha != tm["sha256"]: raise RuntimeError(f"{split} manifest SHA mismatch: {got_sha} != {tm['sha256']}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    if split == "dev300": tasks = list(raw["tasks"])
    elif split == "val_seen": tasks = [t for t in raw["tasks"] if t.get("split") == "val_seen"]
    else: raise ValueError(split)
    if len(tasks) != int(tm["n"]): raise RuntimeError(f"{split} task count {len(tasks)} != {tm['n']}")
    ids_sha = hashlib.sha256("\n".join(str(t["episode_id"]) for t in tasks).encode()).hexdigest()
    if ids_sha != tm["task_ids_sha256"]: raise RuntimeError(f"{split} ids hash mismatch {ids_sha}")
    return tasks, p, got_sha, ids_sha


def ckpt_entry(algo, ep):
    cp = CONFIG["algorithms"][algo]["checkpoints"]
    return cp[str(int(ep))]


def ckpt_path(algo, ep): return Path(ckpt_entry(algo, ep)["path"])


def server_job_dir(split, algo, ep):
    return SERVER_ROOT / split / algo / f"ep{int(ep)}"


def repo_job_dir(split, algo, ep):
    if split == "dev300": return DEV / f"ep{int(ep)}"
    return VAL


def compute_metrics(rows):
    """Official metrics over complete task journal rows (task-equal; K10-A reward; SLE with SR in [0,1])."""
    n = len(rows)
    if n == 0: return {"n": 0}
    rewards = [float(r["actual_episode_reward"]) for r in rows]
    succ = [bool(r["success"]) for r in rows]
    n_success = int(sum(succ)); n_failure = int(n - n_success)
    lsucc = []; dsucc = []; l_all = []; sle_terms = []; zero = 0
    for r in rows:
        S = 1.0 if bool(r["success"]) else 0.0
        D = float(r["cumulative_e2e_ms"]); T = int(r["valid_mec_service_count"])
        if T <= 0:
            zero += 1
            if bool(r["success"]): raise ValueError("success with T=0")
            if r.get("avg_single_step_latency_ms") is not None: raise ValueError("zero-service latency non-null")
            Li = None
        else:
            Li = D / T
            logged = r.get("avg_single_step_latency_ms")
            if logged is None or abs(float(logged) - Li) > 1e-7: raise ValueError(f"avg latency mismatch {logged} vs {Li}")
        if bool(r["success"]):
            lsucc.append(Li); dsucc.append(D)
        if Li is not None: l_all.append(Li)
        sle_terms.append(S * (1.0 - 0.9 * (Li if Li is not None else 0.0) / 400.0) if S > 0 else 0.0)
    sr = n_success / n
    L_success = float(np.mean(lsucc)) if lsucc else None
    D_success = float(np.mean(dsucc)) if dsucc else None
    sle = (sr * (1.0 - 0.9 * L_success / 400.0)) if L_success is not None else None
    sle_indep = float(np.mean(sle_terms))
    sum_D = float(sum(float(r["cumulative_e2e_ms"]) for r in rows if int(r["valid_mec_service_count"]) > 0))
    sum_T = int(sum(int(r["valid_mec_service_count"]) for r in rows if int(r["valid_mec_service_count"]) > 0))
    return {"n": n, "n_success": n_success, "n_failure": n_failure, "n_zero_service": zero, "sr": sr, "sr_pct": sr * 100.0,
            "avg_reward": float(np.mean(rewards)), "success_avg_single_step_latency_ms": L_success,
            "success_avg_cumulative_latency_ms": D_success, "success_avg_cumulative_latency_s": (D_success / 1000.0 if D_success is not None else None),
            "sle": sle, "sle_independent_formula": sle_indep, "sle_formula_error": abs(sle - sle_indep) if sle is not None else None,
            "step_weighted_success_latency_ms_supplementary": (sum_D / sum_T if sum_T > 0 else None),
            "sum_D_success_ms": float(sum(dsucc)) if dsucc else None,
            "sum_T_success": float(sum(dsucc[i] / lsucc[i] for i in range(len(dsucc)))) if dsucc else None,
            "all_task_mean_single_step_latency_ms_supplementary": float(np.mean(l_all)) if l_all else None}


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


def get_gpu_snapshot():
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
        g = []
        for ln in q.splitlines():
            if not ln.strip(): continue
            p = [x.strip() for x in ln.split(",")]
            g.append({"index": int(p[0]), "name": p[1], "utilization_pct": float(p[2]), "memory_used_mib": float(p[3]),
                      "memory_total_mib": float(p[4]), "memory_free_mib": float(p[4]) - float(p[3]), "temperature_c": float(p[5])})
        return g
    except Exception: return []
