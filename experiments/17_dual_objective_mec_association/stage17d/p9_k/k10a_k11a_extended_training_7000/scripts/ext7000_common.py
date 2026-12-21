#!/usr/bin/env python3
"""Shared constants and helpers for K10-A/K11-A 5000->7000 extended training."""
from __future__ import annotations
import hashlib, json, os, subprocess, sys, time
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
P9K = ROOT.parent
REPO = P9K.parents[3]
K10_SCRIPTS = P9K / "k10_additive_single_step_latency/scripts"
K11_SCRIPTS = P9K / "k11_expert_quality_prior/scripts"
K11A_EXT_SCRIPTS = P9K / "k11_expert_quality_prior/k11a_extension/scripts"
SERVER_RUN_ROOT = Path("/data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000")
SERVER_LOG_DIR = Path("/data/citynav_mec/logs/ext7000")
LOGD = SERVER_LOG_DIR
VARIANT_NAMES = ["K10-A-7000", "K11-A-7000"]
ALGOS = ["dqn", "ddpg", "td3", "sac", "ppo"]
DISPLAY = {"dqn": "DQN", "ddpg": "DDPG", "td3": "TD3", "sac": "SAC", "ppo": "PPO"}
EXP_SHORT = {"K10-A": "K10-A-7000", "K11-A": "K11-A-7000"}
ORIG_ROOT = {
    "K10-A": {
        "dqn": Path("/data/citynav_mec/runs/p9_k/k10/K10-A/D_dqn"),
        "ddpg": Path("/data/citynav_mec/runs/p9_k/k10/K10-A/D_ddpg"),
        "td3": Path("/data/citynav_mec/runs/p9_k/k10/K10-A/D_td3"),
        "sac": Path("/data/citynav_mec/runs/p9_k/k10/K10-A/D_sac"),
        "ppo": Path("/data/citynav_mec/runs/p9_k/k10/K10-A/D_ppo"),
    },
    "K11-A": {
        "dqn": Path("/data/citynav_mec/runs/p9_k/k11/K11-A/D_dqn"),
        "ddpg": Path("/data/citynav_mec/runs/p9_k/k11/K11-A/D_ddpg"),
        "ppo": Path("/data/citynav_mec/runs/p9_k/k11/K11-A/D_ppo"),
        "td3": Path("/data/citynav_mec/runs/p9_k/k11a_ext/K11-A/D_td3"),
        "sac": Path("/data/citynav_mec/runs/p9_k/k11a_ext/K11-A/D_sac"),
    },
}
ORIG_GPU_INDEX = {("K10-A", "dqn"): 0, ("K10-A", "ddpg"): 1, ("K10-A", "td3"): 1,
                  ("K10-A", "sac"): 2, ("K10-A", "ppo"): 2,
                  ("K11-A", "dqn"): 0, ("K11-A", "ddpg"): 0, ("K11-A", "td3"): 0,
                  ("K11-A", "sac"): 0, ("K11-A", "ppo"): 0}
ORIG_CUDA_VISIBLE_COUNT = {("K10-A", a): 3 for a in ALGOS} | {("K11-A", a): 1 for a in ALGOS}
TARGET_EP = 7000
ORIG_EP = 5000
NEW_EP = 2000
MILESTONES = [5500, 6000, 6500, 7000]
SAVE_EVERY = 100
SEED = 42
SCHEDULE = 4000
QUEUE_ORDER = [("K10-A", "dqn"), ("K11-A", "dqn"), ("K10-A", "ddpg"), ("K11-A", "ddpg"),
               ("K10-A", "ppo"), ("K11-A", "ppo"), ("K10-A", "sac"), ("K11-A", "sac"),
               ("K10-A", "td3"), ("K11-A", "td3")]

def now_bjt():
    return datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1024 * 1024), b""):
            h.update(c)
    return h.hexdigest()

def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()

def atomic_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)

def read_jsonl(path, limit=None):
    rows = []
    if not Path(path).exists(): return rows
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for ln in f:
            ln = ln.strip()
            if not ln: continue
            try: rows.append(json.loads(ln))
            except Exception: pass
            if limit and len(rows) >= limit: break
    return rows

def tail_jsonl(path, n=200):
    if not Path(path).exists(): return []
    try:
        data = Path(path).read_bytes()
        if data and not data.endswith(b"\n"):
            cut = data.rfind(b"\n"); data = data[:cut + 1] if cut >= 0 else b""
        lines = data.decode("utf-8", errors="replace").splitlines()[-n:]
        out = []
        for ln in lines:
            if ln.strip():
                try: out.append(json.loads(ln))
                except Exception: pass
        return out
    except Exception: return []

def task_id(exp, algo):
    return f"{exp}-7000_{algo}"

def task_dir(exp, algo):
    return SERVER_RUN_ROOT / EXP_SHORT[exp] / algo

def trainer_script_path(exp, algo):
    if exp == "K10-A":
        # Minimal patched copies (only RNG list compatibility) in extension scripts dir
        return HERE / ("ext7000_k10_base_train.py" if algo in ("dqn", "ddpg", "sac") else "ext7000_k10_ext_train.py")
    if algo in ("dqn", "ddpg", "ppo"):
        return K11_SCRIPTS / "train_p9k11.py"
    if algo == "td3":
        return K11A_EXT_SCRIPTS / "ext_train.py"
    return HERE / "ext7000_k11a_sac_ext_train.py"  # log_alpha tensor restore + RNG compat

def trainer_kind(exp, algo):
    if exp == "K10-A": return "k10_base" if algo in ("dqn", "ddpg", "sac") else "k10_ext"
    if algo in ("dqn", "ddpg", "ppo"): return "k11_base"
    if algo == "td3": return "k11_ext_td3"
    return "k11a_ext_sac_patched"

def trainer_args(exp, algo, out_dir, resume_ckpt):
    script = str(trainer_script_path(exp, algo))
    if exp == "K10-A":
        return [script, "--algorithm", algo, "--config-name", "K10-A", "--episodes", str(TARGET_EP),
                "--seed", str(SEED), "--device", "cuda:0", "--out", str(out_dir), "--save-every", str(SAVE_EVERY),
                "--resume", str(resume_ckpt)]
    if algo in ("dqn", "ddpg", "ppo"):
        return [script, "--variant", "K11-A", "--algorithm", algo, "--episodes", str(TARGET_EP),
                "--seed", str(SEED), "--device", "cuda:0", "--out", str(out_dir), "--save-every", str(SAVE_EVERY),
                "--resume", str(resume_ckpt)]
    return [script, "--variant", "K11-A", "--algorithm", algo, "--episodes", str(TARGET_EP),
            "--seed", str(SEED), "--device", "cuda:0", "--out", str(out_dir), "--save-every", str(SAVE_EVERY),
            "--resume", str(resume_ckpt)]

def trainer_env(exp, gpu, orig_idx):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    if exp == "K10-A":
        env["S17C_THREADS"] = "4"
    else:
        env["S17C_THREADS"] = "2"; env["OMP_NUM_THREADS"] = "2"
    env["EXT7000_ORIG_DEVICE_INDEX"] = str(orig_idx)
    return env

def original_checkpoint(exp, algo):
    return ORIG_ROOT[exp][algo] / "last.pt"

def original_history(exp, algo):
    return ORIG_ROOT[exp][algo] / "history.jsonl"

def git_commit_for_path(path):
    try:
        r = subprocess.run(["git", "log", "-1", "--format=%H", "--", str(path.relative_to(REPO))],
                           cwd=str(REPO), capture_output=True, text=True, timeout=30)
        return r.stdout.strip() or None
    except Exception:
        return None

def git_head():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(REPO), capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return None
