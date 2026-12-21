#!/usr/bin/env python3
"""Shared constants/helpers for K10-A-DQN / K11-A-DQN three-algorithm DQN comparison."""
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
EXT7000_ROOT = P9K / "k10a_k11a_extended_training_7000"
EXT7000_SCRIPTS = EXT7000_ROOT / "scripts"
# runtime import paths matching historical trainers
STAGE_DIR = P9K.parent
ASSOC = STAGE_DIR.parent
EXTRA_PATHS = [
    K10_SCRIPTS, P9K / "scripts", ASSOC / "src", ASSOC / "stage17c",
    ASSOC / "stage17d", ASSOC / "stage17d/p9/scripts",
    ASSOC / "stage17d/p6", ASSOC / "stage17d/p7", ASSOC / "stage17d/p9_k/scripts",
    ASSOC / "stage17d/p9_g_revised/scripts", ASSOC / "stage17d/p9_g_revised/rewards",
    ASSOC / "stage17d/p9_j/scripts", K11_SCRIPTS,
]

SERVER_ROOT = Path("/data/citynav_mec/runs/p9_k/dqn_comparison")
LOGD = Path("/data/citynav_mec/logs/dqn_comparison")
EXPS = ["K10-A-DQN", "K11-A-DQN"]
EXP_BASE = {"K10-A-DQN": "K10-A", "K11-A-DQN": "K11-A"}
STATE_VARIANT = {"K10-A-DQN": "K10-A", "K11-A-DQN": "K11-A"}
NEW_KINDS = ["standard", "dueling"]
KIND_DISPLAY = {"standard": "Standard DQN", "dueling": "Dueling DQN", "ddqn": "DDQN"}
TASK_ORDER = [
    "K10-A-DQN_standard", "K10-A-DQN_dueling",
    "K11-A-DQN_standard", "K11-A-DQN_dueling",
]
TARGET_EP = 6000
ORIG_EP = 5000
SCHEDULE = 4000
SEED = 42
SAVE_EVERY = 100
FORMAL_SAVE_EVERY = 500
MILESTONES = [1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000]
WINDOWS = [(1, 500), (1001, 2000), (3001, 4000), (4001, 5000), (5001, 6000)]
ACTION_WINDOWS = [(4001, 5000), (5001, 6000)]
ALGO_COLORS = {
    "dqk": "#1f77b4",  # placeholder key replaced below
}
COLORS = {"DQN": "#1f77b4", "DDQN": "#ff7f0e", "Dueling DQN": "#2ca02c",
          "DDPG": "#2ca02c", "TD3": "#9467bd", "SAC": "#ff7f0e", "PPO": "#d62728"}
# Seven-algorithm combined color scheme (Standard DQN blue, DDQN orange, Dueling green,
# keep original EXT7000 colors where possible for DDPG/TD3/SAC/PPO)
COLORS7 = {"DQN": "#1f77b4", "DDQN": "#ff7f0e", "Dueling DQN": "#2ca02c",
           "DDPG": "#17becf", "TD3": "#9467bd", "SAC": "#e377c2", "PPO": "#d62728"}
# fixed three-DQN colors per new directive
COLORS3 = {"DQN": "#1f77b4", "DDQN": "#ff7f0e", "Dueling DQN": "#2ca02c"}
EXPERIMENT_COLORS = {"K10-A-DQN": "#1f77b4", "K11-A-DQN": "#d62728"}

# Historical reused DDQN (EXT7000 history_1_7000 first 6000 rows)
REUSE_DDQN = {
    "K10-A-DQN_ddqn": {
        "experiment": "K10-A-DQN", "state_variant": "K10-A", "algorithm": "DDQN", "dqn_variant": "ddqn",
        "original_5000_history": "/data/citynav_mec/runs/p9_k/k10/K10-A/D_dqn/history.jsonl",
        "extended_7000_history": "/data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K10-A-7000/dqn/history_1_7000.jsonl",
        "original_5000_checkpoint": "/data/citynav_mec/runs/p9_k/k10/K10-A/D_dqn/last.pt",
        "first6000_sha256": "cdc65eecc7e4cc9dbb02242dd917a3bdc0ab6aeec8d6ec04be4a5896db20d6fa",
        "full7000_sha256": "113966226b036cd2eea677427efb43ebc37a32c5e65463661d79372c716e3dbc",
        "git_commits": {"original_trainer": "0132cde59386756515de571f19c75b818b5c5fa2", "ext7000_result": "b3f5da045697185db2bea3e57400e48587a944ce", "ext7000_metadata": "80bb40e1a7f70d53c2098565360b496a6b1a6570"},
    },
    "K11-A-DQN_ddqn": {
        "experiment": "K11-A-DQN", "state_variant": "K11-A", "algorithm": "DDQN", "dqn_variant": "ddqn",
        "original_5000_history": "/data/citynav_mec/runs/p9_k/k11/K11-A/D_dqn/history.jsonl",
        "extended_7000_history": "/data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/dqn/history_1_7000.jsonl",
        "original_5000_checkpoint": "/data/citynav_mec/runs/p9_k/k11/K11-A/D_dqn/last.pt",
        "first6000_sha256": "51626d1f84ce744496073de87c81b90d5ddac556cb2e67ade615f6c78a6c120c",
        "full7000_sha256": "1da04adc5b41e82970755408ed216b922098efc1a3cfbeb4ed4313dcae9ff098",
        "git_commits": {"original_trainer": "fe38ec56048f4184a0ea52724ca6ab6c4c68e0ac", "ext7000_result": "b3f5da045697185db2bea3e57400e48587a944ce", "ext7000_metadata": "80bb40e1a7f70d53c2098565360b496a6b1a6570"},
    },
}
# Other original DRL algorithms for Fig5 (1-6000 from EXT7000 histories)
OTHER_DRL = {}
for _exp, _short in [("K10-A-DQN", "K10-A"), ("K11-A-DQN", "K11-A")]:
    for _algo, _name in [("ddpg", "DDPG"), ("td3", "TD3"), ("sac", "SAC"), ("ppo", "PPO")]:
        OTHER_DRL[f"{_exp}_{_algo}"] = {
            "experiment": _exp, "state_variant": _short, "algorithm": _name,
            "history": f"/data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/{_short}-7000/{_algo}/history_1_7000.jsonl",
        }


def replay_task_dir(task_id):
    if "_" not in task_id: raise ValueError(task_id)
    exp, kind = task_id.rsplit("_", 1)
    return SERVER_ROOT / exp / kind


def trainer_args(task_id, gpu=None, resume=""):
    exp, kind = task_id.rsplit("_", 1)
    variant = STATE_VARIANT[exp]
    dqn_variant = "standard" if kind == "standard" else "dueling"
    out = replay_task_dir(task_id)
    script = str(HERE / "dqn_compare_train.py")
    args = [script, "--variant", variant, "--dqn-variant", dqn_variant,
            "--episodes", str(TARGET_EP), "--seed", str(SEED), "--device", "cuda:0",
            "--out", str(out), "--save-every", str(SAVE_EVERY), "--schedule", str(SCHEDULE)]
    if resume:
        args += ["--resume", str(resume)]
    return args


def now_bjt():
    return datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1024 * 1024), b""):
            h.update(c)
    return h.hexdigest()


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


def tail_jsonl(path, n=150):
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


def git_out(args, cwd=REPO, timeout=60):
    try:
        r = subprocess.run(["git"] + args, cwd=str(cwd), capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "").strip(), (r.stderr or "").strip()
    except Exception as e:
        return 1, "", str(e)


def git_head():
    rc, out, _ = git_out(["rev-parse", "HEAD"])
    return out if rc == 0 else "unknown"
