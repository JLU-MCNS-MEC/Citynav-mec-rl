#!/usr/bin/env python3
"""K11-E shared definitions: frozen K11-A five DRL checkpoints, paths, exact helpers."""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                       # k11e_decision_diagnostics
K11_ROOT = ROOT.parent                   # k11_expert_quality_prior
K11A_ROOT = K11_ROOT / "k11a_sr_replace"
EXT_ROOT = K11_ROOT / "k11a_extension"
for _p in [str(HERE), str(K11_ROOT / "scripts"), str(EXT_ROOT / "scripts")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)
import k11_common as kc
import ext_common as ec
import ext_eval_worker as ew

REPO = kc.REPO
SERVER_RUN_ROOT = Path("/data/citynav_mec/runs/p9_k/k11e")
LOG_DIR = Path("/data/citynav_mec/logs/p9_k11e")
DEV_N = 300
ALGOS = ["dqn", "ddpg", "td3", "sac", "ppo"]
ALGO_DISPLAY = {"dqn": "DQN", "ddpg": "DDPG", "td3": "TD3", "sac": "SAC", "ppo": "PPO"}
EXPERT_ORDER = ["small", "medium", "ts", "tm", "large"]
SAME_EXPERT_TIE_TOL_MS = 1e-9
EXPECTED_SAME_PAIRS = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]  # G1-G6, G2-G7, G3-G8, G4-G9, G5-G10


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def now_bjt():
    return kc.now_bjt()


def checkpoint_specs():
    specs = {}
    exp_eps = {"dqn": 5000, "ddpg": 5000, "ppo": 5000, "sac": 5000, "td3": 4000}
    for algo in ALGOS:
        sp = (K11A_ROOT / "data" / f"selection_{algo}.json") if algo in ("dqn", "ddpg", "ppo") else (EXT_ROOT / "data" / f"selection_{algo}.json")
        sel = json.loads(sp.read_text())
        specs[algo] = {
            "algorithm": algo, "variant": "K11-A", "episode": int(sel["selected_episode"]),
            "expected_episode": exp_eps[algo], "checkpoint_path": sel["selected_checkpoint"],
            "checkpoint_sha256": sel["selected_checkpoint_sha256"],
            "selection_file": str(sp), "selection_sha256": sha256_file(sp),
            "dev300_avg_reward": sel["selected_metrics"]["dev300_avg_reward"],
            "dev300_sr": sel["selected_metrics"]["dev300_sr"],
            "dev300_single_step_latency_ms": sel["selected_metrics"]["dev300_success_avg_single_step_latency_ms"],
        }
    return specs


def load_prior():
    qt, q_sr, prior_values = ec.load_q_sr()
    return qt, q_sr, qt["q_f1"], prior_values


def metrics_from_journal(rows):
    return ew.compute_metrics(rows)


def atomic_json(path, obj):
    p = Path(path); tmp = p.with_name(p.name + f".tmp.{np.random.randint(1<<30)}")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(p)
