#!/usr/bin/env python3
"""Shared constants, task loaders, K10-A reward access, journal and metric
utilities for the K10-A Dev-300 / Val-Seen closed-loop evaluation.

Strictly reuses the K10-A training reward implementation from
k10_common.K10Reward / ref_k10a (alpha=0.1, beta=0.9, d_ref=400 ms,
gamma=1.0, T_i=0 failure -> 0).  Never introduces another reward formula.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NEW = HERE.parent
K10_ROOT = NEW.parent
P9K = K10_ROOT.parent
REPO = K10_ROOT.parents[4]

# Exact import paths used by K10-A training / K7-D evaluation.
for _p in [
    str(K10_ROOT / "scripts"),
    str(P9K / "scripts"),
    str(REPO / "experiments/17_dual_objective_mec_association/src"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17c"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9/scripts"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p6"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p7"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_g_revised/scripts"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_j/scripts"),
]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

CONFIG_PATH = NEW / "configs/k10a_dev300_val_seen_config.json"
CONFIG = json.loads(CONFIG_PATH.read_text())
ALGOS = list(CONFIG["algorithms"])
ALGO_DISPLAY = {"dqn": "DQN", "ddpg": "DDPG", "td3": "TD3", "sac": "SAC", "ppo": "PPO"}
CANDIDATE_EPISODES = [int(x) for x in CONFIG["candidate_episodes"]]
FIXED_KEYS = ["min_latency", "max_quality_sr", "weighted05_sr"]
FIXED_ORDER = FIXED_KEYS
FIXED_DISPLAY = {k: CONFIG["fixed_policies"][k]["display_name"] for k in FIXED_KEYS}
DISPLAY_TO_KEY = {v: k for k, v in FIXED_DISPLAY.items()}

DEV300_MANIFEST = Path(CONFIG["dev300_manifest"])
VAL_SEEN_MANIFEST = Path(CONFIG["val_seen_manifest"])
CHECKPOINT_ROOT = Path(CONFIG["checkpoint_root"])
SERVER_LOG_DIR = Path(CONFIG["server_log_dir"])
ENV_CONFIG_PATH = Path(CONFIG["env"]["config_path"])
NORM_FILE = Path(CONFIG["env"]["norm_file"])
POOL_VERSION = CONFIG["env"]["pool_version"]
POOL_CONFIG_PATH = Path(CONFIG["env"]["pool_config"])
DEPLOYMENT_FILE = Path(CONFIG["env"]["deployment_file"])
EXPERT_PRIOR_PATH = Path(CONFIG["expert_sr_prior"])

# Paths inside repo.
DEV300_DIR = NEW / "dev300"
VAL_SEEN_DIR = NEW / "val_seen"
DATA_DIR = NEW / "data"
REPORTS_DIR = NEW / "reports"
MANIFESTS_DIR = NEW / "manifests"
LOGS_DIR = NEW / "logs"
TESTS_DIR = NEW / "tests"

# K10-A reward constants imported from the audited training implementation.
from k10_common import (  # noqa: E402
    K10Reward, ref_k10a, ref_k9a, ref_k9c, D_REF_MS, K10_ALPHA, K10_BETA,
    HIST_WINDOW, HIST_PRIOR_MEAN, HIST_PRIOR_WEIGHT, HIST_CLIP_MIN, HIST_CLIP_MAX,
    sr_estimate,
)

K10A_ALPHA = 0.1
K10A_BETA = 0.9
K10A_D_REF_MS = 400.0
K10A_GAMMA = 1.0
TOL_REWARD = 1e-9
TOL_LATENCY = 1e-9
TOL_IDENTITY = 1e-9


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def now_bjt() -> str:
    from datetime import datetime, timezone, timedelta
    return datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")


def load_tasks(split: str):
    """Return (tasks, manifest_path, manifest_sha256, task_ids_sha256)."""
    if split == "dev300":
        raw = json.loads(DEV300_MANIFEST.read_text())
        tasks = list(raw["tasks"])
        mpath = DEV300_MANIFEST
    elif split == "val_seen":
        raw = json.loads(VAL_SEEN_MANIFEST.read_text())
        tasks = [t for t in raw["tasks"] if t.get("split") == "val_seen"]
        mpath = VAL_SEEN_MANIFEST
    else:
        raise ValueError(split)
    msha = sha256_file(mpath)
    ids_sha = hashlib.sha256("\n".join(str(t["episode_id"]) for t in tasks).encode()).hexdigest()
    return tasks, mpath, msha, ids_sha


def checkpoint_path(algo: str, episode: int) -> Path:
    return CHECKPOINT_ROOT / f"D_{algo}" / f"stage_{int(episode)}.pt"


def k10a_reward_value(success: bool, d_ms: float, n_service: int) -> float:
    """Exact scalar K10-A formula via audited k10_common.ref_k10a."""
    return float(ref_k10a(bool(success), float(d_ms), int(n_service)))


def make_fresh_k10a_reward() -> K10Reward:
    return K10Reward("K10-A", K10_ALPHA, K10_BETA, 0.0, K10A_D_REF_MS,
                     window=HIST_WINDOW, prior=HIST_PRIOR_WEIGHT)


def expected_history_raw(success_flags) -> float:
    raw, clipped, _n = sr_estimate(deque(list(success_flags), maxlen=HIST_WINDOW))
    return float(raw)


def compute_tasks_metrics(rows):
    """Independent four-metric computation from per-task rows.

    RewardAvg = mean(G_i) over all tasks (success + failure).
    SR = N_success / N.
    SuccessAvgSingleStepLatencyMs = mean_i(D_i/T_i | S_i=1), T_i>0.
    SuccessAvgCumulativeLatencyMs = mean_i(D_i | S_i=1).
    """
    n = len(rows)
    if n == 0:
        return {"n": 0, "n_success": 0, "n_failure": 0, "sr": None,
                "avg_reward": None, "success_avg_single_step_latency_ms": None,
                "success_avg_cumulative_latency_ms": None,
                "success_avg_cumulative_latency_s": None}
    rewards = []
    succ = []
    lsucc = []
    dsucc = []
    for r in rows:
        s = bool(r["success"])
        D = float(r["cumulative_e2e_ms"])
        T = int(r["valid_mec_service_count"])
        rewards.append(float(r["actual_episode_reward"]))
        succ.append(1 if s else 0)
        if s:
            if T <= 0:
                raise ValueError("success with T=0")
            lsucc.append(D / T)
            dsucc.append(D)
    nsucc = int(sum(succ))
    return {
        "n": n,
        "n_success": nsucc,
        "n_failure": n - nsucc,
        "sr": nsucc / n,
        "avg_reward": sum(rewards) / n,
        "success_avg_single_step_latency_ms": (sum(lsucc) / nsucc) if nsucc else None,
        "success_avg_cumulative_latency_ms": (sum(dsucc) / nsucc) if nsucc else None,
        "success_avg_cumulative_latency_s": (sum(dsucc) / nsucc / 1000.0) if nsucc else None,
    }


def compute_checkpoint_metrics_from_journal(rows):
    m = compute_tasks_metrics(rows)
    fails = [r for r in rows if not bool(r["success"])]
    m["n_failure"] = len(fails)
    m["failure_reward_mean"] = (sum(float(r["actual_episode_reward"]) for r in fails) / len(fails)) if fails else None
    m["max_reward_identity_error"] = max((abs(float(r["actual_episode_reward"]) - float(r["formula_episode_reward"])) for r in rows), default=0.0)
    m["max_abs_sum_step_diff"] = max((abs(float(r["sum_step_rewards"]) - float(r["actual_episode_reward"])) for r in rows if r.get("sum_step_rewards") is not None), default=0.0)
    m["n_zero_service"] = sum(1 for r in rows if int(r["valid_mec_service_count"]) <= 0)
    return m


def read_journal(path, drop_partial=True):
    """Read JSONL journal; if drop_partial, remove an incomplete trailing line."""
    p = Path(path)
    if not p.exists():
        return []
    data = p.read_bytes()
    if data and not data.endswith(b"\n"):
        if not drop_partial:
            raise ValueError(f"incomplete trailing line in {p}")
        cut = data.rfind(b"\n")
        new_len = cut + 1 if cut >= 0 else 0
        with open(p, "r+b") as f:
            f.truncate(new_len)
        data = data[:new_len]
    rows = []
    for i, ln in enumerate(data.decode("utf-8").splitlines()):
        if not ln.strip():
            continue
        try:
            rows.append(json.loads(ln))
        except Exception as e:
            raise ValueError(f"corrupt journal line {i + 1} in {p}: {e}")
    return rows


def append_journal_row(path, row, fsync=True):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(row, ensure_ascii=False) + "\n"
    with open(p, "a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        if fsync:
            os.fsync(f.fileno())


def write_json_atomic(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, p)


def audit_rows(rows, tasks, split, checkpoint_episode=None, checkpoint_sha256=None,
               require_history=True, strict_manifest_order=True,
               allow_t0_zero=True):
    """Independent per-task audit for a single strategy/checkpoint journal."""
    errs = []
    n_expected = len(tasks)
    if len(rows) != n_expected:
        errs.append(f"row count {len(rows)} != expected {n_expected}")
    by_id = {}
    seen_order = []
    for i, r in enumerate(rows):
        tid = str(r.get("task_id", ""))
        if tid in by_id:
            errs.append(f"duplicate task_id {tid}")
        by_id[tid] = (i, r)
        seen_order.append(tid)
        if strict_manifest_order and i < len(tasks):
            if tid != tasks[i]["episode_id"]:
                errs.append(f"task order mismatch at {i}: {tid} != {tasks[i]['episode_id']}")
        if int(r.get("task_index", -1)) != int(r.get("task_index", -2)):
            pass
    expected_ids = [t["episode_id"] for t in tasks]
    if set(seen_order) != set(expected_ids):
        errs.append("task_id set mismatch")
    max_reward_err = 0.0
    max_formula_err = 0.0
    max_step_err = 0.0
    hist = deque(maxlen=HIST_WINDOW)
    max_hist_before_err = 0.0
    max_hist_after_err = 0.0
    for i, r in enumerate(rows):
        tid = r.get("task_id")
        task = tasks[i] if (strict_manifest_order and i < len(tasks)) else next((t for t in tasks if t["episode_id"] == tid), None)
        if task is not None:
            if int(r.get("task_index", -999)) != int(task["index"]):
                errs.append(f"task_index mismatch at {i}")
            if str(r.get("map")) != str(task["map"]):
                errs.append(f"map mismatch at {i}")
        S = bool(r.get("success"))
        T = int(r.get("valid_mec_service_count", -1))
        D = float(r.get("cumulative_e2e_ms", float("nan")))
        if not math.isfinite(D) or D < -1e-9:
            errs.append(f"bad cumulative latency at {i}: {D}")
        if T < 0:
            errs.append(f"negative T at {i}: {T}")
        if S and T <= 0:
            errs.append(f"success with T<=0 at {i}")
        if T <= 0:
            if S:
                errs.append(f"zero-service task marked success at {i}")
            if allow_t0_zero and abs(float(r.get("actual_episode_reward", 0.0))) > 1e-10:
                errs.append(f"zero-service reward nonzero at {i}")
            if r.get("avg_single_step_latency_ms") is not None:
                errs.append(f"zero-service latency not null at {i}")
        else:
            L = D / T
            logged_L = r.get("avg_single_step_latency_ms")
            if logged_L is None or abs(float(logged_L) - L) > TOL_LATENCY:
                errs.append(f"avg_single_step_latency mismatch at {i}")
        formula = k10a_reward_value(S, D, T)
        actual = float(r.get("actual_episode_reward", float("nan")))
        logged_formula = float(r.get("formula_episode_reward", float("nan")))
        max_reward_err = max(max_reward_err, abs(actual - formula))
        max_formula_err = max(max_formula_err, abs(logged_formula - formula))
        if abs(actual - formula) > TOL_REWARD:
            errs.append(f"actual reward formula mismatch at {i}: {actual} vs {formula}")
        if abs(logged_formula - formula) > TOL_REWARD:
            errs.append(f"logged formula mismatch at {i}: {logged_formula} vs {formula}")
        if r.get("sum_step_rewards") is not None:
            e = abs(float(r["sum_step_rewards"]) - actual)
            max_step_err = max(max_step_err, e)
            if e > 1e-7:
                errs.append(f"sum_step_rewards mismatch at {i}: {e}")
        if require_history:
            exp_before = float(sr_estimate(hist)[0])
            if abs(float(r.get("history_sr_before", exp_before)) - exp_before) > 1e-9:
                errs.append(f"history_sr_before mismatch at {i}: {r.get('history_sr_before')} vs {exp_before}")
            max_hist_before_err = max(max_hist_before_err, abs(float(r.get("history_sr_before", exp_before)) - exp_before))
            hist.append(1 if S else 0)
            exp_after = float(sr_estimate(hist)[0])
            if abs(float(r.get("history_sr_after", exp_after)) - exp_after) > 1e-9:
                errs.append(f"history_sr_after mismatch at {i}: {r.get('history_sr_after')} vs {exp_after}")
            max_hist_after_err = max(max_hist_after_err, abs(float(r.get("history_sr_after", exp_after)) - exp_after))
        if checkpoint_episode is not None:
            if r.get("checkpoint_episode") != checkpoint_episode:
                errs.append(f"checkpoint_episode mismatch at {i}: {r.get('checkpoint_episode')}")
        if checkpoint_sha256 is not None:
            if r.get("checkpoint_sha256") != checkpoint_sha256:
                errs.append(f"checkpoint_sha256 mismatch at {i}")
    metrics = compute_tasks_metrics(rows)
    return {
        "split": split,
        "n": len(rows),
        "n_expected": n_expected,
        "audit_pass": len(errs) == 0,
        "errors": errs[:20],
        "n_errors": len(errs),
        "max_actual_formula_error": max_reward_err,
        "max_logged_formula_error": max_formula_err,
        "max_sum_step_reward_error": max_step_err,
        "max_history_before_error": max_hist_before_err,
        "max_history_after_error": max_hist_after_err,
        "metrics": metrics,
    }


def require_field_set():
    return [
        "split", "algorithm", "strategy_name", "checkpoint_episode", "checkpoint_sha256",
        "task_index", "task_id", "success", "termination_reason", "navigation_steps",
        "valid_mec_service_count", "cumulative_e2e_ms", "avg_single_step_latency_ms",
        "actual_episode_reward", "formula_episode_reward", "sum_step_rewards",
        "reward_identity_error", "history_sr_before", "history_sr_after",
        "no_feasible_mec_count", "expert_selection_counts", "result_source", "reused_from",
    ]


def fmt_float(x, nd=None):
    if x is None:
        return "N/A"
    if nd is None:
        return str(x)
    return f"{float(x):.{nd}f}"

def select_best_checkpoint(entries):
    """Only criterion: highest full-precision Dev-300 mean K10-A reward.
    Exact ties keep the lower candidate episode (ascending episode pre-order)."""
    best = None
    for e in sorted(entries, key=lambda x: int(x["episode"])):
        if best is None or float(e["dev300_avg_reward"]) > float(best["dev300_avg_reward"]):
            best = e
    return best


def verify_checkpoint_sha(path, expected_sha256):
    actual = sha256_file(path)
    if expected_sha256 is not None and actual != expected_sha256:
        raise ValueError(f"checkpoint SHA256 mismatch for {path}: {actual} != {expected_sha256}")
    return actual
