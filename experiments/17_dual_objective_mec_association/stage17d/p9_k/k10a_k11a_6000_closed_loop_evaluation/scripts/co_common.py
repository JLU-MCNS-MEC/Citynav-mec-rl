#!/usr/bin/env python3
"""Shared constants, checkpoint resolution, task loading, extended metrics,
and row normalization for K10-A/K11-A 6000-Episode unified closed-loop
evaluation.

Strictly reuses the original K10-A reward implementation (k10_common.K10Reward
and ref_k10a) and the original state builders / frozen expert pool.  No
training code, reward, state space, action space or network is modified.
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
ROOT = HERE.parent
P9K = ROOT.parent
REPO = ROOT.parents[4]
CONFIG = json.loads((ROOT / "configs/config.json").read_text())

# Original import paths (same as historical K10/K11 evaluators).
for _p in [
    str(P9K / "k10_additive_single_step_latency/scripts"),
    str(P9K / "k11_expert_quality_prior/scripts"),
    str(P9K / "k11_expert_quality_prior/k11a_extension/scripts"),
    str(P9K / "dqn_comparison/scripts"),
    str(P9K / "k10_additive_single_step_latency/k10a_dev300_val_seen/scripts"),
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

from k10_common import (K10Reward, ref_k10a, D_REF_MS, K10_ALPHA, K10_BETA,
                        HIST_WINDOW, HIST_PRIOR_MEAN, HIST_PRIOR_WEIGHT,
                        HIST_CLIP_MIN, HIST_CLIP_MAX, sr_estimate)  # noqa: E402
import k_common as kc  # noqa: E402
import train17c as base  # noqa: E402

EXPERIMENTS = list(CONFIG["experiments"])
ALGOS = list(CONFIG["algorithms"])
ALGO_DISPLAY = dict(CONFIG["algorithm_display"])
FIXED = list(CONFIG["fixed_policies"])
FIXED_DISPLAY = dict(CONFIG["fixed_display"])
ALL_STRATEGIES = ALGOS + FIXED
CANDIDATE_EPISODES = [int(x) for x in CONFIG["candidate_episodes"]]
SEEDS = dict(CONFIG["seeds"])
SERVER_RUN_ROOT = Path(CONFIG["server_run_root"])
SERVER_LOG_ROOT = Path(CONFIG["server_log_dir"])
REPORTS_DIR = Path(CONFIG["reports_dir"])
DEV300_MANIFEST = Path(CONFIG["dev300"]["manifest"])
VAL_SEEN_MANIFEST = Path(CONFIG["val_seen"]["manifest"])
ENV_CONFIG_PATH = Path(CONFIG["env"]["config_path"])
NORM_FILE = Path(CONFIG["env"]["norm_file"])
POOL_VERSION = CONFIG["env"]["pool_version"]
POOL_CONFIG_PATH = Path(CONFIG["env"]["pool_config"])
DEPLOYMENT_FILE = Path(CONFIG["env"]["deployment_file"])
EXPERT_PRIOR_PATH = Path(CONFIG["quality"]["sr_prior"])
EXPERT_ORDER = list(CONFIG["quality"]["expert_order"])

K10A_ALPHA = 0.1
K10A_BETA = 0.9
K10A_D_REF_MS = 400.0
K10A_GAMMA = 1.0
TOL_REWARD = 1e-9
TOL_LATENCY = 1e-9

LCSR_THRESHOLDS = [80, 90, 100, 110, 120, 130, 140, 150, 160, 180,
                   200, 250, 300, 350, 400]
LCSR_PRIMARY = 120

REQUIRED_TASK_COLUMNS = [
    "experiment", "algorithm", "checkpoint_episode", "checkpoint_path",
    "task_id", "map_id", "success", "terminal_reason", "decision_steps",
    "valid_service_steps", "cumulative_e2e_latency_ms",
    "avg_single_step_latency_ms", "original_reward", "swse_contribution",
    "lcsr_120_contribution", "selected_mec_counts", "selected_expert_counts",
    "no_feasible_mec_count",
]


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def now_bjt() -> str:
    from datetime import datetime, timezone, timedelta
    return datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")


def write_json_atomic(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=_json_default) + "\n")
    os.replace(tmp, p)


def _json_default(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(type(x))


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    return x


def read_journal(path, drop_partial=False):
    p = Path(path)
    if not p.exists():
        return []
    data = p.read_bytes()
    if data and not data.endswith(b"\n"):
        if not drop_partial:
            raise ValueError(f"partial trailing line in {p}")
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


def load_tasks(split):
    if split == "dev300":
        raw = json.loads(DEV300_MANIFEST.read_text())
        tasks = list(raw["tasks"])
        mpath = DEV300_MANIFEST
        exp_msha = CONFIG["dev300"]["manifest_sha256"]
        exp_isha = CONFIG["dev300"]["task_ids_sha256"]
    elif split == "val_seen":
        raw = json.loads(VAL_SEEN_MANIFEST.read_text())
        tasks = [t for t in raw["tasks"] if t.get("split") == "val_seen"]
        mpath = VAL_SEEN_MANIFEST
        exp_msha = CONFIG["val_seen"]["manifest_sha256"]
        exp_isha = CONFIG["val_seen"]["task_ids_sha256"]
    else:
        raise ValueError(split)
    msha = sha256_file(mpath)
    ids_sha = hashlib.sha256("\n".join(str(t["episode_id"]) for t in tasks).encode()).hexdigest()
    if msha != exp_msha:
        raise RuntimeError(f"{split} manifest sha {msha} != registered {exp_msha}")
    if ids_sha != exp_isha:
        raise RuntimeError(f"{split} task ids sha {ids_sha} != registered {exp_isha}")
    return tasks, mpath, msha, ids_sha


def make_reward() -> K10Reward:
    """Exact original K10-A reward instance (unchanged)."""
    return K10Reward("K10-A", K10_ALPHA, K10_BETA, 0.0, K10A_D_REF_MS,
                     window=HIST_WINDOW, prior=HIST_PRIOR_WEIGHT)


def k10a_reward_value(success, d_ms, n_service) -> float:
    return float(ref_k10a(bool(success), float(d_ms), int(n_service)))


def checkpoint_path(experiment, strategy, episode):
    if experiment not in EXPERIMENTS:
        raise ValueError(experiment)
    if strategy not in ALGOS:
        raise ValueError(strategy)
    ep = int(episode)
    if ep > 6000 or ep not in CANDIDATE_EPISODES:
        raise ValueError(f"forbidden candidate episode {ep} (must be <=6000 and in {CANDIDATE_EPISODES})")
    src = CONFIG["checkpoint_sources"][experiment][strategy]
    if "ext_base" in src and ep in [int(x) for x in src.get("ext_episodes", [])]:
        base_dir = Path(src["ext_base"])
    else:
        base_dir = Path(src["base"])
        if "base_episodes" in src and ep not in [int(x) for x in src["base_episodes"]]:
            raise ValueError(f"episode {ep} not in base_episodes for {experiment}/{strategy}")
    p = base_dir / f"stage_{ep}.pt"
    if not p.exists():
        raise FileNotFoundError(p)
    return p


def historical_dev300_dir(experiment, strategy, episode):
    src = CONFIG["historical_dev300"].get(experiment, {}).get(strategy)
    if not src:
        return None
    if int(episode) in [int(x) for x in src.get("episodes", [])]:
        return Path(src["base"]) / f"ep{int(episode)}"
    return None


def historical_valseen_info(experiment, strategy):
    return CONFIG["historical_val_seen"].get(experiment, {}).get(strategy)


def fixed_source(strategy):
    return CONFIG["fixed_sources"][strategy]


def fixed_output_dir(strategy, split="val_seen"):
    if strategy == "raga_f1":
        return SERVER_RUN_ROOT / split / "fixed" / strategy
    return Path(fixed_source(strategy)["dir"])


def drl_output_dir(experiment, strategy, split, episode=None):
    if split == "dev300":
        return SERVER_RUN_ROOT / "dev300" / experiment / strategy / f"ep{int(episode)}"
    return SERVER_RUN_ROOT / "val_seen" / experiment / strategy


def compute_extended_metrics(rows):
    """Recompute all required basic/extended metrics from raw per-task rows."""
    n = len(rows)
    if n == 0:
        return {"n": 0}
    rewards = []
    succ = 0
    l_success = []
    c_success = []
    l_fail = []
    c_fail = []
    rew_succ = []
    rew_fail = []
    steps_succ = []
    steps_fail = []
    zero_service = 0
    lcsr_counts = {int(t): 0 for t in LCSR_THRESHOLDS}
    swse_contrib_sum = 0.0
    reward_success_contrib = 0.0
    reward_failure_contrib = 0.0
    lcsr_contrib_120 = 0.0
    for r in rows:
        S = bool(r["success"])
        T = int(r.get("valid_mec_service_count", r.get("valid_service_steps", 0)))
        D = float(r.get("cumulative_e2e_ms", r.get("cumulative_e2e_latency_ms", 0.0)))
        R = float(r.get("actual_episode_reward", r.get("original_reward", 0.0)))
        rewards.append(R)
        if T <= 0:
            zero_service += 1
            if S:
                raise ValueError("success with T=0")
            L = None
        else:
            L = D / T
            logged = r.get("avg_single_step_latency_ms")
            if logged is not None and abs(float(logged) - L) > 1e-7:
                raise ValueError(f"avg_single_step_latency mismatch: {logged} vs {L}")
        if S:
            succ += 1
            l_success.append(L)
            c_success.append(D)
            steps_succ.append(int(r.get("navigation_steps", r.get("decision_steps", -1))))
            rew_succ.append(R)
            reward_success_contrib += R
            swse_contrib_sum += R  # S_i*R_i = S_i*(1-0.9*L/400) since S_i*(0.1+0.9*(1-L/400)) = 1-0.9L/400
            for tau in LCSR_THRESHOLDS:
                if L <= float(tau):
                    lcsr_counts[int(tau)] += 1
            if L <= 120.0:
                lcsr_contrib_120 += 1.0
            # verify SWSE identity for every success task
            swse_i = 1.0 - 0.9 * L / 400.0
            if abs(swse_i - R) > 1e-7:
                raise ValueError(f"SWSE identity mismatch: {swse_i} vs R={R}")
        else:
            reward_failure_contrib += R
            rew_fail.append(R)
            steps_fail.append(int(r.get("navigation_steps", r.get("decision_steps", -1))))
            if L is not None:
                l_fail.append(L)
                c_fail.append(D)
    avg_reward = float(np.mean(rewards))
    sr = succ / n
    l_succ = float(np.mean(l_success)) if succ else None
    c_succ = float(np.mean(c_success)) if succ else None
    swse = float(swse_contrib_sum / n)
    out = {
        "n": n,
        "n_success": int(succ),
        "n_failure": int(n - succ),
        "n_zero_service": int(zero_service),
        "sr": sr,
        "sr_pct": sr * 100.0,
        "avg_reward": avg_reward,
        "success_avg_single_step_latency_ms": l_succ,
        "success_avg_cumulative_latency_ms": c_succ,
        "success_avg_cumulative_latency_s": (c_succ / 1000.0) if c_succ is not None else None,
        "swse": swse,
        "swse_x100": swse * 100.0,
        "swse_sr_times_latency_formula": (sr * (1.0 - 0.9 * l_succ / 400.0)) if l_succ is not None else None,
        "swse_formula_max_abs_diff": abs(swse - (sr * (1.0 - 0.9 * l_succ / 400.0))) if l_succ is not None else None,
        "lcsr_primary_tau_ms": 120,
        "lcsr_120": lcsr_counts[120] / n,
        "lcsr_120_pct": 100.0 * lcsr_counts[120] / n,
        "lcsr_curve_counts": lcsr_counts,
        "reward_success_contrib": reward_success_contrib / n,
        "reward_failure_contrib": reward_failure_contrib / n,
        "reward_contrib_sum": (reward_success_contrib + reward_failure_contrib) / n,
        "reward_contrib_sum_abs_diff_from_avg": abs((reward_success_contrib + reward_failure_contrib) / n - avg_reward),
        "swse_minus_reward_success_contrib": abs(swse - reward_success_contrib / n),
        "failure_reward_share": (reward_failure_contrib / (reward_success_contrib + reward_failure_contrib)) if (reward_success_contrib + reward_failure_contrib) != 0 else None,
        "success_conditional_avg_reward": float(np.mean(rew_succ)) if rew_succ else None,
        "failure_conditional_avg_reward": float(np.mean(rew_fail)) if rew_fail else None,
        "success_decision_steps_mean": float(np.mean(steps_succ)) if steps_succ else None,
        "failure_decision_steps_mean": float(np.mean(steps_fail)) if steps_fail else None,
        "failure_successful_service_latency_mean_ms": float(np.mean(l_fail)) if l_fail else None,
        "n_failure_with_services": len(l_fail),
        "failure_avg_cumulative_latency_ms_with_services": float(np.mean(c_fail)) if c_fail else None,
        "swse_contribution_sum_check": swse_contrib_sum / n,
        "lcsr_120_contribution_sum_check": lcsr_contrib_120 / n,
    }
    for tau in LCSR_THRESHOLDS:
        out[f"lcsr_{int(tau)}"] = lcsr_counts[int(tau)] / n
        out[f"lcsr_{int(tau)}_pct"] = 100.0 * lcsr_counts[int(tau)] / n
    return out


def lcsr_full_curve(rows, tau_max=400, step=1):
    n = len(rows)
    ls = []
    for r in rows:
        T = int(r.get("valid_mec_service_count", r.get("valid_service_steps", 0)))
        if bool(r["success"]) and T > 0:
            D = float(r.get("cumulative_e2e_ms", r.get("cumulative_e2e_latency_ms", 0.0)))
            ls.append(D / T)
    taus = list(range(0, int(tau_max) + 1, int(step)))
    arr = np.asarray(ls, np.float64)
    vals = [float(np.sum(arr <= t) / n) if n else None for t in taus]
    return taus, vals


def audit_rows(rows, tasks, split, checkpoint_episode=None, checkpoint_sha256=None,
               require_history=True, allow_t0_zero=True):
    """Independent per-task audit for one strategy/checkpoint journal.
    Supports historical K10/K11 rows and new unified rows."""
    errs = []
    n_expected = len(tasks)
    if len(rows) != n_expected:
        errs.append(f"row count {len(rows)} != expected {n_expected}")
    seen = set()
    hist = deque(maxlen=HIST_WINDOW)
    max_reward_err = 0.0
    max_logged_formula_err = 0.0
    max_step_err = 0.0
    max_hist_before_err = 0.0
    max_hist_after_err = 0.0
    any_hist = any(("history_sr_before" in r or "history_sr_after" in r) for r in rows)
    for i, r in enumerate(rows):
        tid = str(r.get("task_id", ""))
        if tid in seen:
            errs.append(f"duplicate task_id {tid} at {i}")
        seen.add(tid)
        if i < len(tasks):
            t = tasks[i]
            if tid != str(t["episode_id"]):
                errs.append(f"task order mismatch at {i}: {tid} != {t['episode_id']}")
            if int(r.get("task_index", -999)) != int(t["index"]):
                errs.append(f"task_index mismatch at {i}")
            if str(r.get("map", r.get("map_id"))) != str(t["map"]):
                errs.append(f"map mismatch at {i}")
        S = bool(r.get("success"))
        T = int(r.get("valid_mec_service_count", r.get("valid_service_steps", -1)))
        D = float(r.get("cumulative_e2e_ms", r.get("cumulative_e2e_latency_ms", float("nan"))))
        if not math.isfinite(D) or D < -1e-9:
            errs.append(f"bad cumulative latency at {i}: {D}")
        if T < 0:
            errs.append(f"negative T at {i}: {T}")
        if S and T <= 0:
            errs.append(f"success with T<=0 at {i}")
        if T <= 0:
            if S:
                errs.append(f"zero-service task marked success at {i}")
            if allow_t0_zero and abs(float(r.get("actual_episode_reward", r.get("original_reward", 0.0)))) > 1e-10:
                errs.append(f"zero-service reward nonzero at {i}")
            if r.get("avg_single_step_latency_ms") is not None:
                errs.append(f"zero-service latency not null at {i}")
        else:
            L = D / T
            logged_L = r.get("avg_single_step_latency_ms")
            if logged_L is None or abs(float(logged_L) - L) > TOL_LATENCY:
                errs.append(f"avg_single_step_latency mismatch at {i}")
        formula = k10a_reward_value(S, D, T)
        actual = float(r.get("actual_episode_reward", r.get("original_reward", float("nan"))))
        max_reward_err = max(max_reward_err, abs(actual - formula))
        if abs(actual - formula) > 1e-7:
            errs.append(f"actual reward formula mismatch at {i}: {actual} vs {formula}")
        if r.get("formula_episode_reward") is not None:
            logged_formula = float(r["formula_episode_reward"])
            max_logged_formula_err = max(max_logged_formula_err, abs(logged_formula - formula))
            if abs(logged_formula - formula) > 1e-7:
                errs.append(f"logged formula mismatch at {i}: {logged_formula} vs {formula}")
        if r.get("sum_step_rewards") is not None:
            e = abs(float(r["sum_step_rewards"]) - actual)
            max_step_err = max(max_step_err, e)
            if e > 1e-6:
                errs.append(f"sum_step_rewards mismatch at {i}: {e}")
        if require_history and any_hist:
            exp_before = float(sr_estimate(hist)[0])
            got_before = float(r.get("history_sr_before", exp_before))
            max_hist_before_err = max(max_hist_before_err, abs(got_before - exp_before))
            if abs(got_before - exp_before) > 1e-9:
                errs.append(f"history_sr_before mismatch at {i}: {got_before} vs {exp_before}")
            hist.append(1 if S else 0)
            exp_after = float(sr_estimate(hist)[0])
            got_after = float(r.get("history_sr_after", exp_after))
            max_hist_after_err = max(max_hist_after_err, abs(got_after - exp_after))
            if abs(got_after - exp_after) > 1e-9:
                errs.append(f"history_sr_after mismatch at {i}: {got_after} vs {exp_after}")
        if checkpoint_episode is not None and r.get("checkpoint_episode") != int(checkpoint_episode):
            errs.append(f"checkpoint_episode mismatch at {i}: {r.get('checkpoint_episode')}")
        if checkpoint_sha256 is not None and r.get("checkpoint_sha256") != checkpoint_sha256:
            errs.append(f"checkpoint_sha mismatch at {i}: {r.get('checkpoint_sha256')}")
    if n_expected == len(rows) and len(tasks) > 0:
        expected_ids = {str(t["episode_id"]) for t in tasks}
        if seen != expected_ids:
            errs.append("task_id set mismatch")
    try:
        metrics = compute_extended_metrics(rows) if rows else {"n": 0}
    except Exception as e:
        errs.append(f"metric recompute error: {e}")
        metrics = {"n": len(rows)}
    return {
        "split": split,
        "n": len(rows),
        "n_expected": n_expected,
        "audit_pass": len(errs) == 0,
        "n_errors": len(errs),
        "errors": errs[:20],
        "max_actual_formula_error": max_reward_err,
        "max_logged_formula_error": max_logged_formula_err,
        "max_sum_step_reward_error": max_step_err,
        "max_history_before_error": max_hist_before_err,
        "max_history_after_error": max_hist_after_err,
        "metrics": metrics,
    }


def canonical_task_row(row, experiment, algorithm_display, checkpoint_episode,
                       checkpoint_path_str, is_fixed=False):
    """Convert a raw journal row into the required unified per-task schema.
    Unrecoverable historical fields are explicitly marked 'UNAVAILABLE'."""
    S = bool(row.get("success"))
    T = int(row.get("valid_mec_service_count", row.get("valid_service_steps", 0)))
    D = float(row.get("cumulative_e2e_ms", row.get("cumulative_e2e_latency_ms", 0.0)))
    R = float(row.get("actual_episode_reward", row.get("original_reward", 0.0)))
    L = (D / T) if T > 0 else None
    exp_out = "SHARED" if is_fixed else experiment
    selected_mec = row.get("selected_mec_counts", None)
    if selected_mec is None:
        selected_mec = "UNAVAILABLE"
    expert_counts = row.get("selected_expert_counts", row.get("expert_selection_counts", None))
    if expert_counts is None:
        expert_counts = "UNAVAILABLE"
    return {
        "experiment": exp_out,
        "algorithm": algorithm_display,
        "checkpoint_episode": ("" if is_fixed else int(checkpoint_episode)),
        "checkpoint_path": ("" if is_fixed else str(checkpoint_path_str or "")),
        "task_id": str(row.get("task_id")),
        "map_id": str(row.get("map", row.get("map_id"))),
        "success": int(S),
        "terminal_reason": str(row.get("terminal_reason", row.get("termination_reason", row.get("failure", "")))),
        "decision_steps": int(row.get("navigation_steps", row.get("decision_steps", -1))),
        "valid_service_steps": int(T),
        "cumulative_e2e_latency_ms": D,
        "avg_single_step_latency_ms": ("" if L is None else L),
        "original_reward": R,
        "swse_contribution": (R if S else 0.0),
        "lcsr_120_contribution": (1.0 if (S and L is not None and L <= 120.0) else 0.0),
        "selected_mec_counts": (json.dumps(selected_mec, ensure_ascii=False, sort_keys=True)
                                if isinstance(selected_mec, dict) else str(selected_mec)),
        "selected_expert_counts": (json.dumps(expert_counts, ensure_ascii=False, sort_keys=True)
                                   if isinstance(expert_counts, dict) else str(expert_counts)),
        "no_feasible_mec_count": int(row.get("no_feasible_mec_count", 0)),
    }


def select_c1(entries):
    """Unified pre-registered C1 rule:
    max full-precision Dev-300 mean original K10-A reward;
    exact ties -> higher SR -> lower successful mean single-step latency ms ->
    lower episode -> fixed algorithm display order.
    entries: list of dicts with keys episode, dev300_avg_reward, sr,
    success_avg_single_step_latency_ms, strategy/order."""
    order = {name: i for i, name in enumerate(CONFIG["unified_c1_tie_rule"]["fixed_algorithm_order"])}
    def key(e):
        L = e.get("success_avg_single_step_latency_ms", e.get("dev300_success_avg_single_step_latency_ms"))
        L = float("inf") if L is None else float(L)
        sr = e.get("sr", e.get("dev300_sr"))
        sr = 0.0 if sr is None else float(sr)
        rw = e.get("dev300_avg_reward", e.get("avg_reward"))
        return (-float(rw), -sr, L, int(e["episode"]), order.get(e.get("display", ""), 999))
    return sorted(entries, key=key)[0]
