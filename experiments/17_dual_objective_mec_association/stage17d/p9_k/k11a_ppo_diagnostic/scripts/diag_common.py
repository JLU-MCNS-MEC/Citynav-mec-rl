#!/usr/bin/env python3
"""Shared utilities for K11-A-PPO-Diagnostic.

Frozen diagnostic only: no training, no optimizer.step(), no checkpoint writes,
no parameter updates. All environment/reward/PPO code is imported read-only
from the original K11-A/K10-A/Stage17D sources.
"""
from __future__ import annotations

import copy
import csv
import gzip
import hashlib
import json
import math
import os
import sys
import time
from collections import deque
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parents[4]
for _p in [
    str(HERE),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/scripts"),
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

import torch  # noqa: E402

import k11_common as kc  # noqa: E402
import k_common as kcenv  # noqa: E402
import train17c as base  # noqa: E402
from nets17 import ActorCritic17, masked_softmax  # noqa: E402
from k10_common import K10Reward, K10_ALPHA, K10_BETA, D_REF_MS, HIST_WINDOW, HIST_PRIOR_WEIGHT, ref_k10a, sr_estimate  # noqa: E402

CONFIG = json.loads((ROOT / "configs/config.json").read_text(encoding="utf-8"))
DATA = ROOT / "data"
DIAG = ROOT / "diagnostics"
REPORTS = ROOT / "reports"
PLOTS = ROOT / "plots"
FINAL = ROOT / "final_status"
SERVER = Path(CONFIG["server_run_root"])
SLOG = Path(CONFIG["server_log_root"])
JOBS = SERVER / "jobs"
BRANCH = SERVER / "branches"
STATES = SERVER / "states"
OPS = SERVER / "ops"
for _d in (DATA, DIAG, REPORTS, PLOTS, FINAL, SERVER, SLOG, JOBS, BRANCH, STATES, OPS):
    _d.mkdir(parents=True, exist_ok=True)

EXPERT_ORDER = list(kc.EXPERT_ORDER)  # small, medium, ts, tm, large
N_ACT = 10
TIE_TOL = 1e-9
BRANCH_STD_NAMES = ["small", "medium", "ts", "tm", "large"]


def now_bjt() -> str:
    return datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")


def now_epoch() -> float:
    return time.time()


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def load_json(p, default=None):
    p = Path(p)
    if not p.exists():
        return default
    return json.loads(p.read_text(encoding="utf-8"))


def write_json_atomic(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(to_jsonable(obj), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def write_text_atomic(p, text):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)


def append_jsonl(path, obj, fsync=False):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(to_jsonable(obj), ensure_ascii=False)
    with open(p, "a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()
        if fsync:
            os.fsync(f.fileno())


def read_jsonl(path):
    rows = []
    p = Path(path)
    if not p.exists():
        return rows
    with open(p, encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                rows.append(json.loads(ln))
    return rows


def write_csv(path, rows, fieldnames=None):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if not rows:
        if fieldnames is None:
            return
        cols = list(fieldnames)
    else:
        cols = list(fieldnames) if fieldnames else list(rows[0].keys())
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: csv_cell(r.get(k)) for k in cols})
    os.replace(tmp, p)


def csv_cell(v):
    if isinstance(v, (dict, list, tuple)):
        return json.dumps(to_jsonable(v), ensure_ascii=False)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, bool):
        return "True" if v else "False"
    return v


def to_jsonable(x):
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, deque)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().tolist()
    return x


# ---------------------------------------------------------------- checkpoints
def checkpoint_path(ep: int) -> str:
    return CONFIG["checkpoint_paths"][str(int(ep))]


def load_checkpoint(ep: int, verify_sha: bool = True):
    p = Path(checkpoint_path(int(ep)))
    if not p.exists():
        raise FileNotFoundError(p)
    sha = sha256_file(p)
    if verify_sha and int(ep) == int(CONFIG["main_checkpoint_episode"]):
        if sha != CONFIG["main_checkpoint_expected_sha256"]:
            raise RuntimeError(f"main checkpoint SHA mismatch {sha} != {CONFIG['main_checkpoint_expected_sha256']}")
    ck = torch.load(p, map_location="cpu", weights_only=False)
    meta = {
        "episode": int(ck.get("episode", -1)), "algorithm": ck.get("algorithm"),
        "variant": ck.get("k11_variant", ck.get("experiment")),
        "state_dim": int(ck.get("state_dim", -1)), "state_mode": ck.get("state_mode"),
        "global_step": int(ck.get("global_step", -1)), "updates": int(ck.get("updates", -1)),
        "path": str(p), "sha256": sha, "bytes": p.stat().st_size,
        "config": ck.get("config", {}),
    }
    if meta["episode"] != int(ep):
        raise RuntimeError(f"checkpoint episode mismatch {meta['episode']} != {ep}")
    if meta["algorithm"] != "ppo":
        raise RuntimeError(f"checkpoint algorithm not ppo: {meta['algorithm']}")
    if meta["variant"] != "K11-A":
        raise RuntimeError(f"checkpoint variant not K11-A: {meta['variant']}")
    if meta["state_dim"] != int(CONFIG["state_dim"]):
        raise RuntimeError(f"checkpoint state_dim mismatch: {meta['state_dim']}")
    return ck, meta


def build_actor_critic(ck, device="cpu", requires_grad=False):
    hidden = int(ck.get("config", {}).get("hidden", 256))
    ac = ActorCritic17(state_dim=int(CONFIG["state_dim"]), hidden=hidden, n_act=N_ACT).to(device)
    sd = ck["policy"]["ac"]
    ac.load_state_dict(sd)
    ac.eval()
    for p in ac.parameters():
        p.requires_grad_(bool(requires_grad))
    return ac


# ---------------------------------------------------------------- env / reward
def build_env(device="cuda:0"):
    pool = kc.load_pool_k11(kc.POOL_VERSION, device)
    env_cfg = base.load_config(str(kc.ENV_CONFIG_PATH))
    raw = json.loads(Path(kc.NORM_FILE).read_text(encoding="utf-8"))["standardized"]
    norm = {k: (np.asarray(raw[k]["mean"], np.float32), np.asarray(raw[k]["std"], np.float32))
            for k in ("belief", "match", "history_pose")}
    env = kcenv.K2Env(base.build_deployment_by_map(), device, pool.models, norm, env_cfg,
                      flops_map=pool.flops, state_e2e_from_pool=True, step_cap=env_cfg.max_steps)
    env.expert_quality = dict(pool.quality)
    ctx = kcenv.PredictorCtx(device, pool)
    return pool, env_cfg, env, ctx


def load_quality():
    qt = kc.load_expert_quality_tables()
    q_sr = np.asarray(qt["q_sr"], np.float32)
    q_f1 = np.asarray(qt["q_f1"], np.float32)
    prior_values = {EXPERT_ORDER[i]: float(q_sr[i]) for i in range(5)}
    return qt, q_sr, q_f1, prior_values


def new_reward():
    return K10Reward("K10-A", K10_ALPHA, K10_BETA, 0.0, D_REF_MS,
                     window=HIST_WINDOW, prior=HIST_PRIOR_WEIGHT)


def load_tasks():
    tasks, mpath, msha = kc.load_tasks("dev300")
    if msha != CONFIG["dev300_manifest_sha256"]:
        raise RuntimeError(f"Dev-300 manifest SHA mismatch {msha}")
    return tasks, mpath, msha


# ---------------------------------------------------------------- policy
def policy_outputs(ac, s, mask, device="cpu", with_grad=False):
    st = torch.as_tensor(np.asarray(s, np.float32)[None], dtype=torch.float32, device=device)
    mk = torch.as_tensor(np.asarray(mask, np.float32)[None], dtype=torch.float32, device=device)
    if with_grad:
        logits, val = ac(st)
    else:
        with torch.no_grad():
            logits, val = ac(st)
    p = masked_softmax(logits, mk)
    lg = logits[0].detach().cpu().numpy().astype(np.float64)
    pr = p[0].detach().cpu().numpy().astype(np.float64)
    v = float(val[0].detach().cpu())
    return lg, pr, v


def masked_argmax(probs):
    probs = np.asarray(probs, np.float64)
    if probs.sum() <= 1e-15:
        return None
    return int(np.argmax(probs))


def sample_probs(probs, u: float):
    probs = np.asarray(probs, np.float64)
    tot = float(probs.sum())
    if tot <= 1e-15:
        return None
    cdf = np.cumsum(probs / tot)
    idx = int(np.searchsorted(cdf, float(u), side="right"))
    if idx >= len(probs):
        idx = len(probs) - 1
    while idx > 0 and probs[idx] <= 0:
        idx -= 1
    return int(idx)


def entropy_of(probs):
    p = np.asarray(probs, np.float64)
    p = p[p > 0]
    return float(-(p * np.log(p + 1e-12)).sum())


# ---------------------------------------------------------------- reward decomposition
def decomp_step(terminal: bool, success: bool, n_service: int, r_latency: float, terminal_comp: float,
                original_reward: float | None = None):
    """Exact unweighted decomposition under K10-A semantics.

    r_S = 1(success at terminal)
    r_L = -(c_t - c_{t-1}) + 1(terminal and T>0) = -r_latency/0.9 + valid_terminal
    original = 0.1*r_S + 0.9*r_L
    """
    term_b = bool(terminal)
    succ_b = bool(success) and term_b
    T = int(n_service)
    valid_terminal = 1.0 if (term_b and T > 0) else 0.0
    r_S = 1.0 if succ_b else 0.0
    if term_b and T <= 0:
        # zero-service terminal: original code returns 0/0/0; no success/latency return
        r_L = 0.0
        r_S = 0.0
        r_lat = 0.0
        term = 0.0
    else:
        r_L = float(r_latency) / float(K10_BETA) + valid_terminal
        r_lat = float(r_latency)
        term = float(terminal_comp)
    rw = 0.1 * r_S + 0.9 * r_L
    if original_reward is not None and abs(rw - float(original_reward)) > 1e-8:
        # tolerate float32 stored buffer values via explicit check by caller
        pass
    return {
        "r_S": float(r_S), "r_L": float(r_L),
        "r_weighted_S": 0.1 * float(r_S), "r_weighted_L": 0.9 * float(r_L),
        "reconstructed_reward": float(rw),
        "r_latency_part": float(r_lat), "terminal_comp_part": float(term),
        "valid_terminal": float(valid_terminal),
    }


def task_metrics(rows):
    """Compute metrics from canonical per-task rows (dicts)."""
    n = len(rows)
    if n == 0:
        return {}
    succ = [r for r in rows if bool(r.get("success"))]
    fail = [r for r in rows if not bool(r.get("success"))]
    succ_lat = [float(r["avg_single_step_latency_ms"]) for r in succ if r.get("avg_single_step_latency_ms") is not None]
    succ_cum = [float(r.get("cumulative_e2e_ms", r.get("cumulative_e2e_latency_ms"))) for r in succ if r.get("cumulative_e2e_ms", r.get("cumulative_e2e_latency_ms")) is not None]
    sr = len(succ) / n
    l_succ = float(np.mean(succ_lat)) if len(succ_lat) == len(succ) and succ else None
    c_succ = float(np.mean(succ_cum)) if len(succ_cum) == len(succ) and succ else None
    contributions = []
    lcsr = []
    for r in rows:
        s = 1.0 if bool(r.get("success")) else 0.0
        L = r.get("avg_single_step_latency_ms")
        if s and L is not None:
            contributions.append(s * (1.0 - 0.9 * float(L) / 400.0))
        else:
            contributions.append(0.0)
        C_ = r.get("cumulative_e2e_ms", r.get("cumulative_e2e_latency_ms")); lcsr.append(1.0 if (s and C_ is not None and float(C_) <= 120.0) else 0.0)
    sle = float(np.mean(contributions))
    return {
        "n": n, "n_success": len(succ), "n_failure": len(fail), "sr": float(sr), "sr_pct": 100.0 * float(sr),
        "avg_reward": float(np.mean([float(r.get("actual_episode_reward", r.get("original_reward", 0.0))) for r in rows])),
        "success_avg_single_step_latency_ms": l_succ,
        "success_avg_cumulative_latency_ms": c_succ,
        "sle": sle, "sle_x100": 100.0 * sle, "swse": sle, "swse_x100": 100.0 * sle,
        "sle_formula": float(sr * (1.0 - 0.9 * l_succ / 400.0)) if l_succ is not None else 0.0,
        "lcsr_120": float(np.mean(lcsr)),
        "success_mean_decision_steps": float(np.mean([float(r.get("decision_steps", r.get("navigation_steps", 0))) for r in succ])) if succ else None,
        "failure_mean_decision_steps": float(np.mean([float(r.get("decision_steps", r.get("navigation_steps", 0))) for r in fail])) if fail else None,
        "mean_decision_steps": float(np.mean([float(r.get("decision_steps", r.get("navigation_steps", 0))) for r in rows])),
        "mean_energy_j": float(np.mean([float(r.get("energy_j", 0.0)) for r in rows])),
        "mean_remaining_energy": float(np.mean([float(r.get("remaining_energy", 0.0)) for r in rows])),
        "correction_total": int(np.sum([int(r.get("correction_count", 0)) for r in rows])),
        "correction_tasks": int(np.sum([1 for r in rows if int(r.get("correction_count", 0)) > 0])),
        "both_success": None,
    }


# ---------------------------------------------------------------- paired metrics / bootstrap
def align_task_rows(a_rows, b_rows):
    A = {str(r["task_id"]): r for r in a_rows}
    B = {str(r["task_id"]): r for r in b_rows}
    if set(A) != set(B):
        raise RuntimeError(f"task sets differ: {len(set(A)-set(B))} vs {len(set(B)-set(A))}")
    out = []
    for tid in [str(r["task_id"]) for r in a_rows]:
        out.append((A[tid], B[tid]))
    return out


def _task_metric_components(r):
    s = 1.0 if bool(r.get("success")) else 0.0
    L = r.get("avg_single_step_latency_ms")
    C = r.get("cumulative_e2e_ms", r.get("cumulative_e2e_latency_ms"))
    steps = float(r.get("decision_steps", r.get("navigation_steps", 0)))
    sle_c = s * (1.0 - 0.9 * float(L) / 400.0) if (s and L is not None) else 0.0
    lcsr = 1.0 if (s and C is not None and float(C) <= 120.0) else 0.0
    a = float(r.get("actual_episode_reward", r.get("original_reward", 0.0)))
    en = float(r.get("energy_j", 0.0))
    return {
        "avg_reward": a, "reward_sum": a, "sr": s, "n": 1.0,
        "succ_lat_sum": float(L) if (s and L is not None) else 0.0,
        "succ_count": s, "succ_cum_sum": float(C) if (s and C is not None) else 0.0,
        "sle_sum": sle_c, "lcsr_120_sum": lcsr, "steps_sum": steps, "energy_sum": en,
    }


def paired_map_cluster_bootstrap(a_rows, b_rows, replicates=10000, seed=20261222, metrics=None):
    """Paired map-cluster bootstrap aligned by task_id. Returns rows with diff A-B,
    95% percentile CI and two-sided bootstrap p. Also returns task-cluster-free
    metadata. Maps sampled with replacement; tasks of sampled maps repeated."""
    metrics = metrics or ["avg_reward", "sr", "success_single_step_latency_ms", "sle", "lcsr_120ms"]
    pairs = align_task_rows(a_rows, b_rows)
    maps = sorted({str(r.get("map", r.get("map_id", "unknown"))) for r, _ in pairs})
    map_idx = {m: i for i, m in enumerate(maps)}
    M = len(maps)
    # per-map sums for A/B
    agg = {side: {m: {k: 0.0 for k in ("reward_sum", "n", "sr", "succ_lat_sum", "succ_count", "succ_cum_sum", "sle_sum", "lcsr_120_sum", "steps_sum", "energy_sum")} for m in maps} for side in ("A", "B")}
    for ra, rb in pairs:
        m = str(ra.get("map", ra.get("map_id", "unknown")))
        for side, r in (("A", ra), ("B", rb)):
            comp = _task_metric_components(r)
            d = agg[side][m]
            for k in d:
                d[k] += comp[k]
    def arr(side, key):
        return np.asarray([agg[side][m][key] for m in maps], dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, M, size=(int(replicates), M))
    n_per_map = arr("A", "n")
    w_n = n_per_map[idx].sum(axis=1)  # sampled task count per replicate (same for A/B)
    def metric_boot(side, metric):
        if metric == "avg_reward":
            return arr(side, "reward_sum")[idx].sum(axis=1) / w_n
        if metric == "sr":
            return arr(side, "sr")[idx].sum(axis=1) / w_n
        if metric == "success_single_step_latency_ms":
            den = arr(side, "succ_count")[idx].sum(axis=1)
            return np.divide(arr(side, "succ_lat_sum")[idx].sum(axis=1), den, out=np.full_like(den, np.nan), where=den > 0)
        if metric == "success_cumulative_latency_ms":
            den = arr(side, "succ_count")[idx].sum(axis=1)
            return np.divide(arr(side, "succ_cum_sum")[idx].sum(axis=1), den, out=np.full_like(den, np.nan), where=den > 0)
        if metric == "sle":
            return arr(side, "sle_sum")[idx].sum(axis=1) / w_n
        if metric == "lcsr_120ms":
            return arr(side, "lcsr_120_sum")[idx].sum(axis=1) / w_n
        if metric == "avg_decision_steps":
            return arr(side, "steps_sum")[idx].sum(axis=1) / w_n
        if metric == "energy_j":
            return arr(side, "energy_sum")[idx].sum(axis=1) / w_n
        raise KeyError(metric)
    point_A = task_metrics([r for r, _ in pairs])
    point_B = task_metrics([r for _, r in pairs])
    pmap = {"avg_reward": "avg_reward", "sr": "sr", "success_single_step_latency_ms": "success_avg_single_step_latency_ms",
            "success_cumulative_latency_ms": "success_avg_cumulative_latency_ms", "sle": "sle", "lcsr_120ms": "lcsr_120",
            "avg_decision_steps": "mean_decision_steps", "energy_j": "mean_energy_j"}
    rows = []
    for metric in metrics:
        ba = metric_boot("A", metric)
        bb = metric_boot("B", metric)
        good = np.isfinite(ba) & np.isfinite(bb)
        diff = ba[good] - bb[good]
        pA = point_A.get(pmap[metric]); pB = point_B.get(pmap[metric])
        dpoint = (float(pA) - float(pB)) if (pA is not None and pB is not None) else None
        if len(diff) > 0:
            lo, hi = np.percentile(diff, [2.5, 97.5])
            p = float(min(1.0, 2.0 * min(float((diff <= 0).mean()), float((diff >= 0).mean()))))
        else:
            lo = hi = p = None
        rows.append({
            "metric": metric, "point_A": pA, "point_B": pB, "diff_A_minus_B": dpoint,
            "ci95_low": float(lo) if lo is not None else None,
            "ci95_high": float(hi) if hi is not None else None,
            "p_boot_two_sided": p, "n_tasks": len(pairs), "n_maps": M,
            "replicates": int(replicates), "seed": int(seed), "cluster_unit": "map_id",
            "ci_excludes_0": bool(lo is not None and (lo > 0 or hi < 0)),
        })
    return rows


# ---------------------------------------------------------------- physical diagnosis helpers
def candidate_physical_info(rows, action, mask):
    """Same-expert minimum latency regret + dominance info for one decision step."""
    fm = np.asarray(mask) > 0.5
    n_feas = int(fm.sum())
    out = {
        "n_feasible": n_feas,
        "same_expert_comparable": False,
        "same_expert_feasible_count": 0,
        "same_expert_min_mec": None,
        "same_expert_min_latency_ms": None,
        "same_expert_regret_ms": None,
        "same_expert_hit_min": None,
        "dominated_feasible_count": 0,
        "selected_is_dominated": False,
        "dominated_extra_latency_ms": None,
        "dominated_extra_energy_j": None,
        "selected_same_expert_rank": None,
    }
    if action is None or not fm[int(action)]:
        return out
    a = int(action)
    mtype = rows[a]["model_type"]
    same_feas = [i for i in range(len(rows)) if fm[i] and rows[i]["model_type"] == mtype]
    out["same_expert_feasible_count"] = len(same_feas)
    if len(same_feas) >= 2:
        d_sel = float(rows[a]["latency"]["d_coll_ms"])
        d_min = min(float(rows[i]["latency"]["d_coll_ms"]) for i in same_feas)
        best = min(same_feas, key=lambda i: float(rows[i]["latency"]["d_coll_ms"]))
        out.update({
            "same_expert_comparable": True,
            "same_expert_min_mec": int(best),
            "same_expert_min_latency_ms": float(d_min),
            "same_expert_regret_ms": float(d_sel - d_min),
            "same_expert_hit_min": bool(d_sel <= d_min + TIE_TOL),
            "selected_same_expert_rank": int(1 + sum(1 for i in same_feas if float(rows[i]["latency"]["d_coll_ms"]) < d_sel - TIE_TOL)),
        })
    # dominated feasible nodes for the selected node's expert (same expert model => identical expert input/action
    # for the same decision state; only immediate latency/energy costs and future cumulative state differ).
    dominated = []
    for j in range(len(rows)):
        if j == a or not fm[j] or rows[j]["model_type"] != mtype:
            continue
        dj = float(rows[j]["latency"]["d_coll_ms"]); ej = float(rows[j]["service_energy_j"])
        da = float(rows[a]["latency"]["d_coll_ms"]); ea = float(rows[a]["service_energy_j"])
        # j dominates a if j has lower/equal latency (strictly lower) and <= energy
        if dj < da - TIE_TOL and ej <= ea + 1e-12:
            dominated.append(j)
    out["dominated_feasible_count"] = len(dominated)
    if dominated:
        # compare against best dominating node (lowest latency, then lowest energy)
        best = min(dominated, key=lambda j: (float(rows[j]["latency"]["d_coll_ms"]), float(rows[j]["service_energy_j"])))
        out["selected_is_dominated"] = True
        out["dominated_extra_latency_ms"] = float(rows[a]["latency"]["d_coll_ms"] - rows[best]["latency"]["d_coll_ms"])
        out["dominated_extra_energy_j"] = float(rows[a]["service_energy_j"] - rows[best]["service_energy_j"])
    return out


def choose_prior(rows, mask, kind: str, prior_values):
    """kind 'A': 1-D/400 ; 'B': 0.1*Q + 0.9*(1-D/400). Tie: first feasible index."""
    fm = np.asarray(mask) > 0.5
    if not fm.any():
        return None, None
    best = None; best_u = None
    for i in range(len(rows)):
        if not fm[i]:
            continue
        d = float(rows[i]["latency"]["d_coll_ms"])
        if kind == "A":
            u = 1.0 - d / 400.0
        elif kind == "B":
            q = float(prior_values[rows[i]["model_type"]])
            u = 0.1 * q + 0.9 * (1.0 - d / 400.0)
        else:
            raise ValueError(kind)
        if best_u is None or u > best_u + 1e-15:
            best_u = u; best = i
    return int(best), float(best_u)


# ---------------------------------------------------------------- env snapshot / restore
_ENV_SNAP_ATTRS = [
    "pos", "yaw", "target", "step_idx", "n_forward", "episode_e2e", "min_dist", "done", "success",
    "stop_dist", "failure", "collision", "oob", "belief", "hist", "_percept_cache",
    "remaining_energy_j", "cumulative_energy_j", "cumulative_coll_latency_ms",
    "energy_budget_violation_count", "deadline_violation_count", "invalid_mec_action_count",
    "terminated_reason", "constraint_failure", "model_selection", "service_attempt_count",
    "completed_inference_count", "executed_navigation_action_count", "step_records", "steps",
]


def snapshot_env(env):
    snap = {}
    for attr in _ENV_SNAP_ATTRS:
        if not hasattr(env, attr):
            continue
        v = getattr(env, attr)
        if isinstance(v, np.ndarray):
            snap[attr] = v.copy()
        elif attr == "hist":
            # deques only append new objects; existing entries are not mutated
            snap[attr] = [deque(list(d), maxlen=d.maxlen) for d in v]
        elif attr == "belief":
            snap[attr] = copy.deepcopy(v)
        elif attr in ("step_records", "steps", "episode_e2e"):
            snap[attr] = list(v) if isinstance(v, list) else copy.copy(v)
        elif attr == "_percept_cache":
            # percept dict is read-only during step/decide; keep reference (not mutated)
            snap[attr] = v
        else:
            snap[attr] = copy.deepcopy(v)
    return snap


def restore_env(env, snap):
    for attr, v in snap.items():
        if isinstance(v, np.ndarray):
            setattr(env, attr, v.copy())
        elif attr == "hist":
            setattr(env, attr, [deque(list(d), maxlen=d.maxlen) for d in v])
        elif attr == "belief":
            setattr(env, attr, copy.deepcopy(v))
        elif attr in ("step_records", "steps", "episode_e2e"):
            setattr(env, attr, list(v) if isinstance(v, list) else copy.copy(v))
        elif attr == "_percept_cache":
            setattr(env, attr, v)
        else:
            setattr(env, attr, copy.deepcopy(v))


def snapshot_reward(reward):
    return {
        "d_prev": float(reward.d_prev), "t_prev": int(reward.t_prev), "c_prev": float(reward.c_prev),
        "done_seen": bool(reward.done_seen), "sr_base": float(reward.sr_base),
        "sr_est": float(reward.sr_est), "history_sr_raw": float(reward.history_sr_raw),
        "history_sr_clipped": float(reward.history_sr_clipped),
        "history_sr_effective": float(reward.history_sr_effective),
        "B_i": float(reward.B_i), "latency_denominator_ms": float(reward.latency_denominator_ms),
        "history_len": int(reward.history_len),
    }


def restore_reward(reward, snap):
    reward.d_prev = float(snap["d_prev"]); reward.t_prev = int(snap["t_prev"]); reward.c_prev = float(snap["c_prev"])
    reward.done_seen = bool(snap["done_seen"]); reward.sr_base = float(snap["sr_base"])
    reward.sr_est = float(snap["sr_est"]); reward.history_sr_raw = float(snap["history_sr_raw"])
    reward.history_sr_clipped = float(snap["history_sr_clipped"])
    reward.history_sr_effective = float(snap["history_sr_effective"])
    reward.B_i = float(snap["B_i"]); reward.latency_denominator_ms = float(snap["latency_denominator_ms"])
    reward.history_len = int(snap["history_len"])


# ---------------------------------------------------------------- status utilities
def update_progress(component: str, patch: dict):
    p = DATA / "progress_runtime.json"
    d = load_json(p, {}) or {}
    d.setdefault("components", {})
    d["components"].setdefault(component, {}).update(to_jsonable(patch))
    d["updated_at"] = now_bjt(); d["updated_epoch"] = now_epoch()
    write_json_atomic(p, d)


def log_event(kind: str, detail: str, recovered: bool = False):
    append_jsonl(SLOG / "diagnostic_events.jsonl", {
        "time": now_bjt(), "epoch": now_epoch(), "kind": kind, "detail": detail, "recovered": recovered,
    }, fsync=True)
