#!/usr/bin/env python3
"""K11 metrics, LCSR curves, journal audit and deterministic selection helpers.

All latency metrics use task-equal means:
  avg_reward = mean_i G_i over ALL tasks (failures and zero-service included)
  SR = N_success / N
  successful avg single-step latency = mean_{i:S_i=1} (D_i / T_i)
  successful avg cumulative latency = mean_{i:S_i=1} D_i (ms / 1000 s)
  LCSR(tau) = (1/N) * count_i [S_i=1 and T_i>0 and D_i/T_i <= tau]
"""
from __future__ import annotations

import json
import math
import os
from collections import deque
from pathlib import Path

import numpy as np

from k11_common import load_tasks, DEV300_MANIFEST, VAL_SEEN_MANIFEST, EXPERT_ORDER
from k10_common import ref_k10a, sr_estimate

TAUS_DEFAULT = (100, 120, 150, 200)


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
            raise ValueError(f"corrupt journal line {i+1} in {p}: {e}")
    return rows


def compute_metrics(rows, taus=TAUS_DEFAULT):
    n = len(rows)
    if n == 0:
        out = {"n": 0, "n_success": 0, "n_failure": 0, "sr": None, "avg_reward": None,
               "success_avg_single_step_latency_ms": None,
               "success_avg_cumulative_latency_ms": None,
               "success_avg_cumulative_latency_s": None}
        for t in taus:
            out[f"lcsr_{int(t)}"] = None
        out["lcsr_primary_tau_ms"] = 120
        out["lcsr_primary"] = None
        return out
    rewards = []
    succ = 0
    ls = []
    ds = []
    l_vals = []
    zero = 0
    for r in rows:
        S = bool(r["success"])
        D = float(r["cumulative_e2e_ms"])
        T = int(r["valid_mec_service_count"])
        rewards.append(float(r["actual_episode_reward"]))
        if T <= 0:
            zero += 1
            if S:
                raise ValueError("success with T=0")
            if r.get("avg_single_step_latency_ms") is not None:
                raise ValueError("zero-service latency must be null")
        else:
            L = D / T
            logged = r.get("avg_single_step_latency_ms")
            if logged is None or abs(float(logged) - L) > 1e-7:
                raise ValueError(f"avg_single_step_latency mismatch: {logged} vs {L}")
        if S:
            succ += 1
            ls.append(D / T)
            ds.append(D)
            l_vals.append(D / T)
    l_arr = np.asarray(l_vals, np.float64)
    out = {
        "n": n,
        "n_success": int(succ),
        "n_failure": int(n - succ),
        "n_zero_service": int(zero),
        "sr": succ / n,
        "avg_reward": float(np.mean(rewards)),
        "success_avg_single_step_latency_ms": float(np.mean(ls)) if succ else None,
        "success_avg_cumulative_latency_ms": float(np.mean(ds)) if succ else None,
        "success_avg_cumulative_latency_s": float(np.mean(ds) / 1000.0) if succ else None,
        "sum_D_ms_success_only": float(np.sum(ds)) if succ else None,
        "sum_T_success_only": float(sum(D / L for D, L in zip(ds, ls))) if succ else None,
    }
    for t in taus:
        out[f"lcsr_{int(t)}"] = float(np.sum(l_arr <= float(t)) / n) if n else None
    out["lcsr_primary_tau_ms"] = 120
    out["lcsr_primary"] = out["lcsr_120"]
    return out


def lcsr_curve(rows, start=0, stop=400, step=1):
    taus = list(range(int(start), int(stop) + 1, int(step)))
    n = len(rows)
    ls = []
    for r in rows:
        if bool(r["success"]) and int(r["valid_mec_service_count"]) > 0:
            ls.append(float(r["cumulative_e2e_ms"]) / int(r["valid_mec_service_count"]))
    l_arr = np.asarray(ls, np.float64)
    values = [float(np.sum(l_arr <= t) / n) if n else None for t in taus]
    return taus, values


def audit_journal(rows, tasks, split, expect_checkpoint_episode=None,
                  expect_checkpoint_sha256=None, require_history_when_present=True,
                  allow_zero_service=True):
    errs = []
    n = len(rows)
    if n != len(tasks):
        errs.append(f"row count {n} != tasks {len(tasks)}")
    seen = set()
    max_reward_err = 0.0
    max_step_err = 0.0
    max_hist_before_err = 0.0
    max_hist_after_err = 0.0
    hist = deque(maxlen=100)
    any_hist_fields = any(("history_sr_before" in r) for r in rows)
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
            if str(r.get("map")) != str(t["map"]):
                errs.append(f"map mismatch at {i}")
        S = bool(r.get("success"))
        T = int(r.get("valid_mec_service_count", -1))
        D = float(r.get("cumulative_e2e_ms", float("nan")))
        if not math.isfinite(D) or D < -1e-9:
            errs.append(f"bad D at {i}: {D}")
        if T < 0:
            errs.append(f"negative T at {i}: {T}")
        if S and T <= 0:
            errs.append(f"success with T<=0 at {i}")
        if T <= 0:
            if S:
                errs.append(f"zero-service success at {i}")
            if abs(float(r.get("actual_episode_reward", 0.0))) > 1e-10:
                errs.append(f"zero-service reward nonzero at {i}")
            if r.get("avg_single_step_latency_ms") is not None:
                errs.append(f"zero-service latency non-null at {i}")
        else:
            L = D / T
            if r.get("avg_single_step_latency_ms") is None or abs(float(r["avg_single_step_latency_ms"]) - L) > 1e-7:
                errs.append(f"avg_single_step_latency mismatch at {i}")
        formula = float(ref_k10a(S, D, T))
        actual = float(r.get("actual_episode_reward", float("nan")))
        max_reward_err = max(max_reward_err, abs(actual - formula))
        if abs(actual - formula) > 1e-7:
            errs.append(f"reward formula mismatch at {i}: {actual} vs {formula}")
        if r.get("formula_episode_reward") is not None and abs(float(r["formula_episode_reward"]) - formula) > 1e-7:
            errs.append(f"formula_episode_reward mismatch at {i}")
        if r.get("sum_step_rewards") is not None:
            e = abs(float(r["sum_step_rewards"]) - actual)
            max_step_err = max(max_step_err, e)
            if e > 1e-6:
                errs.append(f"sum_step_rewards mismatch at {i}: {e}")
        if any_hist_fields:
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
        if expect_checkpoint_episode is not None and r.get("checkpoint_episode") != int(expect_checkpoint_episode):
            errs.append(f"checkpoint_episode mismatch at {i}: {r.get('checkpoint_episode')}")
        if expect_checkpoint_sha256 is not None and r.get("checkpoint_sha256") != expect_checkpoint_sha256:
            errs.append(f"checkpoint_sha mismatch at {i}")
    if n == len(tasks):
        expected_ids = {str(t["episode_id"]) for t in tasks}
        if seen != expected_ids:
            errs.append("task_id set mismatch")
    return {
        "n": n, "n_expected": len(tasks), "audit_pass": len(errs) == 0,
        "n_errors": len(errs), "errors": errs[:20],
        "max_reward_error": max_reward_err, "max_step_reward_error": max_step_err,
        "max_history_before_error": max_hist_before_err, "max_history_after_error": max_hist_after_err,
        "metrics": compute_metrics(rows),
    }


def sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()
