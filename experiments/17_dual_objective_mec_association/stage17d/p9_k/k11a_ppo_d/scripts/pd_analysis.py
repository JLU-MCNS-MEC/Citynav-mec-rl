#!/usr/bin/env python3
"""Quantitative analysis for K11-A-PPO-D (training logs only).

Compares:
  - 4 PPO groups (Original PPO reused verified 5000-episode GD history;
    PPO-NetDepth-FixedLR, PPO-D1, PPO-D3 from this experiment)
  - 5 NetDepth-FixedLR algorithms (DDQN/DDPG/TD3/SAC reused + PPO-NetDepth-FixedLR)
Reports 12 required windows, stability, action concentration/heatmaps, SLE_train
proxy, D1 gradient diagnostics vs Original PPO, D3 credit assignment vs Original PPO.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import statistics
import sys
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pd_common as pd

EP = 5000
COMPARE_EP = 4000
WINDOWS = [("1-500", 1, 500), ("501-1000", 501, 1000), ("1001-1500", 1001, 1500),
           ("1501-2000", 1501, 2000), ("2001-2500", 2001, 2500), ("2501-3000", 2501, 3000),
           ("3001-3500", 3001, 3500), ("3501-4000", 3501, 4000), ("4001-4500", 4001, 4500),
           ("4501-5000", 4501, 5000), ("4001-5000", 4001, 5000), ("1-5000", 1, 5000),
           ("1-4000", 1, 4000)]
WIN_REQ_ORDER = [w[0] for w in WINDOWS if w[0] != "1-4000"]
PHASES500 = [(f"{a}-{b}", a, b) for _, a, b in WINDOWS if _ != "1-4000" and (b - a + 1) == 500]
NETDEPTH_ALGOS = ["ddqn", "ddpg", "td3", "sac"]
NETDEPTH_LABEL = {"ddqn": "DDQN-NetDepth-FixedLR", "ddpg": "DDPG-NetDepth-FixedLR",
                  "td3": "TD3-NetDepth-FixedLR", "sac": "SAC-NetDepth-FixedLR"}
PPO_GROUPS = [
    {"key": "Original_PPO", "label": "Original PPO", "variant": "original",
     "history": Path(pd.HIST["original_ppo_history"]),
     "log_dir": Path(pd.HIST["original_ppo_gradient_logs"])},
    {"key": "PPO_NetDepth_FixedLR", "label": "PPO-NetDepth-FixedLR", "variant": "netdepth_fixedlr",
     "history": Path([t for t in pd.TASKS if t["variant"] == "netdepth_fixedlr"][0]["run_dir"]) / "history.jsonl",
     "log_dir": Path([t for t in pd.TASKS if t["variant"] == "netdepth_fixedlr"][0]["run_dir"]) / "gradient_logs"},
    {"key": "PPO_D1", "label": "PPO-D1", "variant": "d1",
     "history": Path([t for t in pd.TASKS if t["variant"] == "d1"][0]["run_dir"]) / "history.jsonl",
     "log_dir": Path([t for t in pd.TASKS if t["variant"] == "d1"][0]["run_dir"]) / "gradient_logs"},
    {"key": "PPO_D3", "label": "PPO-D3", "variant": "d3",
     "history": Path([t for t in pd.TASKS if t["variant"] == "d3"][0]["run_dir"]) / "history.jsonl",
     "log_dir": Path([t for t in pd.TASKS if t["variant"] == "d3"][0]["run_dir"]) / "gradient_logs"},
]


def fnum(x):
    try:
        if x is None or str(x).strip() in ("", "None", "nan", "NaN"):
            return None
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def mean(vals):
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def std_s(vals):
    vals = [v for v in vals if v is not None]
    return statistics.stdev(vals) if len(vals) > 1 else (0.0 if len(vals) == 1 else None)


def var_p(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    m = sum(vals) / len(vals)
    return sum((x - m) ** 2 for x in vals) / len(vals)


def quant(vals, q):
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return None
    idx = min(len(vals) - 1, max(0, int(round(q * (len(vals) - 1)))))
    return vals[idx]


def ols_slope(xs, ys):
    pairs = [(float(x), float(y)) for x, y in zip(xs, ys) if y is not None]
    n = len(pairs)
    if n < 2:
        return None
    mx = sum(x for x, _ in pairs) / n; my = sum(y for _, y in pairs) / n
    den = sum((x - mx) ** 2 for x, _ in pairs)
    if den <= 0:
        return None
    return sum((x - mx) * (y - my) for x, y in pairs) / den


def parse_node_counts(r):
    sc = r.get("mec_node_selection_counts")
    if isinstance(sc, dict):
        vals = [int(float(sc.get(str(i), sc.get(i, 0)) or 0)) for i in range(10)]
        if sum(vals) > 0:
            return vals
    sc = r.get("selected_mec_counts")
    if isinstance(sc, dict):
        vals = [int(float(sc.get(str(i), sc.get(i, 0)) or 0)) for i in range(10)]
        if sum(vals) > 0:
            return vals
    ms = r.get("model_selection")
    if isinstance(ms, list) and len(ms) >= 10:
        try:
            vals = [int(float(x)) for x in ms[:10]]
            if sum(vals) > 0:
                return vals
        except Exception:
            pass
    return None


def parse_expert_counts(r):
    sc = r.get("expert_selection_counts")
    if isinstance(sc, dict) and sc:
        # preserve key order as in JSON (historical TYPES order)
        return {str(k): int(float(v or 0)) for k, v in sc.items()}
    return None


def normalize_row(r):
    ep = int(r.get("episode", 0) or 0)
    reward = fnum(r.get("episode_reward", r.get("reward", r.get("actual_episode_reward"))))
    success = bool(r.get("success"))
    T = r.get("valid_mec_service_count", r.get("valid_service_steps", r.get("T_i", r.get("completed_inference_count"))))
    try:
        T = int(float(T or 0))
    except Exception:
        T = 0
    lat = fnum(r.get("avg_single_step_latency_ms", r.get("mean_step_latency_ms")))
    cum = fnum(r.get("cumulative_e2e_ms", r.get("cumulative_latency_ms", r.get("D_i_ms"))))
    nav = fnum(r.get("navigation_steps", r.get("nav_steps", r.get("steps"))))
    return {"episode": ep, "reward": reward, "success": success, "T": T,
            "avg_latency_ms": lat, "cum_latency_ms": cum, "nav_steps": nav,
            "success_single_latency_ms": (lat if success and lat is not None and T > 0 else None),
            "success_cum_latency_ms": (cum if success else None),
            "action_counts": parse_node_counts(r),
            "expert_counts": parse_expert_counts(r),
            "policy_entropy": fnum(r.get("entropy")),
            "learning_rate": fnum(r.get("learning_rate")),
            "gpu": r.get("gpu"), "task_index": r.get("task_index"),
            "failure_reason": r.get("failure_reason", r.get("termination_reason")),
            "valid_service_count": T}


def load_history(path, cut=EP):
    p = Path(path)
    if not p.exists():
        return []
    op = gzip.open if p.suffix == ".gz" else open
    rows = []
    with op(p, "rt", encoding="utf-8", errors="replace") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            try:
                r = json.loads(ln)
            except Exception:
                continue
            ep = int(r.get("episode", 0) or 0)
            if 1 <= ep <= cut:
                nr = normalize_row(r)
                if nr["reward"] is not None:
                    rows.append(nr)
    rows.sort(key=lambda r: r["episode"])
    seen = {}
    for r in rows:
        seen[r["episode"]] = r
    return [seen[k] for k in sorted(seen)]


def m_series(rows, W):
    out = []
    n = len(rows)
    rq = deque(); sum_r = 0.0; sum_s = 0; lq = deque(); sum_l = 0.0; n_l = 0
    for i, r in enumerate(rows):
        ep = r["episode"]
        rq.append(r); sum_r += float(r["reward"]); sum_s += 1 if r["success"] else 0
        lt = r["success_single_latency_ms"]
        lq.append(lt)
        if lt is not None:
            sum_l += lt; n_l += 1
        if len(rq) > W:
            old = rq.popleft(); sum_r -= float(old["reward"]); sum_s -= 1 if old["success"] else 0
            ol = lq.popleft()
            if ol is not None:
                sum_l -= ol; n_l -= 1
        if ep >= W and len(rq) == W:
            out.append({"episode": ep,
                        "reward_m": sum_r / float(W),
                        "sr_pct_m": 100.0 * sum_s / float(W),
                        "latency_ms_m": (sum_l / n_l) if n_l > 0 else None,
                        "n_success_in_window": n_l})
    return out


def window_metric(rows, a, b):
    sub = [r for r in rows if a <= r["episode"] <= b]
    if not sub:
        return None
    succ = [r for r in sub if r["success"]]
    lats = [r["success_single_latency_ms"] for r in succ if r["success_single_latency_ms"] is not None]
    cums = [r["success_cum_latency_ms"] for r in succ if r["success_cum_latency_ms"] is not None]
    sr = len(succ) / len(sub)
    lmean = mean(lats)
    sle = (sr * (1.0 - 0.9 * lmean / 400.0)) if (len(succ) > 0 and lmean is not None) else None
    return {"n": len(sub), "n_success": len(succ),
            "reward_mean": mean([r["reward"] for r in sub]),
            "reward_std": std_s([r["reward"] for r in sub]),
            "sr": sr, "sr_pct": 100.0 * sr,
            "success_avg_single_step_latency_ms": lmean,
            "success_avg_cumulative_latency_ms": mean(cums),
            "avg_navigation_steps_all": mean([r["nav_steps"] for r in sub]),
            "avg_navigation_steps_success": mean([r["nav_steps"] for r in succ]),
            "zero_service_episodes": sum(1 for r in sub if r["T"] == 0),
            "sle_train_proxy": sle,
            "sle_train_proxy_note": "training-trace proxy only; NOT closed-loop Val-Seen result; reward unchanged"}


def action_stats(sub):
    totals = [0] * 10
    valid_rows = 0; ent_vals = []; maxshare_vals = []; high_conc = 0
    for r in sub:
        c = r.get("action_counts")
        if not c or sum(c) <= 0:
            continue
        valid_rows += 1
        s = sum(c)
        for i in range(10):
            totals[i] += c[i]
        p = [x / s for x in c if x > 0]
        ent = -sum(pi * math.log(pi) for pi in p) / math.log(10.0)
        ent_vals.append(ent)
        ms = max(c) / s
        maxshare_vals.append(ms)
        if ms >= 0.8 or ent <= 0.3:
            high_conc += 1
    st = sum(totals)
    if st > 0:
        pagg = [x / st for x in totals if x > 0]
        agg_ent = -sum(pi * math.log(pi) for pi in pagg) / math.log(10.0)
        agg_max_share = max(totals) / st
        argmax = max(range(10), key=lambda i: totals[i])
        near_single = bool((agg_max_share >= 0.8) or (agg_ent <= 0.3))
    else:
        agg_ent = agg_max_share = argmax = None; near_single = None
    return {"n_episodes_with_actions": valid_rows, "total_action_selections": st,
            "total_counts_by_mec": {str(i): totals[i] for i in range(10)},
            "aggregate_normalized_entropy": agg_ent,
            "aggregate_max_node_share": agg_max_share,
            "most_selected_mec_node": argmax,
            "episode_mean_normalized_entropy": mean(ent_vals),
            "episode_mean_max_node_share": mean(maxshare_vals),
            "high_concentration_episode_ratio": (high_conc / valid_rows) if valid_rows else None,
            "near_single_node_policy_indicator": near_single,
            "high_concentration_rule": "per-episode max_node_share>=0.8 OR normalized_entropy<=0.3",
            "near_single_rule": "aggregate max_node_share>=0.8 OR aggregate normalized_entropy<=0.3"}


def stability_metrics(rows, end=None):
    if not rows:
        return {}
    if end is None:
        end = int(rows[-1]["episode"])
    m100 = m_series(rows, 100)
    m200 = m_series(rows, 200)
    first = window_metric(rows, 1, 500)
    last = window_metric(rows, max(1, end - 499), end)
    last1000_win = window_metric(rows, max(1, end - 999), end)
    l100 = [m for m in m100 if end - 999 <= m["episode"] <= end]
    l200 = [m for m in m200 if end - 999 <= m["episode"] <= end]
    eps = [m["episode"] for m in l100]
    last1000_raw = [r for r in rows if end - 999 <= r["episode"] <= end]
    act_last = action_stats(last1000_raw)
    act_all = action_stats([r for r in rows if r["episode"] <= end])
    act_first = action_stats([r for r in rows if 1 <= r["episode"] <= 1000])
    # reward M100 max drawdown
    peak = None; max_dd = 0.0; max_dd_pct = 0.0; cur_peak_ep = None; peak_ep = None; trough_ep = None
    for m in m100:
        if m["episode"] > end:
            break
        v = m["reward_m"]
        if peak is None or v > peak:
            peak = v; cur_peak_ep = m["episode"]
        dd = peak - v
        if dd > max_dd:
            max_dd = dd; peak_ep = cur_peak_ep; trough_ep = m["episode"]
            max_dd_pct = 100.0 * dd / peak if peak else None
    first_rew = first["reward_mean"] if first else None
    last_rew = last["reward_mean"] if last else None
    first_lat = first.get("success_avg_single_step_latency_ms") if first else None
    last_lat = last.get("success_avg_single_step_latency_ms") if last else None
    pol_ent_vals = [r["policy_entropy"] for r in rows if r["policy_entropy"] is not None]
    pol_ent_last = [r["policy_entropy"] for r in last1000_raw if r["policy_entropy"] is not None]
    l100_rewards = [m["reward_m"] for m in l100]
    l100_sr = [m["sr_pct_m"] for m in l100]
    l100_lat = [m["latency_ms_m"] for m in l100]
    return {
        "end_episode": int(end),
        "first500": first, "last500": last, "last1000": last1000_win,
        "reward_diff_last_minus_first": (last_rew - first_rew) if (first_rew is not None and last_rew is not None) else None,
        "reward_relative_improvement_pct_vs_first": (100.0 * (last_rew - first_rew) / first_rew) if (first_rew not in (None, 0) and last_rew is not None) else None,
        "sr_improvement_pp": (last["sr_pct"] - first["sr_pct"]) if (first and last) else None,
        "success_latency_reduction_ms": (first_lat - last_lat) if (first_lat is not None and last_lat is not None) else None,
        "success_latency_reduction_pct": (100.0 * (first_lat - last_lat) / first_lat) if (first_lat not in (None, 0) and last_lat is not None) else None,
        "last1000_reward_mean": last1000_win["reward_mean"] if last1000_win else None,
        "last1000_m100_reward_std": std_s(l100_rewards),
        "last1000_m200_reward_std": std_s([m["reward_m"] for m in l200]),
        "last1000_m100_sr_std_pct": std_s(l100_sr),
        "last1000_m100_latency_std_ms": std_s(l100_lat),
        "last1000_m100_reward_slope_per_episode": ols_slope(eps, l100_rewards),
        "last1000_m200_reward_slope_per_episode": ols_slope([m["episode"] for m in l200], [m["reward_m"] for m in l200]),
        "last1000_m100_sr_slope_pct_per_episode": ols_slope(eps, l100_sr),
        "last1000_m100_latency_slope_ms_per_episode": ols_slope(eps, l100_lat),
        "last1000_m100_reward_first_to_last": (l100_rewards[-1] - l100_rewards[0]) if len(l100_rewards) > 1 else None,
        "last1000_m100_sr_first_to_last_pp": (l100_sr[-1] - l100_sr[0]) if len(l100_sr) > 1 else None,
        "last1000_m100_latency_first_to_last_ms": (l100_lat[-1] - l100_lat[0]) if len(l100_lat) > 1 and l100_lat[0] is not None and l100_lat[-1] is not None else None,
        "reward_m100_max_drawdown_abs": max_dd, "reward_m100_max_drawdown_pct": max_dd_pct,
        "reward_m100_max_drawdown_peak_episode": peak_ep, "reward_m100_max_drawdown_trough_episode": trough_ep,
        "action_last1000": act_last, "action_all": act_all, "action_first1000": act_first,
        "action_distribution_change_first1000_to_last1000": {
            "aggregate_norm_entropy_change": (act_last["aggregate_normalized_entropy"] - act_first["aggregate_normalized_entropy"]) if (act_last.get("aggregate_normalized_entropy") is not None and act_first.get("aggregate_normalized_entropy") is not None) else None,
            "aggregate_max_node_share_change": (act_last["aggregate_max_node_share"] - act_first["aggregate_max_node_share"]) if (act_last.get("aggregate_max_node_share") is not None and act_first.get("aggregate_max_node_share") is not None) else None,
            "first1000_max_node": act_first.get("most_selected_mec_node"),
            "last1000_max_node": act_last.get("most_selected_mec_node"),
        },
        "policy_entropy_mean_all": mean(pol_ent_vals),
        "policy_entropy_mean_last1000": mean(pol_ent_last),
        "policy_entropy_last_value": pol_ent_vals[-1] if pol_ent_vals else None,
        "action_last1000_is_near_single_node": act_last.get("near_single_node_policy_indicator"),
        "action_last1000_high_concentration_ratio": act_last.get("high_concentration_episode_ratio"),
    }


def conflict_stats(mbs):
    def g(r, k): return fnum(r.get(k)) if r.get(k) is not None else None
    valid = [r for r in mbs if (fnum(r.get("norm_gS")) or 0.0) > 1e-8 and (fnum(r.get("norm_gL")) or 0.0) > 1e-8]
    n = len(mbs); nv = len(valid)
    zs = sum(1 for r in mbs if (fnum(r.get("norm_gS")) or 0.0) <= 1e-8)
    zl = sum(1 for r in mbs if (fnum(r.get("norm_gL")) or 0.0) <= 1e-8)
    cos = [fnum(r.get("cos_SL")) for r in valid if fnum(r.get("cos_SL")) is not None]
    sc = sum(1 for c in cos if c < -0.5); wc = sum(1 for c in cos if -0.5 <= c < 0)
    wa = sum(1 for c in cos if 0 <= c < 0.5); sa = sum(1 for c in cos if c >= 0.5)
    types = defaultdict(int)
    for r in mbs:
        types[str(r.get("actual_update_type"))] += 1
    rg = [fnum(r.get("R_grad")) for r in valid if fnum(r.get("R_grad")) is not None]
    cj = [fnum(r.get("cos_J_delta")) for r in mbs if fnum(r.get("cos_J_delta")) is not None]
    return {"n": n, "n_valid": nv, "frac_valid_all": nv / n if n else None,
            "n_zero_success": zs, "n_zero_latency": zl,
            "conflict_frac_valid": (sc + wc) / nv if nv else None,
            "conflict_frac_all": (sc + wc) / n if n else None,
            "strong_conflict_frac_valid": sc / nv if nv else None,
            "weak_conflict_frac_valid": wc / nv if nv else None,
            "weak_aligned_frac_valid": wa / nv if nv else None,
            "strong_aligned_frac_valid": sa / nv if nv else None,
            "cos_mean": mean(cos), "cos_median": quant(cos, 0.5),
            "weighted_norm_S_median": quant([fnum(r.get("weighted_norm_gS")) for r in valid], 0.5),
            "weighted_norm_L_median": quant([fnum(r.get("weighted_norm_gL")) for r in valid], 0.5),
            "R_grad_median": quant(rg, 0.5), "R_grad_mean": mean(rg),
            "latency_dominant_ratio": (sum(1 for r in valid if (fnum(r.get("weighted_norm_gL")) or 0) > (fnum(r.get("weighted_norm_gS")) or 0)) / nv) if nv else None,
            "cancellation_median": quant([fnum(r.get("cancellation_ratio")) for r in valid], 0.5),
            "type_counts": dict(types),
            "type_I_frac_all": types.get("Type_I_good_both", 0) / n if n else None,
            "type_II_frac_all": types.get("Type_II_success_up_latency_down", 0) / n if n else None,
            "type_III_frac_all": types.get("Type_III_latency_up_success_down", 0) / n if n else None,
            "type_IV_frac_all": types.get("Type_IV_bad_both", 0) / n if n else None,
            "type_III_frac_valid": (sum(1 for r in valid if r.get("actual_update_type") == "Type_III_latency_up_success_down") / nv) if nv else None,
            "type_IV_frac_valid": (sum(1 for r in valid if r.get("actual_update_type") == "Type_IV_bad_both") / nv) if nv else None,
            "projection_triggered_count": sum(1 for r in mbs if r.get("projection_triggered")),
            "projection_trigger_ratio": (sum(1 for r in mbs if r.get("projection_triggered")) / n) if n else None,
            "projection_applied_count": sum(1 for r in mbs if r.get("projection_applied")),
            "projection_applied_ratio": (sum(1 for r in mbs if r.get("projection_applied")) / n) if n else None,
            "clip_frac_mean": mean([fnum(r.get("clip_fraction")) for r in mbs]),
            "approx_kl_mean": mean([fnum(r.get("approx_kl")) for r in mbs]),
            "gradient_clip_trigger_ratio": (sum(1 for r in mbs if r.get("gradient_clip_triggered")) / n) if n else None,
            "cos_J_delta_mean": mean(cj), "cos_J_delta_median": quant(cj, 0.5),
            "success_improving_actual_update_ratio": (sum(1 for r in mbs if (fnum(r.get("dot_success_actual_update")) or 0) > 0) / n) if n else None,
            "joint_improving_actual_update_ratio": (sum(1 for r in mbs if (fnum(r.get("dot_joint_actual_update")) or 0) > 0) / n) if n else None}


def load_update_data(log_dir):
    upd_dir = Path(log_dir) / "updates"
    updates = {}; mbs = []
    for p in sorted(upd_dir.glob("update_*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        u = d.get("update") or {}
        uid = int(u.get("update_id", -1))
        u["_update_episode_end"] = int(u.get("episode_end", -1) or -1)
        updates[uid] = u
        for mb in (d.get("minibatches") or []):
            mb = dict(mb)
            mb["_update_episode_end"] = u["_update_episode_end"]
            mb["_update_id"] = uid
            mbs.append(mb)
    return updates, mbs


def phase_of_ep(ep):
    for name, a, b in PHASES500:
        if a <= ep <= b:
            return name
    if 1 <= ep <= 5000:
        return "4501-5000" if ep > 4500 else f"{((ep - 1) // 500) * 500 + 1}-{((ep - 1) // 500 + 1) * 500}"
    return "outside"


def load_transitions(log_dir, updates):
    tr_dir = Path(log_dir) / "transitions"
    out = []
    for p in sorted(tr_dir.glob("update_*_transitions.csv.gz")):
        try:
            uid = int(p.name.split("_")[1])
        except Exception:
            uid = -1
        ep_end = updates.get(uid, {}).get("_update_episode_end", -1)
        with gzip.open(p, "rt", encoding="utf-8", errors="replace") as f:
            rd = csv.DictReader(f)
            for row in rd:
                rec = {"update_id": uid, "update_episode_end": ep_end}
                for k in ("chunk_complete",):
                    rec[k] = str(row.get(k, "")).lower() in ("true", "1", "1.0")
                for k in ("episode_success",):
                    rec[k] = str(row.get(k, "")).lower() in ("true", "1", "1.0")
                for k in ("remaining_steps", "chunk_len", "n_service"):
                    try: rec[k] = int(float(row.get(k, 0) or 0))
                    except Exception: rec[k] = 0
                for k in ("progress",):
                    rec[k] = fnum(row.get(k))
                for k in ("r_S", "r_L", "r_total", "val_total", "vS_proxy", "vL_proxy",
                          "adv_total_raw", "adv_total_used", "adv_D3_raw", "adv_D3_used",
                          "adv_S_raw", "adv_S_used_diag", "adv_L_raw", "adv_L_used_diag",
                          "adv_S_raw_m1", "adv_S_used_m1", "adv_L_raw_m1", "adv_L_used_m1"):
                    if k in row:
                        rec[k] = fnum(row.get(k))
                rec["progress_bin"] = row.get("progress_bin") or "incomplete"
                rec["remaining_bin"] = row.get("remaining_bin") or "incomplete"
                out.append(rec)
    return out


def group_transition_metrics(rows):
    """Aggregate complete-chunk credit stats for one algorithm from normalized transition list."""
    groups = {"remaining": defaultdict(list), "progress": defaultdict(list), "success_failure": defaultdict(list),
              "task_length": defaultdict(list)}
    for r in rows:
        if not r.get("chunk_complete"):
            continue
        advS = r.get("adv_S_used"); advL = r.get("adv_L_used")
        rawS = r.get("adv_S_raw"); rawL = r.get("adv_L_raw")
        advJ = r.get("adv_joint_used"); rawJ = r.get("adv_joint_raw")
        succ = bool(r.get("episode_success"))
        rem = r.get("remaining_steps", 0)
        clen = r.get("chunk_len", 0)
        vals = {"advS_used": advS, "advL_used": advL, "advS_raw": rawS, "advL_raw": rawL,
                "abs_advS_used": abs(advS) if advS is not None else None,
                "abs_advL_used": abs(advL) if advL is not None else None,
                "abs_advS_raw": abs(rawS) if rawS is not None else None,
                "abs_advL_raw": abs(rawL) if rawL is not None else None,
                "advJ_used": advJ, "rawJ": rawJ, "succ": 1.0 if succ else 0.0,
                "remaining": rem, "progress": r.get("progress"), "chunk_len": clen,
                "lambda_pow_remaining": (0.99 ** max(0, rem))}
        for name, key in (("remaining", r["remaining_bin"]), ("progress", r["progress_bin"]),
                          ("success_failure", "success" if succ else "failure")):
            groups[name][key].append(vals)
        lb = ("<=50" if clen <= 50 else "51-100" if clen <= 100 else "101-160" if clen <= 160 else
              "161-250" if clen <= 250 else ">250")
        groups["task_length"][lb].append(vals)

    def agg(name):
        out = {}
        for k, lst in groups[name].items():
            def mv(key):
                return mean([x.get(key) for x in lst])
            def sv(key):
                return std_s([x.get(key) for x in lst])
            out[k] = {"n": len(lst),
                      "mean_abs_advS_used": mv("abs_advS_used"),
                      "mean_advS_used": mv("advS_used"),
                      "std_advS_used": sv("advS_used"),
                      "median_abs_advS_used": quant([x.get("abs_advS_used") for x in lst], 0.5),
                      "mean_abs_advL_used": mv("abs_advL_used"),
                      "mean_advL_used": mv("advL_used"),
                      "std_advL_used": sv("advL_used"),
                      "median_abs_advL_used": quant([x.get("abs_advL_used") for x in lst], 0.5),
                      "mean_abs_advS_raw": mv("abs_advS_raw"),
                      "mean_abs_advL_raw": mv("abs_advL_raw"),
                      "mean_advJ_used": mv("advJ_used"), "std_advJ_used": sv("advJ_used"),
                      "var_advJ_used": var_p([x.get("advJ_used") for x in lst]),
                      "mean_rawJ": mv("rawJ"), "std_rawJ": sv("rawJ"),
                      "var_rawJ": var_p([x.get("rawJ") for x in lst]),
                      "success_fraction": mv("succ"),
                      "mean_remaining": mv("remaining"), "mean_progress": mv("progress"),
                      "mean_lambda_pow_remaining": mv("lambda_pow_remaining")}
        return out
    res = {k: agg(k) for k in ("remaining", "progress", "success_failure", "task_length")}
    # summary across complete rows
    allc = [r for r in groups["remaining"].get("1-10", [])] + \
           [x for k in groups["remaining"] for x in groups["remaining"][k] if k != "1-10"]
    # above may duplicate? no only other keys; simpler list all complete rows
    allrows = []
    for k in groups["remaining"]:
        allrows.extend(groups["remaining"][k])
    res["summary"] = {
        "n_transitions_complete": len(allrows),
        "n_success_rows": sum(1 for x in allrows if x["succ"] > 0.5),
        "frac_success_rows": mean([x["succ"] for x in allrows]),
        "mean_abs_advS_used": mean([x["abs_advS_used"] for x in allrows]),
        "median_abs_advS_used": quant([x["abs_advS_used"] for x in allrows], 0.5),
        "mean_abs_advL_used": mean([x["abs_advL_used"] for x in allrows]),
        "mean_abs_advS_raw": mean([x["abs_advS_raw"] for x in allrows]),
        "mean_abs_advL_raw": mean([x["abs_advL_raw"] for x in allrows]),
        "var_advJ_used": var_p([x["advJ_used"] for x in allrows]),
        "var_rawJ": var_p([x["rawJ"] for x in allrows]),
    }
    return res


def norm_transitions(rows, algo):
    """Map original GD and D3 transition field names to common keys."""
    out = []
    for r in rows:
        if algo == "original_ppo":
            d = dict(r)
            d["adv_S_used"] = r.get("adv_S_used_m1")
            d["adv_L_used"] = r.get("adv_L_used_m1")
            d["adv_S_raw"] = r.get("adv_S_raw_m1")
            d["adv_L_raw"] = r.get("adv_L_raw_m1")
            d["adv_joint_raw"] = r.get("adv_total_raw")
            d["adv_joint_used"] = r.get("adv_total_used")
        else:
            d = dict(r)
            d["adv_S_used"] = r.get("adv_S_used_diag")
            d["adv_L_used"] = r.get("adv_L_used_diag")
            d["adv_S_raw"] = r.get("adv_S_raw")
            d["adv_L_raw"] = r.get("adv_L_raw")
            d["adv_joint_raw"] = r.get("adv_D3_raw")
            d["adv_joint_used"] = r.get("adv_D3_used")
        out.append(d)
    return out


def hist_rows_for_adv(rows, key, bins):
    vals = [r.get(key) for r in rows if r.get("chunk_complete") and r.get(key) is not None]
    if not vals:
        return []
    h, edges = np.histogram(np.asarray(vals, np.float64), bins=bins)
    tot = float(h.sum()) or 1.0
    return [{"bin_left": float(edges[i]), "bin_right": float(edges[i + 1]),
             "count": int(h[i]), "fraction": float(h[i] / tot)} for i in range(len(h))]


def phase_adv_variance(rows):
    by_phase = defaultdict(list)
    for r in rows:
        if not r.get("chunk_complete"):
            continue
        ph = phase_of_ep(int(r.get("update_episode_end", -1) or -1))
        if ph == "outside":
            continue
        by_phase[ph].append(r)
    out = []
    for name, _, _ in PHASES500:
        sub = by_phase.get(name, [])
        if not sub:
            continue
        rawJ = [r.get("adv_joint_raw") for r in sub if r.get("adv_joint_raw") is not None]
        usedJ = [r.get("adv_joint_used") for r in sub if r.get("adv_joint_used") is not None]
        out.append({"phase": name, "n_transitions": len(sub),
                    "mean_raw_joint": mean(rawJ), "std_raw_joint": std_s(rawJ), "var_raw_joint": var_p(rawJ),
                    "mean_used_joint": mean(usedJ), "std_used_joint": std_s(usedJ), "var_used_joint": var_p(usedJ)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial", action="store_true")
    args = ap.parse_args()
    pd.ensure_dirs()
    summary = {"time": pd.now_bjt(), "experiment": "K11-A-PPO-D", "episodes": EP,
               "windows_required_order": WIN_REQ_ORDER,
               "scope_note": "Training logs only; no closed-loop evaluation; single seed 42; no statistical significance claim."}
    # ---------------- PPO histories ----------------
    ppo_data = {}
    ppo_avail = []
    for g in PPO_GROUPS:
        rows = load_history(g["history"], EP)
        ppo_data[g["key"]] = rows
        ppo_avail.append({"key": g["key"], "label": g["label"], "path": str(g["history"]),
                          "rows": len(rows), "first_ep": rows[0]["episode"] if rows else None,
                          "last_ep": rows[-1]["episode"] if rows else None,
                          "complete_5000": len(rows) == EP,
                          "sha256": pd.sha256_file(g["history"]) if g["history"].exists() else None})
        if not args.partial and len(rows) != EP:
            raise SystemExit(f"PPO history {g['key']} has {len(rows)} rows, expected {EP}")
    summary["ppo_histories"] = ppo_avail
    # NetDepth baseline histories
    nd_hist = {}
    for a in NETDEPTH_ALGOS:
        p = Path(pd.HIST["netdepth_histories"][a])
        rows = load_history(p, EP)
        nd_hist[a] = rows
        if not args.partial and len(rows) != EP:
            raise SystemExit(f"NetDepth history {a} has {len(rows)} rows, expected {EP}")

    # ---------------- window metrics + stability + curves ----------------
    window_rows = []; improvement_rows = []; curves_rows = []
    ppo_stability = {}
    ppo_metrics_by_key = {}
    for g in PPO_GROUPS:
        key = g["key"]; rows = ppo_data[key]
        for wname, a, b in WINDOWS:
            m = window_metric(rows, a, b)
            if m:
                window_rows.append({"group_type": "PPO", "group": key, "label": g["label"], "window": wname, **m})
        st = stability_metrics(rows)
        ppo_stability[key] = st
        ppo_metrics_by_key[key] = {"rows": len(rows), "stability": st}
        improvement_rows.append({"group_type": "PPO", "group": key, "label": g["label"], **{
            k: st.get(k) for k in ("reward_diff_last_minus_first", "reward_relative_improvement_pct_vs_first",
                                   "sr_improvement_pp", "success_latency_reduction_ms", "success_latency_reduction_pct",
                                   "last1000_reward_mean", "last1000_m100_reward_std", "last1000_m200_reward_std",
                                   "last1000_m100_sr_std_pct", "last1000_m100_latency_std_ms",
                                   "last1000_m100_reward_slope_per_episode", "last1000_m200_reward_slope_per_episode",
                                   "last1000_m100_sr_slope_pct_per_episode", "last1000_m100_latency_slope_ms_per_episode",
                                   "reward_m100_max_drawdown_abs", "reward_m100_max_drawdown_pct")},
            "action_last1000_agg_norm_entropy": st["action_last1000"].get("aggregate_normalized_entropy"),
            "action_last1000_max_node_share": st["action_last1000"].get("aggregate_max_node_share"),
            "action_last1000_high_concentration_ratio": st["action_last1000"].get("high_concentration_episode_ratio"),
            "action_last1000_is_near_single_node": st["action_last1000"].get("near_single_node_policy_indicator"),
            "policy_entropy_mean_last1000": st.get("policy_entropy_mean_last1000")})
        for W in (100, 150, 200):
            for m in m_series(rows, W):
                curves_rows.append({"group_type": "PPO", "group": key, "label": g["label"], "window": W,
                                    "episode": m["episode"], "reward_m": m["reward_m"],
                                    "sr_pct_m": m["sr_pct_m"], "latency_ms_m": m["latency_ms_m"]})
    # five netdepth algorithms (4 nonPPO + PPO netdepth)
    five = {NETDEPTH_LABEL[a]: nd_hist[a] for a in NETDEPTH_ALGOS}
    five["PPO-NetDepth-FixedLR"] = ppo_data["PPO_NetDepth_FixedLR"]
    five_windows = []; five_impr = []; five_curves = []
    for label, rows in five.items():
        for wname, a, b in WINDOWS:
            m = window_metric(rows, a, b)
            if m:
                five_windows.append({"group_type": "NetDepthFive", "label": label, "window": wname, **m})
        st = stability_metrics(rows)
        five_impr.append({"group_type": "NetDepthFive", "label": label, **{
            k: st.get(k) for k in ("reward_diff_last_minus_first", "reward_relative_improvement_pct_vs_first",
                                   "sr_improvement_pp", "success_latency_reduction_ms", "success_latency_reduction_pct",
                                   "last1000_reward_mean", "last1000_m100_reward_std", "last1000_m200_reward_std",
                                   "last1000_m100_sr_std_pct", "last1000_m100_latency_std_ms",
                                   "last1000_m100_reward_slope_per_episode", "reward_m100_max_drawdown_abs")},
            "action_last1000_agg_norm_entropy": st["action_last1000"].get("aggregate_normalized_entropy"),
            "action_last1000_max_node_share": st["action_last1000"].get("aggregate_max_node_share"),
            "action_last1000_high_concentration_ratio": st["action_last1000"].get("high_concentration_episode_ratio")})
        for W in (100, 150, 200):
            for m in m_series(rows, W):
                five_curves.append({"group_type": "NetDepthFive", "label": label, "window": W,
                                    "episode": m["episode"], "reward_m": m["reward_m"],
                                    "sr_pct_m": m["sr_pct_m"], "latency_ms_m": m["latency_ms_m"]})
    pd.write_csv(pd.DATA / "ppo_window_metrics.csv", window_rows)
    pd.write_csv(pd.DATA / "ppo_improvements_stability.csv", improvement_rows)
    pd.write_csv(pd.DATA / "ppo_curves_m100_m150_m200.csv", curves_rows)
    pd.write_csv(pd.DATA / "five_algorithms_netdepth_window_metrics.csv", five_windows)
    pd.write_csv(pd.DATA / "five_algorithms_netdepth_improvements.csv", five_impr)
    pd.write_csv(pd.DATA / "five_algorithms_netdepth_curves.csv", five_curves)

    # ---------------- PPO four-way comparisons + algorithm distinction ----------------
    ppo_win_by = defaultdict(dict)
    for r in window_rows:
        ppo_win_by[r["window"]][r["group"]] = r
    comp_rows = []
    metrics_list = [("reward_mean", "mean"), ("sr_pct", "mean"), ("success_avg_single_step_latency_ms", "mean"),
                    ("success_avg_cumulative_latency_ms", "mean"), ("sle_train_proxy", "mean"),
                    ("reward_std", "mean"), ("avg_navigation_steps_all", "mean")]
    for wname, _, _ in WINDOWS:
        for key in [g["key"] for g in PPO_GROUPS]:
            r = ppo_win_by.get(wname, {}).get(key)
            if not r:
                continue
            comp_rows.append({"window": wname, "group": key, "n": r["n"],
                              "reward_mean": r["reward_mean"], "sr_pct": r["sr_pct"],
                              "success_avg_single_step_latency_ms": r["success_avg_single_step_latency_ms"],
                              "success_avg_cumulative_latency_ms": r["success_avg_cumulative_latency_ms"],
                              "sle_train_proxy": r["sle_train_proxy"], "zero_service_episodes": r["zero_service_episodes"]})
    pd.write_csv(pd.DATA / "ppo_four_group_window_comparison.csv", comp_rows)
    # distinction across PPO groups using last500 & last1000 windows
    dist_rows = []
    for wname in ("4501-5000", "1-5000"):
        vals = {key: ppo_win_by.get(wname, {}).get(key) for key in ppo_win_by.get(wname, {})}
        rewards = [(k, v["reward_mean"]) for k, v in vals.items() if v and v.get("reward_mean") is not None]
        if rewards:
            mx = max(rewards, key=lambda x: x[1]); mn = min(rewards, key=lambda x: x[1])
            rs = [x[1] for x in rewards]
            dist_rows.append({"window": wname, "n_groups": len(rewards), "max_group": mx[0], "max_reward": mx[1],
                              "min_group": mn[0], "min_reward": mn[1],
                              "reward_range": mx[1] - mn[1],
                              "reward_std_across_groups": statistics.stdev(rs) if len(rs) > 1 else 0.0,
                              "sr_range_pp": (max(v["sr_pct"] for v in vals.values() if v and v.get("sr_pct") is not None) -
                                              min(v["sr_pct"] for v in vals.values() if v and v.get("sr_pct") is not None)),
                              "latency_range_ms": (max(v["success_avg_single_step_latency_ms"] for v in vals.values() if v and v.get("success_avg_single_step_latency_ms") is not None) -
                                                   min(v["success_avg_single_step_latency_ms"] for v in vals.values() if v and v.get("success_avg_single_step_latency_ms") is not None))})
    pd.write_csv(pd.DATA / "ppo_algorithm_distinction.csv", dist_rows)

    # ---------------- action concentration & heatmaps ----------------
    action_rows = []
    heat_node_rows = []; heat_expert_rows = []
    # bins of 200 episodes
    bins = [(i + 1, min(i + 200, EP)) for i in range(0, EP, 200)]
    for g in PPO_GROUPS:
        key = g["key"]; rows = ppo_data[key]
        st = ppo_stability[key]
        action_rows.append({"group": key, "label": g["label"],
                            "last1000_agg_norm_entropy": st["action_last1000"].get("aggregate_normalized_entropy"),
                            "last1000_max_node_share": st["action_last1000"].get("aggregate_max_node_share"),
                            "last1000_high_concentration_ratio": st["action_last1000"].get("high_concentration_episode_ratio"),
                            "last1000_most_selected_node": st["action_last1000"].get("most_selected_mec_node"),
                            "last1000_near_single_node": st["action_last1000"].get("near_single_node_policy_indicator"),
                            "all_agg_norm_entropy": st["action_all"].get("aggregate_normalized_entropy"),
                            "all_max_node_share": st["action_all"].get("aggregate_max_node_share"),
                            "all_high_concentration_ratio": st["action_all"].get("high_concentration_episode_ratio"),
                            "policy_entropy_mean_last1000": st.get("policy_entropy_mean_last1000"),
                            "policy_entropy_mean_all": st.get("policy_entropy_mean_all"),
                            "action_counts_last1000": json.dumps(st["action_last1000"].get("total_counts_by_mec")),
                            "action_counts_all": json.dumps(st["action_all"].get("total_counts_by_mec"))})
        for a, b in bins:
            sub = [r for r in rows if a <= r["episode"] <= b]
            node_tot = [0] * 10; expert_tot = defaultdict(int)
            total_actions = 0
            for r in sub:
                c = r.get("action_counts")
                if c and sum(c) > 0:
                    total_actions += sum(c)
                    for i in range(10):
                        node_tot[i] += c[i]
                e = r.get("expert_counts")
                if e:
                    for k, v in e.items():
                        expert_tot[str(k)] += int(v)
            for i in range(10):
                cnt = node_tot[i]
                heat_node_rows.append({"group": key, "label": g["label"], "episode_start": a, "episode_end": b,
                                       "mec_node": i, "selection_count": cnt,
                                       "share": (cnt / total_actions) if total_actions else None,
                                       "total_actions_in_bin": total_actions})
            etotal = sum(expert_tot.values())
            for k in sorted(expert_tot.keys()):
                heat_expert_rows.append({"group": key, "label": g["label"], "episode_start": a, "episode_end": b,
                                         "expert": k, "selection_count": int(expert_tot[k]),
                                         "share": (expert_tot[k] / etotal) if etotal else None,
                                         "total_actions_in_bin": etotal})
    # netdepth action concentration for five algos
    for label, rows in five.items():
        st = stability_metrics(rows)
        action_rows.append({"group": label, "label": label,
                            "last1000_agg_norm_entropy": st["action_last1000"].get("aggregate_normalized_entropy"),
                            "last1000_max_node_share": st["action_last1000"].get("aggregate_max_node_share"),
                            "last1000_high_concentration_ratio": st["action_last1000"].get("high_concentration_episode_ratio"),
                            "last1000_most_selected_node": st["action_last1000"].get("most_selected_mec_node"),
                            "last1000_near_single_node": st["action_last1000"].get("near_single_node_policy_indicator"),
                            "all_agg_norm_entropy": st["action_all"].get("aggregate_normalized_entropy"),
                            "all_max_node_share": st["action_all"].get("aggregate_max_node_share"),
                            "all_high_concentration_ratio": st["action_all"].get("high_concentration_episode_ratio"),
                            "policy_entropy_mean_last1000": st.get("policy_entropy_mean_last1000"),
                            "policy_entropy_mean_all": st.get("policy_entropy_mean_all"),
                            "action_counts_last1000": json.dumps(st["action_last1000"].get("total_counts_by_mec")),
                            "action_counts_all": json.dumps(st["action_all"].get("total_counts_by_mec"))})
    pd.write_csv(pd.DATA / "action_concentration.csv", action_rows)
    pd.write_csv(pd.DATA / "action_heatmap_mec_nodes.csv", heat_node_rows)
    pd.write_csv(pd.DATA / "action_heatmap_experts.csv", heat_expert_rows)

    # ---------------- D1 gradient diagnostics vs Original PPO ----------------
    d1_updates, d1_mbs = load_update_data([g for g in PPO_GROUPS if g["key"] == "PPO_D1"][0]["log_dir"])
    orig_updates, orig_mbs = load_update_data(PPO_GROUPS[0]["log_dir"])
    summary["d1_original_update_counts"] = {"original": len(orig_updates), "d1": len(d1_updates),
                                             "original_mbs": len(orig_mbs), "d1_mbs": len(d1_mbs)}
    d1_phase_rows = []; fig5_rows = []
    for alg_label, mbs in (("Original_PPO", orig_mbs), ("PPO_D1", d1_mbs)):
        if not mbs:
            continue
        overall = conflict_stats(mbs)
        d1_phase_rows.append({"algorithm": alg_label, "phase": "overall", **overall})
        # per 500-ep phase
        for name, a, b in PHASES500:
            sub = [m for m in mbs if a <= int(m.get("_update_episode_end", m.get("episode_end", -1)) or -1) <= b]
            if sub:
                row = {"algorithm": alg_label, "phase": name, **conflict_stats(sub)}
                d1_phase_rows.append(row)
        # long format for fig5
        rowsoverall = d1_phase_rows[-1] if False else None
        for name, a, b in PHASES500:
            sub = [m for m in mbs if a <= int(m.get("_update_episode_end", m.get("episode_end", -1)) or -1) <= b]
            if not sub:
                continue
            cs = conflict_stats(sub)
            fig5_rows += [
                {"algorithm": alg_label, "phase": name, "panel": "conflict_ratio", "value": cs["conflict_frac_valid"]},
                {"algorithm": alg_label, "phase": name, "panel": "strong_conflict_ratio", "value": cs["strong_conflict_frac_valid"]},
                {"algorithm": alg_label, "phase": name, "panel": "projection_trigger_ratio", "value": cs["projection_trigger_ratio"]},
                {"algorithm": alg_label, "phase": name, "panel": "R_grad_median", "value": cs["R_grad_median"]},
                {"algorithm": alg_label, "phase": name, "panel": "cos_J_delta_mean", "value": cs["cos_J_delta_mean"]},
                {"algorithm": alg_label, "phase": name, "panel": "type_III_frac_valid", "value": cs["type_III_frac_valid"]},
            ]
        # overall type rows
        for tname, frac_key in (("Type_I_good_both", "type_I_frac_all"), ("Type_II_success_up_latency_down", "type_II_frac_all"),
                                ("Type_III_latency_up_success_down", "type_III_frac_all"), ("Type_IV_bad_both", "type_IV_frac_all")):
            fig5_rows.append({"algorithm": alg_label, "phase": "overall", "panel": f"type_{tname}", "value": overall[frac_key]})
    pd.write_csv(pd.DATA / "d1_gradient_stats_by_phase.csv", d1_phase_rows)
    pd.write_csv(pd.DATA / "fig5_source.csv", fig5_rows)
    # d1 projection real application summary
    d1_special = None
    if d1_mbs:
        d1_special = {"overall": conflict_stats(d1_mbs),
                      "n_update_files": len(d1_updates),
                      "normalization_identity_max": max([(u.get("adv_used_identity_max_err_m1") or 0.0) for u in d1_updates.values()] or [0]),
                      "grad_identity_max_rel": max([(u.get("grad_identity_max_rel_err_m1") or 0.0) for u in d1_updates.values()] or [0]),
                      "max_applied_grad_recon_err": max([(u.get("max_applied_descent_grad_recon_err") or 0.0) for u in d1_updates.values()] or [0])}
    summary["d1_diagnostics"] = d1_special
    summary["original_ppo_diagnostics_overall"] = conflict_stats(orig_mbs) if orig_mbs else None

    # ---------------- D3 credit assignment vs Original PPO ----------------
    d3_updates, d3_mbs = load_update_data([g for g in PPO_GROUPS if g["key"] == "PPO_D3"][0]["log_dir"])
    d3_raw_tr = load_transitions([g for g in PPO_GROUPS if g["key"] == "PPO_D3"][0]["log_dir"], d3_updates)
    orig_raw_tr = load_transitions(PPO_GROUPS[0]["log_dir"], orig_updates)
    d3_tr = norm_transitions(d3_raw_tr, "d3")
    orig_tr = norm_transitions(orig_raw_tr, "original_ppo")
    d3_grouped = group_transition_metrics(d3_tr)
    orig_grouped = group_transition_metrics(orig_tr)
    # CSV rows combined
    for name, grouped in (("Original_PPO", orig_grouped), ("PPO_D3", d3_grouped)):
        for section in ("remaining", "progress", "success_failure", "task_length"):
            rows_out = []
            for k, v in sorted(grouped[section].items()):
                rows_out.append({"algorithm": name, "group": k, **{kk: vv for kk, vv in v.items()}})
            pd.write_csv(pd.DATA / f"d3_credit_by_{section}_{name}.csv", rows_out)
    # combined by_remaining etc files (append D3)
    for section in ("remaining", "progress", "success_failure", "task_length"):
        p_orig = pd.DATA / f"d3_credit_by_{section}_Original_PPO.csv"
        p_d3 = pd.DATA / f"d3_credit_by_{section}_PPO_D3.csv"
        rows = []
        for p in (p_orig, p_d3):
            if p.exists():
                with open(p, encoding="utf-8") as f:
                    rows += list(csv.DictReader(f))
        pd.write_csv(pd.DATA / f"d3_credit_by_{section}.csv", rows)
    # summary combined
    d3_summary_rows = []
    for name, grouped in (("Original_PPO", orig_grouped), ("PPO_D3", d3_grouped)):
        for k, v in grouped["summary"].items():
            d3_summary_rows.append({"algorithm": name, "metric": k, "value": v})
    pd.write_csv(pd.DATA / "d3_credit_summary.csv", d3_summary_rows)
    # variance by phase
    var_rows = []
    for name, rows in (("Original_PPO", orig_tr), ("PPO_D3", d3_tr)):
        for r in phase_adv_variance(rows):
            var_rows.append({"algorithm": name, **r})
    pd.write_csv(pd.DATA / "d3_advantage_variance_by_phase.csv", var_rows)
    # KL/clip/grad/etc by phase from minibatches
    kl_rows = []
    for name, mbs in (("Original_PPO", orig_mbs), ("PPO_D3", d3_mbs)):
        for phname, a, b in PHASES500:
            sub = [m for m in mbs if a <= int(m.get("_update_episode_end", m.get("episode_end", -1)) or -1) <= b]
            if not sub:
                continue
            kl_rows.append({"algorithm": name, "phase": phname, "n_mb": len(sub),
                            "approx_kl_mean": mean([fnum(m.get("approx_kl")) for m in sub]),
                            "clip_fraction_mean": mean([fnum(m.get("clip_fraction")) for m in sub]),
                            "gradient_norm_mean": mean([fnum(m.get("gradient_norm")) for m in sub]),
                            "policy_loss_mean": mean([fnum(m.get("policy_loss")) for m in sub]),
                            "value_loss_mean": mean([fnum(m.get("value_loss")) for m in sub]),
                            "entropy_mean": mean([fnum(m.get("entropy")) for m in sub]),
                            "adv_D3_used_std_mean": mean([fnum(m.get("adv_D3_used_std")) for m in sub]),
                            "adv_D3_raw_std_mean": mean([fnum(m.get("adv_D3_std")) for m in sub])})
    pd.write_csv(pd.DATA / "d3_kl_clip_by_phase.csv", kl_rows)
    # histograms of A_S_used and A_L_used for success/failure & latency distribution (COMMON edges per metric/subset)
    hist_rows = []
    alg_rows = {"Original_PPO": orig_tr, "PPO_D3": d3_tr}
    for subset_name in ("all_complete", "success", "failure"):
        subsets = {}
        for name, rows in alg_rows.items():
            if subset_name == "all_complete":
                subsets[name] = [r for r in rows if r.get("chunk_complete")]
            elif subset_name == "success":
                subsets[name] = [r for r in rows if r.get("chunk_complete") and r.get("episode_success")]
            else:
                subsets[name] = [r for r in rows if r.get("chunk_complete") and not r.get("episode_success")]
        for keyname, key in (("advS_used", "adv_S_used"), ("advL_used", "adv_L_used")):
            pooled = []
            for name, sub in subsets.items():
                pooled += [r.get(key) for r in sub if r.get(key) is not None]
            if not pooled:
                continue
            lo = quant(pooled, 0.01); hi = quant(pooled, 0.99)
            if lo is None or hi is None or hi <= lo:
                lo = min(pooled); hi = max(pooled) + 1e-9
            edges = np.linspace(lo, hi, 41)
            for name, sub in subsets.items():
                vals = [r.get(key) for r in sub if r.get(key) is not None]
                if not vals:
                    continue
                h, _ = np.histogram(np.asarray(vals, np.float64), bins=edges)
                tot = float(h.sum()) or 1.0
                for i in range(len(h)):
                    hist_rows.append({"algorithm": name, "subset": subset_name, "metric": keyname,
                                      "bin_left": float(edges[i]), "bin_right": float(edges[i + 1]),
                                      "count": int(h[i]), "fraction": float(h[i] / tot),
                                      "n_total": len(vals), "mean": mean(vals), "std": std_s(vals),
                                      "median": quant(vals, 0.5), "p10": quant(vals, 0.1), "p90": quant(vals, 0.9)})
    pd.write_csv(pd.DATA / "d3_advantage_histograms.csv", hist_rows)
    summary["d3_credit"] = {"original": {k: orig_grouped[k] for k in ("summary", "remaining", "progress", "success_failure")},
                            "ppo_d3": {k: d3_grouped[k] for k in ("summary", "remaining", "progress", "success_failure")},
                            "n_transitions_original": len(orig_tr), "n_transitions_d3": len(d3_tr),
                            "n_transitions_complete_original": orig_grouped["summary"]["n_transitions_complete"],
                            "n_transitions_complete_d3": d3_grouped["summary"]["n_transitions_complete"]}
    # D3 update-level special metrics
    if d3_mbs:
        summary["d3_update_diagnostics"] = {
            "n_update_files": len(d3_updates), "n_mbs": len(d3_mbs),
            "lambda_S": d3_updates and list(d3_updates.values())[0].get("lambda_S"),
            "lambda_L": d3_updates and list(d3_updates.values())[0].get("lambda_L"),
            "max_adv_restore_err": max([(u.get("adv_restore_identity_max_err_vs_original_total_gae") or 0.0) for u in d3_updates.values()] or [0]),
            "max_adv_D3_vs_total_raw_err": max([(u.get("adv_D3_vs_total_raw_max_err") or 0.0) for u in d3_updates.values()] or [0]),
            "mean_adv_D3_raw_var": mean([fnum(u.get("adv_D3_raw_var")) for u in d3_updates.values()]),
            "mean_adv_total_raw_var": mean([fnum(u.get("adv_total_raw_var")) for u in d3_updates.values()]),
        }

    # ---------------- answer helper: compare each PPO vs Original / each other ----------------
    def get_win(key, wname):
        for r in window_rows:
            if r["group"] == key and r["window"] == wname:
                return r
        return None
    q = {}
    for key in ("PPO_NetDepth_FixedLR", "PPO_D1", "PPO_D3"):
        a = get_win(key, "4501-5000"); b = get_win("Original_PPO", "4501-5000")
        if a and b:
            q[key] = {"last500_reward_delta_vs_original": a["reward_mean"] - b["reward_mean"],
                      "last500_sr_delta_pp_vs_original": a["sr_pct"] - b["sr_pct"],
                      "last500_latency_delta_ms_vs_original": (a["success_avg_single_step_latency_ms"] - b["success_avg_single_step_latency_ms"]) if (a.get("success_avg_single_step_latency_ms") is not None and b.get("success_avg_single_step_latency_ms") is not None) else None,
                      "last500_reward": a["reward_mean"], "last500_sr_pct": a["sr_pct"],
                      "last500_latency_ms": a["success_avg_single_step_latency_ms"]}
    summary["ppo_vs_original_last500"] = q
    summary["ppo_stability"] = ppo_stability
    pd.write_json_atomic(pd.DATA / "analysis_summary.json", summary)
    pd.write_json_atomic(pd.DATA / "analysis_done.json", {
        "time": pd.now_bjt(), "complete": len(ppo_data["PPO_NetDepth_FixedLR"]) == EP and
        len(ppo_data["PPO_D1"]) == EP and len(ppo_data["PPO_D3"]) == EP,
        "rows": {k: len(v) for k, v in ppo_data.items()}, "partial": bool(args.partial),
        "d1_mbs": len(d1_mbs), "d3_mbs": len(d3_mbs), "d3_transitions": len(d3_tr)})
    print(json.dumps({"ok": True, "partial": args.partial,
                      "ppo_rows": {k: len(v) for k, v in ppo_data.items()},
                      "d1_updates": len(d1_updates), "d1_mbs": len(d1_mbs),
                      "d3_updates": len(d3_updates), "d3_mbs": len(d3_mbs),
                      "d3_transitions": len(d3_tr), "d3_transitions_original": len(orig_tr),
                      "ppo_vs_original_last500": q}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
