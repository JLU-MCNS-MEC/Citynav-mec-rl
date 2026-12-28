#!/usr/bin/env python3
"""Training analysis for K11-A-DDQN-DDPG-B64-LR5e5 (fair 1..5000 comparison)."""
from __future__ import annotations

import json
import math
import statistics
import sys
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bb_common as bb
import bb_metrics as bm

DATA = bb.DATA
ALGOS = ["ddqn", "ddpg"]
WINDOWS = [("1-500", 1, 500), ("501-1000", 501, 1000), ("1001-1500", 1001, 1500),
           ("1501-2000", 1501, 2000), ("2001-2500", 2001, 2500), ("2501-3000", 2501, 3000),
           ("3001-3500", 3001, 3500), ("3501-4000", 3501, 4000), ("4001-4500", 4001, 4500),
           ("4501-5000", 4501, 5000), ("3001-4000", 3001, 4000), ("4001-5000", 4001, 5000),
           ("1-5000", 1, 5000)]
STABILITY_FIELDS = ["m100_std", "m150_std", "m200_std", "m100_slope", "m150_slope", "m200_slope",
                    "m100_detrended_std", "m150_detrended_std", "m200_detrended_std",
                    "m100_max_drawdown", "m150_max_drawdown", "m200_max_drawdown"]
SERIES = [
    ("ddqn_original_b128_lr1e4", "DDQN-B128-LR1e4", "ddqn", "original", "historical_3layer_fixedlr"),
    ("ddqn_new_b64_lr5e5", "DDQN-B64-LR5e5", "ddqn", "new", "new_formal"),
    ("ddpg_original_b128_lr1e4", "DDPG-B128-LR1e4", "ddpg", "original", "historical_3layer_fixedlr"),
    ("ddpg_new_b64_lr5e5", "DDPG-B64-LR5e5", "ddpg", "new", "new_formal"),
    ("td3_original_b128_lr1e4", "TD3-NetDepth-FixedLR", "td3", "historical", "historical_3layer_fixedlr"),
    ("sac_original_b128_lr1e4", "SAC-NetDepth-FixedLR", "sac", "historical", "historical_3layer_fixedlr"),
    ("original_ppo", "Original K11-A PPO", "ppo", "historical", "original_ppo_2layer_decay"),
]


def load_series(key, algo, kind):
    if kind == "new":
        p = bb.ROOT / algo / "history.jsonl.gz"
        if not p.exists():
            p = Path(bb.TASK_BY_ALGO[algo]["run_dir"]) / "history.jsonl"
    elif kind == "original" and algo in ("ddqn", "ddpg"):
        p = Path(bb.CONFIG["historical"]["all_three_layer_histories"][algo])
    elif algo == "ppo":
        p = Path(bb.CONFIG["historical"]["original_ppo_history"])
    else:
        p = Path(bb.CONFIG["historical"]["all_three_layer_histories"][algo])
    rows = bb.read_history(p)
    out = []
    for r in rows:
        ep = int(r.get("episode", 0) or 0)
        if 1 <= ep <= 5000:
            out.append((ep, r, bm.parse_row(r)))
    out.sort(key=lambda x: x[0])
    eps = [x[0] for x in out]
    if eps != list(range(1, 5001)):
        raise SystemExit(f"{key}: history not contiguous 1..5000 (n={len(eps)})")
    return out


def row_metrics_raw(sub):
    parsed = [x[2] for x in sub]; n = len(parsed)
    succ = [p for p in parsed if p["S"]]
    Ls = [p["L"] for p in succ if p["L"] is not None]
    Cs = [p["D"] for p in succ]
    rewards = [p["R"] for p in parsed]
    Lsucc = (sum(Ls) / len(Ls)) if len(Ls) == len(succ) and Ls else None
    Csuc = (sum(Cs) / len(Cs)) if Cs else None
    sr = len(succ) / n if n else None
    sle_train = (sr * (1.0 - 0.9 * Lsucc / 400.0)) if (sr is not None and Lsucc is not None) else None
    act = bm.action_stats(parsed)
    return {
        "n_episodes": n, "n_success": len(succ), "n_failure": n - len(succ),
        "avg_reward": float(sum(rewards) / n) if n else None,
        "reward_std": (statistics.stdev(rewards) if n > 1 else 0.0),
        "sr": sr, "sr_pct": (100.0 * sr if sr is not None else None),
        "success_avg_single_step_latency_ms": Lsucc,
        "success_avg_cumulative_latency_ms": Csuc,
        "training_sle_proxy": sle_train,
        "training_sle_proxy_per_task_mean": (sum((p["R"] if p["S"] else 0.0) for p in parsed) / n) if n else None,
        "max_node_share": act["max_node_share"], "most_selected_mec_node": act["most_selected_mec_node"],
        "aggregate_normalized_entropy": act["aggregate_normalized_entropy"], "hhi": act["hhi"],
        "episode_mean_max_node_share": act["episode_mean_max_node_share"],
        "high_concentration_episode_ratio": act["single_node_high_concentration_task_share"],
        "total_action_selections": act["total_selections"],
        "_act": act,
    }


def rolling(rows, window, key):
    out = {}; q_r = deque(); q_s = deque(); q_l = deque()
    sum_r = 0.0; n_s = 0; sum_l = 0.0; n_l = 0
    for ep, r, p in rows:
        if key == "reward":
            q_r.append(float(p["R"])); sum_r += float(p["R"])
            if len(q_r) > window: sum_r -= q_r.popleft()
            if ep >= window and len(q_r) == window: out[ep] = sum_r / window
        elif key == "sr":
            v = 1.0 if p["S"] else 0.0
            q_s.append(v); n_s += v
            if len(q_s) > window: n_s -= q_s.popleft()
            if ep >= window and len(q_s) == window: out[ep] = 100.0 * n_s / window
        else:
            ss = 1.0 if p["S"] else 0.0
            q_s.append(ss); n_s += ss
            v = p["L"] if (p["S"] and p["L"] is not None) else None
            q_l.append(v)
            if v is not None: sum_l += v; n_l += 1
            if len(q_s) > window:
                n_s -= q_s.popleft()
                old = q_l.popleft()
                if old is not None: sum_l -= old; n_l -= 1
            if ep >= window and len(q_s) == window:
                out[ep] = (sum_l / n_l) if n_l > 0 else None
    return out


def ols(xs, ys):
    pts = [(float(x), float(y)) for x, y in zip(xs, ys) if y is not None and math.isfinite(float(y))]
    if len(pts) < 2: return None, None, None
    mx = sum(x for x, _ in pts) / len(pts); my = sum(y for _, y in pts) / len(pts)
    den = sum((x - mx) ** 2 for x, _ in pts)
    if den <= 0: return None, None, None
    slope = sum((x - mx) * (y - my) for x, y in pts) / den
    intercept = my - slope * mx
    resid = [y - (intercept + slope * x) for x, y in pts]
    return slope, intercept, resid


def max_drawdown(vals):
    peak = None; mdd = 0.0; cur_peak = None
    for v in vals:
        if v is None: continue
        if peak is None or v > peak: peak = v; cur_peak = v
        dd = peak - v
        if dd > mdd: mdd = dd
    return mdd if peak is not None else None


def curve_stats(curve, a, b):
    eps = [e for e in sorted(curve) if a <= e <= b]
    vals = [curve[e] for e in eps if curve.get(e) is not None]
    slope, _, resid = ols(eps, [curve.get(e) for e in eps])
    return {"std": (statistics.stdev(vals) if len(vals) > 1 else (0.0 if vals else None)),
            "slope": slope,
            "detrended_std": (statistics.stdev(resid) if resid and len(resid) > 1 else (0.0 if resid else None)),
            "max_drawdown": max_drawdown(vals)}


def main():
    bb.ensure_dirs()
    data = {}
    for key, label, algo, kind, src in SERIES:
        try:
            rows = load_series(key, algo, kind)
        except Exception as e:
            if key == "original_ppo":
                rows = None
            else:
                raise
        if rows:
            curves = {w: rolling(rows, w, "reward") for w in (100, 150, 200)}
            curves_sr = {w: rolling(rows, w, "sr") for w in (100, 200)}
            curves_lat = {w: rolling(rows, w, "latency") for w in (100, 200)}
            data[key] = {"key": key, "label": label, "algorithm": algo, "kind": kind, "source": src,
                         "rows": rows, "curves": curves, "curves_sr": curves_sr, "curves_lat": curves_lat}
    # 1) reward/SR/latency curves CSV
    reward_rows = []; sr_lat_rows = []
    for key, d in data.items():
        for ep in range(1, 5001):
            if ep >= 100:
                reward_rows.append({"series_key": key, "series_label": d["label"], "algorithm": d["algorithm"],
                                    "config_type": d["kind"], "episode": ep,
                                    "reward_m100": d["curves"][100].get(ep),
                                    "reward_m150": d["curves"][150].get(ep),
                                    "reward_m200": d["curves"][200].get(ep)})
                sr_lat_rows.append({"series_key": key, "series_label": d["label"], "algorithm": d["algorithm"],
                                    "config_type": d["kind"], "episode": ep,
                                    "sr_m100_pct": d["curves_sr"][100].get(ep), "sr_m200_pct": d["curves_sr"][200].get(ep),
                                    "success_latency_m100_ms": d["curves_lat"][100].get(ep),
                                    "success_latency_m200_ms": d["curves_lat"][200].get(ep)})
    bb.write_csv(DATA / "training_reward_m100_m150_m200.csv", reward_rows)
    bb.write_csv(DATA / "training_sr_latency_m100_m200.csv", sr_lat_rows)

    # 2) window metrics + action concentration + heatmap bins
    wm_rows = []; act_rows = []; heat_rows = []
    for key, d in data.items():
        rows = d["rows"]
        prev = None
        for wname, a, b in WINDOWS:
            sub = [x for x in rows if a <= x[0] <= b]
            m = row_metrics_raw(sub); act = m.pop("_act")
            st = {}
            for w in (100, 150, 200):
                cs = curve_stats(d["curves"][w], a, b)
                for kk, vv in cs.items():
                    st[f"m{w}_{kk}"] = vv
            rec = {"series_key": key, "series_label": d["label"], "algorithm": d["algorithm"],
                   "config_type": d["kind"], "window": wname, "start_episode": a, "end_episode": b,
                   **m, **st}
            rec["reward_improvement_vs_prev_window"] = (m["avg_reward"] - prev["avg_reward"]) if (prev and m["avg_reward"] is not None and prev["avg_reward"] is not None) else None
            rec["sr_improvement_pp_vs_prev_window"] = (m["sr_pct"] - prev["sr_pct"]) if (prev and m["sr_pct"] is not None and prev["sr_pct"] is not None) else None
            rec["success_latency_decrease_ms_vs_prev_window"] = (prev["success_avg_single_step_latency_ms"] - m["success_avg_single_step_latency_ms"]) if (prev and m["success_avg_single_step_latency_ms"] is not None and prev["success_avg_single_step_latency_ms"] is not None) else None
            wm_rows.append(rec); prev = m
            act_rows.append({
                "series_key": key, "series_label": d["label"], "algorithm": d["algorithm"],
                "config_type": d["kind"], "window": wname, "start_episode": a, "end_episode": b,
                "n_episodes_with_actions": act["n_tasks_with_actions"],
                "total_selections": act["total_selections"],
                "max_node_share": act["max_node_share"],
                "most_selected_mec_node": act["most_selected_mec_node"],
                "aggregate_normalized_entropy": act["aggregate_normalized_entropy"],
                "hhi": act["hhi"],
                "episode_mean_max_node_share": act["episode_mean_max_node_share"],
                "episode_mean_normalized_entropy": act["episode_mean_normalized_entropy"],
                "high_concentration_episode_ratio": act["single_node_high_concentration_task_share"],
                "high_concentration_rule": act["high_concentration_rule"],
                **{f"mec_freq_{i}": act["mec_frequencies"][str(i)] for i in range(10)},
            })
        # heatmap bins by 1000-episode training stages for four configs
        if key in ("ddqn_original_b128_lr1e4", "ddqn_new_b64_lr5e5", "ddpg_original_b128_lr1e4", "ddpg_new_b64_lr5e5"):
            for bname, a, b in [("1-1000", 1, 1000), ("1001-2000", 1001, 2000), ("2001-3000", 2001, 3000),
                                ("3001-4000", 3001, 4000), ("4001-5000", 4001, 5000), ("1-5000", 1, 5000)]:
                sub = [x for x in rows if a <= x[0] <= b]
                act = bm.action_stats([x[2] for x in sub])
                for node in range(10):
                    heat_rows.append({
                        "series_key": key, "series_label": d["label"], "algorithm": d["algorithm"],
                        "config_type": d["kind"], "stage_bin": bname, "start_episode": a, "end_episode": b,
                        "node": node, "count": act["mec_counts"][str(node)],
                        "frequency": act["mec_frequencies"][str(node)],
                        "total_selections": act["total_selections"],
                        "max_node_share": act["max_node_share"],
                        "most_selected_mec_node": act["most_selected_mec_node"]})
    wm_fields = list(wm_rows[0].keys())
    bb.write_csv(DATA / "training_window_metrics.csv", wm_rows, fieldnames=wm_fields)
    bb.write_csv(DATA / "training_action_concentration.csv", act_rows)
    bb.write_csv(DATA / "training_action_heatmap_bins.csv", heat_rows)

    # 3) improvement summary per series (first500 vs last500, full stability, action concentration, comparison baselines)
    imp_rows = []
    def get_row(key, w):
        return next((r for r in wm_rows if r["series_key"] == key and r["window"] == w), None)
    for key, d in data.items():
        first = get_row(key, "1-500"); last = get_row(key, "4501-5000"); full = get_row(key, "1-5000")
        def rel(a, b):
            return (100.0 * (a - b) / b) if (a is not None and b not in (None, 0)) else None
        def chg(k):
            return (last[k] - first[k]) if (first and last and first.get(k) is not None and last.get(k) is not None) else None
        # overall linear trend / detrended over M windows full 1..5000
        rec = {"series_key": key, "series_label": d["label"], "algorithm": d["algorithm"], "config_type": d["kind"],
               "first500_reward": first["avg_reward"] if first else None,
               "last500_reward": last["avg_reward"] if last else None,
               "reward_change_abs": chg("avg_reward"),
               "reward_change_rel_pct": rel(last["avg_reward"], first["avg_reward"]) if first and last else None,
               "reward_improvement_amplitude": chg("avg_reward"),
               "first500_sr_pct": first["sr_pct"] if first else None,
               "last500_sr_pct": last["sr_pct"] if last else None,
               "sr_change_pp": chg("sr_pct"), "sr_improvement_pp": chg("sr_pct"),
               "first500_success_latency_ms": first["success_avg_single_step_latency_ms"] if first else None,
               "last500_success_latency_ms": last["success_avg_single_step_latency_ms"] if last else None,
               "latency_change_ms": chg("success_avg_single_step_latency_ms"),
               "latency_decrease_ms": (-chg("success_avg_single_step_latency_ms") if chg("success_avg_single_step_latency_ms") is not None else None),
               "latency_decrease_pct": (-rel(last["success_avg_single_step_latency_ms"], first["success_avg_single_step_latency_ms"]) if first and last else None),
               "first500_success_cumulative_latency_ms": first["success_avg_cumulative_latency_ms"] if first else None,
               "last500_success_cumulative_latency_ms": last["success_avg_cumulative_latency_ms"] if last else None,
               "cumulative_latency_change_ms": chg("success_avg_cumulative_latency_ms"),
               "first500_training_sle_proxy": first["training_sle_proxy"] if first else None,
               "last500_training_sle_proxy": last["training_sle_proxy"] if last else None,
               "training_sle_proxy_change": chg("training_sle_proxy"),
               "first500_reward_std": first["reward_std"] if first else None,
               "last500_reward_std": last["reward_std"] if last else None,
               "first500_max_node_share": first["max_node_share"] if first else None,
               "last500_max_node_share": last["max_node_share"] if last else None,
               "max_node_share_change": chg("max_node_share"),
               "first500_high_concentration_ratio": first["high_concentration_episode_ratio"] if first else None,
               "last500_high_concentration_ratio": last["high_concentration_episode_ratio"] if last else None,
               "high_concentration_change": chg("high_concentration_episode_ratio"),
               "full5000_reward_std": full["reward_std"] if full else None,
               "full5000_max_node_share": full["max_node_share"] if full else None,
               "full5000_high_concentration_ratio": full["high_concentration_episode_ratio"] if full else None,
               "full5000_training_sle_proxy": full["training_sle_proxy"] if full else None,
               "full_m100_std": full["m100_std"] if full else None,
               "full_m150_std": full["m150_std"] if full else None,
               "full_m200_std": full["m200_std"] if full else None,
               # tail 4001-5000 stability
               "tail4001_5000_m100_std": get_row(key, "4001-5000")["m100_std"] if get_row(key, "4001-5000") else None,
               "tail4001_5000_m150_std": get_row(key, "4001-5000")["m150_std"] if get_row(key, "4001-5000") else None,
               "tail4001_5000_m200_std": get_row(key, "4001-5000")["m200_std"] if get_row(key, "4001-5000") else None}
        imp_rows.append(rec)
    bb.write_csv(DATA / "training_improvement_summary.csv", imp_rows)

    # 4) pairwise comparison new vs original per algorithm
    cmp_rows = []
    for algo in ALGOS:
        orig = next(r for r in imp_rows if r["algorithm"] == algo and r["config_type"] == "original")
        new = next(r for r in imp_rows if r["algorithm"] == algo and r["config_type"] == "new")
        def diff(k):
            return (new.get(k) - orig.get(k)) if (new.get(k) is not None and orig.get(k) is not None) else None
        def rel(k):
            a, b = new.get(k), orig.get(k)
            return (100.0 * (a - b) / b) if (a is not None and b not in (None, 0)) else None
        cmp_rows.append({
            "algorithm": algo, "label": bb.LABEL[algo],
            "new_config": "B64-LR5e5", "original_config": "B128-LR1e4",
            "reward_first500_change_vs_orig": diff("first500_reward"),
            "reward_last500_change_vs_orig": diff("last500_reward"),
            "reward_last500_rel_change_pct_vs_orig": rel("last500_reward"),
            "sr_last500_pp_change_vs_orig": diff("last500_sr_pct"),
            "latency_last500_change_ms_vs_orig": diff("last500_success_latency_ms"),
            "latency_last500_rel_change_pct_vs_orig": rel("last500_success_latency_ms"),
            "cumulative_latency_last500_change_ms_vs_orig": diff("last500_success_cumulative_latency_ms"),
            "sle_proxy_last500_change_vs_orig": diff("last500_training_sle_proxy"),
            "reward_std_last500_diff_vs_orig": diff("last500_reward_std"),
            "m100_std_full_diff_vs_orig": diff("full_m100_std"),
            "m200_std_full_diff_vs_orig": diff("full_m200_std"),
            "max_node_share_last500_diff_vs_orig": diff("last500_max_node_share"),
            "high_concentration_last500_diff_vs_orig": diff("last500_high_concentration_ratio"),
            "reward_gain_first_to_last500_new": new["reward_change_abs"],
            "reward_gain_first_to_last500_orig": orig["reward_change_abs"],
            "reward_gain_diff_vs_orig": (new["reward_change_abs"] - orig["reward_change_abs"]) if (new["reward_change_abs"] is not None and orig["reward_change_abs"] is not None) else None,
        })
    bb.write_csv(DATA / "training_new_vs_original_summary.csv", cmp_rows)

    # 4b) training diagnostics (Q/TD/loss/grad) per window from raw per-episode rows
    DIAG_FIELDS = ["q_value_mean", "q_value_std", "q_value_max", "q_value_min", "target_q", "target_q_value",
                   "td_error_mean_abs", "td_error_abs", "q_loss_value", "critic_loss_value", "actor_loss_value",
                   "actor_grad_norm", "critic_grad_norm", "gradient_norm", "actor_logits_std",
                   "actor_logits_range_value", "actor_max_prob", "actor_entropy", "actual_entropy",
                   "alpha_lr_mean", "lr_check_ok", "actual_batch_size", "learning_rate"]
    diag_rows = []
    def _stats(vals):
        if not vals: return None, None, None, None, 0
        arr = np.asarray(vals, dtype=float)
        return float(arr.mean()), float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, float(np.median(arr)), float(np.percentile(arr, 90)), int(len(arr))
    for key, d in data.items():
        rows = d["rows"]
        for wname, a, b in WINDOWS:
            sub = [r for ep, r, p in rows if a <= ep <= b]
            rec = {"series_key": key, "series_label": d["label"], "algorithm": d["algorithm"],
                   "config_type": d["kind"], "window": wname, "start_episode": a, "end_episode": b,
                   "n_rows": len(sub)}
            for f in DIAG_FIELDS:
                vals = []
                for r in sub:
                    v = r.get(f)
                    if v is None:
                        if f == "target_q":
                            v = r.get("target_q_value")
                        elif f == "target_q_value":
                            v = r.get("target_q")
                        elif f == "q_loss_value":
                            v = r.get("critic_loss_value") if r.get("critic_loss_value") is not None else r.get("q_loss")
                        elif f == "q_value_mean":
                            v = r.get("q_value")
                        elif f == "td_error_mean_abs":
                            v = r.get("td_error") if r.get("td_error") is not None else r.get("td_error_abs")
                        elif f == "critic_grad_norm":
                            v = r.get("gradient_norm") if r.get("gradient_norm") is not None else r.get("grad_q")
                        elif f == "actor_grad_norm":
                            v = r.get("grad_pi")
                        elif f == "actor_loss_value":
                            v = r.get("actor_loss") if r.get("actor_loss") is not None else r.get("loss_pi")
                    if isinstance(v, bool):
                        v = 1.0 if v else 0.0
                    if isinstance(v, (int, float)) and math.isfinite(float(v)):
                        vals.append(float(v))
                mn, sd, md, p90, n = _stats(vals)
                rec[f"{f}_mean"] = mn; rec[f"{f}_std"] = sd; rec[f"{f}_median"] = md
                rec[f"{f}_p90"] = p90; rec[f"{f}_n"] = n
            # signed td_error mean as well
            svals = []
            for r in sub:
                v = r.get("td_error_signed")
                if v is None:
                    # derive signed td from q - target or q_value_target diff where available
                    a1 = r.get("q_value_mean") if r.get("q_value_mean") is not None else r.get("q_value")
                    a2 = r.get("target_q_value") if r.get("target_q_value") is not None else r.get("target_q")
                    if isinstance(a1, (int, float)) and isinstance(a2, (int, float)):
                        v = float(a1) - float(a2)
                if isinstance(v, (int, float)) and math.isfinite(float(v)):
                    svals.append(float(v))
            mn, sd, md, p90, n = _stats(svals)
            rec["td_error_signed_mean"] = mn; rec["td_error_signed_std"] = sd; rec["td_error_signed_n"] = n
            diag_rows.append(rec)
    bb.write_csv(DATA / "training_diagnostics_windows.csv", diag_rows)

    # 5) compact summary JSON
    summ = {"time": bb.now_bjt(), "experiment": bb.EXP,
            "windows": [w[0] for w in WINDOWS],
            "series": {k: {"label": d["label"], "algorithm": d["algorithm"], "kind": d["kind"],
                           "first500": get_row(k, "1-500"), "last500": get_row(k, "4501-5000"),
                           "full5000": get_row(k, "1-5000")} for k, d in data.items()},
            "new_vs_original": cmp_rows,
            "improvement_summary": imp_rows,
            "source_notes": {"new": "new formal Ep0 seed42 batch64 fixed LR5e-5 histories",
                             "original_ddqn_ddpg": str(bb.CONFIG["historical"]["netdepth_3layer_server_runs_dir"]),
                             "original_td3_sac": "historical 3-layer NetDepth-FixedLR histories rows 1..5000",
                             "original_ppo": "Original K11-A PPO 2-layer decayed LR history rows 1..5000",
                             "curve_window": "exact full backward M100/M150/M200 windows; no extra smoothing",
                             "sle_train_proxy": "SR*(1-0.9*L_success/400); auxiliary training statistic only, not closed-loop result"}}
    bb.write_json_atomic(DATA / "analysis_summary.json", summ)
    print(json.dumps({"series": len(data), "window_rows": len(wm_rows),
                      "heatmap_rows": len(heat_rows), "improvement_rows": len(imp_rows),
                      "comparison_rows": len(cmp_rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
