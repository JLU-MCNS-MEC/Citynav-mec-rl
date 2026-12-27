#!/usr/bin/env python3
"""Training-process analysis for K11-A-Baseline-Final.

Uses real per-episode training logs only. Exact backward moving windows:
M100/M150/M200; no extra smoothing, no fabricated values. New 4 algorithms
(3-layer 256-256-256 fixed LR 1e-4, strict resume 5001..6000) plus original
K11-A two-layer decayed-LR 4 algorithms and Original K11-A PPO references for
figures/comparisons.
"""
from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from collections import deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bl_common as bl
import bl_metrics as bm

DATA = bl.DATA
ALGOS = ["ddqn", "ddpg", "td3", "sac"]
WINDOWS = [("1-500", 1, 500), ("3501-4000", 3501, 4000), ("4001-4500", 4001, 4500),
           ("4501-5000", 4501, 5000), ("5001-5500", 5001, 5500), ("5501-6000", 5501, 6000),
           ("4001-5000", 4001, 5000), ("5001-6000", 5001, 6000), ("1-6000", 1, 6000)]
ORIG_ROOT = Path("/data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000")
ORIG_ALGO_DIR = {"ddqn": "dqn", "ddpg": "ddpg", "td3": "td3", "sac": "sac", "ppo": "ppo"}
SERIES = [("new_3layer_fixed1e-4", "K11-A-Baseline-Final 3-layer fixed LR 1e-4", a, "new", a) for a in ALGOS] + \
         [("orig_2layer_decay", "K11-A original 2-layer decayed LR", a, "orig", a) for a in ALGOS] + \
         [("orig_original_ppo", "Original K11-A PPO 2-layer decayed LR", "ppo", "orig", "ppo")]


def load_series(kind, algo):
    if kind == "new":
        p = bl.TRAINING / algo / "history.jsonl.gz"
        if not p.exists():
            p = Path(bl.TASK_BY_ALGO[algo]["run_dir"]) / "history.jsonl"
    else:
        p = ORIG_ROOT / ORIG_ALGO_DIR[algo] / "history.jsonl"
    rows = bl.read_history(p)
    out = []
    for r in rows:
        ep = int(r.get("episode", 0) or 0)
        if ep < 1 or ep > 6000:
            continue
        out.append((ep, r, bm.parse_row(r)))
    out.sort(key=lambda x: x[0])
    # validate contiguous 1..6000
    eps = [x[0] for x in out]
    if eps != list(range(1, 6001)):
        raise SystemExit(f"{kind}/{algo} history not contiguous 1..6000: n={len(eps)} first={eps[:3]} last={eps[-3:]}")
    return out


def row_metrics(sub):
    """sub: list of (ep, raw, parsed)."""
    n = len(sub)
    parsed = [x[2] for x in sub]
    succ = [p for p in parsed if p["S"]]
    Ls = [p["L"] for p in succ if p["L"] is not None]
    Cs = [p["D"] for p in succ]
    rewards = [p["R"] for p in parsed]
    sle_proxy = float(sum((p["R"] if p["S"] else 0.0) for p in parsed) / n) if n else None
    act = bm.action_stats(parsed)
    sd = statistics.stdev(rewards) if len(rewards) > 1 else 0.0
    return {
        "n": n, "n_success": len(succ), "n_failure": n - len(succ),
        "reward_mean": float(sum(rewards) / n) if n else None,
        "reward_std": float(sd),
        "sr": (len(succ) / n) if n else None,
        "sr_pct": (100.0 * len(succ) / n) if n else None,
        "success_avg_single_step_latency_ms": (float(sum(Ls) / len(Ls)) if len(Ls) == len(succ) and Ls else None),
        "success_avg_cumulative_latency_ms": (float(sum(Cs) / len(Cs)) if Cs else None),
        "training_sle_proxy": sle_proxy,
        "max_node_share": act["max_node_share"],
        "most_selected_mec_node": act["most_selected_mec_node"],
        "aggregate_normalized_entropy": act["aggregate_normalized_entropy"],
        "hhi": act["hhi"],
        "episode_mean_max_node_share": act["episode_mean_max_node_share"],
        "single_node_high_concentration_task_share": act["single_node_high_concentration_task_share"],
        "total_selections": act["total_selections"],
        "n_tasks_with_actions": act["n_tasks_with_actions"],
        "_parsed": parsed, "_act": act,
    }


def clean_metrics(m):
    return {k: v for k, v in m.items() if not k.startswith("_")}


def rolling(rows_parsed, window, key):
    """Exact full backward moving window ending at each episode (only ep>=window)."""
    out = []
    q_r = deque(); q_s = deque(); q_l = deque(); q_c = deque()
    sum_r = 0.0; n_s = 0; sum_l = 0.0; n_l = 0; sum_c = 0.0
    for ep, r, p in rows_parsed:
        val_r = float(p["R"]) if key == "reward" else (1.0 if p["S"] else 0.0) if key == "sr" else (p["L"] if p["S"] and p["L"] is not None else None)
        if key == "reward":
            q_r.append(val_r); sum_r += val_r
            if len(q_r) > window:
                sum_r -= q_r.popleft()
            if ep >= window and len(q_r) == window:
                out.append((ep, sum_r / window))
        elif key == "sr":
            q_s.append(val_r); n_s += val_r
            if len(q_s) > window:
                n_s -= q_s.popleft()
            if ep >= window and len(q_s) == window:
                out.append((ep, 100.0 * n_s / window))
        else:  # latency / cumulative
            q_s.append(1.0 if p["S"] else 0.0); n_s += 1.0 if p["S"] else 0.0
            q_l.append(val_r)
            if val_r is not None:
                sum_l += val_r; n_l += 1
            q_c.append(float(p["D"]) if p["S"] else None)
            if q_c[-1] is not None:
                sum_c += q_c[-1]
            if len(q_s) > window:
                n_s -= q_s.popleft()
                old_l = q_l.popleft()
                if old_l is not None:
                    sum_l -= old_l; n_l -= 1
                old_c = q_c.popleft()
                if old_c is not None:
                    sum_c -= old_c
            if ep >= window and len(q_s) == window:
                if key == "latency":
                    out.append((ep, (sum_l / n_l) if n_l > 0 else None))
                else:
                    out.append((ep, (sum_c / n_s) if n_s > 0 else None))
    return out


def ols_slope(xs, ys):
    pts = [(float(x), float(y)) for x, y in zip(xs, ys) if y is not None and math.isfinite(float(y))]
    n = len(pts)
    if n < 2:
        return None
    mx = sum(x for x, _ in pts) / n; my = sum(y for _, y in pts) / n
    den = sum((x - mx) ** 2 for x, _ in pts)
    if den <= 0:
        return None
    return sum((x - mx) * (y - my) for x, y in pts) / den


def main():
    bl.ensure_dirs()
    data = {}
    for ck, clabel, algo, kind, s_algo in SERIES:
        data[(ck, algo)] = {"config_key": ck, "config_label": clabel, "algorithm": algo,
                            "kind": kind, "label": bl.LABEL.get(algo, "Original PPO"),
                            "rows": load_series(kind, s_algo)}
    # 1. window metrics (new four; required) + original reference extra
    wm_new = []; wm_orig = []
    for (ck, algo), info in data.items():
        for wname, a, b in WINDOWS:
            sub = [x for x in info["rows"] if a <= x[0] <= b]
            if not sub:
                continue
            m = clean_metrics(row_metrics(sub))
            rec = {"config_key": ck, "config_label": info["config_label"],
                   "algorithm": algo, "algorithm_label": info["label"],
                   "window": wname, "start_episode": a, "end_episode": b, **m}
            (wm_new if info["kind"] == "new" else wm_orig).append(rec)
    wfields = ["config_key", "config_label", "algorithm", "algorithm_label", "window", "start_episode", "end_episode",
               "n", "n_success", "n_failure", "reward_mean", "reward_std", "sr", "sr_pct",
               "success_avg_single_step_latency_ms", "success_avg_cumulative_latency_ms",
               "training_sle_proxy", "max_node_share", "most_selected_mec_node",
               "aggregate_normalized_entropy", "hhi", "episode_mean_max_node_share",
               "single_node_high_concentration_task_share", "total_selections", "n_tasks_with_actions"]
    bl.write_csv(DATA / "training_window_metrics.csv", wm_new, fieldnames=wfields)
    bl.write_csv(DATA / "training_window_metrics_original_ref.csv", wm_orig, fieldnames=wfields)

    # 2. M100/M150/M200 curves for all series (new four, original two-layer four, Original PPO)
    reward_curves = []; sr_lat_curves = []
    curve_cache = {}
    for (ck, algo), info in data.items():
        rows = info["rows"]
        r100 = dict(rolling(rows, 100, "reward")); r150 = dict(rolling(rows, 150, "reward")); r200 = dict(rolling(rows, 200, "reward"))
        sr100 = dict(rolling(rows, 100, "sr")); sr200 = dict(rolling(rows, 200, "sr"))
        l100 = dict(rolling(rows, 100, "latency")); l200 = dict(rolling(rows, 200, "latency"))
        c100 = dict(rolling(rows, 100, "cum")); c200 = dict(rolling(rows, 200, "cum"))
        curve_cache[(ck, algo)] = {"r100": r100, "r150": r150, "r200": r200, "sr100": sr100, "sr200": sr200,
                                   "l100": l100, "l200": l200, "c100": c100, "c200": c200}
        for ep in range(100, 6001):
            reward_curves.append({
                "config_key": ck, "config_label": info["config_label"], "algorithm": algo,
                "algorithm_label": info["label"], "episode": ep,
                "reward_m100": r100.get(ep), "reward_m150": r150.get(ep), "reward_m200": r200.get(ep)})
            sr_lat_curves.append({
                "config_key": ck, "config_label": info["config_label"], "algorithm": algo,
                "algorithm_label": info["label"], "episode": ep,
                "sr_m100_pct": sr100.get(ep), "sr_m200_pct": sr200.get(ep),
                "success_latency_m100_ms": l100.get(ep), "success_latency_m200_ms": l200.get(ep),
                "success_cum_latency_m100_ms": c100.get(ep), "success_cum_latency_m200_ms": c200.get(ep)})
    bl.write_csv(DATA / "training_reward_m100_m150_m200.csv", reward_curves)
    bl.write_csv(DATA / "training_sr_latency_m100_m200.csv", sr_lat_curves)

    # 3. action concentration + heatmap source
    conc_rows = []; heat_rows = []
    for (ck, algo), info in data.items():
        rows = info["rows"]
        for wname, a, b in [("1-500", 1, 500), ("3501-4000", 3501, 4000), ("4001-4500", 4001, 4500),
                            ("4501-5000", 4501, 5000), ("5001-5500", 5001, 5500),
                            ("5501-6000", 5501, 6000), ("5001-6000", 5001, 6000), ("1-6000", 1, 6000)]:
            sub = [x for x in rows if a <= x[0] <= b]
            m = row_metrics(sub)
            act = m["_act"]
            conc_rows.append({
                "config_key": ck, "config_label": info["config_label"], "algorithm": algo,
                "algorithm_label": info["label"], "window": wname, "start_episode": a, "end_episode": b,
                "n_episodes_with_actions": act["n_tasks_with_actions"],
                "total_selections": act["total_selections"],
                "max_node_share": act["max_node_share"], "most_selected_mec_node": act["most_selected_mec_node"],
                "aggregate_normalized_entropy": act["aggregate_normalized_entropy"],
                "hhi": act["hhi"], "episode_mean_max_node_share": act["episode_mean_max_node_share"],
                "episode_mean_normalized_entropy": act["episode_mean_normalized_entropy"],
                "high_concentration_task_share": act["single_node_high_concentration_task_share"],
                "high_concentration_rule": act["high_concentration_rule"],
                "mec_freq_0": act["mec_frequencies"]["0"], "mec_freq_1": act["mec_frequencies"]["1"],
                "mec_freq_2": act["mec_frequencies"]["2"], "mec_freq_3": act["mec_frequencies"]["3"],
                "mec_freq_4": act["mec_frequencies"]["4"], "mec_freq_5": act["mec_frequencies"]["5"],
                "mec_freq_6": act["mec_frequencies"]["6"], "mec_freq_7": act["mec_frequencies"]["7"],
                "mec_freq_8": act["mec_frequencies"]["8"], "mec_freq_9": act["mec_frequencies"]["9"]})
        for wname, a, b in [("1-6000", 1, 6000), ("last1000_5001-6000", 5001, 6000), ("4501-5000", 4501, 5000)]:
            sub = [x for x in rows if a <= x[0] <= b]
            act = row_metrics(sub)["_act"]
            for node in range(10):
                heat_rows.append({
                    "config_key": ck, "config_label": info["config_label"], "algorithm": algo,
                    "algorithm_label": info["label"], "window": wname, "node": node,
                    "count": act["mec_counts"][str(node)],
                    "frequency": act["mec_frequencies"][str(node)]})
    bl.write_csv(DATA / "training_action_concentration.csv", conc_rows)
    bl.write_csv(DATA / "training_action_heatmap.csv", heat_rows)

    # 4. improvement summary (new four)
    imp_rows = []
    for a in ALGOS:
        info = data[("new_3layer_fixed1e-4", a)]; rows = info["rows"]
        first = row_metrics([x for x in rows if 1 <= x[0] <= 500])
        last = row_metrics([x for x in rows if 5501 <= x[0] <= 6000])
        w5000 = row_metrics([x for x in rows if 4501 <= x[0] <= 5000])
        w6000 = row_metrics([x for x in rows if 5501 <= x[0] <= 6000])
        last1000 = row_metrics([x for x in rows if 5001 <= x[0] <= 6000])
        e5000 = rows[4999]; e6000 = rows[5999]
        c = curve_cache[("new_3layer_fixed1e-4", a)]
        eps_last = list(range(5001, 6001))
        m100_vals = [c["r100"].get(ep) for ep in eps_last if c["r100"].get(ep) is not None]
        m200_vals = [c["r200"].get(ep) for ep in eps_last if c["r200"].get(ep) is not None]
        m100_slope = ols_slope(eps_last, [c["r100"].get(ep) for ep in eps_last])
        m200_slope = ols_slope(eps_last, [c["r200"].get(ep) for ep in eps_last])
        def rel(a0, b0):
            return (100.0 * (b0 - a0) / a0) if (a0 is not None and b0 is not None and a0 != 0) else None
        sl = lambda k: (last[k] - first[k]) if (last.get(k) is not None and first.get(k) is not None) else None
        sp = lambda k: (last[k] - w5000[k]) if (last.get(k) is not None and w5000.get(k) is not None) else None
        imp_rows.append({
            "algorithm": a, "label": bl.LABEL[a],
            "first500_reward": first["reward_mean"], "last500_reward": last["reward_mean"],
            "reward_change_abs": sl("reward_mean"), "reward_change_rel_pct": rel(first["reward_mean"], last["reward_mean"]),
            "first500_sr_pct": first["sr_pct"], "last500_sr_pct": last["sr_pct"],
            "sr_change_pp": sl("sr_pct"),
            "first500_success_latency_ms": first["success_avg_single_step_latency_ms"],
            "last500_success_latency_ms": last["success_avg_single_step_latency_ms"],
            "success_latency_change_ms": sl("success_avg_single_step_latency_ms"),
            "success_latency_change_rel_pct": rel(first["success_avg_single_step_latency_ms"], last["success_avg_single_step_latency_ms"]),
            "first500_success_cumulative_latency_ms": first["success_avg_cumulative_latency_ms"],
            "last500_success_cumulative_latency_ms": last["success_avg_cumulative_latency_ms"],
            "success_cumulative_latency_change_ms": sl("success_avg_cumulative_latency_ms"),
            "success_cumulative_latency_change_rel_pct": rel(first["success_avg_cumulative_latency_ms"], last["success_avg_cumulative_latency_ms"]),
            "first500_training_sle_proxy": first["training_sle_proxy"], "last500_training_sle_proxy": last["training_sle_proxy"],
            "training_sle_proxy_change_abs": sl("training_sle_proxy"),
            "first500_reward_std": first["reward_std"], "last500_reward_std": last["reward_std"],
            "first500_max_node_share": first["max_node_share"], "last500_max_node_share": last["max_node_share"],
            "max_node_share_change": sl("max_node_share"),
            "first500_high_concentration_share": first["single_node_high_concentration_task_share"],
            "last500_high_concentration_share": last["single_node_high_concentration_task_share"],
            "high_concentration_share_change": sl("single_node_high_concentration_task_share"),
            "ep5000_reward": e5000[2]["R"], "ep6000_reward": e6000[2]["R"],
            "ep5000_success": bool(e5000[2]["S"]), "ep6000_success": bool(e6000[2]["S"]),
            "ep5000_success_latency_ms": e5000[2]["L"], "ep6000_success_latency_ms": e6000[2]["L"],
            "ep5000_selected_mec_counts": json.dumps(e5000[1].get("selected_mec_counts") or e5000[1].get("model_selection")),
            "ep6000_selected_mec_counts": json.dumps(e6000[1].get("selected_mec_counts") or e6000[1].get("model_selection")),
            "window4501_5000_reward": w5000["reward_mean"], "window5501_6000_reward": w6000["reward_mean"],
            "window_reward_change_abs": sp("reward_mean"),
            "window_reward_change_rel_pct": rel(w5000["reward_mean"], w6000["reward_mean"]),
            "window4501_5000_sr_pct": w5000["sr_pct"], "window5501_6000_sr_pct": w6000["sr_pct"],
            "window_sr_change_pp": sp("sr_pct"),
            "window4501_5000_success_latency_ms": w5000["success_avg_single_step_latency_ms"],
            "window5501_6000_success_latency_ms": w6000["success_avg_single_step_latency_ms"],
            "window_success_latency_change_ms": sp("success_avg_single_step_latency_ms"),
            "window4501_5000_success_cumulative_latency_ms": w5000["success_avg_cumulative_latency_ms"],
            "window5501_6000_success_cumulative_latency_ms": w6000["success_avg_cumulative_latency_ms"],
            "window_success_cumulative_latency_change_ms": sp("success_avg_cumulative_latency_ms"),
            "window4501_5000_max_node_share": w5000["max_node_share"],
            "window5501_6000_max_node_share": w6000["max_node_share"],
            "window_max_node_share_change": sp("max_node_share"),
            "window4501_5000_high_concentration_share": w5000["single_node_high_concentration_task_share"],
            "window5501_6000_high_concentration_share": w6000["single_node_high_concentration_task_share"],
            "window_high_concentration_share_change": sp("single_node_high_concentration_task_share"),
            "last1000_max_node_share": last1000["max_node_share"],
            "last1000_high_concentration_share": last1000["single_node_high_concentration_task_share"],
            "last1000_reward_std": last1000["reward_std"],
            "last1000_m100_reward_std": statistics.stdev(m100_vals) if len(m100_vals) > 1 else 0.0,
            "last1000_m200_reward_std": statistics.stdev(m200_vals) if len(m200_vals) > 1 else 0.0,
            "last1000_m100_reward_slope_per_episode": m100_slope,
            "last1000_m200_reward_slope_per_episode": m200_slope,
            "last1000_m100_sr_slope_pct_per_episode": ols_slope(eps_last, [c["sr100"].get(ep) for ep in eps_last]),
            "last1000_m100_latency_slope_ms_per_episode": ols_slope(eps_last, [c["l100"].get(ep) for ep in eps_last]),
        })
    bl.write_csv(DATA / "training_improvement_summary.csv", imp_rows)

    # compact JSON summary for report
    def get_wm(algo, w, kind="new"):
        key = ("new_3layer_fixed1e-4", algo) if kind == "new" else ("orig_2layer_decay", algo)
        for rec in (wm_new if kind == "new" else wm_orig):
            if rec["config_key"] == key[0] and rec["algorithm"] == algo and rec["window"] == w:
                return rec
        return None
    summary = {"time": bl.now_bjt(),
               "windows": [w[0] for w in WINDOWS],
               "new_algorithm_improvements": {r["algorithm"]: {k: r[k] for k in (
                   "first500_reward", "last500_reward", "reward_change_abs", "reward_change_rel_pct",
                   "first500_sr_pct", "last500_sr_pct", "sr_change_pp",
                   "first500_success_latency_ms", "last500_success_latency_ms",
                   "success_latency_change_ms", "first500_training_sle_proxy", "last500_training_sle_proxy",
                   "first500_max_node_share", "last500_max_node_share",
                   "first500_high_concentration_share", "last500_high_concentration_share",
                   "window4501_5000_reward", "window5501_6000_reward", "window_reward_change_abs",
                   "window4501_5000_sr_pct", "window5501_6000_sr_pct", "window_sr_change_pp",
                   "window4501_5000_success_latency_ms", "window5501_6000_success_latency_ms",
                   "window4501_5000_max_node_share", "window5501_6000_max_node_share",
                   "window4501_5000_high_concentration_share", "window5501_6000_high_concentration_share",
                   "last1000_max_node_share", "last1000_high_concentration_share",
                   "last1000_m100_reward_std", "last1000_m200_reward_std",
                   "ep5000_reward", "ep6000_reward")} for r in imp_rows},
               "td3_concentration": {r["algorithm"]: {k: r[k] for k in (
                   "first500_max_node_share", "last500_max_node_share",
                   "window4501_5000_max_node_share", "window5501_6000_max_node_share", "last1000_max_node_share",
                   "first500_high_concentration_share", "last500_high_concentration_share",
                   "window4501_5000_high_concentration_share", "window5501_6000_high_concentration_share",
                   "last1000_high_concentration_share")} for r in imp_rows},
               "source_notes": {
                   "new": "strict resumed K11-A-NetDepth-FixedLR 5001..6000 + historical 1..5000 (same 3-layer fixed 1e-4 config)",
                   "original_two_layer": str(ORIG_ROOT),
                   "original_ppo": f"{ORIG_ROOT}/ppo/history.jsonl rows 1..6000",
                   "m_smoothing": "none; exact full backward moving windows M100/M150/M200; no outlier removal"}}
    bl.write_json_atomic(DATA / "training_analysis_summary.json", summary)
    print(json.dumps({"windows_rows_new": len(wm_new), "window_rows_orig": len(wm_orig),
                      "reward_curve_rows": len(reward_curves), "sr_latency_rows": len(sr_lat_curves),
                      "concentration_rows": len(conc_rows), "improvement_rows": len(imp_rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
