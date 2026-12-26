#!/usr/bin/env python3
"""Quantitative analysis for K11-A-NetDepth-FixedLR using real training logs only.

Reads current four algorithm histories (server) and historical configs A-D
(truncated strictly to Episode 1..4000; missing DDQN FixedLR marked N/A).
Outputs window metrics, improvements/stability, algorithm distinction,
M100 curves, action concentration and heatmap source CSVs + summary JSON.
"""
from __future__ import annotations

import csv
import gzip
import json
import math
import statistics
import sys
from collections import deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import nd_common as nd

TASKS = nd.TASKS
CFG = nd.CONFIG
EPISODES = int(nd.CONFIG.get("episodes", 5000))  # current E target 5000 (initial 4000 extended)
COMPARE_EPISODES = 4000  # historical comparison window per original directive
ALGOS = ["ddqn", "ddpg", "td3", "sac"]
WINDOWS = [("1-500", 1, 500), ("1001-1500", 1001, 1500), ("2001-2500", 2001, 2500),
           ("3001-3500", 3001, 3500), ("3501-4000", 3501, 4000), ("3001-4000", 3001, 4000),
           ("1-4000", 1, 4000),
           ("4001-4500", 4001, 4500), ("4501-5000", 4501, 5000), ("4001-5000", 4001, 5000),
           ("1-5000", 1, 5000)]


def fnum(x):
    try:
        if x is None or str(x).strip() in ("", "None", "nan"):
            return None
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def parse_counts(r):
    sc = r.get("selected_mec_counts")
    if isinstance(sc, dict):
        vals = []
        for i in range(10):
            v = sc.get(str(i), sc.get(i, 0))
            vals.append(int(float(v or 0)))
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
            "action_counts": parse_counts(r)}


def load_history(path, cut=4000):
    p = Path(path)
    if not str(path) or not p.exists():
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
    # enforce unique contiguous 1..N for actual log validation
    eps = [r["episode"] for r in rows]
    if rows and (len(set(eps)) != len(eps) or eps != list(range(1, len(eps) + 1))):
        # keep unique by episode to avoid double counting; analysis notes duplicates
        seen = {}
        for r in rows:
            seen[r["episode"]] = r
        rows = [seen[k] for k in sorted(seen)]
    return rows


def m100_series(rows):
    """Exact full-100-episode sliding windows; values only for episode >= 100."""
    out = []
    n = len(rows)
    rq = deque(); sq = deque(); lq = deque(); sum_r = 0.0; sum_s = 0; sum_l = 0.0; n_l = 0
    for i, r in enumerate(rows):
        ep = r["episode"]
        rq.append(r); sum_r += float(r["reward"]); sum_s += 1 if r["success"] else 0
        lt = r["success_single_latency_ms"]
        if lt is not None:
            lq.append(lt); sum_l += lt; n_l += 1
        else:
            lq.append(None)
        if len(rq) > 100:
            old = rq.popleft(); sum_r -= float(old["reward"]); sum_s -= 1 if old["success"] else 0
            ol = lq.popleft()
            if ol is not None:
                sum_l -= ol; n_l -= 1
        if ep >= 100 and len(rq) == 100:
            out.append({"episode": ep,
                        "reward_m100": sum_r / 100.0,
                        "sr_m100": 100.0 * sum_s / 100.0,
                        "latency_m100_ms": (sum_l / n_l) if n_l > 0 else None,
                        "n_success_in_window": n_l})
    return out


def mean(vals):
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def std_s(vals):
    vals = [v for v in vals if v is not None]
    return statistics.stdev(vals) if len(vals) > 1 else (0.0 if len(vals) == 1 else None)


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


def window_metric(rows, a, b):
    sub = [r for r in rows if a <= r["episode"] <= b]
    if not sub:
        return None
    succ = [r for r in sub if r["success"]]
    lats = [r["success_single_latency_ms"] for r in succ if r["success_single_latency_ms"] is not None]
    cums = [r["success_cum_latency_ms"] for r in succ if r["success_cum_latency_ms"] is not None]
    return {
        "n": len(sub), "n_success": len(succ),
        "reward_mean": mean([r["reward"] for r in sub]),
        "reward_std": std_s([r["reward"] for r in sub]),
        "sr": len(succ) / len(sub), "sr_pct": 100.0 * len(succ) / len(sub),
        "success_avg_single_step_latency_ms": mean(lats),
        "success_avg_cumulative_latency_ms": mean(cums),
        "avg_navigation_steps_all": mean([r["nav_steps"] for r in sub]),
        "avg_navigation_steps_success": mean([r["nav_steps"] for r in succ]),
        "zero_service_episodes": sum(1 for r in sub if r["T"] == 0),
    }


def action_stats(sub):
    totals = [0] * 10
    valid_rows = 0
    ent_vals = []
    maxshare_vals = []
    high_conc = 0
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
    else:
        agg_ent = None; agg_max_share = None; argmax = None
    return {"n_episodes_with_actions": valid_rows, "total_action_selections": st,
            "total_counts_by_mec": {str(i): totals[i] for i in range(10)},
            "aggregate_normalized_entropy": agg_ent,
            "aggregate_max_node_share": agg_max_share,
            "most_selected_mec_node": argmax,
            "episode_mean_normalized_entropy": mean(ent_vals),
            "episode_mean_max_node_share": mean(maxshare_vals),
            "high_concentration_episode_ratio": (high_conc / valid_rows) if valid_rows else None,
            "high_concentration_rule": "per-episode max_node_share>=0.8 OR normalized_entropy<=0.3"}


def stability_metrics(rows, m100, end=None):
    if end is None:
        end = int(rows[-1]["episode"]) if rows else 4000
    first = window_metric(rows, 1, 500)
    last = window_metric(rows, max(1, end - 499), end)
    last1000 = [m for m in m100 if end - 999 <= m["episode"] <= end]
    last1000_raw = [r for r in rows if end - 999 <= r["episode"] <= end]
    eps = [m["episode"] for m in last1000]
    rd = {
        "first500": first, "last500": last,
        "reward_diff_last_minus_first": (last["reward_mean"] - first["reward_mean"]) if (last and first) else None,
        "reward_relative_improvement_pct_vs_first": (100.0 * (last["reward_mean"] - first["reward_mean"]) / first["reward_mean"]) if (last and first and first["reward_mean"]) else None,
        "sr_improvement_pp": (last["sr_pct"] - first["sr_pct"]) if (last and first) else None,
        "success_latency_reduction_ms": (first["success_avg_single_step_latency_ms"] - last["success_avg_single_step_latency_ms"]) if (last and first and first.get("success_avg_single_step_latency_ms") is not None and last.get("success_avg_single_step_latency_ms") is not None) else None,
        "success_latency_reduction_pct": (100.0 * (first["success_avg_single_step_latency_ms"] - last["success_avg_single_step_latency_ms"]) / first["success_avg_single_step_latency_ms"]) if (last and first and first.get("success_avg_single_step_latency_ms")) else None,
        "last1000_m100_reward_std": std_s([m["reward_m100"] for m in last1000]),
        "last1000_m100_sr_std_pct": std_s([m["sr_m100"] for m in last1000]),
        "last1000_m100_latency_std_ms": std_s([m["latency_m100_ms"] for m in last1000]),
        "last1000_m100_reward_slope_per_episode": ols_slope(eps, [m["reward_m100"] for m in last1000]),
        "last1000_m100_sr_slope_pct_per_episode": ols_slope(eps, [m["sr_m100"] for m in last1000]),
        "last1000_m100_latency_slope_ms_per_episode": ols_slope(eps, [m["latency_m100_ms"] for m in last1000]),
    }
    # reward M100 max drawdown over full M100 series
    peak = None; max_dd = 0.0; max_dd_pct = 0.0; peak_ep = None; trough_ep = None; cur_peak_ep = None
    for m in m100:
        v = m["reward_m100"]
        if peak is None or v > peak:
            peak = v; cur_peak_ep = m["episode"]
        dd = peak - v
        if dd > max_dd:
            max_dd = dd; peak_ep = cur_peak_ep; trough_ep = m["episode"]
            max_dd_pct = 100.0 * dd / peak if peak else None
    m100_upto = [m for m in m100 if m["episode"] <= end]
    peak = None; max_dd = 0.0; max_dd_pct = 0.0; peak_ep = None; trough_ep = None; cur_peak_ep = None
    for m in m100_upto:
        v = m["reward_m100"]
        if peak is None or v > peak:
            peak = v; cur_peak_ep = m["episode"]
        dd = peak - v
        if dd > max_dd:
            max_dd = dd; peak_ep = cur_peak_ep; trough_ep = m["episode"]
            max_dd_pct = 100.0 * dd / peak if peak else None
    rd.update({"end_episode": int(end), "reward_m100_max_drawdown_abs": max_dd, "reward_m100_max_drawdown_pct": max_dd_pct,
               "reward_m100_max_drawdown_peak_episode": peak_ep, "reward_m100_max_drawdown_trough_episode": trough_ep,
               "drawdown_definition": f"peak-to-trough decline of reward M100 series (episodes 100..{end})"})
    rd["action_last1000"] = action_stats(last1000_raw)
    rd["action_all"] = action_stats([r for r in rows if r["episode"] <= end])
    rd["action_all4000"] = rd["action_all"]  # backward-compatible key
    return rd


def load_all_configs():
    data = {}  # (config, algo) -> rows
    sources = {}
    # A original K11-A history truncated to 4000
    for a in ALGOS:
        e = CFG["original_k11a"][a]
        rows = load_history(e["history_path"], 4000)
        data[("A_256_256_decay", a)] = rows
        sources[("A_256_256_decay", a)] = {"path": e["history_path"], "available": len(rows) > 0, "rows": len(rows),
                                            "sha256": e.get("history_sha256")}
    # B and C exports
    for cfgname in ("B_128_128_decay", "C_256_128_decay"):
        for a in ALGOS:
            p = CFG["historical_comparison_configs"][cfgname]["paths"][a]
            rows = load_history(p, 4000)
            data[(cfgname, a)] = rows
            sources[(cfgname, a)] = {"path": p, "available": len(rows) > 0, "rows": len(rows),
                                      "sha256": nd.sha256_file(p) if Path(p).exists() else None}
    # D FixedLR (no ddqn)
    for a in ALGOS:
        p = CFG["historical_comparison_configs"]["D_256_256_fixed"]["paths"].get(a)
        rows = load_history(p, 4000) if p else []
        data[("D_256_256_fixed", a)] = rows
        sources[("D_256_256_fixed", a)] = {"path": p or "N/A", "available": len(rows) > 0, "rows": len(rows),
                                            "sha256": nd.sha256_file(p) if p and Path(p).exists() else None,
                                            "note": "N/A: no historical FixedLR DDQN" if p is None else
                                                    ("SAC historical FixedLR used alpha optimizer LR=3e-4 (vs 1e-4 in E)" if a == "sac" else None)}
    # E current
    for t in TASKS:
        a = t["algorithm"]
        rows = load_history(Path(t["run_dir"]) / "history.jsonl", EPISODES)
        data[("E_256_256_256_fixed", a)] = rows
        sources[("E_256_256_256_fixed", a)] = {"path": str(Path(t["run_dir"]) / "history.jsonl"),
                                                "available": len(rows) > 0, "rows": len(rows),
                                                "sha256": nd.sha256_file(Path(t["run_dir"]) / "history.jsonl") if (Path(t["run_dir"]) / "history.jsonl").exists() else None}
    # PPO series
    ppos = {}
    for name, e in CFG["ppos_reference"].items():
        rows = load_history(e["path"], 4000)
        ppos[name] = rows
        sources[(name, "ppo")] = {"path": e["path"], "available": len(rows) > 0, "rows": len(rows),
                                   "sha256": e.get("sha256")}
    return data, ppos, sources


def main():
    nd.ensure_dirs()
    data, ppos, sources = load_all_configs()
    # availability manifest
    src_rows = []
    for (cfgname, algo), s in sorted(sources.items()):
        src_rows.append({"config": cfgname, "algorithm": algo, "source_path": s["path"],
                         "available": s["available"], "rows_loaded": s["rows"], "sha256": s.get("sha256"),
                         "note": s.get("note")})
    nd.write_csv(nd.DATA / "historical_comparison_sources_used.csv", src_rows)

    # M100 curves + window/improvement metrics
    m100_rows = []
    window_rows = []
    improvement_rows = []
    summary = {"time": nd.now_bjt(), "experiment": nd.EXP, "episodes": EPISODES,
               "compare_episode_window": COMPARE_EPISODES,
               "windows": [w[0] for w in WINDOWS], "configs": {}, "sources": src_rows,
               "notes": {"single_seed": "All results are single-seed (42) training-log analyses; no cross-seed significance claim.",
                         "episode_extension_5000": "User instruction 2026-12-26 extended E from initial 4000 to 5000 episodes per algorithm; hidden/LR/epsilon/all other settings unchanged. Historical A-D comparisons use real logs truncated to first 4000 episodes (fair comparison window); E full-5000 results and first-4000 fair comparison are both reported.",
                         "fixed_lr_DDQN_N_A": "Historical Config D FixedLR has no DDQN result; marked N/A, no fabricated curve.",
                         "fixed_lr_SAC_alpha_lr": "Historical FixedLR SAC alpha optimizer LR was 3e-4; Config E SAC uses alpha optimizer LR=1e-4 (alpha itself auto-tuned with init 3e-4/min1e-5/max1e-3/eta0.5).",
                         "config_variables": {"A": "[256,256]+decayed LR", "B": "[128,128]+decayed LR", "C": "[256,128]+decayed LR",
                                              "D": "[256,256]+fixed LR (DDQN N/A; SAC alpha opt LR 3e-4)",
                                              "E": "[256,256,256]+fixed LR (SAC alpha opt LR 1e-4)"}}}
    for (cfgname, algo), rows in data.items():
        if not rows:
            summary["configs"][f"{cfgname}/{algo}"] = {"available": False, "rows": 0, "note": "N/A - not trained historically; no fabricated curve"}
            continue
        m100 = m100_series(rows)
        for m in m100:
            m100_rows.append({"config": cfgname, "algorithm": algo, **m})
        wm = {}
        for wname, a, b in WINDOWS:
            m = window_metric(rows, a, b)
            if m:
                wm[wname] = m
                window_rows.append({"config": cfgname, "algorithm": algo, "window": wname, **m})
        st = stability_metrics(rows, m100)
        st4000 = None
        if cfgname == "E_256_256_256_fixed" and len(rows) >= COMPARE_EPISODES:
            rows4000 = [r for r in rows if r["episode"] <= COMPARE_EPISODES]
            st4000 = stability_metrics(rows4000, m100_series(rows4000), end=COMPARE_EPISODES)
        improvement_rows.append({"config": cfgname, "algorithm": algo, "end_episode": st.get("end_episode"),
                                 "reward_diff_last_minus_first": st["reward_diff_last_minus_first"],
                                 "reward_relative_improvement_pct_vs_first": st["reward_relative_improvement_pct_vs_first"],
                                 "sr_improvement_pp": st["sr_improvement_pp"],
                                 "success_latency_reduction_ms": st["success_latency_reduction_ms"],
                                 "success_latency_reduction_pct": st["success_latency_reduction_pct"],
                                 "last1000_m100_reward_std": st["last1000_m100_reward_std"],
                                 "last1000_m100_sr_std_pct": st["last1000_m100_sr_std_pct"],
                                 "last1000_m100_latency_std_ms": st["last1000_m100_latency_std_ms"],
                                 "last1000_m100_reward_slope_per_episode": st["last1000_m100_reward_slope_per_episode"],
                                 "last1000_m100_sr_slope_pct_per_episode": st["last1000_m100_sr_slope_pct_per_episode"],
                                 "last1000_m100_latency_slope_ms_per_episode": st["last1000_m100_latency_slope_ms_per_episode"],
                                 "reward_m100_max_drawdown_abs": st["reward_m100_max_drawdown_abs"],
                                 "reward_m100_max_drawdown_pct": st["reward_m100_max_drawdown_pct"],
                                 "last1000_agg_norm_action_entropy": st["action_last1000"]["aggregate_normalized_entropy"],
                                 "last1000_max_mec_node_share": st["action_last1000"]["aggregate_max_node_share"],
                                 "last1000_most_selected_mec_node": st["action_last1000"]["most_selected_mec_node"],
                                 "last1000_episode_mean_norm_entropy": st["action_last1000"]["episode_mean_normalized_entropy"],
                                 "last1000_high_concentration_episode_ratio": st["action_last1000"]["high_concentration_episode_ratio"],
                                 "last1000_action_counts": json.dumps(st["action_last1000"]["total_counts_by_mec"])})
        summary["configs"][f"{cfgname}/{algo}"] = {"available": True, "rows": len(rows),
                                                   "hidden_dims": CFG["historical_comparison_configs"][cfgname]["hidden_dims"],
                                                   "lr_scheme": CFG["historical_comparison_configs"][cfgname]["lr_scheme"],
                                                   "windows": wm, "stability": st,
                                                   "stability_full5000": st if (cfgname == "E_256_256_256_fixed" and len(rows) >= 5000) else None,
                                                   "stability_4000": st4000,
                                                   "source": sources.get((cfgname, algo))}
    nd.write_csv(nd.DATA / "m100_curves_all_configs.csv", m100_rows,
                 ["config", "algorithm", "episode", "reward_m100", "sr_m100", "latency_m100_ms", "n_success_in_window"])
    nd.write_csv(nd.DATA / "window_metrics_5configs.csv", window_rows)
    nd.write_csv(nd.DATA / "training_improvements_5configs.csv", improvement_rows)

    # action concentration all configs (last1000 + all4000)
    ac_rows = []
    for (cfgname, algo), rows in data.items():
        if not rows:
            ac_rows.append({"config": cfgname, "algorithm": algo, "available": False})
            continue
        end = int(rows[-1]["episode"]) if rows else 4000
        st = stability_metrics(rows, m100_series(rows), end=end)
        a1 = st["action_last1000"]; a2 = st["action_all"]
        ac_rows.append({"config": cfgname, "algorithm": algo, "available": True, "end_episode": end,
                        "last1000_agg_norm_entropy": a1["aggregate_normalized_entropy"],
                        "last1000_max_node_share": a1["aggregate_max_node_share"],
                        "last1000_most_selected_mec": a1["most_selected_mec_node"],
                        "last1000_episode_mean_norm_entropy": a1["episode_mean_normalized_entropy"],
                        "last1000_episode_mean_max_node_share": a1["episode_mean_max_node_share"],
                        "last1000_high_concentration_episode_ratio": a1["high_concentration_episode_ratio"],
                        "all_agg_norm_entropy": a2["aggregate_normalized_entropy"],
                        "all_max_node_share": a2["aggregate_max_node_share"],
                        "all_high_concentration_episode_ratio": a2["high_concentration_episode_ratio"],
                        "all4000_agg_norm_entropy": a2["aggregate_normalized_entropy"],
                        "all4000_max_node_share": a2["aggregate_max_node_share"],
                        "all4000_high_concentration_episode_ratio": a2["high_concentration_episode_ratio"],
                        "action_counts_last1000": json.dumps(a1["total_counts_by_mec"])})
    nd.write_csv(nd.DATA / "action_concentration_by_config.csv", ac_rows)

    # heatmap source for current E: bins of 200 episodes covering 1..EPISODES
    heat_rows = []
    n_bins = int(math.ceil(EPISODES / 200.0))
    for algo in ALGOS:
        rows = data.get(("E_256_256_256_fixed", algo), [])
        for bi in range(n_bins):
            a0 = bi * 200 + 1; a1 = min(EPISODES, (bi + 1) * 200)
            sub = [r for r in rows if a0 <= r["episode"] <= a1]
            totals = [0] * 10
            for r in sub:
                c = r.get("action_counts")
                if c:
                    for i in range(10):
                        totals[i] += c[i]
            tot = sum(totals)
            for i in range(10):
                heat_rows.append({"algorithm": algo, "bin_index": bi, "episode_start": a0, "episode_end": a1,
                                  "mec_action": i, "selection_count": totals[i],
                                  "share_in_bin": (totals[i] / tot) if tot else None})
    nd.write_csv(nd.DATA / "action_heatmap_bins.csv", heat_rows)

    # PPO reference M100 curves and window metrics
    ppo_m100_rows = []
    ppo_window_rows = []
    ppo_summary = {}
    for name, rows in ppos.items():
        if not rows:
            ppo_summary[name] = {"available": False}
            continue
        m100 = m100_series(rows)
        for m in m100:
            ppo_m100_rows.append({"series": name, "algorithm": "ppo", **m})
        wm = {}
        for wname, a, b in WINDOWS:
            m = window_metric(rows, a, b)
            if m:
                wm[wname] = m
                ppo_window_rows.append({"series": name, **m, "window": wname})
        st = stability_metrics(rows, m100)
        ppo_summary[name] = {"available": True, "rows": len(rows), "windows": wm, "stability": st}
    nd.write_csv(nd.DATA / "m100_curves_ppo_reference.csv", ppo_m100_rows,
                 ["series", "algorithm", "episode", "reward_m100", "sr_m100", "latency_m100_ms", "n_success_in_window"])
    nd.write_csv(nd.DATA / "ppo_reference_window_metrics.csv", ppo_window_rows)
    summary["ppo_reference"] = ppo_summary

    # Algorithm distinction per config
    dist_rows = []
    pair_rows = []
    configs = ["A_256_256_decay", "B_128_128_decay", "C_256_128_decay", "D_256_256_fixed", "E_256_256_256_fixed"]
    dist_configs = configs + ["E_256_256_256_fixed_full5000"]
    for cfgname in dist_configs:
        # E fair comparison on first 4000 vs E full 5000
        if cfgname == "E_256_256_256_fixed":
            cfg_rows = {a: [r for r in data.get((cfgname, a), []) if r["episode"] <= COMPARE_EPISODES] for a in ALGOS}
            end_ep = COMPARE_EPISODES
        elif cfgname == "E_256_256_256_fixed_full5000":
            cfg_rows = data.get(("E_256_256_256_fixed", a), {}) if False else {a: data.get(("E_256_256_256_fixed", a), []) for a in ALGOS}
            end_ep = EPISODES
        else:
            cfg_rows = {a: data.get((cfgname, a), []) for a in ALGOS}
            end_ep = COMPARE_EPISODES
        avail = [a for a in ALGOS if cfg_rows.get(a)]
        n_algo = len(avail)
        last500 = {}
        last1000_std = {}
        last500_sr = {}
        last500_lat = {}
        for a in ALGOS:
            rows = cfg_rows.get(a, [])
            if not rows:
                continue
            wm = window_metric(rows, max(1, end_ep - 499), end_ep)
            if wm is None:
                continue
            m100 = m100_series(rows)
            st = stability_metrics(rows, m100, end=end_ep)
            last500[a] = wm["reward_mean"]
            last500_sr[a] = wm["sr_pct"]
            last500_lat[a] = wm["success_avg_single_step_latency_ms"]
            last1000_std[a] = st["last1000_m100_reward_std"]
        vals = list(last500.values())
        srs = [v for v in last500_sr.values() if v is not None]
        lats = [v for v in last500_lat.values() if v is not None]
        within = [v for v in last1000_std.values() if v is not None]
        # pairwise absolute and signed differences on last500 mean reward
        pairs = []
        for i in range(len(ALGOS)):
            for j in range(i + 1, len(ALGOS)):
                a, b = ALGOS[i], ALGOS[j]
                if a in last500 and b in last500:
                    diff = last500[a] - last500[b]
                    pairs.append((a, b, diff))
                    pair_rows.append({"config": cfgname, "end_episode": end_ep, "n_algorithms_available": n_algo,
                                      "algo_a": a, "algo_b": b,
                                      "last500_reward_a": last500[a], "last500_reward_b": last500[b],
                                      "reward_diff_a_minus_b": diff, "abs_reward_diff": abs(diff)})
        row = {
            "config": cfgname, "end_episode": end_ep, "n_algorithms_available": n_algo,
            "algorithms_available": ";".join(avail),
            "comparison_scope": ("four-algorithm" if n_algo == 4 else f"{n_algo}-algorithm (separate fair comparison; not equivalent to four-algorithm range)"),
            "last500_reward_max": max(vals) if vals else None,
            "last500_reward_min": min(vals) if vals else None,
            "last500_reward_range": (max(vals) - min(vals)) if vals else None,
            "last500_reward_std_across_algorithms": std_s(vals),
            "last500_sr_range_pp": (max(srs) - min(srs)) if srs else None,
            "last500_success_latency_range_ms": (max(lats) - min(lats)) if lats else None,
            "mean_last1000_m100_reward_std_within_algorithms": mean(within),
            "max_last1000_m100_reward_std_within_algorithms": max(within) if within else None,
            "between_algo_reward_range_over_mean_within_std": ((max(vals) - min(vals)) / mean(within)) if (vals and mean(within) and mean(within) > 0) else None,
            "between_algo_reward_std_over_mean_within_std": (std_s(vals) / mean(within)) if (vals and std_s(vals) is not None and mean(within) and mean(within) > 0) else None,
            "min_abs_pairwise_reward_diff": min(abs(x[2]) for x in pairs) if pairs else None,
            "n_pairs": len(pairs),
        }
        dist_rows.append(row)
    nd.write_csv(nd.DATA / "algorithm_distinction_by_config.csv", dist_rows)
    nd.write_csv(nd.DATA / "algorithm_pairwise_reward_diff_by_config.csv", pair_rows)

    # extra per-algorithm summary for E
    summary["distinction_by_config"] = dist_rows
    summary["pairwise_E"] = [r for r in pair_rows if r["config"] == "E_256_256_256_fixed"]
    summary["pairwise_E_full5000"] = [r for r in pair_rows if r["config"] == "E_256_256_256_fixed_full5000"]
    summary["algorithm_distinction_notes"] = {
        "four_algo_configs": "A, B, C, E(first-4000 fair comparison) and E_full5000 have all four algorithms; D has only DDPG/TD3/SAC (3-algorithm comparison). Do not treat 3-algorithm range as equivalent to 4-algorithm range.",
        "episode_extension_5000": "E formal training extended from initial 4000 to 5000 episodes by user instruction 2026-12-26; E_256_256_256_fixed is fair first-4000 comparison with A-D; E_256_256_256_fixed_full5000 reports final 5000-episode distinction.",
        "E_changes_vs_A": "For DDQN in E vs A, both network depth (2->3 hidden layers) and LR schedule (decayed 1e-4->3e-5 -> fixed 1e-4) change; performance change cannot be attributed solely to depth.",
        "E_changes_vs_D": "E vs D changes only hidden depth [256,256] -> [256,256,256] for DDPG/TD3/SAC, but for SAC also changes alpha optimizer LR 3e-4 -> 1e-4.",
        "B_vs_C": "B [128,128] and C [256,128] share decayed-LR scheme; E vs B/C changes both depth and LR scheme; A vs B/C changes width only (same decay scheme).",
        "single_seed": "Single seed 42; do not claim cross-seed statistical significance.",
    }
    nd.write_json_atomic(nd.DATA / "analysis_summary.json", summary)
    nd.write_json_atomic(nd.DATA / "analysis_done.json",
                         {"ok": True, "time": nd.now_bjt(), "configs": len(configs),
                          "curve_rows": len(m100_rows), "ppo_curve_rows": len(ppo_m100_rows),
                          "all_E_complete": all(len(data.get(("E_256_256_256_fixed", a), [])) == EPISODES for a in ALGOS)})
    print(json.dumps({"ok": True, "time": nd.now_bjt(),
                      "m100_rows": len(m100_rows), "ppo_m100_rows": len(ppo_m100_rows),
                      "configs": len(configs),
                      "E_complete": all(len(data.get(("E_256_256_256_fixed", a), [])) == EPISODES for a in ALGOS),
                      "distinction_E": [r for r in dist_rows if r["config"] == "E_256_256_256_fixed"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
