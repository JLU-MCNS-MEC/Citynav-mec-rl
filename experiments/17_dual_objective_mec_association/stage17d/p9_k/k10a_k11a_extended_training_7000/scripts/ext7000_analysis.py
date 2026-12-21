#!/usr/bin/env python3
"""EXT7000 complete training statistics, M100 curves, window comparisons,
action concentration and convergence diagnostics.

M100 definition (fixed):
  W_e = [max(1, e-99), e]
  Reward_M100(e) = mean actual_episode_reward over i in W_e
  SR_M100(e)     = mean success over i in W_e
  Latency_M100(e)= sum_{i in W_e, S_i=1} L_i / sum_{i in W_e} S_i ; NaN if no success
  L_i is the episode success single-step latency (L_i_ms / avg_single_step_latency_ms).
Episode 5001 therefore uses episodes 4902..5001 inclusive.

Outputs (in experiment root):
  EXT7000_TRAINING_STATS.csv
  EXT7000_WINDOW_COMPARISON.csv
  EXT7000_ACTION_CONCENTRATION.csv
  diagnostics/ext7000_analysis.json
  diagnostics/ext7000_action_distributions.json
  plots/data/ext7000_m100_series.csv
"""
from __future__ import annotations
import argparse, csv, json, math, os, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ext7000_common as ec

ROOT = ec.ROOT
ALGOS = ec.ALGOS
EXPS = ["K10-A", "K11-A"]
EXP_SHORT = ec.EXP_SHORT
DISPLAY = ec.DISPLAY
EXPERT_ORDER = ["small", "medium", "ts", "tm", "large"]
NODE_TYPES = [EXPERT_ORDER[i % 5] for i in range(10)]  # verified against env.nodes[i].model_type
M100_N = 100
WINDOWS = [(1, 500), (3501, 4000), (4001, 4500), (4501, 5000),
           (5001, 5500), (5501, 6000), (6001, 6500), (6501, 7000)]
# Additional composite/equal windows needed for comparisons (not extra rows in fixed TRAINING_STATS)
COMPARISON_WINDOWS = [(4001, 5000), (5001, 6000), (6001, 7000)]
ALL_METRIC_WINDOWS = WINDOWS + COMPARISON_WINDOWS
ACTION_WINDOWS = [(4001, 5000), (5001, 6000), (6001, 7000)]
COMPARISONS = [
    ("equal_1000_4001_5000_vs_6001_7000", (4001, 5000), (6001, 7000)),
    ("equal_500_4501_5000_vs_6501_7000", (4501, 5000), (6501, 7000)),
    ("continuation_early_4001_5000_vs_5001_6000", (4001, 5000), (5001, 6000)),
    ("continuation_late_5001_6000_vs_6001_7000", (5001, 6000), (6001, 7000)),
    ("equal_1000_4001_5000_vs_6501_7000_shifted", (4001, 5000), (6501, 7000)),
]
METRICS = [
    ("avg_actual_reward", "reward", 1.0, ""),
    ("raw_reward_std", "reward", 1.0, ""),
    ("m100_reward_mean", "reward", 1.0, ""),
    ("m100_reward_std", "reward", 1.0, ""),
    ("success_rate", "fraction", 1.0, ""),
    ("sr_m100_mean", "fraction", 1.0, ""),
    ("sr_m100_std", "fraction", 1.0, ""),
    ("success_single_step_latency_ms", "ms", 1.0, ""),
    ("latency_m100_mean", "ms", 1.0, ""),
    ("latency_m100_std", "ms", 1.0, ""),
    ("success_cumulative_latency_ms", "ms", 1.0, ""),
    ("success_nav_steps", "steps", 1.0, ""),
    ("failure_nav_steps", "steps", 1.0, ""),
    ("slope_reward_per_1000", "reward/1000ep", 1.0, ""),
    ("slope_sr_per_1000", "fraction/1000ep", 1.0, ""),
    ("slope_success_single_step_latency_ms_per_1000", "ms/1000ep", 1.0, ""),
]
METRIC_UNIT = {"avg_actual_reward": "reward", "raw_reward_std": "reward", "m100_reward_mean": "reward", "m100_reward_std": "reward",
               "success_rate": "fraction", "sr_m100_mean": "fraction", "sr_m100_std": "fraction",
               "success_single_step_latency_ms": "ms", "latency_m100_mean": "ms", "latency_m100_std": "ms",
               "success_cumulative_latency_ms": "ms", "success_nav_steps": "steps", "failure_nav_steps": "steps",
               "slope_reward_per_1000": "reward/1000ep", "slope_sr_per_1000": "fraction/1000ep",
               "slope_success_single_step_latency_ms_per_1000": "ms/1000ep"}


def win_str(w):
    return f"{w[0]}-{w[1]}"


def _finite(x):
    try:
        return x is not None and math.isfinite(float(x))
    except Exception:
        return False


def _mean(a):
    return float(np.mean(a)) if len(a) else float("nan")


def _std(a):
    a = np.asarray(a, dtype=float)
    return float(np.std(a, ddof=1)) if len(a) > 1 else float("nan")


def _slope(x, y):
    """OLS slope, intercept, SE, t for finite pairs; slope per episode."""
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    x = x[m]; y = y[m]; n = len(x)
    if n < 3 or np.ptp(x) <= 0:
        return {"n": int(n), "slope": float("nan"), "intercept": float("nan"), "se": float("nan"), "t": float("nan")}
    xm = x.mean(); ym = y.mean()
    sxx = float(np.sum((x - xm) ** 2))
    sxy = float(np.sum((x - xm) * (y - ym)))
    slope = sxy / sxx; intercept = ym - slope * xm
    resid = y - (intercept + slope * x)
    sse = float(np.sum(resid ** 2))
    se = math.sqrt(max(0.0, (sse / max(1, n - 2)) / sxx))
    t = float(slope / se) if se > 0 else float("nan")
    return {"n": int(n), "slope": float(slope), "intercept": float(intercept), "se": float(se), "t": t}


def load_task_rows(exp, algo, require_full=False):
    tid = ec.task_id(exp, algo)
    d = ec.task_dir(exp, algo)
    p_final = d / "history_1_7000.jsonl"
    p_live = d / "history.jsonl"
    path = p_final if p_final.exists() else p_live
    if not path.exists():
        return tid, d, None, [], {"history_path": str(path), "exists": False, "complete": False}
    rows = ec.read_jsonl(path)
    eps = [int(r.get("episode")) for r in rows if r.get("episode") is not None]
    complete = (len(rows) == 7000 and eps == list(range(1, 7001)))
    meta = {"history_path": str(path), "rows": len(rows), "first_episode": eps[0] if eps else None,
            "last_episode": eps[-1] if eps else None, "complete": bool(complete),
            "episodes_contiguous_from_1": eps == list(range(1, len(eps) + 1))}
    if require_full and not complete:
        raise SystemExit(f"{tid}: history not complete 1..7000 ({len(rows)} rows, last={eps[-1] if eps else None}) at {path}")
    return tid, d, path, rows, meta


def extract_series(rows):
    """Extract numeric episode arrays and action fields from history rows (episode ordered)."""
    eps = np.asarray([int(r["episode"]) for r in rows], dtype=int)
    # sort by episode just in case; verify contiguous
    order = np.argsort(eps, kind="stable")
    if not np.all(order == np.arange(len(eps))):
        rows = [rows[i] for i in order]; eps = eps[order]
    n = len(rows)
    reward = np.full(n, np.nan); success = np.zeros(n, dtype=bool); success_f = np.zeros(n)
    nav = np.full(n, np.nan); lat = np.full(n, np.nan); cum = np.full(n, np.nan)
    task_id = [None] * n; term = [None] * n
    model_sel = [None] * n; expert_sel = [None] * n
    for j, r in enumerate(rows):
        rv = r.get("actual_episode_reward", r.get("reward", r.get("training_reward")))
        reward[j] = float(rv) if _finite(rv) else np.nan
        s = bool(r.get("success", False))
        success[j] = s; success_f[j] = 1.0 if s else 0.0
        ny = r.get("nav_steps", r.get("navigation_steps", r.get("steps")))
        nav[j] = float(ny) if _finite(ny) else np.nan
        lv = r.get("L_i_ms", r.get("avg_single_step_latency_ms", r.get("mean_step_latency_ms")))
        lat[j] = float(lv) if _finite(lv) else np.nan
        cv = r.get("cumulative_e2e_ms")
        cum[j] = float(cv) if _finite(cv) else np.nan
        task_id[j] = r.get("task_id"); term[j] = r.get("termination_reason")
        ms = r.get("model_selection")
        if isinstance(ms, list) and len(ms) == 10 and all(_finite(x) for x in ms):
            model_sel[j] = [int(x) for x in ms]
        es = r.get("expert_selection")
        if isinstance(es, dict) and all(k in es for k in EXPERT_ORDER):
            expert_sel[j] = {k: int(es[k]) for k in EXPERT_ORDER}
    return {"episode": eps, "reward": reward, "success": success, "success_f": success_f,
            "nav_steps": nav, "latency": lat, "cumulative": cum, "task_id": task_id,
            "termination_reason": term, "model_selection": model_sel, "expert_selection": expert_sel,
            "experiment": rows[0].get("experiment") if rows else None,
            "algorithm": rows[0].get("algorithm") if rows else None,
            "seed": rows[0].get("seed") if rows else None}


def compute_m100(ser):
    n = len(ser["episode"])
    out = {"reward_m100": np.full(n, np.nan), "sr_m100": np.full(n, np.nan),
           "latency_m100": np.full(n, np.nan), "n_success_m100": np.zeros(n, dtype=int),
           "window_start": np.zeros(n, dtype=int), "window_end": np.zeros(n, dtype=int)}
    rew = ser["reward"]; succ = ser["success"]; lat = ser["latency"]
    for j in range(n):
        ep = int(ser["episode"][j])
        # index j corresponds to episode ep (validated contiguous from 1 in complete runs)
        start_ep = max(1, ep - (M100_N - 1)); end_ep = ep
        i0 = start_ep - 1; i1 = j + 1
        out["window_start"][j] = start_ep; out["window_end"][j] = end_ep
        rw = rew[i0:i1]
        out["reward_m100"][j] = float(np.nanmean(rw)) if np.any(np.isfinite(rw)) else float("nan")
        out["sr_m100"][j] = float(np.mean(succ[i0:i1]))
        sl = succ[i0:i1]
        ns = int(np.sum(sl))
        out["n_success_m100"][j] = ns
        if ns > 0:
            lw = lat[i0:i1][sl]
            # if any success latency is non-finite, use finite values if present
            out["latency_m100"][j] = float(np.nanmean(lw)) if np.any(np.isfinite(lw)) else float("nan")
        else:
            out["latency_m100"][j] = float("nan")
    return out


def window_metrics(ser, m100, w):
    a, b = w
    eps = ser["episode"]
    m = (eps >= a) & (eps <= b)
    if not np.any(m):
        return {"available": False, "n_episodes": 0}
    rew = ser["reward"][m]; succ = ser["success"][m]; succf = ser["success_f"][m]
    nav = ser["nav_steps"][m]; lat = ser["latency"][m]; cum = ser["cumulative"][m]
    mrw = m100["reward_m100"][m]; msr = m100["sr_m100"][m]; mlat = m100["latency_m100"][m]
    n = int(np.sum(m)); ns = int(np.sum(succ)); nf = n - ns
    d = {"available": True, "start_window": a, "end_window": b, "n_episodes": n, "n_success": ns, "n_failure": nf}
    d["avg_actual_reward"] = _mean(rew)
    d["raw_reward_std"] = _std(rew)
    d["m100_reward_mean"] = _mean(mrw)
    d["m100_reward_std"] = _std(mrw)
    d["success_rate"] = _mean(succf)
    d["sr_m100_mean"] = _mean(msr)
    d["sr_m100_std"] = _std(msr)
    d["success_single_step_latency_ms"] = _mean(lat[succ])
    d["latency_m100_mean"] = _mean(mlat)
    d["latency_m100_std"] = _std(mlat)
    d["success_cumulative_latency_ms"] = _mean(cum[succ])
    d["success_nav_steps"] = _mean(nav[succ])
    d["failure_nav_steps"] = _mean(nav[~succ]) if nf > 0 else float("nan")
    x = eps[m].astype(float)
    s1 = _slope(x, rew)
    s2 = _slope(x, succf)
    # success latency slope uses success episodes only (no success => NaN)
    xs = eps[m][succ].astype(float); ys = lat[succ]
    s3 = _slope(xs, ys)
    d["slope_reward_per_1000"] = s1["slope"] * 1000.0
    d["slope_reward_t"] = s1["t"]
    d["slope_sr_per_1000"] = s2["slope"] * 1000.0
    d["slope_sr_t"] = s2["t"]
    d["slope_success_single_step_latency_ms_per_1000"] = s3["slope"] * 1000.0
    d["slope_success_latency_t"] = s3["t"]
    d["slope_note"] = ("slopes are ordinary least-squares per-episode trends x1000; success latency slope uses successful episodes only; "
                       "M100 std is descriptive over overlapping rolling windows, not independent samples")
    return d


def _empty_action_window(w):
    return {"window": win_str(w), "start_episode": w[0], "end_episode": w[1],
            "n_episodes_window": 0, "n_episodes_action_available": 0,
            "n_episodes_model_selection_missing": 0, "n_episodes_expert_selection_missing": 0,
            "n_service_steps": 0, "mec_counts": {f"mec_{i}": 0 for i in range(10)},
            "mec_shares": {f"mec_{i}": None for i in range(10)},
            "expert_counts": {k: 0 for k in EXPERT_ORDER},
            "expert_shares": {k: None for k in EXPERT_ORDER},
            "available": False, "unavailable_reason": None,
            "feasible_conditional_action_rates": "unavailable: per-step feasible MEC mask is not recorded in history.jsonl",
            "note": "training action distribution (behaviour policy / exploration), not deterministic closed-loop policy"}


def compute_action_window(rows, ser, w):
    a, b = w
    d = _empty_action_window(w)
    eps = ser["episode"]
    mask = np.where((eps >= a) & (eps <= b))[0]
    d["n_episodes_window"] = int(len(mask))
    if len(mask) == 0:
        d["unavailable_reason"] = "window not present in history"
        return d
    node_counts = np.zeros(10, dtype=np.int64)
    exp_counts = {k: 0 for k in EXPERT_ORDER}
    n_avail = 0; n_missing_ms = 0; n_missing_es = 0; n_steps = 0
    for j in mask:
        ms = ser["model_selection"][j]
        es = ser["expert_selection"][j]
        if ms is None:
            n_missing_ms += 1
        else:
            arr = np.asarray(ms, dtype=np.int64)
            if np.any(arr < 0): raise SystemExit(f"negative model_selection at episode {int(eps[j])}")
            node_counts += arr
            n_steps += int(arr.sum())
            n_avail += 1
            # derive expert counts from model_selection + fixed node type mapping
            for i, v in enumerate(arr):
                exp_counts[NODE_TYPES[i]] += int(v)
            if es is not None:
                # consistency check against recorded expert_selection (should match exactly)
                for k in EXPERT_ORDER:
                    if int(es[k]) != int(sum(int(arr[i]) for i in range(10) if NODE_TYPES[i] == k)):
                        # record only; do not silently overwrite
                        d.setdefault("expert_consistency_mismatch_episodes", []).append(int(eps[j]))
        if es is None:
            n_missing_es += 1
    d["n_episodes_action_available"] = n_avail
    d["n_episodes_model_selection_missing"] = n_missing_ms
    d["n_episodes_expert_selection_missing"] = n_missing_es
    d["n_service_steps"] = int(n_steps)
    if n_avail == 0:
        d["unavailable_reason"] = "model_selection missing for all episodes in window"
        return d
    shares = node_counts.astype(float) / max(1, n_steps)
    eshares = {k: float(exp_counts[k]) / max(1, n_steps) for k in EXPERT_ORDER}
    d["mec_counts"] = {f"mec_{i}": int(node_counts[i]) for i in range(10)}
    d["mec_shares"] = {f"mec_{i}": float(shares[i]) for i in range(10)}
    d["expert_counts"] = {k: int(exp_counts[k]) for k in EXPERT_ORDER}
    d["expert_shares"] = {k: float(eshares[k]) for k in EXPERT_ORDER}
    # concentration metrics over MEC nodes (10 actions)
    nz = shares[shares > 0]
    entropy_nat = float(-np.sum(nz * np.log(nz))) if len(nz) else 0.0
    entropy_bits = entropy_nat / math.log(2) if entropy_nat > 0 else 0.0
    max_entropy_nat = math.log(10.0)
    d["mec_entropy_nat"] = entropy_nat
    d["mec_entropy_bits"] = entropy_bits
    d["mec_action_entropy_norm"] = float(entropy_nat / max_entropy_nat) if max_entropy_nat > 0 else float("nan")
    d["mec_Neff_exp_H"] = float(math.exp(entropy_nat))
    d["mec_HHI"] = float(np.sum(shares ** 2))
    order = np.argsort(-node_counts, kind="stable")
    d["top1_mec_node"] = int(order[0]); d["top1_mec_share"] = float(shares[order[0]])
    d["top4_mec_share"] = float(np.sum(shares[order[:4]]))
    d["top4_mec_nodes"] = [int(x) for x in order[:4]]
    d["used_mec_nodes"] = int(np.sum(node_counts > 0))
    d["unused_mec_nodes"] = [int(i) for i in range(10) if node_counts[i] == 0]
    eorder = sorted(EXPERT_ORDER, key=lambda k: (-exp_counts[k], EXPERT_ORDER.index(k)))
    d["top1_expert"] = eorder[0]; d["top1_expert_share"] = float(eshares[eorder[0]])
    d["used_experts"] = int(sum(1 for k in EXPERT_ORDER if exp_counts[k] > 0))
    e_nz = np.asarray([eshares[k] for k in EXPERT_ORDER if eshares[k] > 0], dtype=float)
    e_ent = float(-np.sum(e_nz * np.log(e_nz))) if len(e_nz) else 0.0
    d["expert_entropy_nat"] = e_ent
    d["expert_action_entropy_norm"] = float(e_ent / math.log(5.0))
    d["expert_Neff_exp_H"] = float(math.exp(e_ent))
    d["expert_HHI"] = float(sum(eshares[k] ** 2 for k in EXPERT_ORDER))
    d["available"] = True
    d["action_fields_coverage"] = float(n_avail / len(mask))
    if n_missing_ms > 0 or n_missing_es > 0:
        d["unavailable_reason"] = f"partial: model_selection missing {n_missing_ms}/{len(mask)} episodes; shares use available episodes only"
    return d


def metric_fmt(metric, v):
    if not _finite(v):
        return "NaN"
    if metric in ("success_rate", "sr_m100_mean", "sr_m100_std", "slope_sr_per_1000"):
        return f"{v * 100.0:.2f}%"
    if metric in ("avg_actual_reward", "raw_reward_std", "m100_reward_mean", "m100_reward_std", "slope_reward_per_1000"):
        return f"{v:.4f}"
    if "latency" in metric:
        return f"{v:.2f} ms"
    if "steps" in metric:
        return f"{v:.2f}"
    return f"{v:.4f}"


def analyze(require_full=True, quiet=False):
    tasks = []
    all_series = {}
    metas = {}
    for exp in EXPS:
        for algo in ALGOS:
            tid, d, path, rows, meta = load_task_rows(exp, algo, require_full=require_full)
            metas[tid] = meta
            if rows:
                ser = extract_series(rows)
                m100 = compute_m100(ser)
                all_series[(exp, algo)] = {"tid": tid, "dir": str(d), "path": str(path), "series": ser, "m100": m100, "meta": meta}
                tasks.append((exp, algo))
            else:
                all_series[(exp, algo)] = {"tid": tid, "dir": str(d), "path": str(path), "series": None, "m100": None, "meta": meta}
    # ---- M100 series CSV
    m100_csv = ROOT / "plots/data/ext7000_m100_series.csv"
    m100_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(m100_csv, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["experiment", "algorithm", "episode", "window_start", "window_end",
                     "reward_m100", "sr_m100", "latency_m100_ms", "n_success_m100",
                     "actual_episode_reward", "success", "L_i_ms", "cumulative_e2e_ms", "nav_steps"])
        for exp in EXPS:
            for algo in ALGOS:
                ent = all_series[(exp, algo)]
                if ent["series"] is None: continue
                ser = ent["series"]; m100 = ent["m100"]
                for j in range(len(ser["episode"])):
                    wr.writerow([exp, algo, int(ser["episode"][j]), int(m100["window_start"][j]), int(m100["window_end"][j]),
                                 "" if not _finite(m100["reward_m100"][j]) else f"{m100['reward_m100'][j]:.10g}",
                                 "" if not _finite(m100["sr_m100"][j]) else f"{m100['sr_m100'][j]:.10g}",
                                 "" if not _finite(m100["latency_m100"][j]) else f"{m100['latency_m100'][j]:.10g}",
                                 int(m100["n_success_m100"][j]),
                                 "" if not _finite(ser["reward"][j]) else f"{ser['reward'][j]:.10g}",
                                 int(bool(ser["success"][j])),
                                 "" if not _finite(ser["latency"][j]) else f"{ser['latency'][j]:.10g}",
                                 "" if not _finite(ser["cumulative"][j]) else f"{ser['cumulative'][j]:.10g}",
                                 "" if not _finite(ser["nav_steps"][j]) else f"{ser['nav_steps'][j]:.10g}"])
    # ---- Stats and window comparisons and action concentration
    stats_rows = []
    stats_json = {"created_at": ec.now_bjt(), "m100_definition": "W_e=[max(1,e-99),e]; reward/SR mean over W_e; latency=sum_{success in W_e} L_i / count_success; NaN if no success",
                  "windows": [win_str(w) for w in WINDOWS], "tasks": {}, "task_order": [ec.task_id(e, a) for e, a in ec.QUEUE_ORDER]}
    comp_rows = []
    action_rows = []
    action_json = {"created_at": ec.now_bjt(), "node_types": {f"mec_{i}": NODE_TYPES[i] for i in range(10)},
                   "expert_order": EXPERT_ORDER, "windows": [win_str(w) for w in ACTION_WINDOWS],
                   "note": "Training action distributions reflect behaviour policy with exploration; they are NOT deterministic closed-loop policy distributions. "
                           "feasible-conditional action rates are unavailable because per-step feasible MEC masks are not stored in history.jsonl.",
                   "tasks": {}}
    approx_row_counts = []
    for exp in EXPS:
        for algo in ALGOS:
            ent = all_series[(exp, algo)]; tid = ent["tid"]
            ser = ent["series"]; m100 = ent["m100"]
            task_d = {"experiment": exp, "variant": EXP_SHORT[exp], "algorithm": algo, "task_id": tid,
                      "history_meta": ent["meta"], "windows": {}, "action_windows": {}}
            if ser is not None:
                for w in ALL_METRIC_WINDOWS:
                    wm = window_metrics(ser, m100, w)
                    task_d["windows"][win_str(w)] = wm
                    if w in WINDOWS:
                        row = {"experiment": exp, "variant": EXP_SHORT[exp], "algorithm": algo, "algorithm_display": DISPLAY[algo],
                               "window": win_str(w), "window_start": w[0], "window_end": w[1]}
                        for mname, _, _, _ in METRICS:
                            row[mname] = wm.get(mname, float("nan")) if wm.get("available") else float("nan")
                        row["n_episodes"] = wm.get("n_episodes", 0); row["n_success"] = wm.get("n_success", 0); row["n_failure"] = wm.get("n_failure", 0)
                        row["available"] = bool(wm.get("available", False))
                        stats_rows.append(row)
                # comparisons
                for cname, wa, wb in COMPARISONS:
                    va = task_d["windows"].get(win_str(wa), {}); vb = task_d["windows"].get(win_str(wb), {})
                    for mname, unitkind, scale, _ in METRICS:
                        a_val = va.get(mname, float("nan")) if va.get("available") else float("nan")
                        b_val = vb.get(mname, float("nan")) if vb.get("available") else float("nan")
                        delta = (b_val - a_val) if (_finite(a_val) and _finite(b_val)) else float("nan")
                        comp_rows.append({"experiment": exp, "variant": EXP_SHORT[exp], "algorithm": algo,
                                          "algorithm_display": DISPLAY[algo], "comparison": cname,
                                          "window_a": win_str(wa), "window_b": win_str(wb), "metric": mname,
                                          "unit": METRIC_UNIT.get(mname, ""), "value_a": a_val, "value_b": b_val,
                                          "delta_b_minus_a": delta,
                                          "pct_change_b_vs_a": (100.0 * delta / abs(a_val)) if (_finite(delta) and _finite(a_val) and a_val != 0) else float("nan")})
                # action windows
                for w in ACTION_WINDOWS:
                    ad = compute_action_window(rows=ser, ser=ser, w=w)
                    task_d["action_windows"][win_str(w)] = ad
                    ar = {"experiment": exp, "variant": EXP_SHORT[exp], "algorithm": algo, "algorithm_display": DISPLAY[algo],
                          "window": win_str(w), "start_episode": w[0], "end_episode": w[1],
                          "available": ad["available"], "n_episodes_window": ad["n_episodes_window"],
                          "n_episodes_action_available": ad["n_episodes_action_available"],
                          "n_episodes_model_selection_missing": ad["n_episodes_model_selection_missing"],
                          "n_episodes_expert_selection_missing": ad["n_episodes_expert_selection_missing"],
                          "n_service_steps": ad["n_service_steps"],
                          "top1_expert": ad.get("top1_expert"), "top1_expert_share": ad.get("top1_expert_share"),
                          "top1_mec_node": ad.get("top1_mec_node"), "top1_mec_share": ad.get("top1_mec_share"),
                          "top4_mec_share": ad.get("top4_mec_share"), "used_experts": ad.get("used_experts"),
                          "used_mec_nodes": ad.get("used_mec_nodes"),
                          "mec_action_entropy_norm": ad.get("mec_action_entropy_norm"),
                          "mec_entropy_bits": ad.get("mec_entropy_bits"),
                          "mec_Neff_exp_H": ad.get("mec_Neff_exp_H"),
                          "mec_HHI": ad.get("mec_HHI"),
                          "expert_action_entropy_norm": ad.get("expert_action_entropy_norm"),
                          "expert_Neff_exp_H": ad.get("expert_Neff_exp_H"),
                          "expert_HHI": ad.get("expert_HHI")}
                    for i in range(10):
                        ar[f"mec_{i}_count"] = ad["mec_counts"].get(f"mec_{i}", 0)
                        ar[f"mec_{i}_share"] = ad["mec_shares"].get(f"mec_{i}")
                    for k in EXPERT_ORDER:
                        ar[f"expert_{k}_count"] = ad["expert_counts"].get(k, 0)
                        ar[f"expert_{k}_share"] = ad["expert_shares"].get(k)
                    ar["feasible_conditional_action_rates"] = ad.get("feasible_conditional_action_rates")
                    ar["unavailable_reason"] = ad.get("unavailable_reason")
                    ar["note"] = ad.get("note")
                    action_rows.append(ar)
            else:
                for w in ALL_METRIC_WINDOWS:
                    wm = {"available": False, "n_episodes": 0}
                    task_d["windows"][win_str(w)] = wm
                    if w in WINDOWS:
                        row = {"experiment": exp, "variant": EXP_SHORT[exp], "algorithm": algo, "algorithm_display": DISPLAY[algo],
                               "window": win_str(w), "window_start": w[0], "window_end": w[1]}
                        for mname, _, _, _ in METRICS: row[mname] = float("nan")
                        row["n_episodes"] = 0; row["n_success"] = 0; row["n_failure"] = 0; row["available"] = False
                        stats_rows.append(row)
                for w in ACTION_WINDOWS:
                    ad = _empty_action_window(w); task_d["action_windows"][win_str(w)] = ad
                    ar = {"experiment": exp, "variant": EXP_SHORT[exp], "algorithm": algo, "algorithm_display": DISPLAY[algo],
                          "window": win_str(w), "start_episode": w[0], "end_episode": w[1], "available": False,
                          "n_episodes_window": 0, "n_episodes_action_available": 0, "n_episodes_model_selection_missing": 0,
                          "n_episodes_expert_selection_missing": 0, "n_service_steps": 0,
                          "feasible_conditional_action_rates": ad["feasible_conditional_action_rates"],
                          "unavailable_reason": "task history not found", "note": ad["note"]}
                    action_rows.append(ar)
            stats_json["tasks"][tid] = task_d
    # write stats CSV
    stats_cols = ["experiment", "variant", "algorithm", "algorithm_display", "window", "window_start", "window_end",
                  "n_episodes", "n_success", "n_failure", "available"] + [m[0] for m in METRICS]
    stats_p = ROOT / "EXT7000_TRAINING_STATS.csv"
    with open(stats_p, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=stats_cols)
        wr.writeheader()
        for r in stats_rows:
            wr.writerow({k: (r.get(k) if not isinstance(r.get(k), float) else ("" if not _finite(r.get(k)) else f"{r[k]:.10g}")) for k in stats_cols})
    # write comparison CSV
    comp_cols = ["experiment", "variant", "algorithm", "algorithm_display", "comparison", "window_a", "window_b",
                 "metric", "unit", "value_a", "value_b", "delta_b_minus_a", "pct_change_b_vs_a"]
    comp_p = ROOT / "EXT7000_WINDOW_COMPARISON.csv"
    with open(comp_p, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=comp_cols)
        wr.writeheader()
        for r in comp_rows:
            wr.writerow({k: (r.get(k) if not isinstance(r.get(k), float) else ("" if not _finite(r.get(k)) else f"{r[k]:.10g}")) for k in comp_cols})
    # write action concentration CSV
    node_cols = []
    for i in range(10): node_cols += [f"mec_{i}_count", f"mec_{i}_share"]
    exp_cols = []
    for k in EXPERT_ORDER: exp_cols += [f"expert_{k}_count", f"expert_{k}_share"]
    action_cols = ["experiment", "variant", "algorithm", "algorithm_display", "window", "start_episode", "end_episode",
                   "available", "n_episodes_window", "n_episodes_action_available",
                   "n_episodes_model_selection_missing", "n_episodes_expert_selection_missing", "n_service_steps",
                   "top1_expert", "top1_expert_share", "top1_mec_node", "top1_mec_share", "top4_mec_share",
                   "used_experts", "used_mec_nodes", "mec_action_entropy_norm", "mec_entropy_bits",
                   "mec_Neff_exp_H", "mec_HHI", "expert_action_entropy_norm", "expert_Neff_exp_H", "expert_HHI"] + node_cols + exp_cols + \
                  ["feasible_conditional_action_rates", "unavailable_reason", "note"]
    act_p = ROOT / "EXT7000_ACTION_CONCENTRATION.csv"
    with open(act_p, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=action_cols, extrasaction="ignore")
        wr.writeheader()
        for r in action_rows:
            wr.writerow({k: (r.get(k) if not isinstance(r.get(k), float) else ("" if not _finite(r.get(k)) else f"{r[k]:.10g}")) for k in action_cols})
    # action distributions JSON
    for exp in EXPS:
        for algo in ALGOS:
            tid = ec.task_id(exp, algo)
            action_json["tasks"][tid] = {"experiment": exp, "algorithm": algo,
                                         "windows": stats_json["tasks"][tid]["action_windows"]}
        # ---- convergence & discrimination summaries
    # last-1000 algorithm discrimination per experiment and metric
    disc = {"last_1000_window": "6001-7000", "note": "descriptive spread across five algorithms; single seed, training distributions only",
            "by_experiment": {}, "paired_k11a_minus_k10a_last_1000": {}, "paired_k11a_minus_k10a_equal_windows": {}}
    for exp in EXPS:
        disc["by_experiment"][exp] = {}
        for mname in ["avg_actual_reward", "success_rate", "success_single_step_latency_ms",
                      "success_cumulative_latency_ms", "success_nav_steps", "failure_nav_steps",
                      "raw_reward_std", "m100_reward_std", "sr_m100_std", "latency_m100_std"]:
            vals = {}
            for algo in ALGOS:
                tid = ec.task_id(exp, algo)
                wm = stats_json["tasks"][tid]["windows"].get("6001-7000", {})
                vals[algo] = wm.get(mname, float("nan")) if wm.get("available") else float("nan")
            arr = np.asarray([vals[a] for a in ALGOS], dtype=float)
            fin = arr[np.isfinite(arr)]
            dd = {"values": vals}
            if len(fin):
                best = ALGOS[int(np.nanargmax(arr))] if mname not in ("success_single_step_latency_ms", "success_cumulative_latency_ms", "success_nav_steps", "failure_nav_steps") else ALGOS[int(np.nanargmin(arr))]
                worst = ALGOS[int(np.nanargmin(arr))] if mname not in ("success_single_step_latency_ms", "success_cumulative_latency_ms", "success_nav_steps", "failure_nav_steps") else ALGOS[int(np.nanargmax(arr))]
                dd.update({"mean": float(np.mean(fin)), "std_across_algos": _std(fin), "min": float(np.min(fin)), "max": float(np.max(fin)),
                           "range": float(np.max(fin) - np.min(fin)), "best_algorithm": best, "worst_algorithm": worst,
                           "max_over_min": (float(np.nanmax(arr) / np.nanmin(arr)) if np.nanmin(arr) != 0 else float("nan")),
                           "cv_across_algos": (float(_std(fin) / abs(np.mean(fin))) if np.mean(fin) != 0 else float("nan"))})
            disc["by_experiment"][exp][mname] = dd
    for algo in ALGOS:
        t10 = ec.task_id("K10-A", algo); t11 = ec.task_id("K11-A", algo)
        for label, wkey in [("last_1000_window_6001_7000", "6001-7000"), ("pre_equal_4001_5000", "4001-5000")]:
            key = "paired_k11a_minus_k10a_last_1000" if wkey == "6001-7000" else "paired_k11a_minus_k10a_equal_windows"
            kd = {}
            for mname in ["avg_actual_reward", "success_rate", "success_single_step_latency_ms",
                          "success_cumulative_latency_ms", "success_nav_steps", "failure_nav_steps",
                          "raw_reward_std", "m100_reward_std", "sr_m100_std", "latency_m100_std"]:
                a = stats_json["tasks"][t10]["windows"].get(wkey, {}).get(mname, float("nan"))
                b = stats_json["tasks"][t11]["windows"].get(wkey, {}).get(mname, float("nan"))
                kd[mname] = {"K10-A": a, "K11-A": b, "delta_K11A_minus_K10A": (b - a) if (_finite(a) and _finite(b)) else float("nan")}
            disc[key].setdefault(wkey, {})[algo] = kd
    stats_json["algorithm_discrimination"] = disc
    # save action json and analysis json
    ec.atomic_json(ROOT / "diagnostics/ext7000_analysis.json", stats_json)
    ec.atomic_json(ROOT / "diagnostics/ext7000_action_distributions.json", action_json)
    # cross-check summary printed
    if not quiet:
        print(f"analysis written: tasks_with_history={len(tasks)}/10 rows_stats={len(stats_rows)} rows_comp={len(comp_rows)} rows_action={len(action_rows)}")
        for exp in EXPS:
            for algo in ALGOS:
                tid = ec.task_id(exp, algo); meta = metas[tid]
                print(f"  {tid}: rows={meta.get('rows',0)} complete={meta.get('complete')} path={meta.get('history_path')}")
    return stats_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-full", action="store_true", help="require all 10 histories complete 1..7000")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    analyze(require_full=args.require_full, quiet=args.quiet)


if __name__ == "__main__":
    main()
