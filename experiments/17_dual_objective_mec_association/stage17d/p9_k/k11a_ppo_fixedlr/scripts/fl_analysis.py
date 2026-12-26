#!/usr/bin/env python3
"""Quantitative analysis for K11-A-PPO-FixedLR (training logs only).

Three PPO configs (Original PPO reused historical 6000; FixedLR-2/3 new 6000):
windows, metrics, stability, LR consistency, action concentration/heatmaps,
update-level stability, seven-algorithm comparison (4 NetDepth DRL + 3 PPO first5000).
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
import fl_common as fl

EP = 6000
WINDOWS = [("1-500", 1, 500), ("501-1000", 501, 1000), ("1001-1500", 1001, 1500),
           ("1501-2000", 1501, 2000), ("2001-2500", 2001, 2500), ("2501-3000", 2501, 3000),
           ("3001-3500", 3001, 3500), ("3501-4000", 3501, 4000), ("4001-4500", 4001, 4500),
           ("4501-5000", 4501, 5000), ("5001-5500", 5001, 5500), ("5501-6000", 5501, 6000),
           ("3001-4000", 3001, 4000), ("4001-5000", 4001, 5000), ("5001-6000", 5001, 6000),
           ("1-4000", 1, 4000), ("1-5000", 1, 5000), ("1-6000", 1, 6000)]
PHASES500 = [(f"{a}-{b}", a, b) for a, b in zip(range(1, 6001, 500), range(500, 6001, 500))]
LOR_DISPLAY = "deep blue"
PPO_ORDER = ["Original_PPO", "PPO_FixedLR_2", "PPO_FixedLR_3"]
PPO_LABEL = {"Original_PPO": "Original PPO", "PPO_FixedLR_2": "PPO-FixedLR-2", "PPO_FixedLR_3": "PPO-FixedLR-3"}
ND_ALGOS = ["ddqn", "ddpg", "td3", "sac"]
ND_LABEL = {"ddqn": "DDQN-NetDepth-FixedLR", "ddpg": "DDPG-NetDepth-FixedLR",
            "td3": "TD3-NetDepth-FixedLR", "sac": "SAC-NetDepth-FixedLR"}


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


def parse_counts(r):
    sc = r.get("mec_node_selection_counts")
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


def parse_experts(r):
    sc = r.get("expert_selection_counts")
    if isinstance(sc, dict) and sc:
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
    term = str(r.get("termination_reason") or "")
    return {"episode": ep, "reward": reward, "success": success, "T": T,
            "avg_latency_ms": lat, "cum_latency_ms": cum, "nav_steps": nav,
            "success_single_latency_ms": (lat if success and lat is not None and T > 0 else None),
            "success_cum_latency_ms": (cum if success else None),
            "action_counts": parse_counts(r), "expert_counts": parse_experts(r),
            "policy_entropy": fnum(r.get("entropy")),
            "learning_rate": fnum(r.get("learning_rate")),
            "termination_reason": term, "failure": bool(r.get("failure", not success)),
            "task_id": r.get("task_id"), "task_order": r.get("task_order"),
            "success_reward_component": fnum(r.get("success_reward_component")),
            "latency_reward_component": fnum(r.get("latency_reward_component")),
            "no_feasible_mec_count": fnum(r.get("no_feasible_mec_count")),
            "gpu": r.get("gpu"), "elapsed_time": fnum(r.get("elapsed_time")),
            "cumulative_elapsed_sec": fnum(r.get("cumulative_elapsed_sec"))}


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
    rq = deque(); sum_r = 0.0; sum_s = 0; lq = deque(); sum_l = 0.0; n_l = 0
    for r in rows:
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
            out.append({"episode": ep, "reward_m": sum_r / float(W), "sr_pct_m": 100.0 * sum_s / float(W),
                        "latency_ms_m": (sum_l / n_l) if n_l > 0 else None, "n_success_in_window": n_l})
    return out


def action_stats(sub):
    totals = [0] * 10; etot = defaultdict(int)
    valid = 0; ent_vals = []; maxshare_vals = []; high_conc = 0
    for r in sub:
        c = r.get("action_counts")
        if c and sum(c) > 0:
            valid += 1; s = sum(c)
            for i in range(10):
                totals[i] += c[i]
            p = [x / s for x in c if x > 0]
            ent = -sum(pi * math.log(pi) for pi in p) / math.log(10.0)
            ent_vals.append(ent); ms = max(c) / s; maxshare_vals.append(ms)
            if ms >= 0.8 or ent <= 0.3:
                high_conc += 1
        e = r.get("expert_counts")
        if e:
            for k, v in e.items():
                etot[str(k)] += int(v)
    st = sum(totals); et = sum(etot.values())
    if st > 0:
        pagg = [x / st for x in totals if x > 0]
        agg_ent = -sum(pi * math.log(pi) for pi in pagg) / math.log(10.0)
        agg_max = max(totals) / st; argmax = max(range(10), key=lambda i: totals[i])
        near_single = bool(agg_max >= 0.8 or agg_ent <= 0.3)
    else:
        agg_ent = agg_max = argmax = None; near_single = None
    expert_share = ({k: (v / et) for k, v in etot.items()} if et > 0 else {})
    return {"n_episodes_with_actions": valid, "total_action_selections": st,
            "total_counts_by_mec": {str(i): totals[i] for i in range(10)},
            "expert_counts": dict(etot), "expert_share": expert_share,
            "aggregate_normalized_entropy": agg_ent, "aggregate_max_node_share": agg_max,
            "most_selected_mec_node": argmax,
            "episode_mean_normalized_entropy": mean(ent_vals),
            "episode_mean_max_node_share": mean(maxshare_vals),
            "high_concentration_episode_ratio": (high_conc / valid) if valid else None,
            "near_single_node_policy_indicator": near_single,
            "high_concentration_rule": "per-episode max_node_share>=0.8 OR normalized_entropy<=0.3",
            "near_single_rule": "aggregate max_node_share>=0.8 OR aggregate normalized_entropy<=0.3"}


def window_metric(rows, a, b):
    sub = [r for r in rows if a <= r["episode"] <= b]
    if not sub:
        return None
    succ = [r for r in sub if r["success"]]
    fail = [r for r in sub if not r["success"]]
    lats = [r["success_single_latency_ms"] for r in succ if r["success_single_latency_ms"] is not None]
    cums = [r["success_cum_latency_ms"] for r in succ if r["success_cum_latency_ms"] is not None]
    all_lat = [r["avg_latency_ms"] for r in sub if r["T"] > 0 and r["avg_latency_ms"] is not None]
    sr = len(succ) / len(sub); lmean = mean(lats)
    sle = (sr * (1.0 - 0.9 * lmean / 400.0)) if (len(succ) > 0 and lmean is not None) else None
    reasons = defaultdict(int)
    for r in fail:
        reasons[r.get("termination_reason") or "unknown"] += 1
    cats = ["out_of_bounds", "step_cap", "premature_stop", "collision", "zero_service", "other"]
    fail_props = {}
    for c in cats:
        if c == "zero_service":
            cnt = sum(1 for r in fail if r["T"] == 0)
        elif c == "other":
            cnt = sum(v for k, v in reasons.items() if k not in ("out_of_bounds", "step_cap", "premature_stop", "collision"))
        else:
            cnt = reasons.get(c, 0)
        fail_props[f"failure_share_{c}"] = (cnt / len(fail)) if fail else None
        fail_props[f"failure_count_{c}"] = int(cnt)
    act = action_stats(sub)
    ents = [r["policy_entropy"] for r in sub if r["policy_entropy"] is not None]
    lrs = [r["learning_rate"] for r in sub if r["learning_rate"] is not None]
    return {"n": len(sub), "n_success": len(succ), "n_failure": len(fail),
            "reward_mean": mean([r["reward"] for r in sub]),
            "reward_std": std_s([r["reward"] for r in sub]),
            "sr": sr, "sr_pct": 100.0 * sr,
            "success_avg_single_step_latency_ms": lmean if len(succ) > 0 else float("nan"),
            "success_avg_cumulative_latency_ms": mean(cums) if len(succ) > 0 else float("nan"),
            "all_task_avg_single_step_latency_ms": mean(all_lat),
            "avg_navigation_steps_all": mean([r["nav_steps"] for r in sub]),
            "avg_navigation_steps_success": mean([r["nav_steps"] for r in succ]),
            "avg_navigation_steps_failure": mean([r["nav_steps"] for r in fail]),
            "failure_type_counts": json.dumps(dict(reasons)),
            **fail_props,
            "top_mec_node": act["most_selected_mec_node"],
            "top_mec_node_share": act["aggregate_max_node_share"],
            "aggregate_action_norm_entropy": act["aggregate_normalized_entropy"],
            "expert_share_json": json.dumps(act["expert_share"], sort_keys=True),
            "ppo_policy_entropy_mean": mean(ents),
            "lr_min": min(lrs) if lrs else None, "lr_max": max(lrs) if lrs else None,
            "lr_mean": mean(lrs),
            "zero_service_episodes": sum(1 for r in sub if r["T"] == 0),
            "sle_train_proxy": sle,
            "sle_train_proxy_note": "training-trace proxy only; NOT Val-Seen closed-loop SLE; reward unchanged"}


def stability_metrics(rows, end=None):
    if not rows:
        return {}
    if end is None:
        end = int(rows[-1]["episode"])
    m100 = m_series(rows, 100); m200 = m_series(rows, 200)
    first = window_metric(rows, 1, 500); last = window_metric(rows, max(1, end - 499), end)
    l1000 = window_metric(rows, max(1, end - 999), end)
    l100 = [m for m in m100 if end - 999 <= m["episode"] <= end]
    l200 = [m for m in m200 if end - 999 <= m["episode"] <= end]
    eps = [m["episode"] for m in l100]
    last1000_raw = [r for r in rows if end - 999 <= r["episode"] <= end]
    act_last = action_stats(last1000_raw); act_all = action_stats([r for r in rows if r["episode"] <= end])
    peak = None; max_dd = 0.0; max_dd_pct = 0.0; cur_peak = None; peak_ep = None; trough_ep = None
    for m in m100:
        if m["episode"] > end:
            break
        v = m["reward_m"]
        if peak is None or v > peak:
            peak = v; cur_peak = m["episode"]
        dd = peak - v
        if dd > max_dd:
            max_dd = dd; peak_ep = cur_peak; trough_ep = m["episode"]
            max_dd_pct = 100.0 * dd / peak if peak else None
    fr = first["reward_mean"] if first else None; lr_ = last["reward_mean"] if last else None
    fl_ = first.get("success_avg_single_step_latency_ms") if first else None
    ll = last.get("success_avg_single_step_latency_ms") if last else None
    l100r = [m["reward_m"] for m in l100]; l100s = [m["sr_pct_m"] for m in l100]; l100l = [m["latency_ms_m"] for m in l100]
    pol_ent = [r["policy_entropy"] for r in rows if r["policy_entropy"] is not None]
    pol_ent_l = [r["policy_entropy"] for r in last1000_raw if r["policy_entropy"] is not None]
    return {
        "end_episode": int(end), "first500": first, "last500": last, "last1000": l1000,
        "reward_diff_last_minus_first": (lr_ - fr) if (fr is not None and lr_ is not None) else None,
        "reward_relative_improvement_pct_vs_first": (100.0 * (lr_ - fr) / fr) if (fr not in (None, 0) and lr_ is not None) else None,
        "sr_improvement_pp": (last["sr_pct"] - first["sr_pct"]) if (first and last) else None,
        "success_latency_reduction_ms": (fl_ - ll) if (fl_ is not None and ll is not None) else None,
        "success_latency_reduction_pct": (100.0 * (fl_ - ll) / fl_) if (fl_ not in (None, 0) and ll is not None) else None,
        "last1000_reward_mean": l1000["reward_mean"] if l1000 else None,
        "last1000_m100_reward_std": std_s(l100r), "last1000_m200_reward_std": std_s([m["reward_m"] for m in l200]),
        "last1000_m100_sr_std_pct": std_s(l100s), "last1000_m100_latency_std_ms": std_s(l100l),
        "last1000_m100_reward_slope_per_episode": ols_slope(eps, l100r),
        "last1000_m200_reward_slope_per_episode": ols_slope([m["episode"] for m in l200], [m["reward_m"] for m in l200]),
        "last1000_m100_sr_slope_pct_per_episode": ols_slope(eps, l100s),
        "last1000_m100_latency_slope_ms_per_episode": ols_slope(eps, l100l),
        "last1000_m100_reward_first_to_last": (l100r[-1] - l100r[0]) if len(l100r) > 1 else None,
        "last1000_m100_sr_first_to_last_pp": (l100s[-1] - l100s[0]) if len(l100s) > 1 else None,
        "last1000_m100_latency_first_to_last_ms": (l100l[-1] - l100l[0]) if len(l100l) > 1 and l100l[0] is not None and l100l[-1] is not None else None,
        "last1000_has_obvious_improvement_slope_positive": (ols_slope(eps, l100r) is not None and ols_slope(eps, l100r) > 0),
        "reward_m100_max_drawdown_abs": max_dd, "reward_m100_max_drawdown_pct": max_dd_pct,
        "reward_m100_max_drawdown_peak_episode": peak_ep, "reward_m100_max_drawdown_trough_episode": trough_ep,
        "action_last1000": act_last, "action_all": act_all,
        "policy_entropy_mean_all": mean(pol_ent), "policy_entropy_mean_last1000": mean(pol_ent_l)}


def phase_of_ep(ep):
    for name, a, b in PHASES500:
        if a <= ep <= b:
            return name
    return "outside"


def load_update_data(log_dir):
    updates = {}; mbs = []
    for p in sorted((Path(log_dir) / "updates").glob("update_*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        u = d.get("update") or {}
        uid = int(u.get("update_id", -1))
        u["_episode_end"] = int(u.get("episode_end", -1) or -1)
        updates[uid] = u
        for mb in (d.get("minibatches") or []):
            mb = dict(mb); mb["_episode_end"] = u["_episode_end"]; mb["_update_id"] = uid
            mb.setdefault("episode_end", u["_episode_end"])
            mbs.append(mb)
    return updates, mbs


def region_metrics(rows, source_kind):
    """Aggregate one PPO algorithm update metrics per 500-ep phase; preserve missing fields for Original."""
    updates, mbs = load_update_data(rows["log_dir"])
    out = []
    # LR per phase from history rows for this algorithm
    hist = rows["history"]
    for ph, a, b in PHASES500:
        sub = [r for r in hist if a <= r["episode"] <= b]
        lrs = [r["learning_rate"] for r in sub if r["learning_rate"] is not None]
        m_ph = [m for m in mbs if a <= int(m.get("episode_end", -1) or -1) <= b]
        u_ph = [u for u in updates.values() if a <= int(u.get("_episode_end", -1) or -1) <= b]
        def mmean(keys):
            vals = []
            for m in m_ph:
                for k in keys:
                    if m.get(k) is not None:
                        v = fnum(m.get(k))
                        if v is not None:
                            vals.append(v); break
            return mean(vals)
        def umean(keys):
            vals = []
            for u in u_ph:
                for k in keys:
                    v = fnum(u.get(k))
                    if v is not None:
                        vals.append(v); break
            return mean(vals)
        def ufrac(keys):
            vals = []
            for u in u_ph:
                for k in keys:
                    if u.get(k) is not None:
                        vals.append(1.0 if bool(u.get(k)) else 0.0); break
            return mean(vals)
        rec = {"algorithm": rows["label"], "source": source_kind, "phase": ph,
               "n_updates_available": len(u_ph), "n_minibatches_available": len(m_ph),
               "actual_learning_rate_mean_history": mean(lrs),
               "actual_learning_rate_min_history": min(lrs) if lrs else None,
               "actual_learning_rate_max_history": max(lrs) if lrs else None,
               "approx_kl_mean": mmean(["approx_kl"]),
               "policy_entropy_mean": mmean(["entropy", "policy_entropy"]),
               "clip_fraction_mean": mmean(["clip_fraction", "clip_frac"]),
               "policy_loss_mean": mmean(["policy_loss"]),
               "value_loss_mean": mmean(["value_loss"]),
               "gradient_norm_before_clip_mean": mmean(["gradient_norm_before_clip", "grad_norm_original_task"]),
               "gradient_norm_after_clip_mean": mmean(["gradient_norm_after_clip"]) if source_kind != "historical_gd_1_5000" else None,
               "gradient_clipping_trigger_ratio": mean([1.0 if m.get("gradient_clipping_triggered", m.get("gradient_clip_triggered")) else 0.0
                                                        for m in m_ph if ("gradient_clipping_triggered" in m or "gradient_clip_triggered" in m)]) if m_ph else None,
               "explained_variance_mean": mmean(["explained_variance"]) if source_kind != "historical_gd_1_5000" else None,
               "actual_ppo_epochs_mean": umean(["actual_ppo_epochs", "ppo_epochs_done"]),
               "target_kl_early_stop_count": sum(1 for u in u_ph if u.get("target_kl_early_stop") is True),
               "target_kl_early_stop_ratio": ufrac(["target_kl_early_stop"]) if u_ph and source_kind != "historical_gd_1_5000" else None,
               "update_learning_rate_mean": umean(["learning_rate"]),
               "note_missing": ("Original PPO update-level logs only cover episodes 1-5000 from GD; 5001-6000 metrics missing (not fabricated); gradient_norm_after_clip/explained_variance/actual_epochs_earlystop not in GD logs"
                                if source_kind == "historical_gd_1_5000" else "")}
        if source_kind == "historical_gd_1_5000" and a > 5000:
            rec.update({"n_updates_available": 0, "n_minibatches_available": 0, "note_missing": "missing: Original PPO update-level logs are unavailable for episodes 5001-6000"})
        out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial", action="store_true")
    args = ap.parse_args()
    fl.ensure_dirs()
    summary = {"time": fl.now_bjt(), "experiment": "K11-A-PPO-FixedLR", "episodes": EP,
               "windows": [w[0] for w in WINDOWS],
               "notes": {"single_seed": "single seed 42 training-log analysis; no statistical significance claim",
                         "sle_train": "SLE_train=SR*(1-0.9*L_success/400) is training-trace proxy only, not Val-Seen closed-loop SLE",
                         "latency_rule": "success latency only over success tasks, each task avg single-step latency then task-equal mean; no failure-zero fill; NaN if no success task",
                         "original_ppo_source": "k10a_k11a_extended_training_7000/K11-A-7000/ppo/history.jsonl rows 1..6000; same trajectory verified vs D_ppo 5000 and GD reproduction 5000; resumed from D_ppo last.pt ep5000; no mixed seeds"}}
    # load three PPO groups
    ppo = {
        "Original_PPO": {"label": PPO_LABEL["Original_PPO"], "history": load_history(fl.HIST["original_ppo_7000_history"], EP),
                         "log_dir": Path(fl.HIST["gradient_diagnostic_logs"]), "source_kind": "historical_gd_1_5000"},
        "PPO_FixedLR_2": {"label": PPO_LABEL["PPO_FixedLR_2"],
                          "history": load_history(Path([t for t in fl.TASKS if t["variant"] == "fixedlr_2"][0]["run_dir"]) / "history.jsonl", EP),
                          "log_dir": Path([t for t in fl.TASKS if t["variant"] == "fixedlr_2"][0]["run_dir"]) / "gradient_logs",
                          "source_kind": "new_fixedlr_2_6000"},
        "PPO_FixedLR_3": {"label": PPO_LABEL["PPO_FixedLR_3"],
                          "history": load_history(Path([t for t in fl.TASKS if t["variant"] == "fixedlr_3"][0]["run_dir"]) / "history.jsonl", EP),
                          "log_dir": Path([t for t in fl.TASKS if t["variant"] == "fixedlr_3"][0]["run_dir"]) / "gradient_logs",
                          "source_kind": "new_fixedlr_3_6000"},
    }
    for k, v in ppo.items():
        if not args.partial and len(v["history"]) != EP:
            raise SystemExit(f"{k} history rows {len(v['history'])} != {EP}")
    # window metrics / curves / stability
    win_rows = []; curves = []; impr = []; stab = {}
    curve_out = []
    for key in PPO_ORDER:
        hist = ppo[key]["history"]
        for wname, a, b in WINDOWS:
            m = window_metric(hist, a, b)
            if m:
                win_rows.append({"group": key, "label": PPO_LABEL[key], "window": wname, **m})
        st = stability_metrics(hist); stab[key] = st
        impr.append({"group": key, "label": PPO_LABEL[key], **{k: st.get(k) for k in (
            "reward_diff_last_minus_first", "reward_relative_improvement_pct_vs_first", "sr_improvement_pp",
            "success_latency_reduction_ms", "success_latency_reduction_pct", "last1000_reward_mean",
            "last1000_m100_reward_std", "last1000_m200_reward_std", "last1000_m100_sr_std_pct",
            "last1000_m100_latency_std_ms", "last1000_m100_reward_slope_per_episode",
            "last1000_m200_reward_slope_per_episode", "last1000_m100_sr_slope_pct_per_episode",
            "last1000_m100_latency_slope_ms_per_episode", "last1000_m100_reward_first_to_last",
            "last1000_m100_sr_first_to_last_pp", "last1000_m100_latency_first_to_last_ms",
            "last1000_has_obvious_improvement_slope_positive", "reward_m100_max_drawdown_abs",
            "reward_m100_max_drawdown_pct", "policy_entropy_mean_all", "policy_entropy_mean_last1000")},
            "action_last1000_agg_norm_entropy": st["action_last1000"].get("aggregate_normalized_entropy"),
            "action_last1000_max_node_share": st["action_last1000"].get("aggregate_max_node_share"),
            "action_last1000_high_concentration_ratio": st["action_last1000"].get("high_concentration_episode_ratio"),
            "action_last1000_most_selected_node": st["action_last1000"].get("most_selected_mec_node"),
            "action_last1000_near_single": st["action_last1000"].get("near_single_node_policy_indicator"),
            "last1000_expert_share_json": json.dumps(st["action_last1000"].get("expert_share"), sort_keys=True)})
        for W in (100, 150, 200):
            for m in m_series(hist, W):
                curves.append({"group": key, "label": PPO_LABEL[key], "window": W, **m})
    fl.write_csv(fl.DATA / "ppo_window_metrics.csv", win_rows)
    fl.write_csv(fl.DATA / "ppo_improvements_stability.csv", impr)
    fl.write_csv(fl.DATA / "ppo_curves_m100_m150_m200.csv", curves)
    # LR consistency from history
    lr_rows = []
    for t in fl.TASKS:
        v = t["variant"]; hist = ppo["PPO_FixedLR_2" if v == "fixedlr_2" else "PPO_FixedLR_3"]["history"]
        target = float(t["fixed_lr"])
        vals = [r["learning_rate"] for r in hist if r["learning_rate"] is not None]
        devs = [r["episode"] for r in hist if r["learning_rate"] is not None and abs(r["learning_rate"] - target) > 1e-15]
        # update-level LR check
        _, mbs = load_update_data(Path(t["run_dir"]) / "gradient_logs")
        ulars = [fnum(m.get("learning_rate")) for m in mbs if fnum(m.get("learning_rate")) is not None]
        ud = [x for x in ulars if abs(x - target) > 1e-15]
        # resume events from effective config
        eff = fl.read_json(Path(t["run_dir"]) / "effective_config.json", {}) or {}
        resumes = eff.get("resume_history") or []
        lr_rows.append({"task_name": t["task_name"], "variant": v, "configured_lr": target,
                        "history_rows": len(hist), "actual_min_lr": min(vals) if vals else None,
                        "actual_max_lr": max(vals) if vals else None,
                        "distinct_lr_values": len(set(vals)), "lr_deviation_episodes": len(devs),
                        "abnormal_episode_positions": json.dumps(devs[:50]),
                        "update_level_min_lr": min(ulars) if ulars else None,
                        "update_level_max_lr": max(ulars) if ulars else None,
                        "update_level_distinct_lr_values": len(set(ulars)),
                        "update_level_lr_deviations": len(ud),
                        "resume_events": json.dumps(resumes),
                        "resume_lr_before_loop": json.dumps([r.get("optimizer_lr_before_loop") for r in resumes]),
                        "lr_schedule_disabled": True, "scheduler": None,
                        "all_ok": bool(len(vals) == len(hist) and not devs and not ud and all(abs(x - target) <= 1e-15 for x in vals + ulars))})
    fl.write_csv(fl.DATA / "lr_consistency_summary.csv", lr_rows)
    summary["lr_consistency"] = lr_rows
    # action concentration & heatmaps (20 bins of 300 episodes over 6000)
    action_rows = []
    heat_node = []; heat_expert = []
    bins = [(i + 1, min(i + 300, EP)) for i in range(0, EP, 300)]
    for key in PPO_ORDER:
        hist = ppo[key]["history"]; st = stab[key]
        action_rows.append({"group": key, "label": PPO_LABEL[key],
                            "last1000_agg_norm_entropy": st["action_last1000"].get("aggregate_normalized_entropy"),
                            "last1000_max_node_share": st["action_last1000"].get("aggregate_max_node_share"),
                            "last1000_high_concentration_ratio": st["action_last1000"].get("high_concentration_episode_ratio"),
                            "last1000_most_selected_node": st["action_last1000"].get("most_selected_mec_node"),
                            "last1000_near_single": st["action_last1000"].get("near_single_node_policy_indicator"),
                            "last1000_expert_share_json": json.dumps(st["action_last1000"].get("expert_share"), sort_keys=True),
                            "all_agg_norm_entropy": st["action_all"].get("aggregate_normalized_entropy"),
                            "all_max_node_share": st["action_all"].get("aggregate_max_node_share"),
                            "all_high_concentration_ratio": st["action_all"].get("high_concentration_episode_ratio"),
                            "policy_entropy_mean_last1000": st.get("policy_entropy_mean_last1000"),
                            "policy_entropy_mean_all": st.get("policy_entropy_mean_all"),
                            "action_counts_last1000": json.dumps(st["action_last1000"].get("total_counts_by_mec")),
                            "action_counts_all": json.dumps(st["action_all"].get("total_counts_by_mec"))})
        for a, b in bins:
            sub = [r for r in hist if a <= r["episode"] <= b]
            node_tot = [0] * 10; etot = defaultdict(int); total = 0
            for r in sub:
                c = r.get("action_counts")
                if c and sum(c) > 0:
                    total += sum(c)
                    for i in range(10):
                        node_tot[i] += c[i]
                e = r.get("expert_counts")
                if e:
                    for k, v in e.items():
                        etot[str(k)] += int(v)
            for i in range(10):
                heat_node.append({"group": key, "label": PPO_LABEL[key], "episode_start": a, "episode_end": b,
                                  "mec_node": i, "selection_count": node_tot[i],
                                  "share": (node_tot[i] / total) if total else None, "total_actions_in_bin": total})
            et = sum(etot.values())
            for k in sorted(etot.keys()):
                heat_expert.append({"group": key, "label": PPO_LABEL[key], "episode_start": a, "episode_end": b,
                                    "expert": k, "selection_count": int(etot[k]),
                                    "share": (etot[k] / et) if et else None, "total_actions_in_bin": et})
    fl.write_csv(fl.DATA / "action_concentration.csv", action_rows)
    fl.write_csv(fl.DATA / "action_heatmap_mec_nodes.csv", heat_node)
    fl.write_csv(fl.DATA / "action_heatmap_experts.csv", heat_expert)
    # update stability by 500-episode phase
    upd_rows = []
    for key in PPO_ORDER:
        info = {"label": PPO_LABEL[key], "history": ppo[key]["history"], "log_dir": ppo[key]["log_dir"]}
        upd_rows += region_metrics(info, ppo[key]["source_kind"])
    fl.write_csv(fl.DATA / "update_stability_by_phase.csv", upd_rows)
    # LR per phase table for panel a (from history)
    lr_phase_rows = []
    for key in PPO_ORDER:
        hist = ppo[key]["history"]
        for ph, a, b in PHASES500:
            vals = [r["learning_rate"] for r in hist if a <= r["episode"] <= b and r["learning_rate"] is not None]
            lr_phase_rows.append({"algorithm": PPO_LABEL[key], "group": key, "phase": ph,
                                  "lr_mean": mean(vals), "lr_min": min(vals) if vals else None,
                                  "lr_max": max(vals) if vals else None, "n_episodes": len(vals)})
    fl.write_csv(fl.DATA / "lr_by_phase.csv", lr_phase_rows)
    summary["update_stability_by_phase"] = upd_rows
    summary["lr_by_phase"] = lr_phase_rows
    # seven algorithms first 5000 for fig6
    nd_hist = {}
    for a in ND_ALGOS:
        nd_hist[ND_LABEL[a]] = load_history(fl.HIST["netdepth_histories"][a], 5000)
    seven = {}
    for a in ND_ALGOS:
        seven[ND_LABEL[a]] = nd_hist[ND_LABEL[a]]
    for key in PPO_ORDER:
        seven[PPO_LABEL[key]] = [r for r in ppo[key]["history"] if r["episode"] <= 5000]
    seven_curves = []
    for label, hist in seven.items():
        if not args.partial and len(hist) != 5000:
            raise SystemExit(f"seven algorithm {label} first5000 rows {len(hist)} != 5000")
        for W in (100, 200):
            for m in m_series(hist, W):
                seven_curves.append({"label": label, "window": W, **m})
    fl.write_csv(fl.DATA / "seven_algorithms_curves_first5000.csv", seven_curves)
    seven_win = []
    for label, hist in seven.items():
        m = window_metric(hist, 4501, 5000)
        if m:
            seven_win.append({"label": label, "window": "4501-5000", **m})
    fl.write_csv(fl.DATA / "seven_algorithms_last500_first5000.csv", seven_win)
    # summaries / answer helpers
    summary["ppo_stability"] = stab
    wm = {(r["group"], r["window"]): r for r in win_rows}
    def get(k, w): return wm.get((k, w), {})
    q = {}
    for key in ("PPO_FixedLR_2", "PPO_FixedLR_3"):
        a = get(key, "5501-6000"); b = get("Original_PPO", "5501-6000")
        if a and b:
            q[key] = {"last500_reward_delta_vs_original": (fnum(a.get("reward_mean")) or 0) - (fnum(b.get("reward_mean")) or 0),
                      "last500_sr_delta_pp": (fnum(a.get("sr_pct")) or 0) - (fnum(b.get("sr_pct")) or 0),
                      "last500_latency_delta_ms": (fnum(a.get("success_avg_single_step_latency_ms")) or 0) - (fnum(b.get("success_avg_single_step_latency_ms")) or 0)}
    summary["ppo_vs_original_last500"] = q
    summary["sources"] = {"original_ppo_history": fl.HIST["original_ppo_7000_history"],
                          "matched_history_rows_original": len(ppo["Original_PPO"]["history"]),
                          "fixedlr_2_history": str(Path([t for t in fl.TASKS if t["variant"] == "fixedlr_2"][0]["run_dir"]) / "history.jsonl"),
                          "fixedlr_3_history": str(Path([t for t in fl.TASKS if t["variant"] == "fixedlr_3"][0]["run_dir"]) / "history.jsonl"),
                          "netdepth_histories": fl.HIST["netdepth_histories"]}
    fl.write_json_atomic(fl.DATA / "analysis_summary.json", summary)
    fl.write_json_atomic(fl.DATA / "analysis_done.json", {"time": fl.now_bjt(), "partial": bool(args.partial),
                                                          "rows": {k: len(v["history"]) for k, v in ppo.items()},
                                                          "complete": all(len(v["history"]) == EP for v in ppo.values())})
    print(json.dumps({"ok": True, "partial": args.partial, "rows": {k: len(v["history"]) for k, v in ppo.items()},
                      "update_phases": len(upd_rows), "lr_rows": lr_rows,
                      "ppo_vs_original_last500": q}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
