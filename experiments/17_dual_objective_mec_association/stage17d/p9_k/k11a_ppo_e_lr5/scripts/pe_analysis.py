#!/usr/bin/env python3
"""Training analysis for K11-A-PPO-E-LR5 vs Original PPO and historical PPO refs."""
from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pe_common as pc

KEY_WINDOWS = [("1-500", 1, 500), ("1001-1500", 1001, 1500), ("2501-3000", 2501, 3000),
               ("3501-4000", 3501, 4000), ("4501-5000", 4501, 5000), ("5001-5500", 5001, 5500),
               ("5501-6000", 5501, 6000), ("5001-6000", 5001, 6000)]
MAIN_SERIES = [
    ("original_ppo", "Original PPO", "Original K11-A PPO", "original", pc.CONFIG["historical_reference"]["original_ppo_6000_history"], 6000),
    ("ppo_e", "PPO-E", "K11-A-PPO-E", "new", None, 6000),
    ("ppo_lr5_decay", "PPO-LR5-Decay", "K11-A-PPO-LR5-Decay", "new", None, 6000),
    ("ppo_lr5_fixed", "PPO-LR5-Fixed", "K11-A-PPO-LR5-Fixed", "new", None, 6000),
]
REF_SERIES = [
    ("ppo_a", "PPO-A", "K11-A-PPO-A", "reference", pc.CONFIG["historical_reference"]["ppo_a_history"], 6000),
    ("ppo_b", "PPO-B", "K11-A-PPO-B", "reference", pc.CONFIG["historical_reference"]["ppo_b_history"], 6000),
    ("ppo_c", "PPO-C", "K11-A-PPO-C", "reference", pc.CONFIG["historical_reference"]["ppo_c_history"], 6000),
    ("ppo_d1", "PPO-D1", "K11-A-PPO-D1", "reference", pc.CONFIG["historical_reference"]["ppo_d1_history"], 5000),
    ("ppo_d3", "PPO-D3", "K11-A-PPO-D3", "reference", pc.CONFIG["historical_reference"]["ppo_d3_history"], 5000),
    ("ppo_fixedlr_2", "PPO-FixedLR-2", "K11-A-PPO-FixedLR-2", "reference", pc.CONFIG["historical_reference"]["ppo_fixedlr_2_history"], 6000),
    ("ppo_fixedlr_3", "PPO-FixedLR-3", "K11-A-PPO-FixedLR-3", "reference", pc.CONFIG["historical_reference"]["ppo_fixedlr_3_history"], 6000),
]
EXPERT_ORDER = pc.EXPERT_ORDER


def parse_node_counts(r):
    v = r.get("mec_node_selection_counts")
    if v is None:
        v = r.get("model_selection")
    if v is None:
        return None
    if isinstance(v, str):
        try: v = json.loads(v)
        except Exception: return None
    if isinstance(v, dict):
        return [int(float(v.get(str(i), v.get(i, 0)) or 0)) for i in range(10)]
    if isinstance(v, (list, tuple)) and len(v) >= 10:
        try: return [int(float(x)) for x in v[:10]]
        except Exception: return None
    return None


def norm_entropy(counts):
    s = sum(counts)
    if s <= 0: return None
    p = [x / s for x in counts if x > 0]
    return -sum(pi * math.log(pi) for pi in p) / math.log(10.0)


def action_stats(rows):
    tot = [0] * 10; ex_tot = {k: 0 for k in EXPERT_ORDER}; n_act = 0; high = 0
    maxshares = []; ents = []
    for r in rows:
        c = parse_node_counts(r)
        if c and sum(c) > 0:
            n_act += 1; s = sum(c)
            for i in range(10): tot[i] += c[i]
            ms = max(c) / s; ent = norm_entropy(c)
            maxshares.append(ms); ents.append(ent)
            if ms >= 0.8 or (ent is not None and ent <= 0.3): high += 1
        ex = r.get("expert_selection_counts") or r.get("expert_selection") or {}
        if isinstance(ex, str):
            try: ex = json.loads(ex)
            except Exception: ex = {}
        if isinstance(ex, dict):
            for k in EXPERT_ORDER: ex_tot[k] += int(ex.get(k, 0) or 0)
    s = sum(tot); exs = sum(ex_tot.values())
    return {"n_with_actions": n_act, "total_selections": s,
            "mec_counts": {str(i): tot[i] for i in range(10)},
            "mec_freq": {str(i): (tot[i] / s if s > 0 else None) for i in range(10)},
            "expert_counts": ex_tot,
            "expert_freq": {k: (ex_tot[k] / exs if exs > 0 else None) for k in EXPERT_ORDER},
            "max_node_share": (max(tot) / s) if s > 0 else None,
            "most_selected_mec_node": (int(np.argmax(tot)) if s > 0 else None),
            "aggregate_normalized_entropy": norm_entropy(tot),
            "aggregate_hhi": (sum((x / s) ** 2 for x in tot if x > 0) if s > 0 else None),
            "episode_mean_max_node_share": (sum(maxshares) / len(maxshares) if maxshares else None),
            "episode_mean_normalized_entropy": (sum(ents) / len(ents) if ents else None),
            "high_concentration_episode_ratio": (high / n_act if n_act > 0 else None),
            "high_concentration_rule": "episode max_node_share>=0.8 OR normalized_entropy<=0.3"}


def window_metrics(rows, a, b):
    sub = [r for r in rows if a <= int(r.get("episode", 0)) <= b]
    n = len(sub)
    succ = [r for r in sub if bool(r.get("success"))]
    rew = [float(r.get("episode_reward", r.get("actual_episode_reward", 0.0))) for r in sub]
    Ls = [float(r["avg_single_step_latency_ms"]) for r in succ if r.get("avg_single_step_latency_ms") is not None]
    Cs = [float(r.get("cumulative_e2e_ms", r.get("cumulative_latency_ms", 0.0))) for r in succ]
    sr = len(succ) / n if n else None
    L = (sum(Ls) / len(Ls)) if Ls else None
    C = (sum(Cs) / len(Cs)) if Cs else None
    act = action_stats(sub)
    sle = sr * (1.0 - 0.9 * L / 400.0) if (sr is not None and L is not None) else None
    out = {"n_episodes": n, "n_success": len(succ), "n_failure": n - len(succ),
           "avg_reward": sum(rew) / n if n else None,
           "reward_std": statistics.stdev(rew) if n > 1 else (0.0 if n == 1 else None),
           "sr": sr, "sr_pct": 100.0 * sr if sr is not None else None,
           "success_avg_single_step_latency_ms": L, "L_success_ms": L,
           "success_avg_cumulative_latency_ms": C, "C_success_ms": C,
           "training_sle_proxy": sle,
           "max_node_share": act["max_node_share"], "most_selected_mec_node": act["most_selected_mec_node"],
           "aggregate_normalized_entropy": act["aggregate_normalized_entropy"],
           "aggregate_hhi": act["aggregate_hhi"],
           "high_concentration_episode_ratio": act["high_concentration_episode_ratio"],
           "episode_mean_max_node_share": act["episode_mean_max_node_share"],
           "episode_mean_normalized_entropy": act["episode_mean_normalized_entropy"],
           "total_action_selections": act["total_selections"]}
    for i in range(10):
        out[f"mec_freq_{i}"] = act["mec_freq"][str(i)]
    for k in EXPERT_ORDER:
        out[f"expert_freq_{k}"] = act["expert_freq"][k]
    # policy collapse risk warning (concentration + performance degradation checked in report)
    out["high_concentration_flag"] = bool((act["max_node_share"] is not None and act["max_node_share"] >= 0.8) or
                                          (act["aggregate_normalized_entropy"] is not None and act["aggregate_normalized_entropy"] <= 0.3))
    return out


def rolling(rows, w, key):
    out = {}; qr = deque(); qs = deque(); ql = deque(); sr = 0.0; sl = 0.0; nl = 0
    sum_r = 0.0; ns = 0
    for r in rows:
        ep = int(r.get("episode", -1))
        if key == "reward":
            v = float(r.get("episode_reward", r.get("actual_episode_reward", 0.0)))
            qr.append(v); sum_r += v
            if len(qr) > w: sum_r -= qr.popleft()
            if ep >= w and len(qr) == w: out[ep] = sum_r / w
        elif key == "sr":
            v = 1.0 if bool(r.get("success")) else 0.0
            qs.append(v); ns += v
            if len(qs) > w: ns -= qs.popleft()
            if ep >= w and len(qs) == w: out[ep] = 100.0 * ns / w
        else:
            ss = 1.0 if bool(r.get("success")) else 0.0
            qs.append(ss); ns += ss
            L = r.get("avg_single_step_latency_ms") if bool(r.get("success")) and r.get("avg_single_step_latency_ms") is not None else None
            ql.append(L)
            if L is not None: sl += float(L); nl += 1
            if len(qs) > w:
                ns -= qs.popleft(); old = ql.popleft()
                if old is not None: sl -= float(old); nl -= 1
            if ep >= w and len(qs) == w:
                out[ep] = (sl / nl) if nl > 0 else None
    return out


def ols_slope(xs, ys):
    pts = [(float(x), float(y)) for x, y in zip(xs, ys) if y is not None and math.isfinite(float(y))]
    if len(pts) < 2: return None
    mx = sum(x for x, _ in pts) / len(pts); my = sum(y for _, y in pts) / len(pts)
    den = sum((x - mx) ** 2 for x, _ in pts)
    if den <= 0: return None
    return sum((x - mx) * (y - my) for x, y in pts) / den


def load_hist_rows(path, max_ep):
    rows = pc.read_history(path)
    out = []
    for r in rows:
        ep = int(r.get("episode", 0) or 0)
        if 1 <= ep <= max_ep:
            out.append(r)
    out.sort(key=lambda r: int(r["episode"]))
    eps = [int(r["episode"]) for r in out]
    if eps != list(range(1, max_ep + 1)):
        raise SystemExit(f"history not contiguous 1..{max_ep}: n={len(eps)} path={path}")
    return out


def main():
    pc.ensure_dirs()
    series = {}
    for key, label, task_name, kind, path, max_ep in MAIN_SERIES:
        if kind == "new":
            t = pc.task_by_id(key)
            path = Path(t["run_dir"]) / "history.jsonl"
        rows = load_hist_rows(path, max_ep)
        series[key] = {"key": key, "label": label, "task_name": task_name, "kind": kind, "path": str(path),
                       "rows": rows, "max_episode": max_ep}
    for key, label, task_name, kind, path, max_ep in REF_SERIES:
        try:
            rows = load_hist_rows(path, max_ep)
            series[key] = {"key": key, "label": label, "task_name": task_name, "kind": kind, "path": str(path),
                           "rows": rows, "max_episode": max_ep}
        except Exception as e:
            print(f"[warn] ref series {key} skipped: {e}", flush=True)
    # curves
    rew_rows = []; sr_rows = []; ppoe_ep_rows = []
    for key, s in series.items():
        rows = s["rows"]
        c100 = rolling(rows, 100, "reward"); c150 = rolling(rows, 150, "reward"); c200 = rolling(rows, 200, "reward")
        s100 = rolling(rows, 100, "sr"); s200 = rolling(rows, 200, "sr")
        l100 = rolling(rows, 100, "lat"); l200 = rolling(rows, 200, "lat")
        s["curves"] = {"m100": c100, "m150": c150, "m200": c200, "sr100": s100, "sr200": s200, "lat100": l100, "lat200": l200}
        for ep in sorted(c100):
            rew_rows.append({"series_key": key, "series_label": s["label"], "task_name": s["task_name"], "kind": s["kind"],
                             "episode": ep, "reward_m100": c100.get(ep), "reward_m150": c150.get(ep), "reward_m200": c200.get(ep),
                             "sr_m100_pct": s100.get(ep), "sr_m200_pct": s200.get(ep),
                             "success_latency_m100_ms": l100.get(ep), "success_latency_m200_ms": l200.get(ep)})
            if key in ("original_ppo", "ppo_e", "ppo_lr5_decay", "ppo_lr5_fixed"):
                pass
    pc.write_csv(pc.DATA / "training_reward_curves_m100_m150_m200.csv", rew_rows)
    # per-episode action behavior for main four PPO (entropy/max node share from actual per-episode counts)
    ep_act_rows = []
    for key, s in series.items():
        if key not in ("original_ppo", "ppo_e", "ppo_lr5_decay", "ppo_lr5_fixed"):
            continue
        for r in s["rows"]:
            c = parse_node_counts(r)
            if c and sum(c) > 0:
                tot = sum(c); ms = max(c) / tot; ent = norm_entropy(c)
            else:
                ms = None; ent = None
            ep_act_rows.append({"series_key": key, "series_label": s["label"], "episode": int(r["episode"]),
                                "action_entropy": ent, "max_node_share": ms,
                                "feasible_mean": r.get("feasible_mean")})
    pc.write_csv(pc.DATA / "training_episode_action_curves.csv", ep_act_rows)
    # per-episode PPO-E mechanism curves (raw + M100 exact backward where meaningful)
    if "ppo_e" in series:
        rows = series["ppo_e"]["rows"]
        fields = ["pe_mask_triggered_steps", "pe_mask_trigger_rate_feasible_steps", "pe_mask_trigger_rate_all_steps",
                  "pe_deleted_actions_total", "pe_deleted_actions_mean_per_step", "pe_feasible_before_mean",
                  "pe_feasible_after_mean", "pe_multi_same_expert_feasible_steps", "pe_same_expert_comparable_steps",
                  "pe_same_expert_min_hit_rate", "pe_same_expert_non_min_selection_rate",
                  "pe_same_expert_regret_ms_mean", "pe_same_expert_regret_ms_p50", "pe_same_expert_regret_ms_p90",
                  "pe_same_expert_regret_ms_p95", "pe_same_expert_regret_ms_max",
                  "pe_energy_tradeoff_retained_candidates", "pe_equal_latency_retained_candidates",
                  "max_node_share", "action_entropy", "action_hhi"]
        for r in rows:
            ppoe_ep_rows.append({"episode": int(r["episode"]), **{k: r.get(k) for k in fields},
                                 "action_entropy": r.get("action_entropy")})
        pc.write_csv(pc.DATA / "ppo_e_mechanism_episodes.csv", ppoe_ep_rows)
    # window metrics for main series
    wm_rows = []; act_rows = []
    for key, label, task_name, kind, _, max_ep in MAIN_SERIES:
        s = series[key]; rows = s["rows"]
        for wname, a, b in KEY_WINDOWS:
            m = window_metrics(rows, a, b)
            c = s["curves"]
            for wk in ("m100", "m150", "m200", "sr100", "sr200", "lat100", "lat200"):
                vals = [v for e, v in c[wk].items() if a <= e <= b and v is not None]
                m[f"{wk}_std"] = statistics.stdev(vals) if len(vals) > 1 else (0.0 if vals else None)
                eps = [e for e in c[wk] if a <= e <= b]
                m[f"{wk}_slope"] = ols_slope(eps, [c[wk][e] for e in eps])
            wm_rows.append({"series_key": key, "series_label": label, "task_name": task_name, "kind": kind,
                            "window": wname, "start_episode": a, "end_episode": b, **m})
            act_rows.append({"series_key": key, "series_label": label, "window": wname, "start_episode": a, "end_episode": b,
                             "max_node_share": m["max_node_share"], "most_selected_mec_node": m["most_selected_mec_node"],
                             "aggregate_normalized_entropy": m["aggregate_normalized_entropy"], "aggregate_hhi": m["aggregate_hhi"],
                             "high_concentration_episode_ratio": m["high_concentration_episode_ratio"],
                             "high_concentration_flag": m["high_concentration_flag"],
                             **{f"mec_freq_{i}": m[f"mec_freq_{i}"] for i in range(10)},
                             **{f"expert_freq_{k}": m[f"expert_freq_{k}"] for k in EXPERT_ORDER}})
    wm_fields = list(wm_rows[0].keys())
    pc.write_csv(pc.DATA / "training_window_metrics.csv", wm_rows, fieldnames=wm_fields)
    pc.write_csv(pc.DATA / "training_action_concentration.csv", act_rows)
    # first500 vs last500 + last1000 stability summary
    summ_rows = []
    for key, label, task_name, kind, _, max_ep in MAIN_SERIES:
        rows = series[key]["rows"]
        f500 = window_metrics(rows, 1, 500); l500 = window_metrics(rows, 5501, 6000)
        l1000 = window_metrics(rows, 5001, 6000)
        # slopes over last1000 using M100 curves/raw
        c100 = series[key]["curves"]["m100"]; eps = [e for e in sorted(c100) if 5001 <= e <= 6000]
        slope_r_m100 = ols_slope(eps, [c100[e] for e in eps])
        raw_eps = [int(r["episode"]) for r in rows if 5001 <= int(r["episode"]) <= 6000]
        raw_rew = [float(r.get("episode_reward", 0.0)) for r in rows if 5001 <= int(r["episode"]) <= 6000]
        raw_sr = [1.0 if r.get("success") else 0.0 for r in rows if 5001 <= int(r["episode"]) <= 6000]
        raw_lat = [r.get("avg_single_step_latency_ms") for r in rows if 5001 <= int(r["episode"]) <= 6000 and r.get("success") and r.get("avg_single_step_latency_ms") is not None]
        raw_lat_eps = [int(r["episode"]) for r in rows if 5001 <= int(r["episode"]) <= 6000 and r.get("success") and r.get("avg_single_step_latency_ms") is not None]
        rec = {"series_key": key, "series_label": label, "kind": kind,
               "first500_avg_reward": f500["avg_reward"], "last500_avg_reward": l500["avg_reward"],
               "reward_change_first_to_last500": (l500["avg_reward"] - f500["avg_reward"]) if (f500["avg_reward"] is not None and l500["avg_reward"] is not None) else None,
               "first500_sr_pct": f500["sr_pct"], "last500_sr_pct": l500["sr_pct"],
               "sr_change_pp": (l500["sr_pct"] - f500["sr_pct"]) if (f500["sr_pct"] is not None and l500["sr_pct"] is not None) else None,
               "first500_L_success_ms": f500["L_success_ms"], "last500_L_success_ms": l500["L_success_ms"],
               "latency_change_ms": (l500["L_success_ms"] - f500["L_success_ms"]) if (f500["L_success_ms"] is not None and l500["L_success_ms"] is not None) else None,
               "first500_C_success_ms": f500["C_success_ms"], "last500_C_success_ms": l500["C_success_ms"],
               "first500_sle_train": f500["training_sle_proxy"], "last500_sle_train": l500["training_sle_proxy"],
               "last1000_avg_reward": l1000["avg_reward"], "last1000_sr_pct": l1000["sr_pct"],
               "last1000_L_success_ms": l1000["L_success_ms"], "last1000_C_success_ms": l1000["C_success_ms"],
               "last1000_sle_train": l1000["training_sle_proxy"],
               "last1000_reward_m100_slope": slope_r_m100,
               "last1000_reward_raw_slope": ols_slope(raw_eps, raw_rew),
               "last1000_sr_slope_pp_per_ep": (ols_slope(raw_eps, raw_sr) or 0.0) * 100.0 if raw_eps else None,
               "last1000_L_success_slope_ms_per_ep": ols_slope(raw_lat_eps, raw_lat),
               "last1000_reward_m100_std": l1000.get("m100_std"), "last1000_reward_m200_std": l1000.get("m200_std"),
               "last1000_max_node_share": l1000["max_node_share"], "last1000_max_node_share_window": l1000["max_node_share"],
               "first500_max_node_share": f500["max_node_share"],
               "last500_max_node_share": l500["max_node_share"],
               "last500_entropy": l500["aggregate_normalized_entropy"],
               "last500_high_concentration_ratio": l500["high_concentration_episode_ratio"],
               "first500_high_concentration_ratio": f500["high_concentration_episode_ratio"]}
        summ_rows.append(rec)
    pc.write_csv(pc.DATA / "training_first_last_summary.csv", summ_rows)
    # PPO-E mechanism window summary
    mech_rows = []
    if "ppo_e" in series:
        rows = series["ppo_e"]["rows"]
        for wname, a, b in KEY_WINDOWS:
            sub = [r for r in rows if a <= int(r["episode"]) <= b]
            if not sub: continue
            def wavg(key):
                vals = []
                for r in sub:
                    v = r.get(key)
                    if isinstance(v, (int, float)) and math.isfinite(float(v)): vals.append(float(v))
                return (sum(vals) / len(vals)) if vals else None
            mech_rows.append({
                "window": wname, "start_episode": a, "end_episode": b, "n_episodes": len(sub),
                "episodes_with_mask_trigger": sum(1 for r in sub if int(r.get("pe_mask_triggered_steps", 0) or 0) > 0),
                "mask_triggered_steps_total": sum(int(r.get("pe_mask_triggered_steps", 0) or 0) for r in sub),
                "n_feasible_steps_total": sum(int(r.get("pe_n_feasible_steps", 0) or 0) for r in sub),
                "n_decision_steps_total": sum(int(r.get("pe_n_decision_steps", 0) or 0) for r in sub),
                "deleted_actions_total": sum(int(r.get("pe_deleted_actions_total", 0) or 0) for r in sub),
                "episode_mean_mask_trigger_rate_feasible_steps": wavg("pe_mask_trigger_rate_feasible_steps"),
                "episode_mean_mask_trigger_rate_all_steps": wavg("pe_mask_trigger_rate_all_steps"),
                "episode_mean_deleted_actions": wavg("pe_deleted_actions_mean_per_step"),
                "episode_mean_feasible_before": wavg("pe_feasible_before_mean"),
                "episode_mean_feasible_after": wavg("pe_feasible_after_mean"),
                "episode_mean_multi_same_expert_feasible_steps": wavg("pe_multi_same_expert_feasible_steps"),
                "episode_mean_same_expert_comparable_steps": wavg("pe_same_expert_comparable_steps"),
                "episode_mean_same_expert_min_hit_rate": wavg("pe_same_expert_min_hit_rate"),
                "episode_mean_same_expert_non_min_selection_rate": wavg("pe_same_expert_non_min_selection_rate"),
                "episode_mean_same_expert_regret_ms": wavg("pe_same_expert_regret_ms_mean"),
                "episode_mean_same_expert_regret_ms_p50": wavg("pe_same_expert_regret_ms_p50"),
                "episode_mean_same_expert_regret_ms_p90": wavg("pe_same_expert_regret_ms_p90"),
                "episode_mean_same_expert_regret_ms_p95": wavg("pe_same_expert_regret_ms_p95"),
                "episode_mean_same_expert_regret_ms_max": wavg("pe_same_expert_regret_ms_max"),
                "energy_tradeoff_retained_candidates_total": sum(int(r.get("pe_energy_tradeoff_retained_candidates", 0) or 0) for r in sub),
                "energy_tradeoff_retained_steps_total": sum(int(r.get("pe_energy_tradeoff_retained_steps", 0) or 0) for r in sub),
                "equal_latency_retained_candidates_total": sum(int(r.get("pe_equal_latency_retained_candidates", 0) or 0) for r in sub),
                "equal_latency_retained_steps_total": sum(int(r.get("pe_equal_latency_retained_steps", 0) or 0) for r in sub),
                "max_node_share_window": window_metrics(sub, a, b)["max_node_share"],
                "entropy_window": window_metrics(sub, a, b)["aggregate_normalized_entropy"],
            })
        pc.write_csv(pc.DATA / "ppo_e_mechanism_windows.csv", mech_rows)
    summary = {"time": pc.now_bjt(), "experiment": pc.EXP,
               "series_loaded": {k: {"label": v["label"], "kind": v["kind"], "rows": len(v["rows"]), "max_episode": v["max_episode"], "path": v["path"]} for k, v in series.items()},
               "key_windows": [w[0] for w in KEY_WINDOWS],
               "notes": {"sle_train_proxy": "SR*(1-0.9*L_success/400), auxiliary training metric only, NOT Val-Seen closed-loop result",
                         "curves": "exact full backward M100/M150/M200 windows; no extra smoothing",
                         "comparison": "Original PPO historical first 6000 reference; historical PPO-A/B/C/D1/D3/FixedLR read-only, not retrained",
                         "ppo_e_diag": "per-episode diagnostics aggregated; P50/P90/P95 are means of per-episode quantiles here; Val-Seen exact step-level quantiles are reported separately in eval complete.json"}}
    pc.write_json_atomic(pc.DATA / "training_analysis_summary.json", summary)
    print(json.dumps({"series": list(series.keys()), "window_rows": len(wm_rows), "summary_rows": len(summ_rows), "mech_rows": len(mech_rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
