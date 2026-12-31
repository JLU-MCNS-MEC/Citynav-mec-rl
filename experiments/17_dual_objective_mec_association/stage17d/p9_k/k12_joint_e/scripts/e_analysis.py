#!/usr/bin/env python3
"""K12-Joint-E training analysis: per-500 / final last500 / last1000 / degradation / baselines.

Reads E formal histories (and K12-B/C baselines read-only), writes data/*.csv/json summaries and
data/answer_stats.json for final report. No extra smoothing: rolling windows are raw means.
"""
from __future__ import annotations
import argparse, csv, gzip, json, math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE)); import j_common as jc

PRIORITY = ["sac_hybrid", "ddqn_branch", "ddpg_a", "ddpg_b"]
LABEL = {"sac_hybrid": "SAC-Hybrid", "ddqn_branch": "DDQN-Branch", "ddpg_a": "DDPG-A", "ddpg_b": "DDPG-B",
         "sac_original": "SAC-Original", "ddqn_original": "DDQN-Original", "dqdn_original": "DQN-Original",
         "ppo_2x256": "PPO-2x256", "ddpg_2x256": "DDPG-2x256", "td3_2x256": "TD3-2x256"}


def mean(vals):
    vals = [float(x) for x in vals if x is not None and isinstance(x, (int, float)) and math.isfinite(float(x))]
    return float(np.mean(vals)) if vals else None


def std(vals, ddof=1):
    vals = [float(x) for x in vals if x is not None and isinstance(x, (int, float)) and math.isfinite(float(x))]
    if not vals: return None
    if len(vals) == 1: return 0.0
    return float(np.std(vals, ddof=ddof))


def reward_of(r):
    return r.get("episode_reward", r.get("actual_episode_reward"))


def block_stats(rows, success_lat_keys=True):
    if not rows: return {}
    rew = [reward_of(r) for r in rows]
    succ = [bool(r.get("success")) for r in rows]
    Ls = []
    Ds = []
    for r in rows:
        if r.get("success"):
            l = r.get("avg_single_step_latency_ms")
            if l is None:
                l = (float(r["cumulative_latency_ms"]) / float(r["T_i"])) if r.get("T_i") else None
            if l is not None: Ls.append(float(l))
            d = r.get("cumulative_latency_ms", r.get("D_i_ms"))
            if d is not None: Ds.append(float(d))
    sr = float(np.mean([1.0 if x else 0.0 for x in succ])) if succ else None
    L_mean = mean(Ls); D_mean = mean(Ds)
    sle = float(sr * (1.0 - 0.9 * L_mean / 400.0)) if (sr is not None and L_mean is not None) else 0.0
    p = [r.get("mean_power_w") for r in rows]
    b = [r.get("mean_bandwidth_hz") for r in rows]
    sat = [r.get("joint_sat95") for r in rows]
    conc = [r.get("max_node_share") for r in rows]
    td = [r.get("td_error") for r in rows]
    ep_time = [r.get("episode_time_sec") for r in rows]
    return {"n": len(rows), "episode_start": int(rows[0].get("episode", 0)), "episode_end": int(rows[-1].get("episode", 0)),
            "reward_mean": mean(rew), "reward_std": std(rew), "sr": sr,
            "success_single_step_latency_ms": L_mean, "success_cumulative_latency_ms": D_mean,
            "sle_train": sle, "sle_train_note": "training-only SR*(1-0.9*L/400); not closed-loop evaluation",
            "mean_power_w": mean(p), "mean_bandwidth_hz": mean(b), "mean_bandwidth_mhz": (mean(b) / 1e6) if mean(b) else None,
            "mean_joint_sat95": mean(sat), "mean_power_sat95": mean([r.get("power_sat95") for r in rows]),
            "mean_bandwidth_sat95": mean([r.get("bandwidth_sat95") for r in rows]),
            "mean_power_exact_max": mean([r.get("power_exact_max") for r in rows]),
            "mean_bandwidth_exact_max": mean([r.get("bandwidth_exact_max") for r in rows]),
            "mean_mec_concentration_max_node_share": mean(conc),
            "mean_td_error": mean(td), "total_episode_time_sec": sum(float(x) for x in ep_time if x is not None),
            "mean_energy_j": mean([r.get("total_energy_j", r.get("energy_j")) for r in rows]),
            "mean_remaining_energy_j": mean([r.get("remaining_energy_j") for r in rows])}


def rolling_series(rows, window, key):
    vals = []
    for r in rows:
        v = reward_of(r) if key == "reward" else (1.0 if r.get("success") else 0.0 if key == "sr" else
              (r.get("avg_single_step_latency_ms") if r.get("success") else None) if key == "latency" else None)
        vals.append(v)
    out = []; buf = []
    for v in vals:
        buf.append(v)
        if len(buf) > window: buf.pop(0)
        if len(buf) == window:
            if key == "latency":
                vv = [x for x in buf if x is not None]
                out.append(float(np.mean(vv)) if vv else None)
            else:
                out.append(float(np.mean(buf)))
        else:
            out.append(None)
    return out


def load_run(path, entity):
    rows = []
    p = Path(path)
    if p.exists():
        with open(p, encoding="utf-8", errors="replace") as f:
            for ln in f:
                ln = ln.strip()
                if not ln: continue
                try: rows.append(json.loads(ln))
                except Exception: continue
    return rows


def run_summary(rows, algo):
    if not rows: return {"algo": algo, "n": 0}
    rows = sorted(rows, key=lambda r: int(r.get("episode", 0)))
    target = int(rows[-1].get("episode", len(rows)))
    out = {"algo": algo, "label": LABEL.get(algo, algo), "n": len(rows), "episode_end": target,
           "blocks500": [], "blocks1000": [], "quality": {}}
    for start in range(1, target + 1, 500):
        obs = [r for r in rows if start <= int(r.get("episode", 0)) < start + 500]
        if obs:
            b = block_stats(obs); b["block_start"] = start; b["block_end"] = start + len(obs) - 1; b["block"] = start // 500
            out["blocks500"].append(b)
    for start in range(1, target + 1, 1000):
        obs = [r for r in rows if start <= int(r.get("episode", 0)) < start + 1000]
        if obs:
            b = block_stats(obs); b["block_start"] = start; b["block_end"] = start + len(obs) - 1; b["block"] = start // 1000
            out["blocks1000"].append(b)
    r_mean = rolling_series(rows, 200, "reward")
    sr_series = rolling_series(rows, 200, "sr")
    lat_series = rolling_series(rows, 200, "latency")
    out["rolling_m200"] = {"reward": r_mean, "sr": sr_series, "latency": lat_series}
    last500 = block_stats(rows[-500:]) if len(rows) >= 1 else {}
    last1000 = block_stats(rows[-1000:]) if len(rows) >= 1 else {}
    out["last500"] = last500; out["last1000"] = last1000
    # best500 / prev500 / drawdown / slope
    b500 = [b["reward_mean"] for b in out["blocks500"] if b.get("reward_mean") is not None]
    best500 = max(b500) if b500 else None
    last500_val = last500.get("reward_mean")
    prev500 = out["blocks500"][-2]["reward_mean"] if len(out["blocks500"]) >= 2 else None
    peak500_block = max(out["blocks500"], key=lambda b: b.get("reward_mean", -1e9)) if out["blocks500"] else None
    q = {"optimal500_avg": best500, "best500_minus_last500": (best500 - last500_val) if (best500 is not None and last500_val is not None) else None,
         "last500_minus_prev500": (last500_val - prev500) if (last500_val is not None and prev500 is not None) else None,
         "peak500_block": peak500_block.get("block_start") if peak500_block else None,
         "peak500_episode_range": [peak500_block.get("block_start"), peak500_block.get("block_end")] if peak500_block else None}
    # last1000 M200 slope/std
    tail_r = [x for x in r_mean[-1000:] if x is not None]
    if len(tail_r) >= 4:
        x = np.arange(len(tail_r), dtype=np.float64); y = np.asarray(tail_r, dtype=np.float64)
        slope = float(np.polyfit(x, y, 1)[0]); q["last1000_m200_slope_per_ep"] = slope
        q["last1000_m200_std"] = float(np.std(y, ddof=1))
        q["last1000_m200_min"] = float(np.min(y)); q["last1000_m200_max"] = float(np.max(y))
        q["last1000_m200_end"] = float(y[-1]); q["last1000_m200_start"] = float(y[0])
    else:
        q["last1000_m200_slope_per_ep"] = None; q["last1000_m200_std"] = None
    # peak to trough drawdown over full M200 series
    peak = None; peak_idx = None; max_dd = 0.0; dd_info = None
    for i, v in enumerate(r_mean):
        if v is None: continue
        if peak is None or v > peak: peak = v; peak_idx = i
        dd = peak - v
        if dd > max_dd:
            max_dd = dd; dd_info = {"peak_episode": peak_idx + 1, "trough_episode": i + 1, "peak_m200": float(peak), "trough_m200": float(v), "drawdown": float(dd)}
    q["peak_to_trough_max_drawdown_m200"] = float(max_dd) if dd_info else None
    q["max_drawdown_detail"] = dd_info
    # persistent degradation: end below peak and negative last1000 slope
    q["final_m200"] = tail_r[-1] if tail_r else None
    q["persistent_degradation_flag"] = bool(dd_info is not None and q.get("last1000_m200_slope_per_ep") is not None and q["last1000_m200_slope_per_ep"] < 0 and (q.get("final_m200") is not None and dd_info["peak_m200"] - q["final_m200"] > 0.01))
    # numerical divergence checks
    tds = [r.get("td_error") for r in rows if r.get("td_error") is not None]
    losses = [r.get("loss_q") for r in rows if r.get("loss_q") is not None]
    qmax = [r.get("q_abs_max") for r in rows if r.get("q_abs_max") is not None]
    finite_ok = True
    for r in rows:
        for k in ("episode_reward", "mean_power_w", "mean_bandwidth_hz", "td_error", "loss_q"):
            v = r.get(k)
            if isinstance(v, (int, float)) and not math.isfinite(float(v)): finite_ok = False
    q["max_abs_td_error"] = max((abs(float(x)) for x in tds), default=None)
    q["median_td_error"] = float(np.median(tds)) if tds else None
    q["max_loss_q_abs"] = max((abs(float(x)) for x in losses), default=None)
    q["max_q_abs_max"] = max((abs(float(x)) for x in qmax), default=None)
    q["numerical_divergence_flag"] = bool((not finite_ok) or (q["max_abs_td_error"] is not None and q["median_td_error"] not in (None, 0) and q["max_abs_td_error"] > 1e4 * max(q["median_td_error"], 1e-9)) or (q["max_loss_q_abs"] is not None and q["max_loss_q_abs"] > 1e6))
    q["all_finite_history"] = finite_ok
    # MEC concentration / SR-reward tradeoff last1000
    lr = rows[-1000:]
    sr_l = [1.0 if r.get("success") else 0.0 for r in lr]
    rw_l = [reward_of(r) for r in lr]
    if len(lr) >= 10 and np.std(sr_l) > 0 and np.std(rw_l) > 0:
        q["last1000_corr_sr_reward"] = float(np.corrcoef(sr_l, rw_l)[0, 1])
    else:
        q["last1000_corr_sr_reward"] = None
    q["last1000_mean_mec_concentration"] = mean([r.get("max_node_share") for r in lr])
    q["last1000_mean_power_w"] = mean([r.get("mean_power_w") for r in lr])
    q["last1000_mean_bandwidth_mhz"] = mean([r.get("mean_bandwidth_hz") for r in lr])
    q["last1000_mean_joint_sat95"] = mean([r.get("joint_sat95") for r in lr])
    out["quality"] = q
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", default=str(jc.DATA)); args = ap.parse_args()
    outdir = Path(args.data_dir); outdir.mkdir(parents=True, exist_ok=True)
    runs = {}
    for a in PRIORITY:
        rd = Path(jc.CONFIG["algorithms"][a]["run_dir"])
        rows = load_run(rd / "history.jsonl", a)
        runs[a] = rows
        s = run_summary(rows, a)
        runs[a + "_summary"] = s
        # rolling CSV per algorithm (M100/M150/M200)
        if rows:
            for win in (100, 150, 200):
                r = rolling_series(rows, win, "reward"); sr = rolling_series(rows, win, "sr"); lat = rolling_series(rows, win, "latency")
                with gzip.open(outdir / f"rolling_m{win}_{a}.csv.gz", "wt", encoding="utf-8", newline="") as f:
                    w = csv.writer(f); w.writerow(["episode", "reward_mean", "sr", "success_single_step_latency_ms"])
                    for i, row in enumerate(rows):
                        w.writerow([int(row.get("episode", i + 1)), r[i], sr[i], lat[i]])
    # baseline summaries
    baselines = {}
    for bn, bi in jc.CONFIG["baselines"].items():
        rows = load_run(bi["path"], bn)
        if rows and len(rows) > bi.get("episodes", len(rows)):
            rows = rows[:int(bi.get("episodes", len(rows)))]
        key = {"SAC-Original": "sac_original", "DDQN-Original": "ddqn_original", "DQN-Original": "dqdn_original",
               "PPO-2x256": "ppo_2x256", "DDPG-2x256": "ddpg_2x256", "TD3-2x256": "td3_2x256"}[bn]
        runs[key] = rows
        s = run_summary(rows, key); runs[key + "_summary"] = s
        baselines[bn] = {"key": key, "n": len(rows), "summary": s, "path": bi["path"]}
    # per500 table CSV
    rows_csv = []
    for key in list(PRIORITY) + ["sac_original", "ddqn_original", "dqdn_original", "ppo_2x256", "ddpg_2x256", "td3_2x256"]:
        s = runs.get(key + "_summary") or {}
        for b in s.get("blocks500", []):
            rows_csv.append({"algorithm": key, "label": s.get("label", key), **{k: b.get(k) for k in
                ["block", "block_start", "block_end", "n", "reward_mean", "reward_std", "sr", "success_single_step_latency_ms",
                 "success_cumulative_latency_ms", "sle_train", "mean_power_w", "mean_bandwidth_hz", "mean_joint_sat95",
                 "mean_power_sat95", "mean_bandwidth_sat95", "mean_mec_concentration_max_node_share", "mean_td_error", "total_episode_time_sec"]}})
    if rows_csv:
        jc.write_csv(outdir / "per500_metrics.csv", rows_csv, fieldnames=list(rows_csv[0].keys()))
    # comprehensive summary json (strip big rolling series to keep manageable; save rolling series separately to npz maybe)
    summary = {"time": jc.now_bjt(), "experiment": jc.EXP, "algorithms": {}, "baselines": {}}
    for a in PRIORITY:
        s = dict(runs[a + "_summary"])
        s.pop("rolling_m200", None)
        summary["algorithms"][a] = s
    for bn, b in baselines.items():
        s = dict(b["summary"]); s.pop("rolling_m200", None)
        summary["baselines"][bn] = s
    # baseline comparison first4000 & 6000
    comp = {}
    for a, bkey, target in [("sac_hybrid", "sac_original", 4000), ("ddqn_branch", "ddqn_original", 4000),
                             ("ddpg_a", "ddpg_2x256", 6000), ("ddpg_b", "ddpg_2x256", 6000)]:
        sr_ = run_summary(runs[a][:target], a); sb_ = run_summary(runs[bkey][:target], bkey)
        comp[a] = {"baseline_key": bkey, "baseline_label": LABEL.get(bkey), "target_episodes": target,
                   "candidate_last500": sr_.get("last500"), "baseline_last500": sb_.get("last500"),
                   "candidate_last1000": sr_.get("last1000"), "baseline_last1000": sb_.get("last1000"),
                   "candidate_quality": sr_.get("quality"), "baseline_quality": sb_.get("quality"),
                   "delta_reward_last500": (sr_.get("last500", {}).get("reward_mean") - sb_.get("last500", {}).get("reward_mean")) if sr_.get("last500", {}).get("reward_mean") is not None and sb_.get("last500", {}).get("reward_mean") is not None else None,
                   "delta_sr_last500": (sr_.get("last500", {}).get("sr") - sb_.get("last500", {}).get("sr")) if sr_.get("last500", {}).get("sr") is not None and sb_.get("last500", {}).get("sr") is not None else None,
                   "delta_sle_train_last500": (sr_.get("last500", {}).get("sle_train") - sb_.get("last500", {}).get("sle_train")) if sr_.get("last500", {}).get("sle_train") is not None and sb_.get("last500", {}).get("sle_train") is not None else None}
    summary["baseline_comparison"] = comp
    summary["notes"] = {"sle_train": "training-only SR*(1-0.9*L/400) computed from training history successful single-step latency; NOT closed-loop evaluation",
                        "rolling": "raw rolling means M100/M150/M200, no additional smoothing",
                        "no_new_closed_loop": True}
    jc.write_json_atomic(outdir / "training_summary.json", summary)
    jc.write_json_atomic(outdir / "baseline_comparison.json", comp)
    # answer stats
    ans = {"time": jc.now_bjt(), "algorithms": {a: runs[a + "_summary"].get("quality") for a in PRIORITY},
           "last500": {a: runs[a + "_summary"].get("last500") for a in PRIORITY},
           "last1000": {a: runs[a + "_summary"].get("last1000") for a in PRIORITY},
           "comparison": comp, "baselines": {k: {"last500": runs[k + "_summary"].get("last500"), "last1000": runs[k + "_summary"].get("last1000"), "quality": runs[k + "_summary"].get("quality")} for k in ["sac_original", "ddqn_original", "dqdn_original", "ppo_2x256", "ddpg_2x256", "td3_2x256"]}}
    jc.write_json_atomic(outdir / "answer_stats.json", ans)
    # per-episode CSV (compressed) for each E algorithm with core fields (not raw logs)
    core_fields = ["episode", "task_id", "episode_reward", "success", "termination_reason", "T_i", "cumulative_latency_ms",
                   "avg_single_step_latency_ms", "success_single_step_latency_ms", "mean_power_w", "mean_bandwidth_hz",
                   "mean_uplink_latency_ms", "mean_transmission_energy_j", "mean_hovering_energy_j", "total_energy_j", "remaining_energy_j",
                   "power_sat95", "bandwidth_sat95", "joint_sat95", "power_exact_max", "bandwidth_exact_max", "joint_exact_max",
                   "max_node_share", "max_expert_share", "action_entropy", "epsilon", "sac_alpha", "alpha_clamp_high", "alpha_clamp_low",
                   "loss_q", "loss_pi", "td_error", "mean_q", "mean_target_q", "mean_q_nav", "mean_q_lat", "td_error_nav", "td_error_lat",
                   "reward_decomposition_episode_max_error", "r_nav_sum", "r_lat_sum", "entropy", "mec_entropy", "power_entropy", "bandwidth_entropy",
                   "entropy_gap", "q_action_range", "q_abs_max", "prob_q_spearman", "node_power_range_mean", "node_bandwidth_range_mean",
                   "diag_nav_grad_norm", "diag_lat_grad_norm", "diag_nav_lat_grad_cosine", "diag_nav_lat_grad_conflict_element_fraction",
                   "rolling_m200_reward", "rolling_m200_sr", "rolling_m200_latency"]
    for a in PRIORITY:
        rows = runs.get(a, [])
        if not rows: continue
        r200 = rolling_series(rows, 200, "reward"); s200 = rolling_series(rows, 200, "sr"); l200 = rolling_series(rows, 200, "latency")
        with gzip.open(outdir / f"episode_metrics_{a}.csv.gz", "wt", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=core_fields, extrasaction="ignore"); w.writeheader()
            for i, row in enumerate(rows):
                rr = {k: row.get(k) for k in core_fields}
                rr["rolling_m200_reward"] = r200[i]; rr["rolling_m200_sr"] = s200[i]; rr["rolling_m200_latency"] = l200[i]
                w.writerow(rr)
    print(json.dumps({"ok": True, "summary": str(outdir / "training_summary.json"), "per500_rows": len(rows_csv),
                      "algorithms": {a: {"n": runs[a + "_summary"].get("n"), "last500_reward": runs[a + "_summary"].get("last500", {}).get("reward_mean"),
                                         "last500_sr": runs[a + "_summary"].get("last500", {}).get("sr")} for a in PRIORITY}}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
