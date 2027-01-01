#!/usr/bin/env python3
"""Stage-4 unified analysis for K12-Joint-DDPG-Improve: H2 vs DDPG-C vs DDPG-D, convergence, stability, resources/energy, C/D mechanism diagnostics, inference cost, ablation reasoning."""
from __future__ import annotations
import argparse, gzip, json, math, statistics, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import j_common as jc
import j_nets as jn

TORCH_THREADS = 4
ALL = jc.ALL_GROUPS


def fnum(x, d=None):
    try:
        if x in (None, "", "None"): return d
        v = float(x); return v if math.isfinite(v) else d
    except Exception: return d


def mean(vals):
    v = [float(x) for x in vals if fnum(x) is not None]; return float(np.mean(v)) if v else None


def std(vals):
    v = [float(x) for x in vals if fnum(x) is not None]; return float(np.std(v)) if v else None


def load_ep(g):
    return jc.load_csv(jc.TRAINING / f"per_episode_{g}.csv.gz")


def metrics_rows(rows):
    n = len(rows); succ = [r for r in rows if str(r.get("success")).lower() in ("true", "1")]
    sr = len(succ) / n if n else None
    lats = [fnum(r.get("success_single_step_latency_ms")) for r in succ if fnum(r.get("success_single_step_latency_ms")) is not None]
    L = float(np.mean(lats)) if lats else None
    sle = sr * (1.0 - 0.9 * L / 400.0) if (sr is not None and L is not None) else None
    def mv(k):
        return mean([r.get(k) for r in rows])
    return {"n": n, "n_success": len(succ), "avg_reward": mv("episode_reward"), "sr": sr, "sr_pct": sr * 100.0 if sr is not None else None,
            "success_avg_single_step_latency_ms": L, "sle_train": sle, "mean_power_w": mv("mean_power_w"), "mean_bandwidth_mhz": mv("mean_bandwidth_mhz"),
            "joint_sat95": mv("joint_sat95"), "power_sat95": mv("power_sat95"), "bandwidth_sat95": mv("bandwidth_sat95"),
            "mean_energy_j": mv("total_energy_j"), "max_energy_j": max([float(r["total_energy_j"]) for r in rows if fnum(r.get("total_energy_j")) is not None], default=None),
            "mean_remaining_energy_j": mv("remaining_energy_j"), "min_remaining_energy_j": min([float(r["remaining_energy_j"]) for r in rows if fnum(r.get("remaining_energy_j")) is not None], default=None),
            "mean_battery_usage_ratio": mv("battery_usage_ratio"), "max_battery_usage_ratio": max([float(r["battery_usage_ratio"]) for r in rows if fnum(r.get("battery_usage_ratio")) is not None], default=None),
            "mean_action_entropy": mv("action_entropy"), "mean_node_entropy_norm": mv("node_entropy_norm"), "mean_expert_entropy_norm": mv("expert_entropy_norm"),
            "mean_max_node_share": mv("max_node_share"), "mean_max_expert_share": mv("max_expert_share"), "mean_actor_policy_entropy": mv("actor_policy_entropy"),
            "mean_uplink_latency_ms": mv("mean_uplink_latency_ms"), "mean_mec_inference_latency_ms": mv("mean_mec_inference_latency_ms"),
            "mean_uav_encoding_latency_ms": mv("mean_uav_encoding_latency_ms"), "mean_service_latency_ms": mv("mean_service_latency_ms"),
            "mean_energy_j_task": mv("total_energy_j")}


def read_D_diag(g="ddpg_d"):
    p = jc.run_dir(g) / "gradient_diagnostics.jsonl.gz"
    rows = []
    if not p.exists(): return rows
    with jc.TolerantGzipLines(p) as f:
        for ln in f:
            ln = ln.strip()
            if not ln: continue
            try: rows.append(json.loads(ln))
            except Exception: continue
    return rows


def agg_D(rows):
    if not rows: return {}
    def m(path):
        vals = []
        for r in rows:
            v = r
            for k in path.split("."):
                v = v.get(k) if isinstance(v, dict) else None
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)): vals.append(float(v))
        return float(np.mean(vals)) if vals else None
    def rate(key):
        v = [1.0 if bool(r.get(key)) else 0.0 for r in rows if r.get(key) is not None]
        return float(np.mean(v)) if v else None
    out = {"n_updates": len(rows), "episode_min": min(int(r.get("episode", 0)) for r in rows), "episode_max": max(int(r.get("episode", 0)) for r in rows)}
    for g in ("shared", "mec", "power", "bandwidth"):
        pref = f"grad_{g}_"
        for k in ("gradient_norm_nav", "gradient_norm_lat", "weighted_gradient_norm_nav", "weighted_gradient_norm_lat", "gradient_dot_product",
                  "cosine_similarity", "conflict_element_fraction", "gradient_norm_base", "dot_base_nav", "projection_coefficient",
                  "gradient_norm_before_projection", "gradient_norm_after_projection", "dot_before_nav", "dot_after_nav",
                  "dot_before_lat", "dot_after_lat", "correction_norm", "correction_relative"):
            out[f"{g}_{k}"] = m(pref + k)
        out[f"{g}_conflict_rate"] = rate(pref + "conflict_flag_nav_lat")
        out[f"{g}_base_harm_rate"] = rate(pref + "base_harm_nav_flag")
        out[f"{g}_projection_rate"] = rate(pref + "projection_applied")
    out["actor_gradient_norm_nav"] = m("actor_gradient_norm_nav"); out["actor_gradient_norm_lat"] = m("actor_gradient_norm_lat")
    out["actor_cosine_similarity"] = m("actor_cosine_similarity"); out["actor_conflict_rate"] = rate("actor_conflict_flag_nav_lat")
    out["actor_base_harm_rate"] = rate("actor_base_harm_nav_flag"); out["actor_projection_any_rate"] = rate("actor_projection_any")
    out["actor_correction_relative"] = m("actor_correction_relative")
    out["actor_gradient_norm_before_projection"] = m("actor_gradient_norm_before_projection")
    out["actor_gradient_norm_after_projection"] = m("actor_gradient_norm_after_projection")
    out["dot_after_nav_whole"] = m("actor_dot_after_nav"); out["dot_before_nav_whole"] = m("actor_dot_before_nav")
    out["dot_after_lat_whole"] = m("actor_dot_after_lat"); out["dot_before_lat_whole"] = m("actor_dot_before_lat")
    out["actor_grad_norm_before_clip"] = m("actor_grad_norm_before_clip"); out["actor_grad_norm_after_clip"] = m("actor_grad_norm_after_clip")
    out["grad_clip_applied_rate"] = rate("grad_clip_applied"); out["grad_clip_ratio"] = m("grad_clip_ratio")
    for g in ("shared", "mec", "power", "bandwidth", "whole"):
        out[f"adam_descent_cos_nav_{g}"] = m(f"adam_descent_cos_nav_{g}")
        out[f"adam_descent_dot_nav_{g}"] = m(f"adam_descent_dot_nav_{g}")
        out[f"adam_descent_norm_{g}"] = m(f"adam_descent_norm_{g}")
    return out


def measure_inference(device_str="cpu"):
    torch.set_num_threads(TORCH_THREADS); device = torch.device(device_str)
    torch.manual_seed(42)
    cfg = jc.CONFIG["algorithms"]["ddpg_c"]
    out = {}
    actors = {}
    for g in ALL:
        pi = jn.JointActorCritic(159, [256, 256], n_mec=10, stochastic=False, with_value=False).to(device).eval()
        actors[g] = pi
    x = torch.randn(1, 159, device=device)
    # representative conditional bounds
    p_lo = torch.full((1, 10), 0.05, device=device); b_lo = torch.full((1, 10), 2e6, device=device)
    mask = torch.ones(1, 10, device=device)
    import time
    def bench(fn, warmup=200, repeats=1000):
        with torch.no_grad():
            for _ in range(warmup): fn()
            if str(device).startswith("cuda"): torch.cuda.synchronize()
            ts = []
            for _ in range(repeats):
                t0 = time.perf_counter_ns(); fn();
                if str(device).startswith("cuda"): torch.cuda.synchronize()
                ts.append((time.perf_counter_ns() - t0) / 1e6)
        ts = np.asarray(ts)
        return {"mean_ms": float(ts.mean()), "median_ms": float(np.median(ts)), "p95_ms": float(np.percentile(ts, 95)), "repeats": repeats}
    for g, pi in actors.items():
        # pure actor forward
        pure = bench(lambda pi=pi: pi(x))
        # full deterministic decision: actor forward + masked_softmax + argmax + conditional continuous mapping
        def full(pi=pi):
            o = pi(x); p = jn.masked_softmax(o["logits"], mask); m = int(torch.argmax(p[0]).item())
            up = float(o["raw_u_p"][0]); ub = float(o["raw_u_b"][0])
            P = p_lo[0, m] + 0.5 * (up + 1.0) * (ja_PMAX - p_lo[0, m]); B = b_lo[0, m] + 0.5 * (ub + 1.0) * (ja_BMAX - b_lo[0, m])
            return m, float(P), float(B)
        full_r = bench(full)
        out[g] = {"pure_actor_forward": pure, "full_decision_including_mapping": full_r, "device": device_str, "batch": 1, "warmup": 200, "repeats": 1000,
                  "note": "H2/C/D share identical 12-d JointActorCritic; pure forward timings are measured independently on same device/input/warmup"}
    return out


ja_PMAX = 0.2; ja_BMAX = 10_000_000.0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--infer-device", default="cpu"); args = ap.parse_args()
    jc.ensure_dirs(); t0 = time.time()
    eps = {g: load_ep(g) for g in ALL}
    for g in ALL:
        if len(eps[g]) < 6000:
            raise SystemExit(f"{g}: per_episode rows {len(eps[g])} < 6000; export final data first")
    last500 = {}; last1000 = {}; windows1000 = []; stab = {}; conv = {}
    for g in ALL:
        rows = eps[g]
        last500[g] = metrics_rows(rows[-500:]); last1000[g] = metrics_rows(rows[-1000:])
        for k in range(6):
            w = rows[k * 1000:(k + 1) * 1000]
            windows1000.append({"group": g, "window": f"{k*1000+1}-{(k+1)*1000}", **metrics_rows(w)})
        sc = jc.read_json(jc.TRAINING / f"stability_convergence_{g}.json", {}) or {}
        stab[g] = sc; conv[g] = sc.get("convergence_thresholds_M200", [])
    # deltas
    def delta(a, b, k, pct=False):
        va, vb = last500[a].get(k), last500[b].get(k)
        if va is None or vb is None: return None
        if pct: return (va - vb) / vb * 100.0 if vb != 0 else None
        return va - vb
    comp_rows = []
    for g in ALL:
        comp_rows.append({"group": g, "label": jc.LABELS[g], **last500[g]})
    jc.write_csv(jc.TRAINING / "comparison_last500_all_groups.csv", comp_rows)
    jc.write_csv(jc.TRAINING / "comparison_last1000_all_groups.csv", [{"group": g, "label": jc.LABELS[g], **last1000[g]} for g in ALL])
    jc.write_csv(jc.TRAINING / "per1000_metrics_all_groups.csv", windows1000)
    jc.write_csv(jc.TRAINING / "comparison_last500_deltas.csv", [{"pair_metric": f"{a}-{b}_{k}", "value": delta(a, b, k), "pct": delta(a, b, k, True)}
                                                                for a, b in (("ddpg_c", "h2"), ("ddpg_d", "h2"), ("ddpg_c", "ddpg_d"))
                                                                for k in ("avg_reward", "sr_pct", "success_avg_single_step_latency_ms", "sle_train", "mean_power_w", "mean_bandwidth_mhz", "joint_sat95", "mean_energy_j")])
    # convergence + stability table
    conv_rows = []
    for g in ALL:
        for c in conv[g]:
            conv_rows.append({"group": g, **c})
    jc.write_csv(jc.TRAINING / "convergence_all_groups.csv", conv_rows)
    stab_rows = []
    for g in ALL:
        s = stab[g]
        row = {"group": g, "n": s.get("n")}
        for k in ("M200_std_last1000", "M200_slope_last1000_per_ep", "M200_max_drawdown_full", "M200_max_drawdown_at_episode", "best500_reward",
                  "best500_start_episode", "best500_minus_last500", "last500_minus_prev500_reward", "auc_reward_raw", "auc_reward_normalized",
                  "persistent_late_degradation_flag", "hard_collapse_flag", "numeric_divergence_flag"):
            row[k] = s.get(k)
        stab_rows.append(row)
    jc.write_csv(jc.TRAINING / "stability_all_groups.csv", stab_rows)
    # resource/energy table last500/1000/full from resource_energy CSV
    re_summary = {}; re_all_rows = []
    for g in ALL:
        rr = jc.load_csv(jc.TRAINING / f"resource_energy_{g}.csv")
        re_summary[g] = {r["window"]: r for r in rr}
        for r in rr:
            row = dict(r); row["group"] = g; re_all_rows.append(row)
    if re_all_rows:
        fields = list(dict.fromkeys([k for r in re_all_rows for k in r.keys()]))
        jc.write_csv(jc.TRAINING / "resource_energy_all_groups.csv", re_all_rows, fieldnames=fields)
    # C diagnostics windows
    c_fields = ["c_same_expert_selected_is_min_latency_rate_all", "c_same_expert_selected_is_min_latency_rate_ge2",
                "c_same_expert_latency_regret_ms_mean_all", "c_same_expert_latency_regret_ms_mean_ge2",
                "c_same_expert_latency_regret_ms_max_all", "c_same_expert_effective_range_ms_mean_ge2",
                "c_same_expert_qnav_absdiff_mean_update", "c_same_expert_qlat_absdiff_mean_update",
                "c_joint_q_latency_pearson_sampled", "c_joint_q_latency_spearman_sampled", "c_n_ge2_steps", "c_n_service_steps",
                "c_ge2_step_fraction", "c_same_expert_n_effective_mean", "c_same_expert_qnav_absdiff_mean_sampled", "c_same_expert_qlat_absdiff_mean_sampled"]
    c_windows = []
    rowsC = eps["ddpg_c"]
    for label, sub in [("full_6000", rowsC), ("last1000", rowsC[-1000:]), ("last500", rowsC[-500:])] + [(f"Ep{k*1000+1}-{(k+1)*1000}", rowsC[k*1000:(k+1)*1000]) for k in range(6)]:
        rec = {"window": label, "n_episodes": len(sub)}
        for k in c_fields:
            rec[k] = mean([r.get(k) for r in sub])
        rec["c_n_ge2_steps_sum"] = int(sum(int(float(r.get("c_n_ge2_steps") or 0)) for r in sub if fnum(r.get("c_n_ge2_steps")) is not None))
        rec["c_n_service_steps_sum"] = int(sum(int(float(r.get("c_n_service_steps") or 0)) for r in sub if fnum(r.get("c_n_service_steps")) is not None))
        c_windows.append(rec)
    jc.write_csv(jc.TRAINING / "c_diagnostics_windows.csv", c_windows)
    jc.write_json_atomic(jc.TRAINING / "c_diagnostics_windows.json", {"time": jc.now_bjt(), "windows": c_windows})
    # H2 comparison for shared behavior metrics
    c_vs_h2 = {}
    for k in ("mean_action_entropy", "mean_node_entropy_norm", "mean_expert_entropy_norm", "mean_max_node_share", "mean_max_expert_share", "mean_actor_policy_entropy"):
        c_vs_h2[k] = {"h2": last500["h2"].get(k), "ddpg_c": last500["ddpg_c"].get(k), "ddpg_d": last500["ddpg_d"].get(k)}
    jc.write_json_atomic(jc.TRAINING / "behavior_concentration_comparison.json", {"last500": c_vs_h2,
                               "note": "H2 steps log lacks all-node conditional bounds/distances per step, so exact H2 same-expert min-latency selection/regret cannot be recomputed; C same-expert diagnostics are reported with random-choice reference 0.5 and H2 expert/node concentration/entropy comparison."})
    # D grad diagnostics windows
    d_rows = read_D_diag("ddpg_d")
    d_windows = []
    for label, sel in [("full_available", d_rows), ("last1000", [r for r in d_rows if int(r.get("episode", 0)) > 5000]),
                       ("last500", [r for r in d_rows if int(r.get("episode", 0)) > 5500])] + [(f"Ep{k*1000+1}-{(k+1)*1000}", [r for r in d_rows if k * 1000 < int(r.get("episode", 0)) <= (k + 1) * 1000]) for k in range(6)]:
        a = agg_D(sel); a["window"] = label; d_windows.append(a)
    jc.write_csv(jc.TRAINING / "d_gradient_diagnostics_windows.csv", d_windows)
    jc.write_json_atomic(jc.TRAINING / "d_gradient_diagnostics_windows.json", {"time": jc.now_bjt(), "source": str(jc.run_dir("ddpg_d") / "gradient_diagnostics.jsonl.gz"), "n_update_rows": len(d_rows), "windows": d_windows})
    # inference timing
    infer = {}
    try:
        infer = measure_inference(args.infer_device)
        jc.write_json_atomic(jc.TRAINING / "inference_timing.json", {"time": jc.now_bjt(), **infer})
    except Exception as e:
        infer = {"error": f"{type(e).__name__}: {e}"}
    # parameter counts
    pcounts = {}
    for g in ALL:
        if g == "h2":
            pi = jn.JointActorCritic(159, [256, 256], n_mec=10, stochastic=False, with_value=False)
            q = jn.JointCritic(159, [256, 256], n_mec=10)
        elif g == "ddpg_c":
            pi = jn.JointActorCritic(159, [256, 256], n_mec=10, stochastic=False, with_value=False)
            q = jn.ExpertSharedCritic(159, [256, 256], n_mec=10, n_experts=5)
        else:
            pi = jn.JointActorCritic(159, [256, 256], n_mec=10, stochastic=False, with_value=False)
            q = jn.DualCritic(159, [256, 256], n_mec=10)
        pcounts[g] = {"actor_params": sum(p.numel() for p in pi.parameters()), "critic_params": sum(p.numel() for p in q.parameters()),
                      "target_params_double": 2 * (sum(p.numel() for p in pi.parameters()) + sum(p.numel() for p in q.parameters())),
                      "training_total_including_targets": 2 * (sum(p.numel() for p in pi.parameters()) + sum(p.numel() for p in q.parameters())),
                      "online_deployment_params": sum(p.numel() for p in pi.parameters())}
    # efficiency
    eff_rows = []
    for g in ALL:
        rows = eps[g]
        tot_elapsed = fnum(rows[-1].get("cumulative_elapsed_sec"))
        ep_times = [fnum(r.get("episode_time_sec")) for r in rows]
        per1000 = []
        for k in range(6):
            t_end = fnum(rows[(k + 1) * 1000 - 1].get("cumulative_elapsed_sec")); t_start = 0.0 if k == 0 else fnum(rows[k * 1000 - 1].get("cumulative_elapsed_sec"))
            per1000.append({"window": f"{k*1000+1}-{(k+1)*1000}", "elapsed_sec": (t_end - t_start) if (t_end is not None and t_start is not None) else None})
        eff_rows.append({"group": g, "total_training_elapsed_sec": tot_elapsed, "mean_episode_time_sec": mean(ep_times),
                         "per1000": json.dumps(per1000), "actor_params": pcounts[g]["actor_params"], "critic_params": pcounts[g]["critic_params"],
                         "training_total_params_including_targets": pcounts[g]["training_total_including_targets"],
                         "online_deployment_params": pcounts[g]["online_deployment_params"],
                         "inference_pure_actor_mean_ms": (infer.get(g, {}) or {}).get("pure_actor_forward", {}).get("mean_ms") if isinstance(infer.get(g), dict) else None,
                         "inference_full_decision_mean_ms": (infer.get(g, {}) or {}).get("full_decision_including_mapping", {}).get("mean_ms") if isinstance(infer.get(g), dict) else None,
                         "gpu_memory_allocated_mean_mb": mean([r.get("gpu_memory_allocated_mb") for r in rows]),
                         "gpu_memory_allocated_max_mb": max([float(r["gpu_memory_allocated_mb"]) for r in rows if fnum(r.get("gpu_memory_allocated_mb")) is not None], default=None)})
    jc.write_csv(jc.TRAINING / "efficiency_cost_all_groups.csv", eff_rows)
    # mechanism/ablation analysis
    def dv(a, k, b="h2"):
        va, vb = last500[a].get(k), last500[b].get(k)
        return None if (va is None or vb is None) else float(va) - float(vb)
    def pct(a, k, b="h2"):
        va, vb = last500[a].get(k), last500[b].get(k)
        return None if (va is None or vb is None or vb == 0) else (float(va) - float(vb)) / float(vb) * 100.0
    ablation = {"time": jc.now_bjt(),
                "C_vs_H2": {k: {"h2": last500["h2"].get(k), "ddpg_c": last500["ddpg_c"].get(k), "delta": dv("ddpg_c", k), "relative_pct": pct("ddpg_c", k)} for k in last500["h2"].keys()},
                "D_vs_H2": {k: {"h2": last500["h2"].get(k), "ddpg_d": last500["ddpg_d"].get(k), "delta": dv("ddpg_d", k), "relative_pct": pct("ddpg_d", k)} for k in last500["h2"].keys()},
                "C_vs_D": {k: {"ddpg_c": last500["ddpg_c"].get(k), "ddpg_d": last500["ddpg_d"].get(k), "delta": dv("ddpg_c", k, "ddpg_d"), "relative_pct": pct("ddpg_c", k, "ddpg_d")} for k in last500["h2"].keys()},
                "notes": {
                    "D_attribution": "DDPG-D differs from H2 by BOTH dual-objective critic (DDPG-B style, full action on both branches) and protected gradient projection. Historical DDPG-B used fixed LR 5e-5 (vs H2 LR 1e-4), so strict single-variable attribution of D-H2 to projection is impossible; D-H2 is the combined mechanism effect, and gradient diagnostics directly show how often projection was applied and its magnitude/alignment effect.",
                    "C_attribution": "DDPG-C differs from H2 only in critic structure (expert-shared Q_nav(s,e_m) + full-action Q_lat(s,m,p,b) with same actor/environment/reward/lr/batch/seed); C-H2 isolates critic decomposition under H2 hyperparameters, with structural Q_nav sharing approximation caveat.",
                    "single_seed": "H2, DDPG-C, DDPG-D are all single training seed (42); results are descriptive, no cross-seed statistical significance."},
                "profile_c": c_windows, "profile_d": d_windows, "inference": infer, "parameter_counts": pcounts}
    jc.write_json_atomic(jc.TRAINING / "ablation_analysis.json", ablation)
    unified = {"time": jc.now_bjt(), "groups": ALL, "labels": jc.LABELS, "last500": last500, "last1000": last1000,
               "stability": stab, "convergence": conv, "per1000": windows1000, "resource_energy": re_summary,
               "c_diagnostics_windows": c_windows, "d_gradient_windows": d_windows, "inference": infer, "params": pcounts,
               "efficiency": eff_rows, "ablation": ablation, "behavior_last500": c_vs_h2}
    jc.write_json_atomic(jc.TRAINING / "unified_summary.json", unified)
    print(json.dumps({"ok": True, "elapsed": time.time() - t0,
                      "last500": {g: {k: last500[g].get(k) for k in ("avg_reward", "sr_pct", "success_avg_single_step_latency_ms", "sle_train")} for g in ALL},
                      "D_windows": len(d_windows), "C_windows": len(c_windows), "infer_device": args.infer_device,
                      "d_conflict_shared": (d_windows[0].get("shared_conflict_rate") if d_windows else None),
                      "d_projection_shared": (d_windows[0].get("shared_projection_rate") if d_windows else None)}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
