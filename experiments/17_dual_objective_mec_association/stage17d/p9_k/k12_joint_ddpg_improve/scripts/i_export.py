#!/usr/bin/env python3
"""Export training data, rolling curves, window/last500/last1000 metrics, stability, convergence, diagnostics and checkpoint manifests."""
from __future__ import annotations
import argparse, gzip, json, math, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import j_common as jc

EPS = [500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000]
CORE_FIELDS = ["group", "episode", "task_id", "map", "success", "termination_reason", "episode_reward", "reward_nav", "reward_lat",
               "navigation_steps", "valid_mec_service_count", "success_single_step_latency_ms", "success_cumulative_latency_ms",
               "avg_single_step_latency_ms", "mean_uplink_latency_ms", "mean_mec_inference_latency_ms", "mean_uav_encoding_latency_ms",
               "mean_service_latency_ms", "mean_power_w", "mean_bandwidth_mhz", "total_energy_j", "remaining_energy_j", "battery_usage_ratio",
               "sle_train", "mec_selection_counts", "expert_selection_counts", "mec_selection_fractions", "expert_selection_fractions",
               "action_entropy", "node_entropy_norm", "expert_entropy_norm", "actor_policy_entropy", "max_node_share", "max_expert_share",
               "power_sat95", "bandwidth_sat95", "joint_sat95", "resource_constraint_active_ratio", "projection_flag_ratio",
               "no_feasible_mec_count", "zero_service_task", "reward_decomposition_expected_identity_error", "reward_decomposition_error_max",
               "actor_loss", "critic_loss", "loss_nav", "loss_lat", "mean_q", "mean_target_q", "mean_q_nav", "mean_q_lat", "mean_q_joint",
               "td_error", "td_error_nav", "td_error_lat", "td_error_joint", "actor_grad_norm", "critic_grad_norm",
               "learning_rate", "lr_actor", "lr_critic", "actual_batch_size", "batch_size_config", "fixed_lr_config",
               "gpu_memory_allocated_mb", "gpu_memory_reserved_mb", "gpu_max_memory_allocated_mb",
               "episode_time_sec", "cumulative_elapsed_sec", "throughput_ep_per_min", "global_step", "updates", "update_count"]
C_DIAG_FIELDS = ["c_n_service_steps", "c_n_ge2_steps", "c_ge2_step_fraction", "c_same_expert_selected_is_min_latency_rate_all",
                 "c_same_expert_selected_is_min_latency_rate_ge2", "c_same_expert_latency_regret_ms_mean_all", "c_same_expert_latency_regret_ms_mean_ge2",
                 "c_same_expert_latency_regret_ms_max_all", "c_same_expert_latency_regret_ms_max_ge2",
                 "c_same_expert_effective_range_ms_mean_ge2", "c_same_expert_feasible_range_ms_mean_ge2", "c_same_expert_n_effective_mean",
                 "c_same_expert_qnav_absdiff_mean_update", "c_same_expert_qnav_absdiff_max_update", "c_same_expert_qlat_absdiff_mean_update",
                 "c_same_expert_qlat_range_mean_update", "c_same_expert_qnav_absdiff_mean_sampled", "c_same_expert_qlat_absdiff_mean_sampled",
                 "c_joint_q_latency_pearson_sampled", "c_joint_q_latency_spearman_sampled", "c_n_sampled_critic_states"]
D_DIAG_FIELDS = [k for k in []]
for scope in ("ep", "roll"):
    for k in ("conflict_rate_shared", "conflict_rate_mec", "conflict_rate_whole", "base_harm_rate_shared", "base_harm_rate_mec",
              "projection_rate_shared", "projection_rate_mec", "projection_rate_any", "grad_norm_nav_shared", "grad_norm_nav_mec",
              "grad_norm_lat_shared", "grad_norm_lat_mec", "actor_grad_norm_nav", "actor_grad_norm_lat", "correction_rel_shared",
              "correction_rel_mec", "correction_rel_whole", "norm_before_proj_shared", "norm_after_proj_shared", "norm_before_proj_mec",
              "norm_after_proj_mec", "norm_before_proj_whole", "norm_after_proj_whole", "dot_after_nav_shared", "dot_after_nav_mec",
              "adam_cos_nav_whole", "adam_cos_nav_shared", "adam_cos_nav_mec", "adam_cos_nav_power", "adam_cos_nav_bandwidth",
              "clip_fraction", "grad_clip_ratio_mean", "actor_grad_norm_before_clip", "actor_cos_nav_lat", "cos_nav_lat_shared",
              "cos_nav_lat_mec", "dot_nav_lat_whole"):
        D_DIAG_FIELDS.append(f"d_{scope}_{k}")
D_DIAG_FIELDS.append("d_updates_ep")
ALL_FIELDS = CORE_FIELDS + C_DIAG_FIELDS + D_DIAG_FIELDS


def _isnum(x): return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def norm_row(g, r):
    ep = int(r.get("episode", 0))
    L = r.get("success_single_step_latency_ms")
    success = bool(r.get("success"))
    rec = {k: r.get(k) for k in ALL_FIELDS}
    rec["group"] = g; rec["episode"] = ep
    rec["episode_reward"] = float(r.get("actual_episode_reward", r.get("episode_reward", 0.0)))
    rec["total_energy_j"] = r.get("total_energy_j", r.get("energy_j"))
    if rec.get("mean_bandwidth_mhz") is None and r.get("mean_bandwidth_hz") is not None:
        rec["mean_bandwidth_mhz"] = float(r.get("mean_bandwidth_hz")) / 1e6
    if rec.get("remaining_energy_j") is None: rec["remaining_energy_j"] = r.get("remaining_energy_j")
    if rec.get("battery_usage_ratio") is None and _isnum(r.get("energy_j")): rec["battery_usage_ratio"] = float(r["energy_j"]) / 360000.0
    if rec.get("sle_train") is None:
        rec["sle_train"] = float(1.0 - 0.9 * float(L) / 400.0) if (success and _isnum(L)) else 0.0
    if rec.get("action_entropy") is None: rec["action_entropy"] = r.get("action_entropy")
    rec["success"] = success
    return rec


def group_hist(g):
    if g == "h2": return jc.load_history(jc.history_path("h2"))
    return jc.load_history(jc.run_dir(g) / "history.jsonl")


def load_rows(g, up_to=None, with_latency_components=True):
    hist = group_hist(g)
    if up_to is not None: hist = [r for r in hist if int(r.get("episode", 0)) <= int(up_to)]
    norm = [norm_row(g, r) for r in hist]
    norm.sort(key=lambda x: x["episode"])
    # verify contiguous unique episodes
    eps = [int(r["episode"]) for r in norm]
    if eps and eps != list(range(1, len(eps) + 1)):
        raise RuntimeError(f"{g}: non-contiguous or duplicate episodes: n={len(eps)} first={eps[:3]} last={eps[-3:]}")
    # derive per-episode latency components from raw steps log when history lacks them
    if with_latency_components and norm and any(None in (r.get("mean_mec_inference_latency_ms"), r.get("mean_uav_encoding_latency_ms")) for r in norm[: min(5, len(norm))]):
        cache = jc.TRAINING / f"episode_latency_components_{g}.json"
        cached = jc.read_json(cache, {}) or {}
        need_max = int(norm[-1]["episode"])
        if int(cached.get("n", 0) or 0) < need_max:
            sp = jc.run_dir(g) / "steps.jsonl.gz"
            if sp.exists():
                acc = {}
                with jc.TolerantGzipLines(sp) as f:
                    for ln in f:
                        ln = ln.strip()
                        if not ln: continue
                        try: rr = json.loads(ln)
                        except Exception: continue
                        ep = int(rr.get("episode", 0) or 0)
                        if ep <= 0: continue
                        if ep > need_max: break
                        a = acc.setdefault(ep, {"n": 0, "u": 0.0, "m": 0.0, "v": 0.0, "s": 0.0})
                        a["n"] += 1
                        a["u"] += float(rr.get("uplink_latency_ms", rr.get("d_up_ms", 0.0)) or 0.0)
                        a["m"] += float(rr.get("MEC_inference_latency_ms", rr.get("d_inf_ms", 0.0)) or 0.0)
                        a["v"] += float(rr.get("UAV_compute_latency_ms", rr.get("d_uav_total_ms", 0.0)) or 0.0)
                        a["s"] += float(rr.get("service_latency_ms", rr.get("d_coll_ms", 0.0)) or 0.0)
                comp = {str(ep): {"mean_uplink_latency_ms": a["u"] / a["n"], "mean_mec_inference_latency_ms": a["m"] / a["n"],
                                  "mean_uav_encoding_latency_ms": a["v"] / a["n"], "mean_service_latency_ms": a["s"] / a["n"]} for ep, a in acc.items()}
                cached = {"n": need_max, "components": comp, "time": jc.now_bjt()}
                jc.write_json_atomic(cache, cached)
        comp = cached.get("components", {}) or {}
        for r in norm:
            cc = comp.get(str(int(r["episode"])))
            if cc:
                for k, v in cc.items():
                    if r.get(k) is None or r.get(k) == "": r[k] = v
    return norm


def rolling_series(rows, W):
    rew = np.asarray([float(r["episode_reward"]) for r in rows], float)
    succ = np.asarray([1.0 if bool(r["success"]) else 0.0 for r in rows], float)
    lat = np.asarray([float(r["success_single_step_latency_ms"]) if (bool(r["success"]) and _isnum(r["success_single_step_latency_ms"])) else np.nan for r in rows], float)
    out = []
    for i in range(W - 1, len(rows)):
        e = np.arange(i - W + 1, i + 1)
        sr = float(succ[e].mean())
        lv = lat[e][np.isfinite(lat[e])]
        L = float(lv.mean()) if len(lv) else None
        out.append({"episode": int(rows[i]["episode"]), "reward_mean": float(rew[e].mean()), "sr": sr, "sr_pct": sr * 100.0,
                    "success_single_step_latency_ms": L})
    return out


def _mean(vals):
    v = [float(x) for x in vals if _isnum(x)]; return float(np.mean(v)) if v else None
def _max(vals):
    v = [float(x) for x in vals if _isnum(x)]; return float(np.max(v)) if v else None
def _min(vals):
    v = [float(x) for x in vals if _isnum(x)]; return float(np.min(v)) if v else None
def _std(vals):
    v = [float(x) for x in vals if _isnum(x)]; return float(np.std(v)) if v else None


def window_metrics(rows):
    n = len(rows); succ = [r for r in rows if bool(r["success"])]
    sr = len(succ) / n if n else None
    lats = [float(r["success_single_step_latency_ms"]) for r in succ if _isnum(r.get("success_single_step_latency_ms"))]
    L = float(np.mean(lats)) if lats else None
    sle = sr * (1.0 - 0.9 * L / 400.0) if (sr is not None and L is not None) else None
    out = {"n": n, "n_success": len(succ), "avg_reward": _mean([r["episode_reward"] for r in rows]), "sr": sr, "sr_pct": sr * 100.0 if sr is not None else None,
           "success_avg_single_step_latency_ms": L, "sle_train": sle,
           "mean_power_w": _mean([r.get("mean_power_w") for r in rows]), "mean_bandwidth_mhz": _mean([r.get("mean_bandwidth_mhz") for r in rows]),
           "joint_sat95": _mean([r.get("joint_sat95") for r in rows]), "power_sat95": _mean([r.get("power_sat95") for r in rows]),
           "bandwidth_sat95": _mean([r.get("bandwidth_sat95") for r in rows]),
           "mean_energy_j": _mean([r.get("total_energy_j") for r in rows]), "max_energy_j": _max([r.get("total_energy_j") for r in rows]),
           "min_remaining_energy_j": _min([r.get("remaining_energy_j") for r in rows]), "mean_remaining_energy_j": _mean([r.get("remaining_energy_j") for r in rows]),
           "mean_battery_usage_ratio": _mean([r.get("battery_usage_ratio") for r in rows]), "max_battery_usage_ratio": _max([r.get("battery_usage_ratio") for r in rows]),
           "mean_action_entropy": _mean([r.get("action_entropy") for r in rows]), "mean_actor_policy_entropy": _mean([r.get("actor_policy_entropy") for r in rows]),
           "mean_max_node_share": _mean([r.get("max_node_share") for r in rows]), "mean_max_expert_share": _mean([r.get("max_expert_share") for r in rows]),
           "mean_node_entropy_norm": _mean([r.get("node_entropy_norm") for r in rows]), "mean_expert_entropy_norm": _mean([r.get("expert_entropy_norm") for r in rows]),
           "mean_uplink_latency_ms": _mean([r.get("mean_uplink_latency_ms") for r in rows]), "mean_mec_inference_latency_ms": _mean([r.get("mean_mec_inference_latency_ms") for r in rows]),
           "mean_uav_encoding_latency_ms": _mean([r.get("mean_uav_encoding_latency_ms") for r in rows]), "mean_service_latency_ms": _mean([r.get("mean_service_latency_ms") for r in rows]),
           "projection_flag_ratio": _mean([r.get("projection_flag_ratio") for r in rows]), "resource_constraint_active_ratio": _mean([r.get("resource_constraint_active_ratio") for r in rows]),
           "no_feasible_mec_count_sum": int(sum(int(r.get("no_feasible_mec_count") or 0) for r in rows)), "zero_service_tasks": int(sum(1 for r in rows if r.get("zero_service_task"))),
           "reward_decomposition_expected_identity_error_max": _max([r.get("reward_decomposition_expected_identity_error") for r in rows]),
           "reward_decomposition_error_max": _max([r.get("reward_decomposition_error_max") for r in rows]),
           "mean_actor_loss": _mean([r.get("actor_loss") for r in rows]), "mean_critic_loss": _mean([r.get("critic_loss") for r in rows]),
           "mean_loss_nav": _mean([r.get("loss_nav") for r in rows]), "mean_loss_lat": _mean([r.get("loss_lat") for r in rows]),
           "mean_td_error": _mean([r.get("td_error") for r in rows]), "mean_td_error_nav": _mean([r.get("td_error_nav") for r in rows]),
           "mean_td_error_lat": _mean([r.get("td_error_lat") for r in rows]), "mean_td_error_joint": _mean([r.get("td_error_joint") for r in rows]),
           "mean_mean_q": _mean([r.get("mean_q") for r in rows]), "mean_mean_target_q": _mean([r.get("mean_target_q") for r in rows]),
           "mean_q_nav": _mean([r.get("mean_q_nav") for r in rows]), "mean_q_lat": _mean([r.get("mean_q_lat") for r in rows]),
           "mean_actor_grad_norm": _mean([r.get("actor_grad_norm") for r in rows]), "mean_critic_grad_norm": _mean([r.get("critic_grad_norm") for r in rows]),
           "mean_lr_actor": _mean([r.get("lr_actor") for r in rows]), "mean_lr_critic": _mean([r.get("lr_critic") for r in rows]),
           "mean_actual_batch_size": _mean([r.get("actual_batch_size") for r in rows]),
           "mean_episode_time_sec": _mean([r.get("episode_time_sec") for r in rows]), "mean_throughput_ep_per_min": _mean([r.get("throughput_ep_per_min") for r in rows]),
           "nan_inf_numeric_count": int(sum(1 for r in rows for k in ("episode_reward", "loss_q", "loss_pi", "mean_q", "td_error", "actor_grad_norm", "critic_grad_norm") if _isnum(r.get(k)) and abs(float(r.get(k))) > 1e6)),
           "c_num_episodes_with_diag": int(sum(1 for r in rows if r.get("c_n_service_steps") is not None)),
           "c_same_expert_selected_is_min_rate_all": _mean([r.get("c_same_expert_selected_is_min_latency_rate_all") for r in rows]),
           "c_same_expert_selected_is_min_rate_ge2": _mean([r.get("c_same_expert_selected_is_min_latency_rate_ge2") for r in rows]),
           "c_same_expert_latency_regret_ms_mean_all": _mean([r.get("c_same_expert_latency_regret_ms_mean_all") for r in rows]),
           "c_same_expert_latency_regret_ms_mean_ge2": _mean([r.get("c_same_expert_latency_regret_ms_mean_ge2") for r in rows]),
           "c_same_expert_qnav_absdiff_mean_update": _mean([r.get("c_same_expert_qnav_absdiff_mean_update") for r in rows]),
           "c_same_expert_qlat_absdiff_mean_update": _mean([r.get("c_same_expert_qlat_absdiff_mean_update") for r in rows]),
           "c_joint_q_latency_pearson_sampled": _mean([r.get("c_joint_q_latency_pearson_sampled") for r in rows]),
           "c_joint_q_latency_spearman_sampled": _mean([r.get("c_joint_q_latency_spearman_sampled") for r in rows]),
           "d_updates_ep_sum": int(sum(int(r.get("d_updates_ep") or 0) for r in rows)),
           "d_conflict_rate_shared": _mean([r.get("d_ep_conflict_rate_shared") for r in rows]),
           "d_conflict_rate_mec": _mean([r.get("d_ep_conflict_rate_mec") for r in rows]),
           "d_conflict_rate_whole": _mean([r.get("d_ep_conflict_rate_whole") for r in rows]),
           "d_base_harm_rate_shared": _mean([r.get("d_ep_base_harm_rate_shared") for r in rows]),
           "d_base_harm_rate_mec": _mean([r.get("d_ep_base_harm_rate_mec") for r in rows]),
           "d_projection_rate_shared": _mean([r.get("d_ep_projection_rate_shared") for r in rows]),
           "d_projection_rate_mec": _mean([r.get("d_ep_projection_rate_mec") for r in rows]),
           "d_projection_rate_any": _mean([r.get("d_ep_projection_rate_any") for r in rows]),
           "d_correction_rel_shared": _mean([r.get("d_ep_correction_rel_shared") for r in rows]),
           "d_correction_rel_mec": _mean([r.get("d_ep_correction_rel_mec") for r in rows]),
           "d_correction_rel_whole": _mean([r.get("d_ep_correction_rel_whole") for r in rows]),
           "d_grad_norm_nav_shared": _mean([r.get("d_ep_grad_norm_nav_shared") for r in rows]),
           "d_grad_norm_nav_mec": _mean([r.get("d_ep_grad_norm_nav_mec") for r in rows]),
           "d_grad_norm_lat_shared": _mean([r.get("d_ep_grad_norm_lat_shared") for r in rows]),
           "d_grad_norm_lat_mec": _mean([r.get("d_ep_grad_norm_lat_mec") for r in rows]),
           "d_actor_cos_nav_lat": _mean([r.get("d_ep_actor_cos_nav_lat") for r in rows]),
           "d_adam_cos_nav_whole": _mean([r.get("d_ep_adam_cos_nav_whole") for r in rows]),
           "d_clip_fraction": _mean([r.get("d_ep_clip_fraction") for r in rows]),
           }
    return out


def stability_and_convergence(rows, rolling):
    n = len(rows); rew = np.asarray([float(r["episode_reward"]) for r in rows], float)
    m200 = np.asarray([float(r["reward_mean"]) for r in rolling[200]], float)
    m200_ep = np.asarray([int(r["episode"]) for r in rolling[200]], int)
    last1000 = m200[-1000:] if len(m200) >= 2 else m200
    std1000 = float(np.std(last1000)) if len(last1000) else None
    slope = float(np.polyfit(np.arange(len(last1000), dtype=float), last1000, 1)[0]) if len(last1000) >= 2 else None
    # max drawdown on full M200
    peak = np.maximum.accumulate(m200) if len(m200) else np.array([])
    dd = (peak - m200) if len(m200) else np.array([])
    maxdd = float(dd.max()) if len(dd) else None
    maxdd_i = int(np.argmax(dd)) if len(dd) else None
    # best consecutive 500 reward
    best_val = None; best_start = None
    if n >= 500:
        cs = np.concatenate([[0.0], np.cumsum(rew)])
        sums = (cs[500:] - cs[:-500]) / 500.0
        bi = int(np.argmax(sums)); best_val = float(sums[bi]); best_start = int(bi + 1)
    last500 = window_metrics(rows[-500:]) if n >= 1 else {}
    prev500 = window_metrics(rows[-1000:-500]) if n >= 1000 else {}
    auc_raw = float((np.trapezoid if hasattr(np, "trapezoid") else np.trapz)(rew, np.arange(1, n + 1))) if n >= 2 else None
    auc_norm = (auc_raw / n) if auc_raw is not None else None
    # convergence thresholds on M200 rolling
    conv = []
    for thr in (0.70, 0.75, 0.78, 0.79, 0.80):
        first_ep = None; stable_start = None; stable_confirm = None; first_meta = {}; stable_meta = {}
        good = m200 >= thr
        if len(good) and bool(good.any()):
            idx = int(np.argmax(good)); first_ep = int(m200_ep[idx])
            r = rows[first_ep - 1] if first_ep - 1 < len(rows) else {}
            first_meta = {"global_step": r.get("global_step"), "updates": r.get("updates"), "cumulative_elapsed_sec": r.get("cumulative_elapsed_sec")}
            # first run of >=200 consecutive True
            run = 0
            for j, v in enumerate(good):
                if v: run += 1
                else: run = 0
                if run >= 200:
                    stable_start = int(m200_ep[j - 199]); stable_confirm = int(m200_ep[j])
                    rs = rows[stable_start - 1] if stable_start - 1 < len(rows) else {}
                    stable_meta = {"global_step": rs.get("global_step"), "updates": rs.get("updates"), "cumulative_elapsed_sec": rs.get("cumulative_elapsed_sec")}
                    break
        conv.append({"threshold": thr, "first_episode": first_ep, **first_meta,
                     "stable_200_episode_start": stable_start, "stable_200_confirm_episode": stable_confirm, **stable_meta,
                     "reached": first_ep is not None, "stable_200_reached": stable_start is not None})
    last1000_w = window_metrics(rows[-1000:]) if n else {}
    persistent_late = bool(len(last1000) >= 10 and slope is not None and slope < 0 and last500.get("avg_reward") is not None and best_val is not None and (best_val - float(last500["avg_reward"])) > 0.005)
    hard_collapse = bool(last500.get("avg_reward") is not None and (last500["avg_reward"] < 0.3 or (last500.get("sr") is not None and last500["sr"] < 0.1)))
    numeric_div = bool(last500.get("nan_inf_numeric_count", 0) > 0)
    return {"n": n, "M200_std_last1000": std1000, "M200_slope_last1000_per_ep": slope, "M200_max_drawdown_full": maxdd,
            "M200_max_drawdown_at_episode": int(m200_ep[maxdd_i]) if maxdd_i is not None else None,
            "best500_reward": best_val, "best500_start_episode": best_start,
            "best500_minus_last500": (best_val - float(last500["avg_reward"])) if (best_val is not None and last500.get("avg_reward") is not None) else None,
            "last500_minus_prev500_reward": (float(last500["avg_reward"]) - float(prev500["avg_reward"])) if (last500.get("avg_reward") is not None and prev500.get("avg_reward") is not None) else None,
            "auc_reward_raw": auc_raw, "auc_reward_normalized": auc_norm,
            "persistent_late_degradation_flag": persistent_late, "hard_collapse_flag": hard_collapse, "numeric_divergence_flag": numeric_div,
            "convergence_thresholds_M200": conv, "last500": last500, "last1000": last1000_w}


def checkpoint_manifest(g, deep=False):
    rd = jc.run_dir(g); out = []
    files = [rd / f"stage_{ep}.pt" for ep in EPS] + [rd / "last.pt"]
    for p in files:
        rec = {"group": g, "file": p.name, "path": str(p), "exists": p.exists(), "size_bytes": p.stat().st_size if p.exists() else None,
               "sha256": jc.sha256_file(p) if p.exists() else None}
        if deep and p.exists() and g != "h2":
            try:
                import torch
                ck = torch.load(str(p), map_location="cpu", weights_only=False)
                pol = ck.get("policy") or {}; opts = ck.get("optimizers") or {}; rp = ck.get("replay") or {}
                pol_keys = {k: sorted(v.keys())[:8] if isinstance(v, dict) else None for k, v in pol.items()}
                rec.update({"schema": ck.get("schema"), "experiment": ck.get("experiment"), "algorithm": ck.get("algorithm"),
                            "variant": ck.get("variant"), "critic_type": ck.get("critic_type"),
                            "episode": ck.get("episode"), "global_step": ck.get("global_step"), "updates": ck.get("updates"),
                            "policy_keys": sorted(pol.keys()), "optimizer_keys": sorted(opts.keys()),
                            "replay_size": int(rp.get("size", len(rp.get("r", [])))) if isinstance(rp, dict) else None,
                            "has_r_nav": bool(isinstance(rp, dict) and "r_nav" in rp), "has_r_lat": bool(isinstance(rp, dict) and "r_lat" in rp),
                            "has_rng_state": bool(ck.get("rng_state")), "hist_sr_len": len(ck.get("hist_sr") or []),
                            "state_complete": bool({"pi", "pit", "q", "qt"}.issubset(set(pol.keys())) and {"opt_pi", "opt_q"}.issubset(set(opts.keys())) and isinstance(rp, dict) and len(rp.get("r", [])) > 0 and ck.get("rng_state"))})
                del ck
            except Exception as e:
                rec["load_error"] = f"{type(e).__name__}: {e}"; rec["state_complete"] = False
        out.append(rec)
    man = {"time": jc.now_bjt(), "group": g, "run_dir": str(rd), "checkpoints": out,
           "all_12_checkpoints_exist": all(r["exists"] for r in out[:-1]) if g != "h2" else all(r["exists"] for r in out[:-1]),
           "last_exists": bool(out[-1]["exists"]),
           "all_state_complete": (all(bool(r.get("state_complete")) for r in out if r["exists"]) if (deep and g != "h2") else None),
           "note": "Large checkpoints/replay remain server-side; repo records path/size/SHA256 (and full-state metadata at final deep check)."}
    jc.write_json_atomic(jc.TRAINING / f"checkpoint_manifest_{g}.json", man)
    return man


def export_group(g, up_to=None, deep_ckpt=False):
    rows = load_rows(g, up_to=up_to)
    if not rows: raise RuntimeError(f"{g}: no history rows")
    jc.write_csv(jc.TRAINING / f"per_episode_{g}.csv.gz", rows, fieldnames=ALL_FIELDS, gzip_out=True)
    rolls = {}; roll_rows = {}
    for W in (100, 150, 200):
        rr = rolling_series(rows, W); rolls[W] = rr
        jc.write_csv(jc.TRAINING / f"rolling_m{W}_{g}.csv.gz", rr, fieldnames=["episode", "reward_mean", "sr", "sr_pct", "success_single_step_latency_ms"], gzip_out=True)
    # 500-episode windows (12 max) for completed windows
    windows = []
    for w0 in range(1, 6001, 500):
        wr = [r for r in rows if w0 <= int(r["episode"]) <= w0 + 499]
        if len(wr) == 500:
            m = window_metrics(wr); m["window"] = f"{w0}-{w0+499}"; windows.append(m)
    jc.write_json_atomic(jc.TRAINING / f"window_metrics_{g}.json", {"time": jc.now_bjt(), "group": g, "n_windows": len(windows), "windows": windows})
    jc.write_csv(jc.TRAINING / f"window_metrics_{g}.csv", windows)
    sc = stability_and_convergence(rows, rolls)
    jc.write_json_atomic(jc.TRAINING / f"stability_convergence_{g}.json", {"time": jc.now_bjt(), "group": g, **sc})
    jc.write_json_atomic(jc.TRAINING / f"last500_{g}.json", sc["last500"])
    jc.write_json_atomic(jc.TRAINING / f"last1000_{g}.json", sc["last1000"])
    # resource/energy per window + last500/last1000/full
    re_rows = []
    for w in windows:
        re_rows.append({"group": g, "window": w["window"], **{k: w.get(k) for k in ("mean_power_w", "mean_bandwidth_mhz", "joint_sat95", "power_sat95", "bandwidth_sat95", "mean_energy_j", "max_energy_j", "min_remaining_energy_j", "mean_battery_usage_ratio", "max_battery_usage_ratio", "mean_action_entropy", "mean_max_node_share", "mean_max_expert_share", "mean_node_entropy_norm", "mean_expert_entropy_norm", "projection_flag_ratio", "resource_constraint_active_ratio", "mean_uplink_latency_ms", "mean_mec_inference_latency_ms", "mean_uav_encoding_latency_ms", "mean_service_latency_ms", "n")}})
    for name, m in (("last500", sc["last500"]), ("last1000", sc["last1000"]), ("full_available", window_metrics(rows))):
        re_rows.append({"group": g, "window": name, **{k: m.get(k) for k in ("mean_power_w", "mean_bandwidth_mhz", "joint_sat95", "power_sat95", "bandwidth_sat95", "mean_energy_j", "max_energy_j", "min_remaining_energy_j", "mean_battery_usage_ratio", "max_battery_usage_ratio", "mean_action_entropy", "mean_max_node_share", "mean_max_expert_share", "mean_node_entropy_norm", "mean_expert_entropy_norm", "projection_flag_ratio", "resource_constraint_active_ratio", "mean_uplink_latency_ms", "mean_mec_inference_latency_ms", "mean_uav_encoding_latency_ms", "mean_service_latency_ms", "n")}})
    jc.write_csv(jc.TRAINING / f"resource_energy_{g}.csv", re_rows)
    ckman = checkpoint_manifest(g, deep=deep_ckpt)
    # per-group summary JSON for stages
    out = {"time": jc.now_bjt(), "group": g, "n_rows": len(rows), "complete_6000": len(rows) >= 6000,
           "last500": {k: sc["last500"].get(k) for k in ("avg_reward", "sr_pct", "success_avg_single_step_latency_ms", "sle_train", "mean_power_w", "mean_bandwidth_mhz", "joint_sat95", "mean_energy_j")},
           "last1000": {k: sc["last1000"].get(k) for k in ("avg_reward", "sr_pct", "success_avg_single_step_latency_ms", "sle_train")},
           "stability": {k: sc.get(k) for k in ("M200_std_last1000", "M200_slope_last1000_per_ep", "M200_max_drawdown_full", "best500_reward", "best500_start_episode", "best500_minus_last500", "last500_minus_prev500_reward", "auc_reward_raw", "auc_reward_normalized", "persistent_late_degradation_flag", "hard_collapse_flag", "numeric_divergence_flag")},
           "convergence": sc["convergence_thresholds_M200"], "checkpoints": {"all_12_exist": ckman["all_12_checkpoints_exist"], "last_exists": ckman["last_exists"], "all_state_complete": ckman["all_state_complete"], "n_present": sum(1 for r in ckman["checkpoints"] if r["exists"])},
           "train_total_elapsed_sec": float(rows[-1].get("cumulative_elapsed_sec") or 0.0),
           "c_diag_summary": {k: sc["last500"].get(k) for k in ("c_num_episodes_with_diag", "c_same_expert_selected_is_min_rate_all", "c_same_expert_selected_is_min_rate_ge2", "c_same_expert_latency_regret_ms_mean_all", "c_same_expert_latency_regret_ms_mean_ge2", "c_same_expert_qnav_absdiff_mean_update", "c_same_expert_qlat_absdiff_mean_update", "c_joint_q_latency_pearson_sampled", "c_joint_q_latency_spearman_sampled")},
           "d_grad_summary": {k: sc["last500"].get(k) for k in sorted(sc["last500"].keys()) if k.startswith("d_")}}
    jc.write_json_atomic(jc.DATA / f"group_{g}_summary.json", out)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--group", choices=jc.ALL_GROUPS + ["all"], default="all"); ap.add_argument("--up-to", type=int, default=None)
    ap.add_argument("--deep-checkpoints", action="store_true"); args = ap.parse_args()
    jc.ensure_dirs()
    groups = jc.ALL_GROUPS if args.group == "all" else [args.group]
    outs = {}
    for g in groups:
        t0 = time.time(); outs[g] = export_group(g, up_to=args.up_to, deep_ckpt=args.deep_checkpoints); outs[g]["elapsed"] = time.time() - t0
    print(json.dumps({"ok": True, "groups": {g: {"rows": o["n_rows"], "complete": o["complete_6000"], "last500": o["last500"], "ckpt_all12": o["checkpoints"]["all_12_exist"], "elapsed": o["elapsed"]} for g, o in outs.items()}}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
