#!/usr/bin/env python3
"""Per-group export, diagnostics, checkpoint manifest, stage1 report/figure for K12-Joint-DDPG-Hyperparam."""
from __future__ import annotations
import argparse, csv, gzip, json, math, shutil, sys, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import h_common as hc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ALL = hc.ALL_GROUPS


def mval(rows, k):
    v = [float(r[k]) for r in rows if isinstance(r.get(k), (int, float)) and math.isfinite(float(r[k]))]
    return float(np.mean(v)) if v else None


def maxval(rows, k):
    v = [float(r[k]) for r in rows if isinstance(r.get(k), (int, float)) and math.isfinite(float(r[k]))]
    return float(np.max(v)) if v else None


def derive_step_stats(g, rebuild=False):
    out_csv = hc.TRAINING / f"step_episode_stats_{g}.csv.gz"
    if out_csv.exists() and not rebuild:
        with gzip.open(out_csv, "rt", encoding="utf-8") as _gf:
            rows = list(csv.DictReader(_gf))
        for _r in rows:
            _r["episode"] = int(float(_r["episode"]))
            for _k in list(_r.keys()):
                if _k == "episode": continue
                try:
                    _f = float(_r[_k])
                    _r[_k] = int(_f) if _k.endswith("_count") or _k.endswith("_steps") or _k.endswith("_count") else _f
                except Exception: pass
        if len(rows) >= int(hc.group_cfg(g)["episodes"] if g != "h0" else 6000): return rows
    sp = hc.run_dir(g) / "steps.jsonl.gz"
    if not sp.exists(): return []
    acc = defaultdict(lambda: {"step_count": 0, "sum_tx_energy_j": 0.0, "sum_hover_energy_j": 0.0, "sum_service_energy_j": 0.0,
                              "sum_uplink_ms": 0.0, "sum_mec_inf_ms": 0.0, "sum_uav_ms": 0.0, "sum_service_ms": 0.0,
                              "power_oob": 0, "bandwidth_oob": 0, "projection": 0, "resource_constraint": 0, "deadline_violation": 0, "energy_negative_steps": 0})
    with gzip.open(sp, "rt", encoding="utf-8", errors="replace") as f:
        for ln in f:
            ln = ln.strip()
            if not ln: continue
            try: r = json.loads(ln)
            except Exception: continue
            ep = int(r.get("episode", 0) or 0)
            if ep <= 0: continue
            a = acc[ep]; a["step_count"] += 1
            a["sum_tx_energy_j"] += float(r.get("transmission_energy_j", 0.0) or 0.0)
            a["sum_hover_energy_j"] += float(r.get("hovering_energy_j", 0.0) or 0.0)
            a["sum_service_energy_j"] += float(r.get("total_service_energy_j", 0.0) or 0.0)
            a["sum_uplink_ms"] += float(r.get("uplink_latency_ms", 0.0) or 0.0)
            a["sum_mec_inf_ms"] += float(r.get("MEC_inference_latency_ms", 0.0) or 0.0)
            a["sum_uav_ms"] += float(r.get("UAV_compute_latency_ms", 0.0) or 0.0)
            a["sum_service_ms"] += float(r.get("service_latency_ms", 0.0) or 0.0)
            P = float(r.get("selected_power_w", 0.0) or 0.0); B = float(r.get("selected_bandwidth_hz", 0.0) or 0.0)
            if P < 0.05 - 1e-9 or P > 0.2 + 1e-8: a["power_oob"] += 1
            if B < 2e6 - 1.0 or B > 1e7 + 1.0: a["bandwidth_oob"] += 1
            if bool(r.get("projection_flag")): a["projection"] += 1
            if bool(r.get("resource_constraint_active")): a["resource_constraint"] += 1
            if float(r.get("service_latency_ms", 0.0) or 0.0) > 400.0 + 1e-6: a["deadline_violation"] += 1
            if float(r.get("remaining_energy_j", 1.0) or 1.0) < 0: a["energy_negative_steps"] += 1
    rows = []
    for ep in sorted(acc.keys()):
        a = acc[ep]; n = max(a["step_count"], 1)
        rows.append({"episode": ep, "derived_step_count": a["step_count"], "derived_sum_tx_energy_j": a["sum_tx_energy_j"],
                     "derived_sum_hover_energy_j": a["sum_hover_energy_j"], "derived_sum_service_energy_j": a["sum_service_energy_j"],
                     "derived_mean_uplink_latency_ms": a["sum_uplink_ms"] / n, "derived_mean_mec_inference_latency_ms": a["sum_mec_inf_ms"] / n,
                     "derived_mean_uav_encoding_latency_ms": a["sum_uav_ms"] / n, "derived_mean_service_latency_ms": a["sum_service_ms"] / n,
                     "derived_power_oob_count": a["power_oob"], "derived_bandwidth_oob_count": a["bandwidth_oob"],
                     "derived_projection_count": a["projection"], "derived_resource_constraint_steps": a["resource_constraint"],
                     "derived_deadline_violation_count": a["deadline_violation"], "derived_energy_negative_steps": a["energy_negative_steps"]})
    if rows: hc.write_csv(out_csv, rows, gzip_out=True)
    return rows


def mean_of(rows, k):
    v = [float(r[k]) for r in rows if r.get(k) not in (None, "") and isinstance(r.get(k), (int, float, str)) and _isnum(r[k])]
    return float(np.mean(v)) if v else None


def _isnum(x):
    try: return math.isfinite(float(x))
    except Exception: return False


def window_stats(rows, name):
    n = len(rows); succ = [r for r in rows if bool(r.get("success"))]
    rew = [float(r["actual_episode_reward"]) for r in rows]
    sr = float(len(succ) / n) if n else None
    lats = [float(r["success_single_step_latency_ms"]) for r in succ if r.get("success_single_step_latency_ms") not in (None, "") and _isnum(r["success_single_step_latency_ms"])]
    L = float(np.mean(lats)) if lats else None
    sle = (sr * (1.0 - 0.9 * L / 400.0)) if (sr is not None and L is not None) else None
    def mv(k): return mean_of(rows, k)
    return {"window": name, "n": n, "n_success": len(succ), "avg_reward": float(np.mean(rew)) if rew else None, "sr": sr, "sr_pct": (sr * 100.0 if sr is not None else None),
            "success_avg_single_step_latency_ms": L, "sle_train": sle,
            "mean_power_w": mv("mean_power_w"), "mean_bandwidth_mhz": mv("mean_bandwidth_mhz"), "mean_power_p10_w": mv("power_p10_w"), "mean_power_p50_w": mv("power_p50_w"), "mean_power_p90_w": mv("power_p90_w"),
            "mean_bandwidth_p10_mhz": mv("bandwidth_p10_mhz"), "mean_bandwidth_p50_mhz": mv("bandwidth_p50_mhz"),
            "mean_bandwidth_p90_mhz": mv("bandwidth_p90_mhz"),
            "power_sat95": mv("power_sat95"), "bandwidth_sat95": mv("bandwidth_sat95"), "joint_sat95": mv("joint_sat95"),
            "mean_energy_j": mv("total_energy_j"), "max_energy_j": maxval(rows, "total_energy_j"), "mean_remaining_energy_j": mv("remaining_energy_j"),
            "mean_tx_energy_j": mv("sum_tx_energy_j"), "mean_tx_energy_stepmean_j": mv("mean_transmission_energy_j_stepmean"),
            "mean_hover_energy_j": mv("mean_hovering_energy_j_stepmean"), "mean_service_energy_stepmean_j": mv("mean_total_service_energy_j_stepmean"),
            "mean_critic_loss": mv("critic_loss"), "mean_actor_loss": mv("actor_loss"), "mean_td_error": mv("td_error_abs_mean"), "mean_td_error_signed": mv("td_error_signed_mean"),
            "mean_mean_q": mv("mean_q"), "mean_mean_target_q": mv("mean_target_q"), "mean_actor_grad_norm": mv("actor_grad_norm"), "mean_critic_grad_norm": mv("critic_grad_norm"),
            "mean_max_node_share": mv("max_node_share"), "mean_node_entropy_norm": mv("node_entropy_norm"),
            "mean_projection_flag_ratio": mv("projection_flag_ratio"), "mean_resource_constraint_active_ratio": mv("resource_constraint_active_ratio"),
            "mean_lr_actor": mv("lr_actor"), "mean_lr_critic": mv("lr_critic"), "mean_actual_batch_size": mv("actual_batch_size"),
            "mean_episode_time_sec": mv("episode_time_sec"), "mean_throughput_ep_per_min": mv("throughput_ep_per_min"),
            "derived_power_oob_count": sum(int(r.get("step_power_oob_count", 0) or 0) for r in rows), "derived_bandwidth_oob_count": sum(int(r.get("step_bandwidth_oob_count", 0) or 0) for r in rows),
            "derived_deadline_violation_count": sum(int(r.get("step_deadline_violation_count", 0) or 0) for r in rows),
            "derived_projection_steps": sum(int(r.get("step_projection_count", 0) or 0) for r in rows),
            "derived_resource_constraint_steps": sum(int(r.get("step_resource_constraint_count", 0) or 0) for r in rows),
            "derived_energy_negative_steps": sum(int(r.get("step_energy_negative_steps", 0) or 0) for r in rows)}


def rolling_series(rows, W):
    out = []; n = len(rows)
    for i in range(W - 1, n):
        win = rows[i - W + 1:i + 1]
        rw = [float(x["actual_episode_reward"]) for x in win]
        sr = float(np.mean([1.0 if x["success"] else 0.0 for x in win]))
        ls = [float(x["success_single_step_latency_ms"]) for x in win if x["success"] and x.get("success_single_step_latency_ms") not in (None, "") and _isnum(x["success_single_step_latency_ms"])]
        L = float(np.mean(ls)) if ls else None
        out.append({"episode": int(win[-1]["episode"]), "reward_mean": float(np.mean(rw)), "sr": sr, "sr_pct": sr * 100.0, "success_single_step_latency_ms": L})
    return out


def normalize_rows(g, hist, step_rows):
    step_by_ep = {int(r["episode"]): r for r in step_rows}
    out = []
    for r in hist:
        ep = int(r.get("episode", 0)); st = step_by_ep.get(ep, {})
        def gv(k, default=None):
            v = r.get(k, default)
            return v
        def num(k):
            v = r.get(k)
            return float(v) if isinstance(v, (int, float)) and math.isfinite(float(v)) else ""
        def gpu_val(k):
            v = r.get(k)
            if isinstance(v, (int, float)) and math.isfinite(float(v)) and float(v) > 0: return float(v)
            return ""
        tx_sum = st.get("derived_sum_tx_energy_j", "")
        rec = {
            "group": g, "Group": hc.LABELS[g], "episode": ep, "task_id": r.get("task_id"), "map": r.get("map"),
            "actual_episode_reward": num("actual_episode_reward") if num("actual_episode_reward") != "" else num("episode_reward"),
            "episode_reward": num("episode_reward"), "success": bool(r.get("success")), "termination_reason": r.get("termination_reason"),
            "sle_train": ((1.0 - 0.9 * float(r["success_single_step_latency_ms"]) / 400.0) if (r.get("success") and r.get("success_single_step_latency_ms") is not None and _isnum(r.get("success_single_step_latency_ms"))) else (0.0 if not r.get("success") else "")),
            "navigation_steps": r.get("navigation_steps"), "valid_mec_service_count": r.get("valid_mec_service_count"),
            "success_single_step_latency_ms": r.get("success_single_step_latency_ms") if r.get("success_single_step_latency_ms") is not None else "",
            "success_cumulative_latency_ms": r.get("success_cumulative_e2e_ms") if r.get("success_cumulative_e2e_ms") is not None else "",
            "avg_single_step_latency_ms": r.get("avg_single_step_latency_ms"), "cumulative_e2e_ms": r.get("cumulative_e2e_ms"),
            "mean_uplink_latency_ms": st.get("derived_mean_uplink_latency_ms", num("mean_uplink_latency_ms")),
            "mean_mec_inference_latency_ms": st.get("derived_mean_mec_inference_latency_ms", ""),
            "mean_uav_encoding_latency_ms": st.get("derived_mean_uav_encoding_latency_ms", ""),
            "mean_service_latency_ms": st.get("derived_mean_service_latency_ms", ""),
            "mean_power_w": num("mean_power_w"), "mean_bandwidth_mhz": (float(r["mean_bandwidth_hz"]) / 1e6 if isinstance(r.get("mean_bandwidth_hz"), (int, float)) else ""),
            "mean_bandwidth_hz": num("mean_bandwidth_hz"),
            "total_energy_j": num("energy_j"), "mean_energy_j": num("energy_j"), "mean_transmission_energy_j_stepmean": num("mean_transmission_energy_j"),
            "mean_tx_energy_j": num("mean_transmission_energy_j"),
            "sum_tx_energy_j": tx_sum, "mean_hovering_energy_j_stepmean": num("mean_hovering_energy_j"), "sum_hover_energy_j": st.get("derived_sum_hover_energy_j", ""),
            "mean_total_service_energy_j_stepmean": num("mean_total_service_energy_j"), "sum_service_energy_j": st.get("derived_sum_service_energy_j", ""),
            "remaining_energy_j": num("remaining_energy_j"), "battery_usage_ratio": (float(r["energy_j"]) / 360000.0 if isinstance(r.get("energy_j"), (int, float)) else ""),
            "actor_loss": num("loss_pi"), "critic_loss": num("loss_q"), "loss_pi": num("loss_pi"), "loss_q": num("loss_q"),
            "mean_q": num("mean_q"), "mean_target_q": num("mean_target_q"),
            "td_error": num("td_error") if r.get("td_error") is not None else (num("td_error_abs_mean") if r.get("td_error_abs_mean") is not None else ""),
            "td_error_abs_mean": num("td_error_abs_mean") if r.get("td_error_abs_mean") is not None else (num("td_error") if r.get("td_error") is not None else ""),
            "td_error_signed_mean": num("td_error_signed_mean") if r.get("td_error_signed_mean") is not None else "",
            "actor_grad_norm": num("grad_pi") if r.get("grad_pi") is not None else num("actor_grad_norm"),
            "critic_grad_norm": num("grad_q") if r.get("grad_q") is not None else num("critic_grad_norm"),
            "grad_pi": num("grad_pi") if r.get("grad_pi") is not None else num("actor_grad_norm"), "grad_q": num("grad_q") if r.get("grad_q") is not None else num("critic_grad_norm"),
            "replay_size": num("replay_size"), "updates": num("updates"), "update_count": num("update_count") if r.get("update_count") is not None else num("updates"),
            "global_step": num("global_step"),
            "lr_actor": num("lr_actor"), "lr_critic": num("lr_critic"), "lr": num("lr") if r.get("lr") is not None else num("lr_actor"),
            "actual_batch_size": num("actual_batch_size") if r.get("actual_batch_size") is not None else (num("batch_size_actual") if r.get("batch_size_actual") is not None else ""),
            "batch_size_config": int((hc.CONFIG["h0_reference"] if g == "h0" else hc.group_cfg(g)).get("batch_size", 0)),
            "fixed_lr_config": float((hc.CONFIG["h0_reference"] if g == "h0" else hc.group_cfg(g)).get("fixed_lr", 0.0)),
            "gpu_memory_allocated_mb": gpu_val("gpu_memory_allocated_mb"), "gpu_memory_reserved_mb": gpu_val("gpu_memory_reserved_mb"), "gpu_max_memory_allocated_mb": gpu_val("gpu_max_memory_allocated_mb"),
            "episode_time_sec": num("episode_time_sec"), "cumulative_elapsed_sec": num("cumulative_elapsed_sec"), "throughput_ep_per_min": num("throughput_ep_per_min"),
            "mec_selection_counts": json.dumps(r.get("mec_selection_counts"), ensure_ascii=False), "expert_selection_counts": json.dumps(r.get("expert_selection_counts"), ensure_ascii=False),
            "max_node_share": num("max_node_share"), "node_entropy_norm": num("node_entropy_norm"), "mec_entropy_raw": num("mec_node_selection_entropy_raw"),
            "max_expert_share": num("max_expert_share"), "expert_entropy_norm": num("expert_entropy_norm"), "action_entropy": num("action_entropy"),
            "power_sat90": num("power_sat90"), "power_sat95": num("power_sat95"), "power_sat99": num("power_sat99"),
            "bandwidth_sat90": num("bandwidth_sat90"), "bandwidth_sat95": num("bandwidth_sat95"), "bandwidth_sat99": num("bandwidth_sat99"),
            "joint_sat90": num("joint_sat90"), "joint_sat95": num("joint_sat95"), "joint_sat99": num("joint_sat99"),
            "power_p10_w": num("power_p10_w"), "power_p50_w": num("power_p50_w"), "power_p90_w": num("power_p90_w"), "power_p95_w": num("power_p95_w"),
            "bandwidth_p10_mhz": (float(r["bandwidth_p10_hz"]) / 1e6 if isinstance(r.get("bandwidth_p10_hz"), (int, float)) else ""),
            "bandwidth_p50_mhz": (float(r["bandwidth_p50_hz"]) / 1e6 if isinstance(r.get("bandwidth_p50_hz"), (int, float)) else ""),
            "bandwidth_p90_mhz": (float(r["bandwidth_p90_hz"]) / 1e6 if isinstance(r.get("bandwidth_p90_hz"), (int, float)) else ""),
            "bandwidth_p95_mhz": (float(r["bandwidth_p95_hz"]) / 1e6 if isinstance(r.get("bandwidth_p95_hz"), (int, float)) else ""),
            "std_power_w": num("std_power_w"), "std_bandwidth_mhz": (float(r["std_bandwidth_hz"]) / 1e6 if isinstance(r.get("std_bandwidth_hz"), (int, float)) else ""),
            "min_power_w": num("min_power_w"), "max_power_w": num("max_power_w"), "min_bandwidth_mhz": (float(r["min_bandwidth_hz"]) / 1e6 if isinstance(r.get("min_bandwidth_hz"), (int, float)) else ""),
            "max_bandwidth_mhz": (float(r["max_bandwidth_hz"]) / 1e6 if isinstance(r.get("max_bandwidth_hz"), (int, float)) else ""),
            "projection_flag_ratio": num("projection_flag_ratio"), "resource_constraint_active_ratio": num("resource_constraint_active_ratio"),
            "step_power_oob_count": st.get("derived_power_oob_count", ""), "step_bandwidth_oob_count": st.get("derived_bandwidth_oob_count", ""),
            "step_deadline_violation_count": st.get("derived_deadline_violation_count", ""),
            "step_projection_count": st.get("derived_projection_count", ""), "step_resource_constraint_count": st.get("derived_resource_constraint_steps", ""),
            "step_energy_negative_steps": st.get("derived_energy_negative_steps", ""),
        }
        out.append(rec)
    return out


def checkpoint_manifest(g):
    rd = hc.run_dir(g); out = []
    files = [rd / f"stage_{ep}.pt" for ep in hc.EPS] + [rd / "last.pt"]
    for p in files:
        rec = {"group": g, "file": p.name, "path": str(p), "exists": p.exists(), "size_bytes": p.stat().st_size if p.exists() else None, "sha256": hc.sha256_file(p) if p.exists() else None}
        if p.exists():
            try:
                ck = torch.load(str(p), map_location="cpu", weights_only=False)
                pol = set((ck.get("policy") or {}).keys()); opt = set((ck.get("optimizers") or {}).keys()); rp = ck.get("replay") or {}
                rec.update({"episode": int(ck.get("episode", -1)), "global_step": int(ck.get("global_step", -1)), "updates": int(ck.get("updates", -1)),
                            "task_id": ck.get("task_id"), "task_name": ck.get("task_name"), "experiment": ck.get("experiment"), "variant": ck.get("variant"),
                            "batch_size": ck.get("batch_size"), "fixed_lr": ck.get("fixed_lr"),
                            "policy_keys": sorted(pol), "optimizer_keys": sorted(opt), "counters": ck.get("counters"), "replay_size": int(rp.get("size", -1)),
                            "replay_ptr": int(rp.get("ptr", -1)), "has_replay_rng": "rng" in rp, "has_rng_state": bool(ck.get("rng_state")),
                            "hist_sr_len": len(ck.get("hist_sr") or []), "state_complete": bool({"pi", "pit", "q", "qt"}.issubset(pol) and {"opt_pi", "opt_q"}.issubset(opt) and rp.get("size", 0) > 0 and ck.get("rng_state"))})
                del ck
            except Exception as e:
                rec["load_error"] = f"{type(e).__name__}: {e}"; rec["state_complete"] = False
        out.append(rec)
    man = {"time": hc.now_bjt(), "group": g, "label": hc.LABELS[g], "run_dir": str(rd), "checkpoints": out,
           "all_12_checkpoints_exist": all(r["exists"] for r in out[:-1]), "all_state_complete": all(r.get("state_complete") for r in out if r["exists"]),
           "note": "Large checkpoints/replay buffers stay server-side; repo records path/size/SHA256/full-state fields only."}
    hc.write_json_atomic(hc.TRAINING / f"checkpoint_manifest_{g}.json", man)
    return man


def export_group(g):
    dc_hist = hc.load_history(hc.history_path(g)); expected = 6000
    if len(dc_hist) < expected:
        return {"ok": False, "group": g, "error": f"history incomplete {len(dc_hist)}/{expected}"}
    if len(dc_hist) > expected: dc_hist = dc_hist[:expected]
    step_rows = derive_step_stats(g)
    norm = normalize_rows(g, dc_hist, step_rows)
    cols = list(norm[0].keys())
    hc.write_csv(hc.TRAINING / f"per_episode_{g}.csv.gz", norm, fieldnames=cols, gzip_out=True)
    rolls = {}
    for W in (100, 150, 200):
        rr = rolling_series(norm, W)
        hc.write_csv(hc.TRAINING / f"rolling_m{W}_{g}.csv.gz", rr, fieldnames=["episode", "reward_mean", "sr", "sr_pct", "success_single_step_latency_ms"], gzip_out=True)
        rolls[W] = rr
    # 12 windows and last500/last1000/full
    win_rows = []; windows = []
    for k in range(12):
        a = k * 500; b = a + 500; windows.append((a + 1, b, norm[a:b]))
    for a, b, sub in windows:
        w = window_stats(sub, f"{a}-{b}"); w["group"] = g; w["Group"] = hc.LABELS[g]; win_rows.append(w)
    hc.write_csv(hc.TRAINING / f"window_metrics_{g}.csv", win_rows, fieldnames=["group", "Group"] + [k for k in win_rows[0].keys() if k not in ("group", "Group")])
    hc.write_json_atomic(hc.TRAINING / f"window_metrics_{g}.json", {"time": hc.now_bjt(), "group": g, "windows": win_rows})
    last500 = window_stats(norm[-500:], "5501-6000"); last1000 = window_stats(norm[-1000:], "5001-6000"); full = window_stats(norm, "1-6000")
    # stability
    m200 = rolls[200]; r200 = np.asarray([x["reward_mean"] for x in m200]); ep200 = np.asarray([x["episode"] for x in m200])
    mask_last1000 = ep200 >= 5001; r_last1000 = r200[mask_last1000]
    slope = float(np.polyfit(ep200[mask_last1000].astype(float), r_last1000, 1)[0]) if len(r_last1000) > 2 else None
    std_last1000 = float(np.std(r_last1000, ddof=1)) if len(r_last1000) > 1 else None
    # max drawdown of M200 full
    peak = -1e9; maxdd = 0.0; peak_ep = None; dd_ep = None
    for e, v in zip(ep200.tolist(), r200.tolist()):
        if v > peak: peak = v; peak_ep = e
        dd = peak - v
        if dd > maxdd: maxdd = dd; dd_ep = e
    # best consecutive 500 window mean
    best_win = None; best_start = None
    rew = np.asarray([float(x["actual_episode_reward"]) for x in norm])
    cs = np.concatenate([[0.0], np.cumsum(rew)])
    for s in range(0, 6000 - 500 + 1):
        v = (cs[s + 500] - cs[s]) / 500.0
        if best_win is None or v > best_win: best_win = float(v); best_start = s + 1
    auc_raw = float((np.trapezoid if hasattr(np, 'trapezoid') else np.trapz)(rew, np.arange(1, 6001))); auc_norm = auc_raw / 6000.0
    last500_r = last500["avg_reward"]; prev500 = window_stats(norm[-1000:-500], "5001-5500")["avg_reward"]
    hard_collapse = bool((best_win is not None and last500_r is not None and (best_win - last500_r) > 0.05) or (slope is not None and slope < -0.0005))
    persistent = bool((last500_r is not None and best_win is not None and last500_r < best_win - 0.01) or (slope is not None and slope < -0.00005))
    # numeric sanity
    num_fields = ["actual_episode_reward", "actor_loss", "critic_loss", "mean_q", "mean_target_q", "td_error_abs_mean", "actor_grad_norm", "critic_grad_norm"]
    nonfinite = {}; over = {}
    for f in num_fields:
        vals = [float(r[f]) for r in norm if r.get(f) not in (None, "") and _isnum(r[f])]
        nonfinite[f] = sum(1 for x in vals if not math.isfinite(x)); over[f] = sum(1 for x in vals if abs(x) > 1e6)
    nan_inf_total = int(sum(nonfinite.values())); numeric_diverged = bool(nan_inf_total > 0)
    # convergence thresholds on M200
    eps200 = [x["episode"] for x in m200]; vals200 = [x["reward_mean"] for x in m200]
    thr_rows = []
    for thr in (0.70, 0.75, 0.78, 0.79, 0.80):
        first_ep = next((e for e, v in zip(eps200, vals200) if v >= thr), None)
        stable_start = None; stable_confirm = None
        run_start_i = None
        for i, v in enumerate(vals200):
            if v >= thr:
                if run_start_i is None: run_start_i = i
                if i - run_start_i + 1 >= 200:
                    stable_start = eps200[run_start_i]; stable_confirm = eps200[i]; break
            else:
                run_start_i = None
        def at_ep(e):
            if e is None: return None
            row = next((x for x in norm if int(x["episode"]) == int(e)), None)
            if not row: return None
            return {"global_step": int(row.get("global_step") or 0), "updates": int(row.get("updates") or 0), "cumulative_elapsed_sec": float(row.get("cumulative_elapsed_sec") or 0.0)}
        thr_rows.append({"threshold": thr, "first_episode": first_ep, "first_interactions_global_step": at_ep(first_ep),
                         "first_updates": at_ep(first_ep), "first_elapsed_sec": at_ep(first_ep),
                         "stable_200_episode_start": stable_start, "stable_200_confirm_episode": stable_confirm,
                         "stable_interactions_global_step": at_ep(stable_start), "stable_updates": at_ep(stable_start), "stable_elapsed_sec": at_ep(stable_start)})
    last500_stats = {**last500, "M200_std_last1000": std_last1000, "M200_slope_last1000_per_ep": slope, "M200_max_drawdown_full": maxdd, "M200_max_drawdown_at_episode": dd_ep,
                     "best500_reward": best_win, "best500_start_episode": best_start, "best500_minus_last500": (best_win - last500_r if best_win is not None and last500_r is not None else None),
                     "last500_minus_prev500_reward": (last500_r - prev500 if last500_r is not None and prev500 is not None else None),
                     "persistent_late_degradation_flag": persistent, "hard_collapse_flag": hard_collapse, "auc_reward_raw": auc_raw, "auc_reward_normalized": auc_norm,
                     "nan_inf_numeric_count": nan_inf_total, "numeric_divergence_flag": numeric_diverged, "nonfinite_by_field": nonfinite, "over_1e6_by_field": over,
                     "late_power_std_last500_w": float(np.std([float(x["mean_power_w"]) for x in norm[-500:] if x.get("mean_power_w") not in (None, "")], ddof=1)) if last500 else None,
                     "late_bandwidth_std_last500_mhz": float(np.std([float(x["mean_bandwidth_mhz"]) for x in norm[-500:] if x.get("mean_bandwidth_mhz") not in (None, "")], ddof=1)) if last500 else None,
                     "late_power_mean_last500_w": last500.get("mean_power_w"), "late_bandwidth_mean_last500_mhz": last500.get("mean_bandwidth_mhz")}
    # GPU memory from sampler
    gp_samples = defaultdict(list)
    sp = hc.OPS / "gpu_mem_samples.jsonl"
    if sp.exists():
        with open(sp, encoding="utf-8") as f:
            for ln in f:
                try: r = json.loads(ln)
                except Exception: continue
                if r.get("group") == g and r.get("used_memory_mib") is not None: gp_samples[g].append(float(r["used_memory_mib"]))
    gpu_hist = [float(r["gpu_memory_allocated_mb"]) for r in norm if r.get("gpu_memory_allocated_mb") not in (None, "")]
    gpu_peak_hist = [float(r["gpu_max_memory_allocated_mb"]) for r in norm if r.get("gpu_max_memory_allocated_mb") not in (None, "")]
    gpu_summary = {"group": g, "history_gpu_allocated_available_rows": len(gpu_hist),
                   "history_gpu_mean_mb": (float(np.mean(gpu_hist)) if gpu_hist else None), "history_gpu_peak_mb": (float(np.max(gpu_peak_hist)) if gpu_peak_hist else None),
                   "sampler_samples": len(gp_samples[g]), "sampler_mean_mb": (float(np.mean(gp_samples[g])) if gp_samples[g] else None),
                   "sampler_max_mb": (float(np.max(gp_samples[g])) if gp_samples[g] else None),
                   "note": ("H0 historical GPU memory not recorded (unavailable) unless sampler/data exists" if g == "h0" else
                            "H1/H2 history field queried default cuda:0 due read-only diagnostic bug and stored 0; real process GPU memory recorded by independent nvidia-smi sampler (started 10:39); H3 history uses corrected device-specific query" if g in ("h1", "h2") else
                            "H3 history uses corrected device-specific torch.cuda query; sampler also recorded")}
    diag = {"time": hc.now_bjt(), "group": g, "label": hc.LABELS[g],
            "last500": last500_stats, "last1000": last1000, "full_6000": full,
            "convergence_thresholds_M200": thr_rows,
            "per1000_elapsed_sec": {f"{k*1000+1}-{(k+1)*1000}": float(norm[(k+1)*1000-1].get("cumulative_elapsed_sec", 0) or 0) - (0.0 if k == 0 else float(norm[k*1000-1].get("cumulative_elapsed_sec", 0) or 0)) for k in range(6)},
            "total_training_elapsed_sec": float(norm[-1].get("cumulative_elapsed_sec") or 0.0),
            "gpu_memory": gpu_summary,
            "unavailable_fields_note": ("H0 original history does not record actual_batch_size, td_error/td_error_abs_mean/signed, GPU memory; these are marked unavailable/blank rather than fabricated." if g == "h0" else "H1/H2 history GPU memory fields are 0 due query-default-device bug; use sampler summary; H3 uses corrected device query.")}
    hc.write_json_atomic(hc.TRAINING / f"diagnostics_{g}.json", diag)
    hc.write_json_atomic(hc.TRAINING / f"last500_{g}.json", last500_stats)
    hc.write_json_atomic(hc.TRAINING / f"last1000_{g}.json", last1000)
    # resource/energy csv per windows+last500/last1000/full
    re_rows = [{"group": g, "Group": hc.LABELS[g], **w} for w in win_rows] + [{"group": g, "Group": hc.LABELS[g], **last500}, {"group": g, "Group": hc.LABELS[g], **last1000}, {"group": g, "Group": hc.LABELS[g], **full}]
    hc.write_csv(hc.TRAINING / f"resource_energy_{g}.csv", re_rows)
    # checkpoint manifest
    ckman = checkpoint_manifest(g)
    outj = {"ok": True, "group": g, "rows": len(norm), "last500": {k: last500.get(k) for k in ("avg_reward", "sr_pct", "success_avg_single_step_latency_ms", "sle_train", "mean_power_w", "mean_bandwidth_mhz", "joint_sat95")},
            "stability": {"best500_reward": best_win, "best500_minus_last500": last500_stats["best500_minus_last500"], "M200_std_last1000": std_last1000, "M200_slope_last1000": slope,
                          "M200_max_drawdown_full": maxdd, "auc_raw": auc_raw, "auc_norm": auc_norm, "persistent_late_degradation_flag": persistent, "hard_collapse_flag": hard_collapse, "numeric_divergence_flag": numeric_diverged},
            "convergence": thr_rows, "checkpoints": {"all_12_exist": ckman["all_12_checkpoints_exist"], "all_state_complete": ckman["all_state_complete"]}, "gpu_memory": gpu_summary}
    hc.write_json_atomic(hc.DATA / f"group_{g}_summary.json", outj)
    return outj


def stage1_fig_and_report(g, res, h0_res=None):
    # plot M100/M150/M200 reward H0 vs g
    plots_map = {}
    for a in ("h0", g):
        if a == g and g == "h0": pass
        for W in (100, 150, 200):
            p = hc.TRAINING / f"rolling_m{W}_{a}.csv.gz"
            if p.exists():
                with gzip.open(p, "rt", encoding="utf-8") as _gf:
                    plots_map[(a, W)] = list(csv.DictReader(_gf))
    rows_csv = []
    for a in (["h0"] if g != "h0" else []) + [g]:
        for W in (100, 150, 200):
            for r in plots_map.get((a, W), []):
                rows_csv.append({"group": a, "Group": hc.LABELS[a], "window": f"M{W}", "episode": r["episode"], "reward_mean": r["reward_mean"], "sr": r["sr"], "success_single_step_latency_ms": r["success_single_step_latency_ms"]})
    hc.SRC.mkdir(parents=True, exist_ok=True); hc.PLOTS.mkdir(parents=True, exist_ok=True)
    csvp = hc.SRC / f"stage1_{g}_vs_h0_source.csv"
    hc.write_csv(csvp, rows_csv)
    plt.rcParams.update({"font.sans-serif": ["Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Zen Hei", "DejaVu Sans"], "font.family": "sans-serif",
                         "axes.unicode_minus": False, "axes.grid": True, "grid.color": "#dddddd", "grid.linewidth": 0.7, "font.size": 10,
                         "savefig.bbox": "tight", "figure.facecolor": "white"})
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.8))
    for ci, W in enumerate((100, 150, 200)):
        ax = axes[ci]
        for a in (["h0"] if g != "h0" else []) + [g]:
            rr = plots_map.get((a, W), [])
            xs = [int(r["episode"]) for r in rr]; ys = [float(r["reward_mean"]) for r in rr]
            if xs: ax.plot(xs, ys, color=hc.COLORS[a], linewidth=2.2, linestyle="-", label=hc.LABELS[a])
        ax.set_title(f"({chr(97 + ci)}) Reward M{W}"); ax.set_xlabel("Episode"); ax.set_ylabel("Reward"); ax.set_xlim(0, 6000); ax.set_ylim(0.5, 0.9)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        ax.legend(frameon=False)
    fig.suptitle(f"Stage1 {hc.LABELS[g]} vs H0 (M100/M150/M200 Reward, 0.5–0.9)")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    png = hc.PLOTS / f"stage1_{g}_vs_h0.png"; pdf = hc.PLOTS / f"stage1_{g}_vs_h0.pdf"
    fig.savefig(png, dpi=300, facecolor="white"); fig.savefig(pdf, facecolor="white"); plt.close(fig)
    srcpy = hc.SRC / f"stage1_{g}_vs_h0_source.py"; shutil.copyfile(__file__, srcpy)
    hc.write_json_atomic(hc.PLOTS / f"figures_manifest_stage1_{g}.json", {"time": hc.now_bjt(), "experiment": hc.EXP, "group": g,
        "figures": [{"figure": f"Stage1_{g}_vs_H0", "stem": f"stage1_{g}_vs_h0", "png": str(png), "pdf": str(pdf), "source_csv": [str(csvp)], "source_script": str(srcpy), "dpi": 300}]})
    if h0_res is None:
        p = hc.DATA / "group_h0_summary.json"; h0_res = hc.read_json(p, {}) or {}
    diag = hc.read_json(hc.TRAINING / f"diagnostics_{g}.json", {}) or {}
    l5 = diag.get("last500", {}) if diag else res["last500"]; h0l = h0_res.get("last500", {}) if h0_res else {}
    L = [f"# K12-Joint-DDPG-Hyperparam Stage1 独立报告 — {hc.LABELS[g]}", "", f"- 生成时间：{hc.now_bjt()}（北京时间）",
         f"- 运行状态：{hc.LABELS[g]} 已完成 6000/6000 Episode；本次仅训练，不进行 Dev-300 C1 与 Val-Seen 闭环。", "",
         "## 配置", "", f"- group={g}；task_name=`{hc.group_cfg(g)['task_name']}`；batch_size={hc.group_cfg(g)['batch_size']}；fixed_lr={hc.group_cfg(g)['fixed_lr']}；hidden_dims={hc.group_cfg(g)['hidden_dims']}；seed={hc.group_cfg(g)['seed']}；warmup={hc.group_cfg(g)['warmup']}；update_every={hc.group_cfg(g)['update_every']}；replay_cap={hc.group_cfg(g)['replay_cap']}；tau={hc.group_cfg(g)['tau']}；gamma={hc.group_cfg(g)['gamma']}；epsilon={hc.group_cfg(g)['epsilon_start']}->{hc.group_cfg(g)['epsilon_end']} over {hc.group_cfg(g)['epsilon_schedule_episodes']}；grad_clip={hc.group_cfg(g)['grad_clip_norm']}。",
         "- H0复用 K12-Joint-C-DDPG-2x256（batch64, LR5e-5），未重新训练。", "",
         "## 末500轮核心指标（Ep5501-6000 原始 Episode Reward 算术平均）", "",
         "| 指标 | " + hc.LABELS[g] + " | H0 | 差值(g−H0) |", "|---|---:|---:|---:|"]
    def ff(v, n=6): return "—" if v is None else f"{float(v):.{n}f}"
    L.append(f"| Average Reward | {ff(l5.get('avg_reward'))} | {ff(h0l.get('avg_reward'))} | {ff((l5.get('avg_reward') - h0l.get('avg_reward')) if l5.get('avg_reward') is not None and h0l.get('avg_reward') is not None else None)} |")
    L.append(f"| SR% | {ff(l5.get('sr_pct'), 4)} | {ff(h0l.get('sr_pct'), 4)} | {ff((l5.get('sr_pct') - h0l.get('sr_pct')) if l5.get('sr_pct') is not None and h0l.get('sr_pct') is not None else None, 4)}pp |")
    L.append(f"| 成功单步时延(ms) | {ff(l5.get('success_avg_single_step_latency_ms'), 4)} | {ff(h0l.get('success_avg_single_step_latency_ms'), 4)} | {ff((l5.get('success_avg_single_step_latency_ms') - h0l.get('success_avg_single_step_latency_ms')) if l5.get('success_avg_single_step_latency_ms') is not None and h0l.get('success_avg_single_step_latency_ms') is not None else None, 4)} |")
    L.append(f"| SLE_train | {ff(l5.get('sle_train'), 6)} | {ff(h0l.get('sle_train'), 6)} | {ff((l5.get('sle_train') - h0l.get('sle_train')) if l5.get('sle_train') is not None and h0l.get('sle_train') is not None else None, 6)} |")
    L.append(f"| Mean Power (W) | {ff(l5.get('mean_power_w'), 6)} | {ff(h0l.get('mean_power_w'), 6)} | — |")
    L.append(f"| Mean Bandwidth (MHz) | {ff(l5.get('mean_bandwidth_mhz'), 6)} | {ff(h0l.get('mean_bandwidth_mhz'), 6)} | — |")
    L.append(f"| JointSat95 | {ff(l5.get('joint_sat95'), 6)} | {ff(h0l.get('joint_sat95'), 6)} | — |")
    st = res["stability"]
    L += ["", "## 稳定性和收敛效率", "",
          f"- 最优连续500轮 Reward={ff(st.get('best500_reward'), 6)}，best500−last500={ff(st.get('best500_minus_last500'), 6)}；last500−prev500={ff(l5.get('last500_minus_prev500_reward'), 6)}",
          f"- 最后1000轮 M200 std={ff(l5.get('M200_std_last1000'), 6)}；M200斜率={ff(l5.get('M200_slope_last1000_per_ep'), 8)}/ep；全程M200最大回撤={ff(l5.get('M200_max_drawdown_full'), 6)}；AUC raw={ff(l5.get('auc_reward_raw'), 4)}，归一化AUC={ff(l5.get('auc_reward_normalized'), 6)}",
          f"- 数值发散/NaN/Inf={st.get('numeric_divergence_flag')}；硬坍塌={st.get('hard_collapse_flag')}；后期持续退化={st.get('persistent_late_degradation_flag')}", "",
          "| 阈值 | 首次达到Ep | 首次global_step | 首次updates | 稳定200窗口起始Ep | 稳定确认Ep |", "|---:|---:|---:|---:|---:|---:|"]
    for t in res.get("convergence", []):
        _fg = t.get("first_interactions_global_step") or {}; _fu = t.get("first_updates") or {}
        L.append(f"| {t['threshold']:.2f} | {t['first_episode'] if t['first_episode'] is not None else '未达到'} | {_fg.get('global_step', '—') if isinstance(_fg, dict) else _fg or '—'} | {_fu.get('updates', '—') if isinstance(_fu, dict) else _fu or '—'} | {t['stable_200_episode_start'] if t['stable_200_episode_start'] is not None else '未达到'} | {t['stable_200_confirm_episode'] if t['stable_200_confirm_episode'] is not None else '未达到'} |")
    L += ["", "## 训练诊断（末500轮）", "",
          f"- Actor loss={ff(l5.get('mean_actor_loss'), 6)}；Critic loss={ff(l5.get('mean_critic_loss'), 6)}；TD(abs)={ff(l5.get('mean_td_error'), 6)}；Mean Q={ff(l5.get('mean_mean_q'), 6)}；Target Q={ff(l5.get('mean_mean_target_q'), 6)}",
          f"- Actor grad norm={ff(l5.get('mean_actor_grad_norm'), 6)}；Critic grad norm={ff(l5.get('mean_critic_grad_norm'), 6)}；lr_actor={ff(l5.get('mean_lr_actor'), 8)}；lr_critic={ff(l5.get('mean_lr_critic'), 8)}；actual_batch={ff(l5.get('mean_actual_batch_size'), 2)}",
          f"- GPU memory: {res.get('gpu_memory')}",
          f"- 训练耗时：总训练 elapsed={ff(diag.get('total_training_elapsed_sec'), 2)} s；每1000轮耗时(s)={diag.get('per1000_elapsed_sec')}",
          "- 注意：实际耗时受同机其他GPU任务并发影响，配置间训练成本比较仅供描述性参考；H0历史未记录字段（actual_batch_size、td_error、GPU显存等）标注为不可用，不虚构。", "",
          "## Checkpoint", "",
          f"- 12个正式checkpoint(500..6000)+last.pt：全部存在={res['checkpoints']['all_12_exist']}，完整恢复状态={res['checkpoints']['all_state_complete']}；明细见 `training/checkpoint_manifest_{g}.json`。", "",
          "## 输出文件", "",
          f"- `training/per_episode_{g}.csv.gz`, `training/rolling_m100/150/200_{g}.csv.gz`, `training/diagnostics_{g}.json`, `training/resource_energy_{g}.csv`, `training/checkpoint_manifest_{g}.json`, `plots/stage1_{g}_vs_h0.png/pdf`, `plots/source/stage1_{g}_vs_h0_source.csv`", ""]
    hc.write_text_atomic(hc.REPORTS / f"STAGE1_{g.upper()}_REPORT.md", "\n".join(L))
    return str(hc.REPORTS / f"STAGE1_{g.upper()}_REPORT.md")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--group", choices=hc.ALL_GROUPS + ["all"], default="all"); args = ap.parse_args()
    hc.ensure_dirs(); outs = {}
    algos = hc.ALL_GROUPS if args.group == "all" else [args.group]
    if args.group != "all" and args.group != "h0":
        # ensure H0 export exists for comparison
        if not (hc.TRAINING / "per_episode_h0.csv.gz").exists():
            outs["h0"] = export_group("h0")
    for g in algos:
        if g == "h0" and "h0" in outs: continue
        r = export_group(g)
        outs[g] = r
        if r.get("ok") and g != "h0":
            h0r = hc.read_json(hc.DATA / "group_h0_summary.json", {}) or (outs.get("h0") if isinstance(outs.get("h0"), dict) else {})
            try: stage1_fig_and_report(g, r, h0r)
            except Exception as e:
                r["stage1_report_error"] = f"{type(e).__name__}: {e}"
    print(json.dumps({"ok": all(v.get("ok") for v in outs.values()), "groups": {g: {k: v.get(k) for k in ("ok", "rows", "last500")} for g, v in outs.items()}}, ensure_ascii=False, indent=1))
    return 0 if all(v.get("ok") for v in outs.values()) else 2


if __name__ == "__main__":
    sys.exit(main())
