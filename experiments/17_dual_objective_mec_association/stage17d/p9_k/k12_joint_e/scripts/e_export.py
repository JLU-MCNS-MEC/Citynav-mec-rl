#!/usr/bin/env python3
"""K12-Joint-E compressed result export for staged GitHub pushes.

Exports only lightweight compressed summaries under training/ for selected algorithm(s) up to an episode
cutoff: per-episode CSV.gz, rolling M100/M150/M200 CSV.gz, update stats/sampled compressed update CSV,
per-500 resource/energy stats, and manifest. Large weights/replay/raw step logs stay on server.
"""
from __future__ import annotations
import argparse, csv, gzip, json, math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE)); import j_common as jc

PRIORITY = ["sac_hybrid", "ddqn_branch", "ddpg_a", "ddpg_b"]
LABEL = {"sac_hybrid": "SAC-Hybrid", "ddqn_branch": "DDQN-Branch", "ddpg_a": "DDPG-A", "ddpg_b": "DDPG-B"}


def load_hist(path, cutoff=None):
    rows = []
    if Path(path).exists():
        with open(path, encoding="utf-8", errors="replace") as f:
            for ln in f:
                ln = ln.strip()
                if not ln: continue
                try: r = json.loads(ln)
                except Exception: continue
                if cutoff is not None and int(r.get("episode", 0)) > cutoff: continue
                rows.append(r)
    return rows


def mask_for_roll(rows):
    return [r for r in rows if int(r.get("episode", 0)) >= 1]


def rolling_values(rows, window, metric):
    out = []; buf = []
    for r in rows:
        if metric == "reward": v = r.get("episode_reward", r.get("actual_episode_reward"))
        elif metric == "sr": v = 1.0 if r.get("success") else 0.0
        elif metric == "success_single_step_latency":
            v = r.get("avg_single_step_latency_ms") if r.get("success") else None
            if v is None and r.get("success") and r.get("T_i"): v = float(r["cumulative_latency_ms"]) / float(r["T_i"])
        else: v = r.get(metric)
        buf.append(v)
        if len(buf) > window: buf.pop(0)
        if len(buf) < window: out.append(None); continue
        if metric == "success_single_step_latency":
            vv = [float(x) for x in buf if x is not None and math.isfinite(float(x))]; out.append(float(np.mean(vv)) if vv else None)
        else:
            vv = [float(x) for x in buf if x is not None and math.isfinite(float(x))]; out.append(float(np.mean(vv)) if vv else None)
    return out


def export_algo(algo, cutoff, tag):
    cfg = jc.CONFIG["algorithms"][algo]; rd = Path(cfg["run_dir"]); outd = ROOT / "training"; outd.mkdir(parents=True, exist_ok=True)
    rows = load_hist(rd / "history.jsonl", cutoff)
    if not rows: return {"algo": algo, "rows": 0, "error": "no history"}
    # per-episode compressed CSV
    fields = ["episode", "task_id", "episode_reward", "success", "termination_reason", "T_i", "cumulative_latency_ms",
              "avg_single_step_latency_ms", "success_single_step_latency_ms", "valid_service_count", "no_feasible_mec_count",
              "mean_power_w", "mean_bandwidth_hz", "mean_uplink_latency_ms", "mean_uplink_rate_bps", "mean_transmission_energy_j",
              "mean_hovering_energy_j", "mean_total_service_energy_j", "total_energy_j", "remaining_energy_j",
              "power_sat95", "bandwidth_sat95", "joint_sat95", "power_sat90", "bandwidth_sat90", "joint_sat90",
              "power_sat99", "bandwidth_sat99", "joint_sat99", "power_exact_max", "bandwidth_exact_max", "joint_exact_max",
              "max_node_share", "max_expert_share", "node_entropy_norm", "expert_entropy_norm", "action_entropy",
              "epsilon", "exploration_flag_rate", "sac_alpha", "alpha_clamp_high", "alpha_clamp_low", "entropy", "mec_entropy",
              "power_entropy", "bandwidth_entropy", "entropy_gap", "sac_target_entropy", "loss_q", "loss_pi", "loss_actor",
              "loss_nav", "loss_lat", "loss_critic", "grad_q", "grad_pi", "td_error", "critic_td_error", "mean_q",
              "mean_target_q", "mean_q_nav", "mean_q_lat", "mean_q_joint", "td_error_nav", "td_error_lat",
              "reward_decomposition_episode_max_error", "reward_decomposition_expected_identity_error", "r_nav_sum", "r_lat_sum",
              "q_action_range", "q_mean", "q_std", "q_abs_max", "online_target_mae_feasible", "prob_q_spearman",
              "prob_q_top1_agreement", "node_power_range_mean", "node_bandwidth_range_mean", "selected_node_power_mean",
              "selected_node_bandwidth_mean", "grad_power_head", "grad_bw_head", "grad_mec_head",
              "diag_nav_grad_norm", "diag_lat_grad_norm", "diag_nav_lat_grad_cosine", "diag_nav_lat_grad_conflict_element_fraction",
              "diag_weighted_over_0.1nav_plus_0.9lat", "diag_actor_shared_trunk_grad_norm_nav", "diag_actor_shared_trunk_grad_norm_lat",
              "episode_time_sec"]
    pe = outd / f"per_episode_{algo}.csv.gz"
    with gzip.open(pe, "wt", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader()
        for r in rows: w.writerow({k: r.get(k) for k in fields})
    # rolling CSV
    roll_meta = {}
    for win in (100, 150, 200):
        rw = outd / f"rolling_m{win}_{algo}.csv.gz"
        with gzip.open(rw, "wt", encoding="utf-8", newline="") as f:
            w = csv.writer(f); w.writerow(["episode", "reward_mean", "sr", "success_single_step_latency_ms"])
            for met in ("reward", "sr", "success_single_step_latency"):
                pass
            rvals = rolling_values(rows, win, "reward"); svals = rolling_values(rows, win, "sr"); lvals = rolling_values(rows, win, "success_single_step_latency")
            for i, r in enumerate(rows):
                w.writerow([int(r.get("episode", i + 1)), rvals[i], svals[i], lvals[i]])
        roll_meta[win] = str(rw)
    # update stats/sample compressed
    up_stats = {"algo": algo, "source": str(rd / "updates.jsonl.gz"), "cutoff": cutoff, "n_updates_available": 0}
    upd_fields = ["update_id", "episode", "global_step", "loss_q", "loss_q1", "loss_q2", "loss_pi", "loss_actor", "loss_nav", "loss_lat",
                  "loss_critic", "loss_alpha", "grad_q", "grad_pi", "td_error", "critic_td_error", "td_error_nav", "td_error_lat",
                  "mean_q", "mean_target_q", "mean_q_nav", "mean_q_lat", "mean_q_joint", "alpha", "alpha_clamp_high", "alpha_clamp_low",
                  "mec_entropy", "power_entropy", "bandwidth_entropy", "entropy", "entropy_gap", "sac_target_entropy",
                  "grad_power_head", "grad_bw_head", "grad_mec_head", "grad_body", "grad_value_head", "grad_mec_adv_head",
                  "grad_power_adv_head", "grad_bw_adv_head", "q_action_range", "q_mean", "q_std", "q_abs_max",
                  "online_target_mae_feasible", "prob_q_spearman", "prob_q_top1_agreement", "node_power_range_mean",
                  "node_bandwidth_range_mean", "diag_nav_grad_norm", "diag_lat_grad_norm", "diag_nav_lat_grad_cosine",
                  "diag_nav_lat_grad_conflict_element_fraction", "diag_weighted_over_0.1nav_plus_0.9lat",
                  "diag_actor_shared_trunk_grad_norm_nav", "diag_actor_shared_trunk_grad_norm_lat"]
    key_stats = ["loss_q", "loss_pi", "td_error", "td_error_nav", "td_error_lat", "mean_q", "mean_q_nav", "mean_q_lat", "alpha", "entropy",
                 "entropy_gap", "mec_entropy", "power_entropy", "bandwidth_entropy", "grad_q", "grad_pi", "grad_power_head", "grad_bw_head",
                 "diag_nav_grad_norm", "diag_lat_grad_norm", "diag_nav_lat_grad_cosine", "diag_nav_lat_grad_conflict_element_fraction"]
    sums = {k: [] for k in key_stats}; clamp_hi = 0; clamp_lo = 0; n_clamp = 0
    sampled_rows = []
    if (rd / "updates.jsonl.gz").exists():
        with gzip.open(rd / "updates.jsonl.gz", "rt", encoding="utf-8", errors="replace") as f:
            for ln in f:
                ln = ln.strip()
                if not ln: continue
                try: r = json.loads(ln)
                except Exception: continue
                if cutoff is not None and int(r.get("episode", 0)) > cutoff: continue
                up_stats["n_updates_available"] += 1
                for k in key_stats:
                    v = r.get(k)
                    if isinstance(v, (int, float)) and math.isfinite(float(v)): sums[k].append(float(v))
                if r.get("alpha_clamp_high") is not None:
                    n_clamp += 1; clamp_hi += 1 if r["alpha_clamp_high"] else 0; clamp_lo += 1 if r.get("alpha_clamp_low") else 0
                if (sampled_rows == [] and up_stats["n_updates_available"] == 1) or (up_stats["n_updates_available"] % 100 == 0):
                    sampled_rows.append({k: r.get(k) for k in upd_fields})
    up_stats["days"] = None
    up_stats["summary"] = {k: ({"n": len(v), "mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))} if v else None) for k, v in sums.items()}
    up_stats["alpha_clamp_high_rate"] = (clamp_hi / n_clamp) if n_clamp else None
    up_stats["alpha_clamp_low_rate"] = (clamp_lo / n_clamp) if n_clamp else None
    up_stats["alpha_clamp_steps_observed"] = n_clamp
    jc.write_json_atomic(outd / f"update_stats_{algo}.json", up_stats)
    usamp = outd / f"update_sample_{algo}.csv.gz"
    if sampled_rows:
        with gzip.open(usamp, "wt", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=upd_fields, extrasaction="ignore"); w.writeheader()
            for r in sampled_rows: w.writerow(r)
    # resource/energy per500 stats CSV
    res_rows = []
    for start in range(1, int(rows[-1].get("episode", 0)) + 1, 500):
        br = [r for r in rows if start <= int(r.get("episode", 0)) < start + 500]
        if not br: continue
        def avg(key, filt=None):
            vals = []
            for r in br:
                if filt and not filt(r): continue
                v = r.get(key)
                if isinstance(v, (int, float)) and math.isfinite(float(v)): vals.append(float(v))
            return float(np.mean(vals)) if vals else None
        sr = float(np.mean([1.0 if r.get("success") else 0.0 for r in br]))
        Lsucc = avg("avg_single_step_latency_ms", lambda r: r.get("success"))
        res_rows.append({"algorithm": algo, "block_start": start, "block_end": start + len(br) - 1, "n": len(br),
            "reward_mean": avg("episode_reward"), "sr": sr, "success_single_step_latency_ms": Lsucc,
            "sle_train": (sr * (1 - 0.9 * Lsucc / 400.0)) if Lsucc is not None else 0.0,
            "mean_power_w": avg("mean_power_w"), "mean_bandwidth_hz": avg("mean_bandwidth_hz"),
            "power_sat95": avg("power_sat95"), "bandwidth_sat95": avg("bandwidth_sat95"), "joint_sat95": avg("joint_sat95"),
            "power_exact_max": avg("power_exact_max"), "bandwidth_exact_max": avg("bandwidth_exact_max"), "joint_exact_max": avg("joint_exact_max"),
            "max_node_share": avg("max_node_share"), "expert_entropy_norm": avg("expert_entropy_norm"),
            "mean_total_service_energy_j": avg("mean_total_service_energy_j"), "mean_transmission_energy_j": avg("mean_transmission_energy_j"),
            "mean_hovering_energy_j": avg("mean_hovering_energy_j"), "total_energy_j": avg("total_energy_j"), "remaining_energy_j": avg("remaining_energy_j"),
            "td_error": avg("td_error")})
    if res_rows:
        jc.write_csv(outd / f"resource_energy_stats_{algo}.csv", res_rows, fieldnames=list(res_rows[0].keys()))
    # manifest entry
    man_path = outd / "export_manifest.json"
    man = jc.read_json(man_path, {}) or {"experiment": jc.EXP, "exports": {}}
    key = f"{tag}_{algo}" if tag else algo
    man["exports"][key] = {"time": jc.now_bjt(), "algo": algo, "label": LABEL[algo], "tag": tag, "cutoff_episode": cutoff,
        "history_rows_exported": len(rows), "last_episode": int(rows[-1].get("episode")), "source_history": str(rd / "history.jsonl"),
        "files": {"per_episode_csv_gz": str(pe.relative_to(ROOT)), "rolling_csv_gz": {str(w): str(Path(p).relative_to(ROOT)) for w, p in roll_meta.items()},
                  "update_stats_json": str((outd / f"update_stats_{algo}.json").relative_to(ROOT)),
                  "update_sample_csv_gz": str(usamp.relative_to(ROOT)) if sampled_rows else None,
                  "resource_energy_stats_csv": str((outd / f"resource_energy_stats_{algo}.csv").relative_to(ROOT)) if res_rows else None},
        "sha256": {f: jc.sha256_file(ROOT / f) for f in [str(pe.relative_to(ROOT)), str((outd / f"update_stats_{algo}.json").relative_to(ROOT))]}}
    jc.write_json_atomic(man_path, man)
    return {"algo": algo, "rows": len(rows), "last_episode": int(rows[-1].get("episode")), "updates": up_stats["n_updates_available"],
            "update_sample_rows": len(sampled_rows), "files": man["exports"][key]["files"]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--algorithm", choices=PRIORITY + ["all"], default="all")
    ap.add_argument("--cutoff", type=int, default=None); ap.add_argument("--tag", default="")
    args = ap.parse_args()
    algos = PRIORITY if args.algorithm == "all" else [args.algorithm]
    out = {}
    for a in algos:
        cutoff = args.cutoff if args.cutoff is not None else int(jc.CONFIG["algorithms"][a]["episodes"])
        out[a] = export_algo(a, cutoff, args.tag)
    print(json.dumps({"ok": True, "tag": args.tag, "cutoff": args.cutoff, "exported": out}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
