#!/usr/bin/env python3
"""PPO-SEML paired Dev-300 comparison analysis (ep6000 baseline vs PPO-SEML)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import diag_common as dc

import numpy as np


def main():
    base_j = dc.JOBS / "det_ep6000_s42"
    seml_j = dc.JOBS / "seml_ep6000_s42"
    if not (base_j / "DONE").exists() or not (seml_j / "DONE").exists():
        raise SystemExit("baseline or seml job not done")
    base_rows = dc.read_jsonl(base_j / "journal.jsonl")
    seml_rows = dc.read_jsonl(seml_j / "journal.jsonl")
    mb = dc.task_metrics(base_rows)
    ms = dc.task_metrics(seml_rows)
    pairs = dc.align_task_rows(base_rows, seml_rows)
    # paired task rows
    paired_rows = []
    both_succ = only_base = only_seml = both_fail = 0
    corr_total = 0; corr_tasks = 0
    for b, s in pairs:
        bs = bool(b["success"]); ss = bool(s["success"])
        if bs and ss: both_succ += 1
        elif bs and not ss: only_base += 1
        elif ss and not bs: only_seml += 1
        else: both_fail += 1
        corr_total += int(s.get("correction_count", 0)); corr_tasks += int(int(s.get("correction_count", 0)) > 0)
        paired_rows.append({
            "task_id": b["task_id"], "task_index": int(b["task_index"]), "map_id": b.get("map_id", b.get("map")),
            "order_idx": int(b["order_idx"]),
            "baseline_success": bs, "seml_success": ss,
            "baseline_reward": float(b["actual_episode_reward"]), "seml_reward": float(s["actual_episode_reward"]),
            "delta_reward_seml_minus_base": float(s["actual_episode_reward"] - b["actual_episode_reward"]),
            "baseline_decision_steps": int(b["decision_steps"]), "seml_decision_steps": int(s["decision_steps"]),
            "baseline_cumulative_latency_ms": float(b["cumulative_e2e_ms"]), "seml_cumulative_latency_ms": float(s["cumulative_e2e_ms"]),
            "baseline_avg_single_step_latency_ms": b.get("avg_single_step_latency_ms"),
            "seml_avg_single_step_latency_ms": s.get("avg_single_step_latency_ms"),
            "baseline_energy_j": float(b.get("energy_j", 0.0)), "seml_energy_j": float(s.get("energy_j", 0.0)),
            "seml_correction_count": int(s.get("correction_count", 0)),
            "baseline_valid_service_count": int(b.get("valid_mec_service_count", b.get("valid_service_steps", 0))),
            "seml_valid_service_count": int(s.get("valid_mec_service_count", s.get("valid_service_steps", 0))),
            "baseline_termination_reason": b.get("termination_reason"), "seml_termination_reason": s.get("termination_reason"),
        })
    dc.write_csv(dc.DATA / "ppo_seml_dev300_paired_tasks.csv", paired_rows)
    boot = dc.paired_map_cluster_bootstrap(base_rows, seml_rows, replicates=10000, seed=20261222,
                                           metrics=["avg_reward", "sr", "success_single_step_latency_ms",
                                                    "success_cumulative_latency_ms", "sle", "lcsr_120ms",
                                                    "avg_decision_steps", "energy_j"])
    # task-level paired cluster? also report task-wise bootstrap? main map-cluster per requirement
    metric_map = {
        "avg_reward": ("avg_reward", mb["avg_reward"], ms["avg_reward"]),
        "sr": ("sr", mb["sr"], ms["sr"]),
        "success_single_step_latency_ms": ("success_avg_single_step_latency_ms", mb["success_avg_single_step_latency_ms"], ms["success_avg_single_step_latency_ms"]),
        "success_cumulative_latency_ms": ("success_avg_cumulative_latency_ms", mb["success_avg_cumulative_latency_ms"], ms["success_avg_cumulative_latency_ms"]),
        "sle": ("sle", mb["sle"], ms["sle"]),
        "lcsr_120ms": ("lcsr_120", mb["lcsr_120"], ms["lcsr_120"]),
        "avg_decision_steps": ("mean_decision_steps", mb["mean_decision_steps"], ms["mean_decision_steps"]),
        "energy_j": ("mean_energy_j", mb["mean_energy_j"], ms["mean_energy_j"]),
    }
    boot_by = {r["metric"]: r for r in boot}
    rows = []
    for metric, r in boot_by.items():
        rows.append({
            "metric": metric, "baseline_value": r["point_A"], "seml_value": r["point_B"],
            "delta_seml_minus_baseline": r["diff_A_minus_B"],
            "delta_abs": abs(float(r["diff_A_minus_B"])) if r["diff_A_minus_B"] is not None else None,
            "ci95_low": r["ci95_low"], "ci95_high": r["ci95_high"], "p_boot_two_sided": r["p_boot_two_sided"],
            "ci_excludes_0": r["ci_excludes_0"], "n_tasks": r["n_tasks"], "n_maps": r["n_maps"],
            "bootstrap_reps": r["replicates"], "bootstrap_seed": r["seed"], "cluster_unit": "map_id",
            "baseline_delta_sr_pp": (ms["sr"] - mb["sr"]) * 100.0 if metric == "sr" else None,
        })
    dc.write_csv(dc.DATA / "ppo_seml_dev300_comparison.csv", rows, fieldnames=[
        "metric", "baseline_value", "seml_value", "delta_seml_minus_baseline", "delta_abs",
        "ci95_low", "ci95_high", "p_boot_two_sided", "ci_excludes_0", "n_tasks", "n_maps",
        "bootstrap_reps", "bootstrap_seed", "cluster_unit"])
    # correction metrics
    corr = {
        "correction_total": corr_total, "correction_tasks": corr_tasks,
        "correction_avg_per_task": corr_total / len(seml_rows), "correction_task_share": corr_tasks / len(seml_rows),
        "both_success": both_succ, "only_baseline_success": only_base, "only_seml_success": only_seml, "both_fail": both_fail,
        "success_flip_net": only_seml - only_base,
    }
    # common success latency difference paired bootstrap via map
    rows_base_lat = []; rows_seml_lat = []
    common = [(b, s) for b, s in pairs if bool(b["success"]) and bool(s["success"])]
    # difference distribution mean over common success tasks
    diffs = np.asarray([float(s["avg_single_step_latency_ms"]) - float(b["avg_single_step_latency_ms"]) for b, s in common])
    maps = sorted({str(b.get("map_id", b.get("map"))) for b, _ in common})
    rng = np.random.default_rng(20261222)
    map_groups = {m: [float(s["avg_single_step_latency_ms"]) - float(b["avg_single_step_latency_ms"]) for b, s in common if str(b.get("map_id", b.get("map"))) == m] for m in maps}
    # bootstrap by map: sample maps and compute n-weighted mean diff (each map tasks repeated)
    counts = np.asarray([len(map_groups[m]) for m in maps]); sums = np.asarray([sum(map_groups[m]) for m in maps])
    idx = rng.integers(0, len(maps), size=(10000, len(maps)))
    bd = sums[idx].sum(1) / counts[idx].sum(1)
    common_lat = {
        "n_common_success_tasks": len(common), "mean_delta_latency_ms_seml_minus_base": float(np.mean(diffs)),
        "ci95_low": float(np.percentile(bd, 2.5)), "ci95_high": float(np.percentile(bd, 97.5)),
        "seml_lower_latency_task_ratio": float(np.mean(diffs < 0)),
        "median_delta_latency_ms": float(np.median(diffs)),
    }
    # historical baseline reference comparison (ep6000 historical journal vs fresh baseline)
    hist = dc.read_jsonl(Path(dc.CONFIG["historical_dev300_ep6000_journal"]))
    hm = dc.task_metrics(hist)
    hist_compare = {
        "historical_avg_reward": hm["avg_reward"], "fresh_baseline_avg_reward": mb["avg_reward"],
        "historical_sr": hm["sr"], "fresh_baseline_sr": mb["sr"],
        "historical_l_succ": hm["success_avg_single_step_latency_ms"],
        "fresh_baseline_l_succ": mb["success_avg_single_step_latency_ms"],
        "max_abs_reward_diff_task": max(abs(float(a["actual_episode_reward"]) - float(b["actual_episode_reward"])) for a, b in zip(hist, base_rows)),
    }
    k11e = dc.CONFIG["historical_k11e_ep5000_ppo_seml"]
    summary = {
        "schema": "k11a_ppo_seml_dev300_analysis_v1", "generated_at": dc.now_bjt(),
        "baseline_metrics": mb, "seml_metrics": ms,
        "delta_seml_minus_baseline": {
            "avg_reward": ms["avg_reward"] - mb["avg_reward"],
            "sr": ms["sr"] - mb["sr"], "sr_pp": (ms["sr"] - mb["sr"]) * 100.0,
            "success_single_step_latency_ms": ms["success_avg_single_step_latency_ms"] - mb["success_avg_single_step_latency_ms"],
            "success_cumulative_latency_ms": ms["success_avg_cumulative_latency_ms"] - mb["success_avg_cumulative_latency_ms"],
            "sle": ms["sle"] - mb["sle"], "lcsr_120": ms["lcsr_120"] - mb["lcsr_120"],
            "mean_decision_steps": ms["mean_decision_steps"] - mb["mean_decision_steps"],
            "mean_energy_j": ms["mean_energy_j"] - mb["mean_energy_j"],
        },
        "bootstrap_map_cluster": boot,
        "corrections_and_flips": corr,
        "common_success_latency_bootstrap": common_lat,
        "fresh_baseline_vs_historical": hist_compare,
        "historical_k11e_ep5000_reference": k11e,
        "historical_ep5000_vs_ep6000_note": "ep5000 historical PPO-SEML from K11-E: baseline SR 53.3333%, L_succ 115.9287ms; SEML SR 54.0000%, L_succ 109.6567ms; ep6000 fresh results reported above.",
    }
    dc.write_json_atomic(dc.DATA / "seml_analysis_summary.json", summary)
    dc.write_json_atomic(dc.DATA / "seml_analysis_done.json", {"time": dc.now_bjt(), "ok": True})
    print(json.dumps({"ok": True, "baseline_sr": mb["sr"], "seml_sr": ms["sr"],
                      "baseline_sle": mb["sle"], "seml_sle": ms["sle"],
                      "corrections": corr, "common_latency": common_lat,
                      "bootstrap": [(r["metric"], r["delta_seml_minus_baseline"], r["ci95_low"], r["ci95_high"]) for r in rows]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
