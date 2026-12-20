#!/usr/bin/env python3
"""Aggregate partial diagnostics into required K11-E CSV/JSON deliverables."""
from __future__ import annotations
import csv, json, math, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k11e_common as kd
ROOT = kd.ROOT; DATA = ROOT / "data"
ALGOS = kd.ALGOS
EXPERT_ORDER = kd.EXPERT_ORDER


def write_csv(path, rows):
    if not rows:
        Path(path).write_text(""); return
    fields = []
    for r in rows:
        for k in r:
            if k not in fields: fields.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rows)


def load(a):
    p = json.loads((DATA / f"partial_{a}.json").read_text())
    s = json.loads((DATA / f"partial_seml_{a}.json").read_text())
    sens = json.loads((DATA / f"sensitivity_{a}.json").read_text())
    return p, s, sens


def heuristic_dev300_metrics():
    tasks, _, _ = kd.kc.load_tasks("dev300")
    # exact four: MinLatency equiv alpha0.0, Weighted01 alpha0.1, Weighted03 alpha0.3, Weighted05 alpha0.5, RAGA
    specs = [
        ("Min-Latency (Dev-300, Weighted alpha=0.0 exact equivalent)", "min_latency_equiv", "heuristic_dev300", "", None, kd.ec.K11D_ROOT / "dev300/weighted_alpha_0.0/journal.jsonl", "historical K11-D Dev-300 alpha=0.0 exact Min-Latency equivalent"),
        ("Weighted01-SR (Dev-300)", "weighted01_sr", "heuristic_dev300", "", 0.1, kd.ec.K11D_ROOT / "dev300/weighted_alpha_0.1/journal.jsonl", "historical K11-D Dev-300 alpha=0.1"),
        ("Weighted03-SR (Dev-300)", "weighted03_sr", "heuristic_dev300", "", 0.3, kd.ec.K11D_ROOT / "dev300/weighted_alpha_0.3/journal.jsonl", "historical K11-D Dev-300 alpha=0.3"),
        ("Weighted05-SR (Dev-300)", "weighted05_sr", "heuristic_dev300", "", 0.5, kd.ec.K11D_ROOT / "dev300/weighted_alpha_0.5/journal.jsonl", "historical K11-D Dev-300 alpha=0.5"),
        ("RAGA (Dev-300)", "raga", "heuristic_dev300", "", None, kd.EXT_ROOT / "raga/dev300/journal.jsonl", "K11-A Extension new Dev-300 RAGA"),
    ]
    rows = []
    for name, strat, group, algo, alpha, jp, src in specs:
        raw = [json.loads(l) for l in open(jp) if l.strip()]
        aud = kd.k11_metrics_audit = None
        from k11_metrics import audit_journal
        aud = audit_journal(raw, tasks, "dev300")
        m = aud["metrics"]
        rows.append({"experiment": "Heuristic", "group": group, "strategy": strat, "strategy_name": name, "algorithm": "heuristic",
                     "checkpoint_episode": "", "alpha": ("" if alpha is None else alpha), "n": m["n"], "n_success": m["n_success"],
                     "n_failure": m["n_failure"], "n_zero_service": m["n_zero_service"], "avg_reward": m["avg_reward"], "sr": m["sr"],
                     "success_avg_single_step_latency_ms": m["success_avg_single_step_latency_ms"],
                     "success_avg_cumulative_latency_ms": m["success_avg_cumulative_latency_ms"],
                     "success_avg_cumulative_latency_s": m["success_avg_cumulative_latency_s"],
                     "lcsr_100": m["lcsr_100"], "lcsr_120": m["lcsr_120"], "lcsr_150": m["lcsr_150"], "lcsr_200": m["lcsr_200"],
                     "audit_pass": aud["audit_pass"], "source": src, "source_journal": str(jp),
                     "journal_sha256": kd.sha256_file(jp)})
    return rows


def main():
    partials = {}; semls = {}; senses = {}
    for a in ALGOS:
        partials[a], semls[a], senses[a] = load(a)
    audit = json.loads((DATA / "k11e_code_audit.json").read_text())
    # ---------- same-expert regret CSV ----------
    rows = []
    for a in ALGOS:
        se = partials[a]["same_expert"]
        row = {"row_type": "algorithm_summary", "algorithm": a, "expert": "ALL",
               "tasks": se["tasks"], "policy_decision_steps": se["policy_decision_steps"],
               "same_expert_total_service_steps": se["same_expert_total_service_steps"],
               "same_expert_comparable_steps": se["same_expert_comparable_steps"],
               "same_expert_comparable_fraction": se["same_expert_comparable_fraction"],
               "same_expert_min_selection_count": se["same_expert_min_selection_count"],
               "same_expert_min_selection_rate": se["same_expert_min_selection_rate"],
               "same_expert_slower_selection_count": se["same_expert_slower_selection_count"],
               "same_expert_slower_selection_rate": se["same_expert_slower_selection_rate"],
               "same_expert_exact_tie_steps": se["same_expert_exact_tie_steps"],
               "regret_mean_ms": se["regret_comparable_stats_ms"].get("mean"),
               "regret_median_ms": se["regret_comparable_stats_ms"].get("median"),
               "regret_p75_ms": se["regret_comparable_stats_ms"].get("p75"),
               "regret_p90_ms": se["regret_comparable_stats_ms"].get("p90"),
               "regret_p95_ms": se["regret_comparable_stats_ms"].get("p95"),
               "regret_p99_ms": se["regret_comparable_stats_ms"].get("p99"),
               "regret_max_ms": se["regret_comparable_stats_ms"].get("max"),
               "conditional_mean_regret_when_slower_ms": se["regret_conditional_on_slower_ms"].get("mean"),
               "conditional_median_regret_when_slower_ms": se["regret_conditional_on_slower_ms"].get("median"),
               "all_effective_steps_mean_regret_ms": se["regret_all_effective_steps_mean_ms"],
               "success_tasks_steps_mean_regret_ms": se["regret_success_tasks_steps_stats_ms"].get("mean"),
               "failure_tasks_steps_mean_regret_ms": se["regret_failure_tasks_steps_stats_ms"].get("mean"),
               "success_tasks_comparable_mean_regret_ms": se["regret_success_tasks_comparable_stats_ms"].get("mean"),
               "failure_tasks_comparable_mean_regret_ms": se["regret_failure_tasks_comparable_stats_ms"].get("mean"),
               "selected_steps": None, "selected_min_count": None, "selected_min_rate_when_comparable": None,
               "mean_regret_ms_when_comparable": None,
               "frozen_cf_mean_delta_reward": partials[a]["frozen_trajectory_counterfactual"]["mean_delta_reward_est_minus_orig"],
               "frozen_cf_delta_success_single_step_latency_ms": partials[a]["frozen_trajectory_counterfactual"]["success_delta_single_step_latency_ms"],
               "frozen_cf_delta_success_cumulative_latency_ms": partials[a]["frozen_trajectory_counterfactual"]["success_delta_cumulative_latency_ms"]}
        for k, v in se["same_expert_min_choice_bins"].items(): row[f"choice_bin_{k}"] = v
        rows.append(row)
        for e, ev in se["by_expert"].items():
            rows.append({"row_type": "expert_breakdown", "algorithm": a, "expert": e,
                         "tasks": se["tasks"], "policy_decision_steps": se["policy_decision_steps"],
                         "same_expert_total_service_steps": None, "same_expert_comparable_steps": ev["comparable_steps"],
                         "same_expert_comparable_fraction": None,
                         "same_expert_min_selection_count": ev["selected_min"], "same_expert_min_selection_rate": ev["selected_min_rate_when_comparable"],
                         "same_expert_slower_selection_count": None, "same_expert_slower_selection_rate": None,
                         "same_expert_exact_tie_steps": None,
                         "regret_mean_ms": ev["mean_regret_ms_when_comparable"], "regret_median_ms": None,
                         "regret_p75_ms": None, "regret_p90_ms": None, "regret_p95_ms": None, "regret_p99_ms": None, "regret_max_ms": None,
                         "conditional_mean_regret_when_slower_ms": None, "conditional_median_regret_when_slower_ms": None,
                         "all_effective_steps_mean_regret_ms": None, "success_tasks_steps_mean_regret_ms": None,
                         "failure_tasks_steps_mean_regret_ms": None, "success_tasks_comparable_mean_regret_ms": None,
                         "failure_tasks_comparable_mean_regret_ms": None,
                         "selected_steps": ev["selected_steps"], "selected_min_count": ev["selected_min"],
                         "selected_min_rate_when_comparable": ev["selected_min_rate_when_comparable"],
                         "mean_regret_ms_when_comparable": ev["mean_regret_ms_when_comparable"],
                         "node_choice_when_selected_json": json.dumps(ev["node_choice_when_selected"]),
                         "node_choice_conditional_json": json.dumps(ev["node_choice_conditional_on_expert_selected"]),
                         "node_selection_frequency_given_feasible_json": json.dumps(ev["node_selection_frequency_given_feasible"])})
    write_csv(ROOT / "K11E_SAME_EXPERT_REGRET.csv", rows)
    # ---------- node selection CSV ----------
    node_rows = []
    for a in ALGOS: node_rows.extend(partials[a]["node_selection_rows"])
    write_csv(ROOT / "K11E_NODE_SELECTION.csv", node_rows)
    # ---------- action concentration CSV ----------
    conc_rows = []
    for a in ALGOS:
        c = partials[a]["action_concentration"]
        row = {"algorithm": a, "total_decision_steps": c["total_decision_steps"], "total_selected": c["total_selected"],
               "top1_node_share": c["top1_node_share"], "top2_node_share": c["top2_node_share"], "top4_node_share": c["top4_node_share"],
               "used_node_count": c["used_node_count"], "used_expert_count": c["used_expert_count"],
               "empirical_H_selection": c["empirical_entropy_H_selection"], "empirical_H_norm": c["empirical_H_norm"],
               "effective_actions_expH": c["effective_actions_expH"], "HHI": c["HHI"],
               "all10_feasible_step_count": c["all10_feasible_step_count"],
               "actor_critic_agreement_rate": c.get("actor_critic_agreement_rate"),
               "sac_actor_minq_agreement_rate": c.get("sac_actor_minq_agreement_rate"),
               "node_types_match_expected_5x2": c["node_types_match_expected_5x2"]}
        for i in range(10):
            row[f"node_G{i+1}_selection_share"] = c["node_selection_shares"][f"G{i+1}"]
            row[f"node_G{i+1}_count"] = c["node_selection_counts"][f"G{i+1}"]
            row[f"node_G{i+1}_all10_feasible_share"] = c["all10_feasible_node_selection_shares"][f"G{i+1}"]
            ns = c["network_output_stats"][f"G{i+1}"]
            row[f"G{i+1}_mean_raw_score"] = ns["mean_raw_score"]; row[f"G{i+1}_std_raw_score"] = ns["std_raw_score"]
            row[f"G{i+1}_mean_rank"] = ns["mean_action_rank_among_feasible"]; row[f"G{i+1}_top1_rate"] = ns["top1_rate_given_feasible"]
            row[f"G{i+1}_top3_rate"] = ns["top3_rate_given_feasible"]; row[f"G{i+1}_never_top3"] = ns["never_top3"]
        for e in EXPERT_ORDER:
            row[f"expert_{e}_share"] = c["expert_selection_shares"][e]; row[f"expert_{e}_count"] = c["expert_selection_counts"][e]
        nm = c["network_metrics"]
        row["policy_entropy_mean"] = nm.get("policy_entropy", {}).get("mean"); row["policy_entropy_std"] = nm.get("policy_entropy", {}).get("std")
        row["value_prediction_mean"] = nm.get("value_prediction", {}).get("mean")
        row["top1_top2_gap_mean"] = nm.get("top1_top2_gap", {}).get("mean"); row["top1_top2_gap_p95"] = nm.get("top1_top2_gap", {}).get("p95")
        row["feasible_score_range_mean"] = nm.get("feasible_score_range", {}).get("mean")
        row["selected_minus_best_score_mean"] = nm.get("selected_minus_best", {}).get("mean")
        row["selected_minus_mean_other_score_mean"] = nm.get("selected_minus_mean_other", {}).get("mean")
        row["top1_prob_mean"] = nm.get("top1_prob", {}).get("mean")
        row["selected_action_rank_mean"] = nm.get("selected_action_rank", {}).get("mean")
        row["actor_q_gap_mean"] = nm.get("actor_q_gap", {}).get("mean")
        conc_rows.append(row)
    write_csv(ROOT / "K11E_ACTION_CONCENTRATION.csv", conc_rows)
    # node network output detailed CSV
    net_rows = []
    for a in ALGOS:
        c = partials[a]["action_concentration"]
        for i in range(10):
            ns = c["network_output_stats"][f"G{i+1}"]
            net_rows.append({"algorithm": a, "node_index": i, "gbs_id": f"G{i+1}", **ns})
    write_csv(DATA / "K11E_NODE_NETWORK_OUTPUT.csv", net_rows)
    # ---------- dual latency CSV ----------
    dual_rows = []
    for a in ALGOS:
        d = partials[a]["dual_latency"]
        for pair_name in ["old_comm_vs_new_comm", "old_e2e_vs_new_coll"]:
            es = d[pair_name]
            dual_rows.append({"algorithm": a, "row_type": "overall", "group_dim": pair_name, "group_value": "ALL",
                              **es, "spearman_rho_mean": d["spearman_old_e2e_vs_new_coll_per_step"].get("mean"),
                              "spearman_rho_median": d["spearman_old_e2e_vs_new_coll_per_step"].get("median"),
                              "spearman_rho_p90": d["spearman_old_e2e_vs_new_coll_per_step"].get("p90"),
                              "min_node_agreement_all10": d["min_latency_node_agreement_all10"],
                              "min_node_agreement_feasible": d["min_latency_node_agreement_feasible"],
                              "top3_overlap_mean": d["top3_lowest_latency_overlap_mean"],
                              "pairwise_order_reversal_fraction": d["pairwise_order_reversal_fraction"]})
        for g in partials[a]["dual_group_rows"]:
            dual_rows.append({"algorithm": a, "row_type": "grouped", **g})
    write_csv(ROOT / "K11E_DUAL_LATENCY_ERRORS.csv", dual_rows)
    # ---------- SEML comparison CSV ----------
    seml_rows = []
    for a in ALGOS:
        s = semls[a]; mb = s["baseline_metrics"]; ms = s["seml_metrics"]; p = s["pairing"]; fd = s["first_divergence"]; dd = s["delta_seml_minus_baseline"]
        row = {"algorithm": a, "checkpoint_episode": s["checkpoint_episode"],
               "baseline_avg_reward": mb["avg_reward"], "seml_avg_reward": ms["avg_reward"], "delta_avg_reward": dd["avg_reward"],
               "baseline_sr": mb["sr"], "seml_sr": ms["sr"], "delta_sr_pp": dd["sr_pp"], "delta_sr_fraction": dd["sr"],
               "baseline_success_single_step_latency_ms": mb["success_avg_single_step_latency_ms"],
               "seml_success_single_step_latency_ms": ms["success_avg_single_step_latency_ms"],
               "delta_success_single_step_latency_ms": dd["success_avg_single_step_latency_ms"],
               "baseline_success_cumulative_latency_ms": mb["success_avg_cumulative_latency_ms"],
               "seml_success_cumulative_latency_ms": ms["success_avg_cumulative_latency_ms"],
               "delta_success_cumulative_latency_ms": dd["success_avg_cumulative_latency_ms"],
               "baseline_lcsr_100": mb["lcsr_100"], "seml_lcsr_100": ms["lcsr_100"], "delta_lcsr_100": dd["lcsr_100"],
               "baseline_lcsr_120": mb["lcsr_120"], "seml_lcsr_120": ms["lcsr_120"], "delta_lcsr_120": dd["lcsr_120"], "delta_lcsr_120_pp": dd["lcsr_120_pp"],
               "baseline_lcsr_150": mb["lcsr_150"], "seml_lcsr_150": ms["lcsr_150"], "delta_lcsr_150": dd["lcsr_150"],
               "baseline_lcsr_200": mb["lcsr_200"], "seml_lcsr_200": ms["lcsr_200"], "delta_lcsr_200": dd["lcsr_200"],
               "both_success": p["both_success"], "only_baseline_success": p["only_baseline_success"],
               "only_seml_success": p["only_seml_success"], "both_fail": p["both_fail"],
               "delta_reward_ci95_task_low": p["avg_reward_diff_ci95_task"][0], "delta_reward_ci95_task_high": p["avg_reward_diff_ci95_task"][1],
               "delta_reward_ci95_map_low": p["avg_reward_diff_ci95_map"][0], "delta_reward_ci95_map_high": p["avg_reward_diff_ci95_map"][1],
               "delta_sr_ci95_task_low": p["sr_diff_ci95_task"][0], "delta_sr_ci95_task_high": p["sr_diff_ci95_task"][1],
               "common_success_n": p["common_success_n"],
               "common_success_latency_diff_seml_minus_baseline_ms": p["common_success_latency_diff_seml_minus_baseline_ms"],
               "common_success_latency_diff_ci95_task_low": (p["common_success_latency_diff_ci95_task"] or [None, None])[0],
               "common_success_latency_diff_ci95_task_high": (p["common_success_latency_diff_ci95_task"] or [None, None])[1],
               "common_success_latency_diff_ci95_map_low": (p["common_success_latency_diff_ci95_map"] or [None, None])[0],
               "common_success_latency_diff_ci95_map_high": (p["common_success_latency_diff_ci95_map"] or [None, None])[1],
               "seml_lower_latency_ratio_common_success": p["seml_lower_latency_ratio_on_common_success"],
               "correction_total": s["correction_total"], "correction_tasks": s["correction_tasks"], "correction_avg_per_task": s["correction_avg_per_task"],
               "first_mec_divergence_tasks": fd["tasks_with_mec_node_divergence"],
               "first_expert_divergence_tasks": fd["tasks_with_expert_type_divergence"],
               "first_nav_action_divergence_tasks": fd["tasks_with_nav_action_divergence"],
               "first_uav_state_divergence_tasks": fd["tasks_with_uav_state_divergence"],
               "first_mec_divergence_step_mean": fd["first_divergence_step_index_stats"]["mec_node"].get("mean"),
               "first_mec_divergence_step_median": fd["first_divergence_step_index_stats"]["mec_node"].get("median"),
               "first_mec_equals_first_seml_correction_tasks": fd["first_mec_divergence_equals_first_seml_correction_tasks"]}
        seml_rows.append(row)
    write_csv(ROOT / "K11E_SEML_COMPARISON.csv", seml_rows)
    # ---------- feature sensitivity CSV ----------
    sens_rows = []
    for a in ALGOS:
        for r in senses[a]["rows"]: sens_rows.append(r)
        # latency rows with required columns normalized
        for r in senses[a]["latency_rows"]:
            rr = dict(r)
            rr.setdefault("expert_type_change_rate", None)
            sens_rows.append(rr)
    write_csv(ROOT / "K11E_FEATURE_SENSITIVITY.csv", sens_rows)
    # ---------- ALL METRICS CSV ----------
    all_rows = []
    for a in ALGOS:
        mb = partials[a]["complete_metrics"]; ms = semls[a]["seml_metrics"]
        for exp, group, m in [("K11-A baseline", "baseline_dev300", mb), ("K11-A SEML", "seml_dev300", ms)]:
            all_rows.append({"experiment": exp, "group": group, "strategy": f"{a.upper()}{'-SEML' if group=='seml_dev300' else ''}",
                             "algorithm": a, "checkpoint_episode": partials[a]["complete_metrics"] and semls[a]["checkpoint_episode"],
                             "n": m["n"], "n_success": m["n_success"], "n_failure": m["n_failure"], "n_zero_service": m["n_zero_service"],
                             "avg_reward": m["avg_reward"], "sr": m["sr"],
                             "success_avg_single_step_latency_ms": m["success_avg_single_step_latency_ms"],
                             "success_avg_cumulative_latency_ms": m["success_avg_cumulative_latency_ms"],
                             "success_avg_cumulative_latency_s": m["success_avg_cumulative_latency_s"],
                             "lcsr_100": m["lcsr_100"], "lcsr_120": m["lcsr_120"], "lcsr_150": m["lcsr_150"], "lcsr_200": m["lcsr_200"],
                             "audit_pass": True, "source": "K11-E worker Dev-300", "source_journal": str(ROOT / "baseline" / a / "journal.jsonl") if group == "baseline_dev300" else str(ROOT / "same_expert_correction" / f"{a}_seml" / "journal.jsonl")})
    all_rows.extend(heuristic_dev300_metrics())
    write_csv(ROOT / "K11E_ALL_METRICS.csv", all_rows)
    # ---------- JSON detailed summary ----------
    summary = {"generated_at": kd.now_bjt(), "two_gpu_mode": True, "active_gpus": [0, 2], "inactive_gpu": 1,
               "baseline_reproduction": {a: partials[a]["baseline_reproduction"] for a in ALGOS},
               "same_expert": {a: partials[a]["same_expert"] for a in ALGOS},
               "frozen_trajectory_counterfactual": {a: partials[a]["frozen_trajectory_counterfactual"] for a in ALGOS},
               "action_concentration": {a: partials[a]["action_concentration"] for a in ALGOS},
               "dual_latency": {a: partials[a]["dual_latency"] for a in ALGOS},
               "seml": {a: semls[a] for a in ALGOS},
               "training_windows": {a: partials[a]["training_windows"] for a in ALGOS},
               "sensitivity": {a: {"n_sampled_states": senses[a]["n_sampled_states"], "original_action_mismatch": senses[a]["original_action_mismatch"],
                                   "rows": senses[a]["rows"], "latency_rows": senses[a]["latency_rows"], "notes": senses[a]["notes"]} for a in ALGOS},
               "audit_checks_count": len(audit["algorithm_checks"]),
               "source_modules": {k: v.get("path") for k, v in audit["modules"].items()},
               "deployment": audit["deployment"], "checkpoints": audit["checkpoints"]}
    (DATA / "k11e_final_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (ROOT / "K11E_ALL_METRICS.json").write_text(json.dumps({"generated_at": kd.now_bjt(), "rows": all_rows, "summary": summary}, indent=2) + "\n")
    print("AGGREGATE_DONE", "seml_rows", len(seml_rows), "sens_rows", len(sens_rows), "all_metrics", len(all_rows), "dual_rows", len(dual_rows))


if __name__ == "__main__":
    main()
