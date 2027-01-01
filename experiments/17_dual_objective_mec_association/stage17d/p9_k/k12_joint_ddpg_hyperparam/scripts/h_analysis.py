#!/usr/bin/env python3
"""Stage2 unified four-group (H0-H3) analysis, 2x2 interaction effects, convergence efficiency."""
from __future__ import annotations
import json, math, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import h_common as hc

ALL = hc.ALL_GROUPS


def ff(v, n=6):
    try: return None if v is None else round(float(v), n)
    except Exception: return None


def load_all():
    diag = {}; last5 = {}; last1 = {}; win = {}; conv = {}
    for g in ALL:
        d = hc.read_json(hc.TRAINING / f"diagnostics_{g}.json", {}) or {}
        if not d: raise SystemExit(f"missing diagnostics_{g}.json; run h_export.py --group all after all training completes")
        diag[g] = d; last5[g] = d.get("last500", {}); last1[g] = d.get("last1000", {})
        win[g] = hc.read_json(hc.TRAINING / f"window_metrics_{g}.json", {}) or {}
        conv[g] = d.get("convergence_thresholds_M200", [])
    return diag, last5, last1, win, conv


def main():
    hc.ensure_dirs(); t0 = time.time()
    diag, last5, last1, win, conv = load_all()
    # unified window metrics
    wrows = []
    for g in ALL:
        for w in (win.get(g, {}).get("windows") or []):
            wrows.append({**w, "group": g, "Group": hc.LABELS[g]})
    hc.write_csv(hc.TRAINING / "window_metrics_all_groups.csv", wrows)
    hc.write_json_atomic(hc.TRAINING / "window_metrics_all_groups.json", {"time": hc.now_bjt(), "groups": ALL, "rows": wrows})
    # last500 / last1000 table
    for nm, src in (("last500_all_groups.csv", last5), ("last1000_all_groups.csv", last1)):
        rows = [{"group": g, "Group": hc.LABELS[g], **src[g]} for g in ALL]
        hc.write_csv(hc.TRAINING / nm, rows)
    # stability table
    stab_rows = []
    for g in ALL:
        d = last5[g]
        stab_rows.append({"group": g, "Group": hc.LABELS[g],
                          "last500_reward": d.get("avg_reward"), "last1000_reward": last1[g].get("avg_reward"),
                          "best500_reward": d.get("best500_reward"), "best500_start_episode": d.get("best500_start_episode"),
                          "best500_minus_last500": d.get("best500_minus_last500"), "last500_minus_prev500": d.get("last500_minus_prev500_reward"),
                          "M200_std_last1000": d.get("M200_std_last1000"), "M200_slope_last1000_per_ep": d.get("M200_slope_last1000_per_ep"),
                          "M200_max_drawdown_full": d.get("M200_max_drawdown_full"), "M200_max_drawdown_at_episode": d.get("M200_max_drawdown_at_episode"),
                          "persistent_late_degradation_flag": d.get("persistent_late_degradation_flag"), "hard_collapse_flag": d.get("hard_collapse_flag"),
                          "auc_reward_raw": d.get("auc_reward_raw"), "auc_reward_normalized": d.get("auc_reward_normalized"),
                          "numeric_divergence_flag": d.get("numeric_divergence_flag"), "nan_inf_numeric_count": d.get("nan_inf_numeric_count"),
                          "late_power_mean_last500_w": d.get("late_power_mean_last500_w"), "late_power_std_last500_w": d.get("late_power_std_last500_w"),
                          "late_bandwidth_mean_last500_mhz": d.get("late_bandwidth_mean_last500_mhz"), "late_bandwidth_std_last500_mhz": d.get("late_bandwidth_std_last500_mhz"),
                          "total_training_elapsed_sec": diag[g].get("total_training_elapsed_sec"), "gpu_sampler_peak_mb": (diag[g].get("gpu_memory") or {}).get("sampler_max_mb"),
                          "gpu_history_peak_mb": (diag[g].get("gpu_memory") or {}).get("history_gpu_peak_mb")})
    hc.write_csv(hc.TRAINING / "stability_metrics_all_groups.csv", stab_rows)
    hc.write_json_atomic(hc.TRAINING / "stability_metrics_all_groups.json", {"time": hc.now_bjt(), "rows": stab_rows})
    # convergence efficiency table
    conv_rows = []
    for g in ALL:
        for t in conv[g]:
            conv_rows.append({"group": g, "Group": hc.LABELS[g], "threshold": t["threshold"], "first_episode": t.get("first_episode"),
                              "first_global_step": (t.get("first_interactions_global_step") or {}).get("global_step") if isinstance(t.get("first_interactions_global_step"), dict) else None,
                              "first_updates": (t.get("first_updates") or {}).get("updates") if isinstance(t.get("first_updates"), dict) else None,
                              "first_elapsed_sec": (t.get("first_elapsed_sec") or {}).get("cumulative_elapsed_sec") if isinstance(t.get("first_elapsed_sec"), dict) else None,
                              "stable_200_episode_start": t.get("stable_200_episode_start"), "stable_200_confirm_episode": t.get("stable_200_confirm_episode"),
                              "stable_global_step": (t.get("stable_interactions_global_step") or {}).get("global_step") if isinstance(t.get("stable_interactions_global_step"), dict) else None,
                              "stable_updates": (t.get("stable_updates") or {}).get("updates") if isinstance(t.get("stable_updates"), dict) else None,
                              "stable_elapsed_sec": (t.get("stable_elapsed_sec") or {}).get("cumulative_elapsed_sec") if isinstance(t.get("stable_elapsed_sec"), dict) else None})
    hc.write_csv(hc.TRAINING / "convergence_efficiency_all_groups.csv", conv_rows)
    hc.write_json_atomic(hc.TRAINING / "convergence_efficiency_all_groups.json", {"time": hc.now_bjt(), "rows": conv_rows,
                          "definition": "first_episode: first episode where M200 rolling reward >= threshold; stable_200_episode_start: first episode starting 200 consecutive M200-window values >= threshold (stable_200_confirm_episode=run_start+199); global_step/updates/elapsed_sec evaluated at the corresponding episode."})
    # efficiency per group
    eff_rows = []
    for g in ALL:
        dg = diag[g]
        eff_rows.append({"group": g, "Group": hc.LABELS[g], "batch_size": (hc.CONFIG["h0_reference"] if g == "h0" else hc.group_cfg(g)).get("batch_size"),
                         "fixed_lr": (hc.CONFIG["h0_reference"] if g == "h0" else hc.group_cfg(g)).get("fixed_lr"),
                         "total_training_elapsed_sec": dg.get("total_training_elapsed_sec"),
                         "per1000_elapsed_sec": json.dumps(dg.get("per1000_elapsed_sec"), ensure_ascii=False),
                         "gpu_sampler_mean_mb": (dg.get("gpu_memory") or {}).get("sampler_mean_mb"), "gpu_sampler_max_mb": (dg.get("gpu_memory") or {}).get("sampler_max_mb"),
                         "gpu_history_peak_mb": (dg.get("gpu_memory") or {}).get("history_gpu_peak_mb"),
                         "total_episodes": 6000, "final_global_step": last5[g].get("global_step") if last5[g].get("global_step") else None,
                         "final_updates": last5[g].get("updates") if last5[g].get("updates") else None, "final_replay_size": last5[g].get("replay_size")})
    hc.write_csv(hc.TRAINING / "sample_efficiency_all_groups.csv", eff_rows)
    # resource energy all
    re_rows = []
    for g in ALL:
        rows = hc.load_csv(hc.TRAINING / f"resource_energy_{g}.csv")
        re_rows.extend(rows)
    if re_rows: hc.write_csv(hc.TRAINING / "resource_energy_all_groups.csv", re_rows, fieldnames=list(re_rows[0].keys()))
    # interaction analysis
    metric_defs = [
        ("last500_reward", "last500 avg reward", True, lambda g: last5[g].get("avg_reward")),
        ("last1000_reward", "last1000 avg reward", True, lambda g: last1[g].get("avg_reward")),
        ("sr_pct", "SR (%)", True, lambda g: last5[g].get("sr_pct")),
        ("success_single_step_latency_ms", "successful-task avg single-step latency (ms)", False, lambda g: last5[g].get("success_avg_single_step_latency_ms")),
        ("sle_train", "SLE_train", True, lambda g: last5[g].get("sle_train")),
        ("m200_reward_std_last1000", "M200 reward std (last1000)", False, lambda g: last5[g].get("M200_std_last1000")),
        ("normalized_auc", "normalized training AUC", True, lambda g: last5[g].get("auc_reward_normalized")),
        ("mean_power_w", "mean power (W)", False, lambda g: last5[g].get("mean_power_w")),
        ("mean_bandwidth_mhz", "mean bandwidth (MHz)", False, lambda g: last5[g].get("mean_bandwidth_mhz")),
        ("joint_sat95", "JointSat95", False, lambda g: last5[g].get("joint_sat95")),
    ]
    inter_rows = []; inter_json = {}
    for key, label, higher_better, fn in metric_defs:
        vals = {g: fn(g) for g in ALL}
        if any(v is None for v in vals.values()):
            inter_rows.append({"metric": key, "label": label, "direction": "higher_better" if higher_better else "lower_better", "H0": vals.get("h0"), "H1": vals.get("h1"), "H2": vals.get("h2"), "H3": vals.get("h3"), "note": "missing value"}); continue
        h0, h1, h2, h3 = vals["h0"], vals["h1"], vals["h2"], vals["h3"]
        d_bl = h1 - h0; d_bh = h3 - h2; d_lr64 = h2 - h0; d_lr128 = h3 - h1
        eff_b = ((h1 - h0) + (h3 - h2)) / 2.0; eff_lr = ((h2 - h0) + (h3 - h1)) / 2.0; interaction = h3 - h2 - h1 + h0
        row = {"metric": key, "label": label, "direction_improvement": "higher" if higher_better else "lower", "H0": h0, "H1": h1, "H2": h2, "H3": h3,
               "Delta_B_low_H1_minus_H0": d_bl, "Delta_B_high_H3_minus_H2": d_bh, "Delta_LR_64_H2_minus_H0": d_lr64, "Delta_LR_128_H3_minus_H1": d_lr128,
               "Effect_B_average": eff_b, "Effect_LR_average": eff_lr, "Interaction_H3_minus_H2_minus_H1_plus_H0": interaction,
               "interpretation": ("positive difference favors larger batch" if higher_better else "negative difference favors larger batch") + " for Delta_B; " + ("positive favors higher LR" if higher_better else "negative favors higher LR") + " for Delta_LR; interaction indicates non-additivity (positive = synergistic on raw scale, negative = antagonistic on raw scale).",
               "caveat": "single training seed descriptive 2x2 interaction only; not a statistically significant causal inference; overlapping rolling windows are not independent samples."}
        if key == "sr_pct":
            row["Delta_B_low_pp"] = d_bl; row["Delta_B_high_pp"] = d_bh; row["Delta_LR_64_pp"] = d_lr64; row["Delta_LR_128_pp"] = d_lr128
            row["Effect_B_pp"] = eff_b; row["Effect_LR_pp"] = eff_lr; row["Interaction_pp"] = interaction
        inter_rows.append(row); inter_json[key] = row
    hc.write_csv(hc.TRAINING / "interaction_analysis.csv", inter_rows)
    hc.write_json_atomic(hc.TRAINING / "interaction_analysis.json", {"time": hc.now_bjt(), "design": {"H0": {"batch": 64, "lr": 5e-5}, "H1": {"batch": 128, "lr": 5e-5}, "H2": {"batch": 64, "lr": 1e-4}, "H3": {"batch": 128, "lr": 1e-4}},
                                                                       "formulas": {"Delta_B_low": "H1-H0", "Delta_B_high": "H3-H2", "Delta_LR_64": "H2-H0", "Delta_LR_128": "H3-H1", "Effect_B": "[(H1-H0)+(H3-H2)]/2", "Effect_LR": "[(H2-H0)+(H3-H1)]/2", "Interaction": "H3-H2-H1+H0"},
                                                                       "metrics": inter_json, "rows": inter_rows,
                                                                       "caveat": "single training seed seed42; descriptive interaction only, not statistically significant causal conclusion; overlapping sliding windows are not independent samples."})
    unified = {"time": hc.now_bjt(), "groups": ALL, "labels": hc.LABELS, "last500": last5, "last1000": last1,
               "stability": {r["group"]: r for r in stab_rows}, "convergence": conv, "interaction": inter_json,
               "efficiency": {r["group"]: r for r in eff_rows}, "n_windows": 12, "windows": ["1-500", "501-1000", "1001-1500", "1501-2000", "2001-2500", "2501-3000", "3001-3500", "3501-4000", "4001-4500", "4501-5000", "5001-5500", "5501-6000"]}
    hc.write_json_atomic(hc.TRAINING / "unified_summary.json", unified)
    # report md
    def f(v, n=6): return "—" if v is None else f"{float(v):.{n}f}"
    L = ["# K12-Joint-DDPG-Hyperparam 四组统一训练分析报告（Stage2）", "", f"- 生成时间：{hc.now_bjt()}（北京时间）",
         "- 范围：仅训练/训练行为诊断/收敛与2×2交互作用分析；不包含Dev-300 C1及Val-Seen闭环测试。", "",
         "## 四组配置与末500轮核心指标", "",
         "| Group | Batch | LR | Last500 Reward | Last500 SR% | Single L(ms) | SLE_train | Last1000 Reward | Best500 Reward | M200 std(last1000) | M200 slope(last1000) | MaxDD | AUC_norm |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for g in ALL:
        d = last5[g]; cfg = hc.CONFIG["h0_reference"] if g == "h0" else hc.group_cfg(g)
        L.append(f"| {hc.LABELS[g]} | {cfg.get('batch_size')} | {cfg.get('fixed_lr')} | {f(d.get('avg_reward'), 6)} | {f(d.get('sr_pct'), 4)} | {f(d.get('success_avg_single_step_latency_ms'), 4)} | {f(d.get('sle_train'), 6)} | {f(last1[g].get('avg_reward'), 6)} | {f(d.get('best500_reward'), 6)} | {f(d.get('M200_std_last1000'), 6)} | {f(d.get('M200_slope_last1000_per_ep'), 8)} | {f(d.get('M200_max_drawdown_full'), 6)} | {f(d.get('auc_reward_normalized'), 6)} |")
    L += ["", "## 每500轮分阶段奖励/SR/时延", "", "| Group | Window | Reward | SR% | Single L(ms) | SLE_train | Mean P(W) | Mean B(MHz) | JointSat95 |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for w in wrows:
        L.append(f"| {w['Group']} | {w['window']} | {f(w.get('avg_reward'), 6)} | {f(w.get('sr_pct'), 2)} | {f(w.get('success_avg_single_step_latency_ms'), 2)} | {f(w.get('sle_train'), 4)} | {f(w.get('mean_power_w'), 4)} | {f(w.get('mean_bandwidth_mhz'), 3)} | {f(w.get('joint_sat95'), 4)} |")
    L += ["", "## 2×2 超参数交互作用（H0/H1/H2/H3）", "", "| 指标 | H0 | H1 | H2 | H3 | ΔB@5e-5 (H1-H0) | ΔB@1e-4 (H3-H2) | ΔLR@B64 (H2-H0) | ΔLR@B128 (H3-H1) | Effect_B | Effect_LR | Interaction |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in inter_rows:
        if r.get("note"): continue
        L.append(f"| {r['metric']} ({r['direction_improvement']} better) | {f(r['H0'], 6)} | {f(r['H1'], 6)} | {f(r['H2'], 6)} | {f(r['H3'], 6)} | {f(r['Delta_B_low_H1_minus_H0'], 6)} | {f(r['Delta_B_high_H3_minus_H2'], 6)} | {f(r['Delta_LR_64_H2_minus_H0'], 6)} | {f(r['Delta_LR_128_H3_minus_H1'], 6)} | {f(r['Effect_B_average'], 6)} | {f(r['Effect_LR_average'], 6)} | {f(r['Interaction_H3_minus_H2_minus_H1_plus_H0'], 6)} |")
    L += ["", "- 说明：以上为单训练种子(seed42)描述性2×2交互效应；重叠滑动窗口不构成独立样本，不将其解释为统计显著因果结论。SR变化百分点数值见 interaction_analysis.csv。", "",
          "## 输出文件", "",
          "- `training/unified_summary.json`, `training/window_metrics_all_groups.csv/json`, `training/last500_all_groups.csv`, `training/last1000_all_groups.csv`, `training/stability_metrics_all_groups.csv/json`, `training/convergence_efficiency_all_groups.csv/json`, `training/interaction_analysis.csv/json`, `training/sample_efficiency_all_groups.csv`, `training/resource_energy_all_groups.csv`", ""]
    hc.write_text_atomic(hc.REPORTS / "UNIFIED_TRAINING_ANALYSIS.md", "\n".join(L))
    print(json.dumps({"ok": True, "groups": ALL, "n_windows": len(wrows), "n_interaction": len(inter_rows), "elapsed": time.time() - t0}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
