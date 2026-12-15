#!/usr/bin/env python3
"""Verify all §29 required deliverable basenames exist and are non-empty."""
from __future__ import annotations
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
K6ROOT = HERE.parents[1]
REQUIRED = [
    # 29.1
    "K6_DYNAMIC_SR_EXPERIMENT_PLAN.md", "K6_DYNAMIC_SR_CODE_AUDIT.md",
    "K6_DYNAMIC_SR_SMOKE_TEST_REPORT.md", "K6_DYNAMIC_SR_EVALUATION_PROTOCOL.md",
    "K6_GPU_SCHEDULING_REPORT.md",
    # 29.2
    "K6_HISTORY_SR_STATE_AUDIT.md", "K6_HISTORY_SR_SENSITIVITY_REPORT.md",
    "K6_HISTORY_SR_CLOSED_LOOP_DIAGNOSTIC.md",
    "history_sr_action_sensitivity.csv", "history_sr_dev300_comparison.csv",
    "history_sr_action_sensitivity.png", "history_sr_dev300_4metrics.png",
    # 29.3
    "K6D_FIVE_ALGORITHMS_EFFECTIVE_CONFIG.md", "K6D_FIVE_ALGORITHMS_TREND_ANALYSIS.md",
    "K6D_FIVE_ALGORITHMS_FINAL_RESULTS.md", "k6d_five_algorithms_metrics.csv",
    "k6d_five_algorithms_ma100_3panel.png", "k6d_five_algorithms_ma100_3panel.pdf",
    "k6d_five_algorithms_regret_ma100.png",
    # 29.4
    "K6B_DYNAMIC_SR_DEV300_CHECKPOINT_SELECTION.md",
    "K6D_DEV300_CHECKPOINT_SELECTION.md", "K6B_OLD_VS_NEW_CHECKPOINT_COMPARISON.md",
    "k6b_dynamic_sr_dev300_checkpoint_metrics.csv", "k6d_dev300_checkpoint_metrics.csv",
    "K6B_DYNAMIC_SR_SELECTED_CHECKPOINT_MANIFEST.json",
    "K6D_SELECTED_CHECKPOINT_MANIFEST.json",
    # 29.5
    "K6B_DYNAMIC_SR_VAL_SEEN_RESULTS.md", "K6B_DYNAMIC_SR_VAL_UNSEEN_RESULTS.md",
    "K6B_DYNAMIC_SR_SEEN_VS_UNSEEN.md", "k6b_dynamic_sr_val_seen_8methods_metrics.csv",
    "k6b_dynamic_sr_val_unseen_8methods_metrics.csv",
    "k6b_val_seen_dynamic_sr_8methods_4metrics.png",
    "k6b_val_seen_dynamic_sr_8methods_4metrics.pdf",
    "k6b_val_unseen_dynamic_sr_8methods_4metrics.png",
    "k6b_val_unseen_dynamic_sr_8methods_4metrics.pdf",
    # 29.6
    "K6D_DYNAMIC_SR_VAL_SEEN_RESULTS.md", "K6D_DYNAMIC_SR_VAL_UNSEEN_RESULTS.md",
    "K6D_DYNAMIC_SR_SEEN_VS_UNSEEN.md", "k6d_dynamic_sr_val_seen_8methods_metrics.csv",
    "k6d_dynamic_sr_val_unseen_8methods_metrics.csv",
    "k6d_val_seen_dynamic_sr_8methods_4metrics.png",
    "k6d_val_seen_dynamic_sr_8methods_4metrics.pdf",
    "k6d_val_unseen_dynamic_sr_8methods_4metrics.png",
    "k6d_val_unseen_dynamic_sr_8methods_4metrics.pdf",
    # 29.7
    "K6_FIXED_STRATEGY_REUSE_AUDIT.md", "K6B_K6D_FIXED_STRATEGIES_COMPARISON.md",
    "K6B_OLD_VS_DYNAMIC_SR_EVALUATION_COMPARISON.md",
    "K6B_K6D_COMPREHENSIVE_COMPARISON.md",
    "k6b_seen_old_vs_dynamic_sr.png", "k6b_unseen_old_vs_dynamic_sr.png",
    "k6b_k6d_val_seen_comparison.png", "k6b_k6d_val_unseen_comparison.png",
    # 29.8
    "K6_DYNAMIC_SR_FINAL_REPORT.md", "K6_NEXT_STAGE_RECOMMENDATION.md",
    "K6_DYNAMIC_SR_CHECKPOINT_MANIFEST.json", "K6_DYNAMIC_SR_TASK_COMPLETION_MANIFEST.json",
    # extra §16/17/18 required plots
    "k6d_five_algorithms_reference_reward_ma100.png", "k6b_k6d_training_comparison.png",
    "k6b_dynamic_sr_seen_vs_unseen.png", "k6d_dynamic_sr_seen_vs_unseen.png",
]


def main():
    files = {}
    for p in K6ROOT.rglob("*"):
        if p.is_file():
            files.setdefault(p.name, []).append(p)
    missing = []; empty = []; found = {}
    for name in REQUIRED:
        ps = files.get(name, [])
        if not ps:
            missing.append(name)
        else:
            good = [p for p in ps if p.stat().st_size > 20]
            if not good:
                empty.append(name)
            found[name] = [str(p.relative_to(K6ROOT)) for p in good]
    out = {"n_required": len(REQUIRED), "n_found": len(found),
           "missing": missing, "empty": empty, "found": found,
           "all_present": not missing and not empty}
    (K6ROOT / "dynamic_sr_evaluation/reports/K6_DELIVERABLE_VERIFICATION.json").write_text(
        json.dumps(out, indent=1) + "\n")
    lines = ["# K6 交付文件核对", "",
             f"必需文件 {len(REQUIRED)}；找到且非空 {len(found)}；缺失 {len(missing)}；空文件 {len(empty)}。", ""]
    if missing:
        lines.append("缺失：")
        lines += [f"- `{m}`" for m in missing]
    else:
        lines.append("全部必需文件均存在且非空。")
    (K6ROOT / "dynamic_sr_evaluation/reports/K6_DELIVERABLE_VERIFICATION.md").write_text(
        "\n".join(lines) + "\n")
    print("VERIFY_DELIVERABLES all_present=", out["all_present"], "missing=", missing, "empty=", empty)
    return 0 if out["all_present"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
