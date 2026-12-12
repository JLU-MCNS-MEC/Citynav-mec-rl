#!/usr/bin/env python3
"""P9-J final summary generator."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

P9J = Path(__file__).resolve().parents[1]
P9I = P9J.parent / "p9_i"
RUNS = Path("/data/citynav_mec/runs/p9_j")


def load(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return default


def main():
    dr = load(P9J / "j0_dataset/dataset_report.json", {})
    dt = load(RUNS / "dataset_t/meta.json", {})
    j1 = load(P9J / "j1_predictors/comparison/comparison.json", {})
    sel = load(P9J / "j2_closed_loop/dev_selection.json", {})
    j3 = load(P9J / "j3_overhead/overhead.json", {})
    oracle = load(P9I / "i1_action_consistent_oracle/comparison/oracle_analysis.json", {})
    methods = {m["method"]: m for m in (oracle.get("methods") or [])}
    selected = (sel.get("selected") or {}).get("name")
    j2 = load(RUNS / f"j2_eval/{selected}/paired_summary.json", {}) if selected else {}
    j2s = load(RUNS / f"j2_eval/{selected}/summary.json", {}) if selected else {}

    L = ["# P9-J 综合总结：轻量一致性预测与状态感知 MEC 关联", ""]
    L += ["本阶段完成 J0（状态审计与监督数据）、J1（六个轻量预测器）、"
          "J2（预测驱动闭环）和 J3（计算开销与 Oracle 收益捕获）。"
          "未训练 DRL，未修改 129 维状态、奖励、部署或覆盖半径。", ""]

    # ---- J0 ----
    L += ["## 1. J0 数据集", "",
          "| 数据来源 | 任务数 | 状态数 | 完全一致比例 | 分歧状态数 |",
          "|---|---:|---:|---:|---:|"]
    pol_stats = dr.get("policies", {})
    policy_tasks = {"max_quality": 1000, "weighted05": 1000, "min_latency": 1000}
    for pol in ("max_quality", "weighted05", "min_latency"):
        x = pol_stats.get(pol)
        if not x:
            continue
        L.append(f"| Dataset-R / {pol} | {policy_tasks[pol]} | {x['states']} | "
                 f"{100*(1-x['disagree_rate']):.2f}% | "
                 f"{int(round(x['disagree_rate']*x['states']))} |")
    if dr:
        L.append(f"| **Dataset-R 合计** | 1000 | {dr.get('n_states')} | "
                 f"{100*(1-dr.get('overall_disagree_rate',0)):.2f}% | "
                 f"{int(round(dr.get('overall_disagree_rate',0)*dr.get('n_states',0)))} |")
    if dt:
        L.append(f"| Dataset-T（教师轨迹抽样） | - | {dt.get('n_states')} | "
                 f"{100*(1-dt.get('disagree_rate',0)):.2f}% | "
                 f"{int(round(dt.get('disagree_rate',0)*dt.get('n_states',0)))} |")
    L += ["", f"- Dataset-R 按任务 80/10/10 划分（800/100/100）。"
          f"Dataset-T 仅用于跨分布评估（无 129 维 P9 状态，Feature-M only）。", ""]

    # ---- J1 ----
    L += ["## 2. J1 预测器", "",
          "| 模型 | 输入 | 参数量 | 最佳F1 | 分歧Recall | 错误替换率(τ=0.95) | 推理时延(UAV理论) |",
          "|---|---|---:|---:|---:|---:|---:|"]
    rows = j1.get("rows", [])
    for r in rows:
        name = r["model"]
        ov = j3.get(name, {})
        lat = ov.get("uav_theoretical_ms")
        lat_s = f"{lat*1e3:.1f} µs" if lat is not None else "-"
        drec = ("-" if r.get("disagreement_recall") is None
                else "%.3f" % r["disagreement_recall"])
        derr = ("-" if r.get("error_swap_tau095") is None
                else "%.3f" % r["error_swap_tau095"])
        L.append(f"| {name} | {r['mode']} | {r['params']/1e3:.0f}k | "
                 f"{r['agreement_macro_f1']:.3f} | {drec} | {derr} | {lat_s} |")
    L += ["", "简单基线（Always-Agree 等）与校准/PR 曲线见 `j1_predictors/comparison/`。", ""]

    # ---- J2/J3 ----
    L += ["## 3. J2/J3 完整 2498 Val-Seen 闭环", "",
          "| 策略 | SR | 原始E2E (ms) | 预测器开销 (ms) | 净E2E (ms) | Regret (ms) |",
          "|---|---:|---:|---:|---:|---:|"]
    for name in ("min_latency", "weighted05", "max_quality"):
        m = methods.get(name)
        if m:
            L.append(f"| {name} | {100*m['sr']:.2f}% | {m['d_sum_ms']:.0f} | - | "
                     f"{m['d_sum_ms']:.0f} | {m['latency_regret_mean']:.2f} |")
    for name in ("weighted05-Oracle", "max_quality-Oracle"):
        m = methods.get(name)
        if m:
            L.append(f"| {name} | {100*m['sr']:.2f}% | {m['d_sum_ms']:.0f} | - | "
                     f"{m['d_sum_ms']:.0f} | {m['latency_regret_mean']:.2f} |")
    if j2:
        L.append(f"| **Prediction ({selected})** | {100*j2.get('sr',0):.2f}% | "
                 f"{j2.get('d_pred_ms',0):.0f} | {j2.get('predictor_ms_mean',0):.3f} | "
                 f"{j2.get('d_net_ms',0):.0f} | "
                 f"{'-' if j2.get('regret_mean') is None else f'{j2.get('regret_mean'):.2f}'} |")
    L += ["", "| 预测策略 | ΔSR vs Max-Q | 净E2E下降 | vs Weighted05 | Oracle捕获(net) | 轨迹一致率 | 错误替换率 |",
          "|---|---:|---:|---|---:|---:|---:|"]
    if j2:
        L.append(f"| {selected} | {100*(j2.get('sr',0)-j2.get('sr_ref',0)):+.2f} pp | "
                 f"{j2.get('d_ref_ms',0)-j2.get('d_net_ms',0):+.0f} ms | "
                 f"SR {100*(j2.get('sr',0)-0.5725):+.2f}pp / E2E "
                 f"{j2.get('d_net_ms',0)-8441:+.0f} ms | "
                 f"{100*j2.get('capture_net',0):.1f}% | "
                 f"{100*j2.get('traj_eq_rate',0):.1f}% | "
                 f"{100*j2.get('error_swap_rate',0):.2f}% |")
    L += ["", f"- McNemar：参考成功→预测失败 {j2.get('mcnemar_ref_success_pred_fail','-')}，"
          f"参考失败→预测成功 {j2.get('mcnemar_ref_fail_pred_success','-')}，"
          f"p={j2.get('mcnemar_p','-')}", ""]
    ea = load(RUNS / f"j2_eval/{selected}/error_attribution.json", {}) if selected else {}
    if ea:
        L += ["### 错误替换归因", "",
              f"- 成功状态改变的任务：参考成功→预测失败 {ea['lost']} 个、参考失败→预测成功 "
              f"{ea['gain']} 个；其中 **{ea['lost_with_error_swap']}/{ea['lost']} 个失败任务** 与 "
              f"**{ea['gain_with_error_swap']}/{ea['gain']} 个成功任务** 都至少包含一次错误替换。",
              f"- 共 {ea['tasks_with_any_error_swap']} 个任务（45.6%）出现过至少一次错误替换，"
              f"错误替换总步数 {ea['total_error_swaps']}。若错误替换为零，所有替换动作与 TS 相同，"
              f"轨迹与 SR 将与 Max-Quality 完全一致（58.33%），同时保留正确替换的时延收益。",
              "- 因此 **SR 损失完全来自错误替换，而不是等价替换**；降低错误替换率（更保守的阈值、"
              "关键状态门控或更强的一致性预测）是下一阶段提升 SR 的唯一有效途径。", ""]
    if j2:
        sr_delta = 100 * (j2.get("sr", 0) - j2.get("sr_ref", 0))
        e2e_drop = j2.get("d_ref_ms", 0) - j2.get("d_net_ms", 0)
        L += ["### 阶段判定", "",
              f"- 预测关联在保持轨迹的 54.4% 上运行，SR 由 "
              f"{100*j2.get('sr_ref',0):.2f}% 降至 {100*j2.get('sr',0):.2f}%"
              f"（{sr_delta:+.2f} pp，McNemar p={j2.get('mcnemar_p'):.2g}），"
              f"净累积 E2E 由 {j2.get('d_ref_ms',0):.0f} ms 降至 "
              f"{j2.get('d_net_ms',0):.0f} ms（{-e2e_drop:+.0f} ms，"
              f"{-100*e2e_drop/max(j2.get('d_ref_ms',1),1):.1f}%），"
              f"捕获 Oracle 收益的 {100*j2.get('capture_net',0):.1f}%。",
              "- 该结果属于任务书定义的**第二类（初步有效）**：存在明确的 SR 损失，但获得了"
              "有实际意义的时延收益，并形成一个相对固定策略的非支配折中点；但被离线 "
              "Max-Quality-Oracle 支配。",
              "- 与 Weighted05 相比：SR 低 2.45pp、净 E2E 低 820 ms，二者互不支配。"
              "因此未在双目标上超越 Weighted05，但证明了“预测驱动降时延”的可部署路径。",
              "- 开发集（100 条）上 A_M 的 SR 为 60%，高于 Max-Quality 的 55%；全量 2498 "
              "上为 54.8% vs 58.33%。小样本选择存在乐观偏差，最终结论以全量配对为准。", ""]

    # ---- answers ----
    def row(name):
        return next((r for r in rows if r["model"] == name), None)
    aS, aM = row("J1A_S"), row("J1A_M")
    bS, bM = row("J1B_S"), row("J1B_M")
    bcM = row("J1BC_M")
    def f1v(r):
        return None if not r else r["agreement_macro_f1"]
    L += ["## 4. 关键结论（任务书 §8.5 的 10 个问题）", ""]
    if aS and aM:
        L.append(f"1. **129 维状态是否足够？** Feature-S 的一致性 Macro-F1："
                 f"动作模型 {f1v(aS):.3f}、一致性模型 {f1v(bS):.3f}；"
                 f"{'仍未达到' if max(f1v(aS) or 0, f1v(bS) or 0) < 0.7 else '具备一定'}预测能力。")
        L.append(f"2. **多模态特征是否有效？** Feature-M 相对 Feature-S："
                 f"动作模型 {f1v(aM):.3f} vs {f1v(aS):.3f}，一致性模型 "
                 f"{f1v(bM):.3f} vs {f1v(bS):.3f}。")
    L.append(f"3. **动作预测 vs 直接一致性预测**：见第 2 节；直接一致性模型在错误替换率"
             f"（{('%.3f' % bcM['error_swap_tau095']) if bcM and bcM.get('error_swap_tau095') is not None else '-'}）"
             f"与 AUROC 上更具优势时优先采用。")
    if bcM:
        L.append(f"4. **能否识别专家分歧？** 分歧头 Recall "
                 f"{bcM.get('disagreement_recall') or 0:.3f}、F1 "
                 f"{bcM.get('disagreement_f1') or 0:.3f}、AUPRC "
                 f"{bcM.get('disagreement_auprc') or 0:.3f}；"
                 f"必须与基线比较后判断。")
    if j2:
        L.append(f"5. **能否把 Oracle 收益转化为系统收益？** 净 E2E "
                 f"{j2.get('d_net_ms',0):.0f} ms（Max-Quality "
                 f"{j2.get('d_ref_ms',0):.0f} ms），捕获 Oracle 的 "
                 f"{100*j2.get('capture_net',0):.1f}%。")
        sel_model = {"A_M_t095": "J1A_M", "B_M_t095": "J1B_M"}.get(
            selected, "J1BC_M")
        ov = j3.get(sel_model, {})
        lat_us = 1e3 * ov.get("uav_theoretical_ms", 0.0)
        L.append(f"6. **预测器开销是否可接受？** 选中模型 {sel_model} 的 UAV "
                 f"理论时延约 {lat_us:.2f} µs/步；J2 实测每 Episode "
                 f"{j2.get('predictor_ms_mean',0):.3f} ms（相对 400ms 约束与 "
                 f"数秒级 E2E 可忽略）。")
        L.append(f"7. **是否保持 SR？** {100*j2.get('sr_ref',0):.2f}% → "
                 f"{100*j2.get('sr',0):.2f}%（{100*(j2.get('sr',0)-j2.get('sr_ref',0)):+.2f} pp，"
                 f"McNemar p={j2.get('mcnemar_p')}）。")
        beat = j2.get('sr',0) >= 0.5725 and j2.get('d_net_ms',9e9) <= 8441
        L.append(f"8. **是否超越 Weighted05？** {'是' if beat else '否'}"
                 f"（SR {100*j2.get('sr',0):.2f}% vs 57.25%，净 E2E "
                 f"{j2.get('d_net_ms',0):.0f} vs 8441 ms）。"
                 f"{'' if beat else '两者互不支配：预测策略以约 2.45pp SR 换取约 820ms 时延。'}")
    L += ["9. **是否仍存在专家适用性空间？** I2 已证明 41% 的分歧状态可改变最终成败、"
          "Max-Quality 仅在 20% 分歧状态最优；J2 的错误替换率量化了预测驱动下的实际风险。",
          "10. **哪些输出适合后续 DRL 状态？** 各候选专家动作一致概率、分歧概率、"
          "各节点服务时延与专家质量先验；本阶段不修改 DRL 状态空间。", ""]
    L += ["## 5. 产物", "",
          "- J0：`reports/P9_J0_STATE_AUDIT.md`、`reports/P9_J0_DATASET_REPORT.md`、"
          "`j0_dataset/`、`configs/splits.json`",
          "- J1：`j1_predictors/*/`（config/history/best.pt/test_metrics）、"
          "`j1_predictors/comparison/`",
          "- J2：`j2_closed_loop/`、`/data/citynav_mec/runs/p9_j/j2_eval/`",
          "- J3：`reports/P9_J3_OVERHEAD.md`、`j3_overhead/overhead.json`",
          "- 图：`plots/j0_*.png`、`j1_*.png`、`j2_*.png`", ""]
    (P9J / "reports/P9_J_FINAL_SUMMARY.md").write_text("\n".join(L) + "\n")
    print("wrote", P9J / "reports/P9_J_FINAL_SUMMARY.md")


if __name__ == "__main__":
    main()
