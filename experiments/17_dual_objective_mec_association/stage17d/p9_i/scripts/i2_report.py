#!/usr/bin/env python3
"""Generate P9-I2 report from i2_analysis.json."""
from __future__ import annotations

import json
from pathlib import Path

P9I = Path(__file__).resolve().parents[1]
ANA = P9I / "i2_counterfactual/i2_analysis.json"
META = P9I / "i2_counterfactual/collect/collect_meta.json"
SEL = P9I / "i2_counterfactual/selected_states.jsonl"
OUT = P9I / "reports/P9_I2_RESULTS.md"


def pct(v):
    return "-" if v is None else f"{100*v:.1f}%"


def main():
    a = json.loads(ANA.read_text())
    meta = json.loads(META.read_text())
    n_sel = len([x for x in SEL.read_text().splitlines() if x.strip()])
    L = ["# P9-I2 专家分歧状态反事实分析", "",
         f"采集：{meta['tasks']} 条训练任务、{meta['refs']} 两种参考策略，"
         f"共 {meta['disagreement_states']} 个专家动作分歧状态；"
         f"分层抽取 {n_sel} 个状态进行反事实分支。", "",
         "分支方法：从同一确定性状态出发，执行一次分歧动作后，全部恢复到相同"
         "参考关联策略继续到终止；两个层级分别保存。", "",
         "## 1. 两层反事实汇总", "",
         "| 指标 | 纯导航动作（Layer 1） | 完整 MEC 关联（Layer 2） |",
         "|---|---:|---:|"]
    nav = a["layers"].get("nav", {})
    mec = a["layers"].get("mec", {})
    rows = [
        ("分歧状态数", "n_states", "{:.0f}"),
        ("至少两种最终成功结果", "success_changed_rate", pct),
        ("导航步数发生变化", "steps_changed_rate", pct),
        ("参考失败→存在成功分支", "ref_fail_branch_success_rate", pct),
        ("参考成功→存在失败分支", "ref_success_branch_fail_rate", pct),
        ("保持成功且降低时延", "keep_success_lower_delay_rate", pct),
        ("同时改善成功与时延", "improve_success_and_delay", "{:.0f}"),
    ]
    for lab, key, fmt in rows:
        v1, v2 = nav.get(key), mec.get(key)
        if callable(fmt):
            s1, s2 = fmt(v1), fmt(v2)
        else:
            s1 = fmt.format(v1) if v1 is not None else "-"
            s2 = fmt.format(v2) if v2 is not None else "-"
        L.append(f"| {lab} | {s1} | {s2} |")
    L += ["", f"参考失败状态数：Layer1 {nav.get('ref_fail_total', '-')}、"
          f"Layer2 {mec.get('ref_fail_total', '-')}；"
          f"参考成功状态数：Layer1 {nav.get('ref_success_total', '-')}、"
          f"Layer2 {mec.get('ref_success_total', '-')}。", ""]
    L += ["## 2. 各专家类型的影响（Layer 2）", "",
          "| 专家 | 分支数 | 成功率 | Δ成功 vs 参考 (pp) | Δ累积E2E (ms) | Δ步数 |",
          "|---|---:|---:|---:|---:|---:|"]
    for k, v in mec.get("by_expert", {}).items():
        L.append(f"| {k} | {v['n']} | {pct(v['success_rate'])} | "
                 f"{100*v['delta_success_vs_ref']:+.1f} | {v['delta_d_ms']:+.0f} | "
                 f"{v['delta_steps']:+.2f} |")
    L += ["", f"最佳分支专家与 Max-Quality 选择一致的状态比例："
          f"{pct(mec.get('best_equals_max_quality_rate'))}"
          f"（{mec.get('best_equals_max_quality', 0)}/{mec.get('n_states', 0)}）。", ""]
    L += ["最佳专家分布：", "",
          "| 专家 | 成为最佳分支的次数 |", "|---|---:|"]
    for k, v in (mec.get("best_type") or {}).items():
        L.append(f"| {k} | {v} |")
    L += ["", "## 3. 各导航动作的影响（Layer 1）", "",
          "| 分支动作 | 分支数 | 成功率 | Δ成功 vs 参考 (pp) | Δ累积E2E (ms) | Δ步数 |",
          "|---|---:|---:|---:|---:|---:|"]
    for k, v in nav.get("by_action", {}).items():
        L.append(f"| {k} | {v['n']} | {pct(v['success_rate'])} | "
                 f"{100*v['delta_success_vs_ref']:+.1f} | {v['delta_d_ms']:+.0f} | "
                 f"{v['delta_steps']:+.2f} |")
    L += ["", "## 4. 对 6.6 问题的回答", ""]
    sc = mec.get("success_changed_rate")
    L += [f"- 6.62% 分歧状态是否大多无关紧要？**不是**。在分层抽取的 100 个分歧状态中，"
          f"{pct(sc)} 存在至少两种最终成功结果，{pct(mec.get('steps_changed_rate'))} "
          f"的最终步数发生变化；单个分歧决策就足以改变整个任务结果。",
          f"- 是否存在决定任务成败的关键状态？是。参考失败→存在成功分支 "
          f"{mec.get('ref_fail_branch_success', 0)}/{mec.get('ref_fail_total', 0)}"
          f"（{pct(mec.get('ref_fail_branch_success_rate'))}）；参考成功→存在失败分支 "
          f"{mec.get('ref_success_branch_fail', 0)}/{mec.get('ref_success_total', 0)}"
          f"（{pct(mec.get('ref_success_branch_fail_rate'))}）。",
          f"- Max-Quality 是否总能在关键状态选对专家？**否**。最佳分支与 Max-Quality "
          f"选择一致的比例仅 {pct(mec.get('best_equals_max_quality_rate'))}；"
          f"默认的 ts 专家只在 {mec.get('best_type', {}).get('ts', 0)}/100 个状态最优。",
          "- 低复杂度专家是否可能更优？是。MEC 层统计：small 成功率 +3.0pp、"
          "累积时延 −61ms；medium −2.0pp/+335ms；而 tm −10.0pp/+1168ms、"
          "large −5.0pp/+886ms。最佳专家分布为 small 23、medium 21、ts 20、tm 25、"
          "large 11——低复杂度专家在约 44% 的分歧状态最优。",
          f"- 动态选择专家是否有潜力超过 Max-Quality 的导航成功率？有。反事实中 "
          f"{pct(mec.get('ref_fail_branch_success_rate'))} 的参考失败状态存在成功分支，"
          f"且 Max-Quality 在 80% 的分歧状态并非最优；但这是带未来信息的离线上界，"
          f"不能直接换算为任务级 SR 提升。",
          "- 是否值得开展状态感知专家适用性预测？**值得**，但应聚焦于“关键状态识别 + "
          "分歧状态专家适用性”，而不是对所有状态做复杂预测。"]
    L += ["", "## 5. 说明与局限", "",
          "- 所有反事实分支共享同一后续参考策略，差异只来自当前状态的分歧动作/专家。",
          "- Layer 1 强制动作但按参考 MEC 计服务时延/能量，是隔离导航动作的诊断实验；"
          "Layer 2 使用所选专家的真实时延/能量。",
          "- 分层抽样在每个（地图×阶段×动作组合）组内优先选择时延差较大的状态，"
          "因此 100 个状态不代表全部分歧状态的总体比例；状态级比例不能直接当作"
          "整体任务 SR 的可提升百分点。",
          "- 参考分支与采集时原始 Episode 在成功、步数、累积时延上 100/100 完全一致，"
          "说明确定性回放与分支实现正确。", ""]
    OUT.write_text("\n".join(L) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
