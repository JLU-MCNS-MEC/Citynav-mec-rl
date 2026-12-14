#!/usr/bin/env python3
"""Generate final synthesis reports for the K6 extension stage."""
from __future__ import annotations

import csv
import json
from pathlib import Path

P9K = Path(__file__).resolve().parents[3]
BASE = P9K / "k6_reward_weight_ablation"
LOGD = Path("/data/citynav_mec/logs/p9_k6ext")


def main():
    val = json.loads((BASE / "k6b_val_seen_evaluation/reports/val_seen_summary.json").read_text())
    entries = {e["method"]: e for e in val["entries"]}
    best = val["best"]
    selw = json.loads((LOGD / "selected_weight.json").read_text())
    selc = json.loads((LOGD / "selected_checkpoints.json").read_text())["selected"]
    # selected SAC reports
    (BASE / "selected_sac_validation/reports/K6_SELECTED_SAC_TRAINING_REPORT.md").write_text(
        "# 选中权重下的追加 SAC 训练\n\n"
        "**未启动。** K6-D/E/F 自动筛选未产生满足全部预注册条件的配置"
        "（K6-D 通过训练全部条件且 Dev-300 SR 提升，但 Dev-300 E2E 8186 ms 超过 "
        "1.25×K6-B 基线 7979 ms 约2.6%；K6-E/F 的训练与 Dev-300 E2E 均超限）。"
        "按用户要求未强行选择，SAC 训练与后续 Dev-300 验证均未执行。"
        "详见 `../../k6_def_extension/reports/K6_DEF_WEIGHT_SELECTION_REPORT.md`。\n")
    (BASE / "selected_sac_validation/reports/K6_SELECTED_DQN_SAC_COMPARISON.md").write_text(
        "# 选中权重的 DQN/SAC 对比\n\n未启动追加 SAC，因此无 DQN/SAC 对比结果。\n")

    # Extract full trend sections for five algorithms
    trend = (BASE / "k6_def_extension/reports/K6_DEF_TREND_ANALYSIS.md").read_text()
    parts = ["# K6-B 五算法 500-Episode 趋势分析", ""]
    for head in ("## K6-B-TD3", "## K6-B-DDPG", "## K6-B-PPO"):
        i = trend.find(head)
        if i >= 0:
            j = trend.find("\n## ", i + 3)
            parts.append(trend[i:j if j > 0 else len(trend)].strip() + "\n")
    i = trend.find("## K6-B 五算法同阶段对比")
    if i >= 0:
        parts.append(trend[i:].strip() + "\n")
    parts.append("DQN/SAC 的 500 窗口见 `../../k6_reward_weight_ablation/reports/K6_TREND_ANALYSIS.md`；"
                 "汇总 CSV 见 `k6b_five_algorithms_metrics.csv`。")
    (BASE / "k6b_five_algorithm_training/reports/K6B_FIVE_ALGORITHMS_TREND_ANALYSIS.md").write_text(
        "\n".join(parts) + "\n")

    # Five algo final rows
    rows = list(csv.DictReader((BASE / "k6b_five_algorithm_training/reports/"
                                "k6b_five_algorithms_metrics.csv").open()))
    def fmt_row(alg, win="last500"):
        r = next(x for x in rows if x["run"] == f"K6-B-{alg}" and x["window"] == win)
        return (f"{alg} SR {float(r['sr'])*100:.1f}%，Ref {float(r['ref']):.4f}，"
                f"E2E {float(r['e2e']):.0f} ms，Regret {float(r['regret']):.1f} ms")

    lines = ["# K6 拓展阶段最终报告", "",
             "日期：2026-12-15。范围：K6-D/E/F 权重拓展（DQN）、K6-B 五算法补全"
             "（新增 TD3/DDPG/PPO）、Dev-300 checkpoint 选择、Val-Seen 2498 条"
             "八方法闭环评测。未启动 K8。", "",
             "## 1. 训练结果（last 500 Episodes）", ""]
    for g in "DEF":
        m = selw["metrics"][g]["last500"]
        lines.append(f"- K6-{g}-DQN：SR {m['sr']*100:.1f}%，Fixed Ref {m['ref']:.4f}，"
                     f"E2E {m['e2e']:.0f} ms，Regret {m['regret']:.1f} ms。")
    for a in ("DQN", "SAC", "TD3", "DDPG", "PPO"):
        lines.append(f"- K6-B-{a}：{fmt_row(a)}。")
    lines += ["", "## 2. Dev-300 checkpoint 选择", ""]
    for a in ("dqn", "sac", "td3", "ddpg", "ppo"):
        p = selc[a]
        lines.append(f"- {a.upper()}：ep{p['episode']}，K6-B Reward "
                     f"{p['metrics']['k6b_reward']:.4f}，SR {p['metrics']['sr']*100:.1f}%，"
                     f"E2E {p['metrics']['e2e_ms']:.0f} ms。")
    lines += ["", "## 3. Val-Seen 2498 条最终闭环结果（八方法）", "",
              "| 方法 | 类型 | Ckpt | 平均奖励 | SR | 成功数 | 平均累积E2E ms | SR加权E2E ms |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for e in val["entries"]:
        lines.append(f"| {e['method']} | {e['type']} | "
                     f"{('ep'+str(e['checkpoint'])) if e['checkpoint'] is not None else '固定'} | "
                     f"{e['k6b_reward']:.4f} | {e['sr']*100:.2f}% | {e['n_success']}/2498 | "
                     f"{e['e2e_ms']:.0f} | {e['sr_weighted_e2e_ms']:.0f} |")
    best_method = best
    lines += ["", f"最优：平均奖励 {best_method['reward']}；SR {best_method['sr']}；"
              f"平均累积E2E {best_method['e2e']}；SR加权E2E {best_method['sr_e2e']}。", "",
              "## 4. 关键问题回答", ""]
    d_last = selw["metrics"]["D"]["last500"]
    import csv as _csv
    drl_names = ["DQN", "SAC", "TD3", "DDPG", "PPO"]
    fixed_names = ["min_latency", "max_quality", "weighted05"]
    drl_best_reward = max(drl_names, key=lambda m: entries[m]["k6b_reward"])
    fixed_best_reward = max(fixed_names, key=lambda m: entries[m]["k6b_reward"])
    lines += [
        f"1. K6-D/E/F 中最均衡的是 K6-D（SR {d_last['sr']*100:.1f}%、Ref {d_last['ref']:.4f}、"
        f"E2E {d_last['e2e']:.0f} ms；E/F SR 更高但 E2E 更大），但按预注册规则仍因 Dev-300 "
        "E2E 超限未通过。",
        "2. 提高 SR 权重确实在 D/E/F 上提升了 SR（last500 51.2%–54.0% vs K6-B-DQN 44.0%），"
        "训练过程中 E2E 从首500局大幅下降（12.1–12.8 s → 8.9–11.9 s），时延学习未消失，"
        "但相对 K6-B 的绝对时延更高、Fixed Ref 略低。",
        "3. 相比 K6-B-DQN，D/E/F 的 Fixed Ref 学习仍上升（0.80–0.81 → 0.82–0.85），"
        "但后期 SR 波动明显（E/F 及 D 的末100局回落），未表现出更稳定的联合优化。",
        "4. 无权重满足预注册全部条件，未启动追加 SAC；若后续放宽时延上限，K6-D 是最接近"
        "均衡的候选。",
        "5. 追加 SAC 未启动，无法验证是否复现 DQN 改善。",
        "6. K6-B 五算法均完成5000并表现出学习：DQN/SAC 的 Fixed Ref 最高且 SR 相对较好；"
        "TD3/DDPG/PPO 的 E2E 与 Regret 明显下降但末段 SR 偏低。last500：" +
        "；".join(fmt_row(a) for a in drl_names) + "。",
        "7. Val-Seen 真实闭环见上表；五算法平均奖励 "
        f"{', '.join(a + ' ' + format(entries[a]['k6b_reward'], '.4f') for a in drl_names)}。",
        f"8. 五 DRL 与固定策略对比：DRL 最高平均奖励为 {drl_best_reward} "
        f"({entries[drl_best_reward]['k6b_reward']:.4f})，低于固定策略最高的 "
        f"{fixed_best_reward} ({entries[fixed_best_reward]['k6b_reward']:.4f})"
        f" 与 weighted05 ({entries['weighted05']['k6b_reward']:.4f})，仅高于 max_quality "
        f"({entries['max_quality']['k6b_reward']:.4f})。全 DRL 的 SR 最高为 DQN "
        f"{entries['DQN']['sr']*100:.2f}%，低于三种固定策略（min_latency 48.24%、"
        "weighted05 57.25%、max_quality 58.33%）。SAC 的平均累积 E2E 5929 ms 为八方法"
        "最低（略优于 min_latency 6429 ms），但 SR 加权 E2E 15381 ms 仍高于 min_latency "
        "13327 ms 与 weighted05 14746 ms；DRL 学到了较低时延，但未能同时取得高 SR。",
        f"9. 平均奖励最高：{best['reward']}（{entries[best['reward']]['k6b_reward']:.4f}）。",
        f"10. SR 最高：{best['sr']}（{entries[best['sr']]['sr']*100:.2f}%）。",
        f"11. 平均累积 E2E 最低：{best['e2e']}（{entries[best['e2e']]['e2e_ms']:.0f} ms）。",
        f"12. SR 加权平均累积 E2E 最低：{best['sr_e2e']}（{entries[best['sr_e2e']]['sr_weighted_e2e_ms']:.0f} ms）。",
        "13. 不建议继续向更高 SR 权重扫描：0.30–0.50 已显示 SR 上升伴随 E2E/Regret 上升且 "
        "Ref 下降，应先解决 SR-时延权衡与末段稳定性。",
        "14. 暂不恢复 164 维消融：K5(164) 相对 K6(159) 未显示稳定收益，本次无相反证据。",
        "15. 局限性：仅 Seed=42；评测状态历史SR通道固定为共同先验0.5、K6-B 奖励按原始任务"
        "顺序离线重算（策略不依赖该顺序，但与训练期动态 sr_base 输入略有差异）；"
        "组间百分点差异未做统计显著性检验，不夸大细小差异。",
    ]
    (BASE / "k6_def_extension/reports/K6_EXTENDED_FINAL_REPORT.md").write_text(
        "\n".join(lines) + "\n")
    rec = ["# K6 拓展阶段下一步建议", "",
           "1. 保留 159 维与 K6 历史SR加权奖励作为基线；固定 K6-B-DQN/SAC 有较好联合表现，"
           "但 Val-Seen 上固定策略 weighted05/max_quality 仍具优势（见综合对比）。",
           "2. 若继续权重研究，优先做 K6-D 与 K6-B 的多 Seed 复现，并明确时延可接受上限；"
           "不建议盲目继续提高 SR 权重。",
           "3. 关注 D/E/F 的末段 SR 退化与 TD3/DDPG/PPO 的低SR-低E2E漂移：下一步应研究"
           "成功信号信用分配/停止行为，而非仅改权重。",
           "4. 对五算法结果先做多 Seed 复现，再讨论是否扩展到更多算法或状态空间消融。",
           "5. 不自动启动 K8；等待用户新指令。"]
    (BASE / "k6_def_extension/reports/K6_NEXT_STAGE_RECOMMENDATION.md").write_text(
        "\n".join(rec) + "\n")
    print("wrote final reports")


if __name__ == "__main__":
    main()
