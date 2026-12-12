#!/usr/bin/env python3
"""Generate P9-I1 results report from oracle_analysis.json."""
from __future__ import annotations

import json
from pathlib import Path

P9I = Path(__file__).resolve().parents[1]
COMP = P9I / "i1_action_consistent_oracle/comparison"
OUT = P9I / "reports/P9_I1_RESULTS.md"


def f(v, nd=1, pct=False):
    if v is None:
        return "-"
    return f"{100*v:.{nd}f}%" if pct else f"{v:.{nd}f}"


def main():
    r = json.loads((COMP / "oracle_analysis.json").read_text())
    refs = [k for k in ("weighted05", "max_quality") if k in r["refs"]]
    L = ["# P9-I1 动作一致性 Oracle 结果（2498 Val-Seen）", "",
         "口径：固定轨迹回放（replay）执行参考策略轨迹并记录 Oracle 反事实时延；"
         "真实闭环（closed）执行 Oracle 关联。两条轨迹均由确定性环境生成，"
         "MEC 部署 M0、500m、400ms、200 步、stage14r 专家池。", ""]
    L += ["## 1. 核心结果", "",
          "| 策略 | SR | SPL | 累积E2E (ms) | Regret (ms) | G_eval |",
          "|---|---:|---:|---:|---:|---:|"]
    for ref in refs:
        rep = r["refs"][ref]["replay"]
        clo = r["refs"][ref]["closed"]
        L.append(f"| {ref}（参考，replay） | {100*rep['sr']:.2f}% | "
                 f"{100*rep['spl']:.2f}% | {rep['d_sum_ms']:.0f} | "
                 f"{rep['latency_regret_mean']:.2f} | {rep['mean_reward']:.4f} |")
        L.append(f"| **{ref}-Oracle（closed）** | {100*clo['sr']:.2f}% | "
                 f"{100*clo['spl']:.2f}% | {clo['d_sum_ms']:.0f} | "
                 f"{clo['latency_regret_mean']:.2f} | {clo['mean_reward']:.4f} |")
    L += ["", "## 2. 配对改善（同一任务 ID）", "", r.get("paired_md", ""), ""]
    for ref in refs:
        p = r["refs"][ref]["paired_closed_vs_replay"]
        L += [f"### {ref}", "",
              f"- 配对任务：{p['n_paired']}",
              f"- SR：{100*p['sr_ref']:.2f}% → {100*p['sr_oracle']:.2f}% "
              f"（{p['delta_sr_pp']:+.2f} pp；McNemar p={p['mcnemar_p']:.3g}；"
              f"参考成功→Oracle失败 {p['mcnemar_ref_success_oracle_fail']}，"
              f"参考失败→Oracle成功 {p['mcnemar_ref_fail_oracle_success']}）",
              f"- 累积 E2E 配对下降：{p['delta_e2e_mean_ms']:.1f} ms/任务，"
              f"95% CI [{p['delta_e2e_ci95'][0]:.1f}, {p['delta_e2e_ci95'][1]:.1f}]，"
              f"总量下降 {p['delta_e2e_pct']:.2f}%",
              f"- SPL 变化 {p['delta_spl']*100:+.2f} pp，步数变化 "
              f"{p['delta_steps_mean']:+.2f}",
              f"- 轨迹哈希一致率：{100*p['traj_equal_rate']:.1f}%", ""]
    L += ["## 3. Oracle 专项统计", ""]
    for ref in refs:
        o = r["refs"][ref]["replay"]["oracle"]
        s = r["refs"][ref]["steps"]
        L += [f"### {ref}", "",
              f"- 节点替换率 {100*o['switch_node_rate']:.2f}%，专家类型替换率 "
              f"{100*o['switch_type_rate']:.2f}%",
              f"- 总时延节约 {o['delta_d_ms']/1000:.0f} s，节约比例 "
              f"{100*o['savings_ratio']:.2f}%，单步平均 {o['mean_saved_ms_per_step']:.2f} ms",
              f"- 平均动作一致候选节点数 {o['mean_consistent_nodes']:.2f}；"
              f"单步节约分布：p50 {s['saved']['p50']:.1f} ms、p90 {s['saved']['p90']:.1f}、"
              f"p95 {s['saved']['p95']:.1f}、最大 {s['saved']['max']:.1f}；"
              f"有节约的步 {100*s['saved']['frac_positive']:.1f}%",
              f"- 额外专家前向 {o['extra_expert_forwards']:,} 次"
              f"（总前向 {o['total_expert_forwards']:,}，基线单专家为步数计）",
              f"- 时延节约（全体一致状态）{f(s['saved_unanimous_vs_divergent']['unanimous']['mean'])} ms/步"
              f"（n={s['saved_unanimous_vs_divergent']['unanimous']['n']}）；"
              f"分歧状态 {f(s['saved_unanimous_vs_divergent']['divergent']['mean'])} ms/步"
              f"（n={s['saved_unanimous_vs_divergent']['divergent']['n']}）",
              f"- 成功任务 {f(s['saved_success_vs_failure']['success']['mean'])} ms/步，"
              f"失败任务 {f(s['saved_success_vs_failure']['failure']['mean'])} ms/步",
              f"- 按参考专家的节约：" + "；".join(
                  f"{k} {v['mean']:.1f}ms(n={v['n']})"
                  for k, v in s["saved_by_ref_expert"].items()),
              ""]
        # replacement matrix
        types = ["small", "medium", "ts", "tm", "large"]
        cnt = s["replacement_matrix"]
        tot = max(sum(cnt.values()), 1)
        L += ["| 参考专家\\Oracle | " + " | ".join(types) + " |",
              "|---|" + "---:|" * len(types)]
        for a in types:
            row = [f"{100 * cnt.get(a + '|' + b, 0) / tot:.1f}%" for b in types]
            L.append(f"| {a} | " + " | ".join(row) + " |")
        L.append("")
    L += ["## 4. 解读", "",
          "- Oracle 在完全保持参考导航动作的前提下降低时延；真实闭环与回放轨迹 "
          "100% 一致，SR 完全不变（McNemar 0/0）。",
          "- 两种参考策略都仍有时延空间：Weighted05 为 13.04%，Max-Quality 为 35.88%。",
          "- **Max-Quality-Oracle 的 SR 58.33% 与累积 E2E 7127ms 同时优于 "
          "Weighted05（57.25%、8441ms）**，是本次实验中第一个在两个原始目标上同时"
          "支配 Weighted05 的策略；经验 Pareto 前沿变为 "
          "{Min-Latency, Max-Quality-Oracle}，Weighted05-Oracle 也被其支配。",
          "- 替换矩阵显示 Max-Quality 的 ts 选择可被 small/medium/ts/tm/large "
          "广泛等价替换（20.0%/16.8%/20.3%/24.1%/18.9%），说明“最高质量专家”"
          "在约 80% 的状态下并非导航必需。",
          "- 该结果是离线 Oracle（允许查询全部专家），额外推理为参考策略 GFLOPs 的 "
          "3.4 倍，且 Oracle 时延不含该开销；不能直接宣称可部署算法能达到该时延。"
          "后续需要轻量级动作一致性预测器。", ""]
    OUT.write_text("\n".join(L) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
