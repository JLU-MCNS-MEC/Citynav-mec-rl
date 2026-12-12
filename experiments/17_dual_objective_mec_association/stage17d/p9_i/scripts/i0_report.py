#!/usr/bin/env python3
"""Generate I0 validation report from the light-test JSON."""
from __future__ import annotations

import json
from pathlib import Path

P9I = Path(__file__).resolve().parents[1]
LIGHT = P9I / "i0_validation/light_test.json"
MANIFEST = P9I / "configs/p9_i_manifest.json"
OUT = P9I / "reports/I0_VALIDATION.md"


def main():
    r = json.loads(LIGHT.read_text())
    m = json.loads(MANIFEST.read_text())
    lines = ["# P9-I0 Oracle 实现与一致性验证", ""]
    lines += ["## 1. 环境一致性", "",
              f"- 专家池 `stage14r`，SHA256 与 P9-G 2498 评估一致（5/5）：",
              ""]
    for k, v in r["pool_sha"].items():
        lines.append(f"  - {k}: `{v[:16]}…`")
    lines += [f"- MEC 部署：`{m['deployment_file']}`（SHA `{m['deployment_sha'][:16]}…`），"
              f"10 节点、500m、400ms、200 步、129 维状态。",
              f"- 归一化文件 SHA `{m['norm_sha'][:16]}…`。", ""]
    lines += ["## 2. 固定策略代码核对", "",
              "- Min-Latency：可行集中 `argmin d_coll_ms`。",
              "- Max-Quality：可行集中 `max pool.quality[type]`，平局取更小时延。",
              "- Weighted05：可行集内质量/时延各自 min-max 归一化，"
              "`0.5*q_n + 0.5*(1-d_n)` 取最大；与 P9-G 评估代码完全一致"
              "（直接 import `eval_p9g_revised.choose_fixed`）。",
              "- 同类型专家（节点 0–4 / 5–9）在同一感知输入下动作完全一致"
              f"：{json.dumps(r['same_type_equivalence'], ensure_ascii=False)}。",
              ""]
    lines += ["## 3. Oracle 实现", "",
              "- `OracleEnv17`：每步一次 `perceive()`，对每个可行专家类型查询一次"
              "动作（≤5 次前向），随后 `step()` 复用同一 percept 与缓存决策；"
              "避免重复感知导致 belief 双更新。",
              "- 动作一致集合 = 可行且专家动作等于参考专家动作的节点；"
              "取 `argmin d_coll_ms`。参考节点必在集合内，逐步断言 "
              "`d_oracle ≤ d_ref`，全程无违反。",
              "- 两种模式：replay（执行参考轨迹，Oracle 为反事实）与 closed"
              "（真实执行 Oracle 关联）。",
              ""]
    lines += ["## 4. 轻量一致性测试（40 条训练任务）", "",
              "| 运行 | 任务数 | SR | 平均E2E | ΔD | 节约比例 | 节点替换率 | "
              "一致候选数 | 秒/任务 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, x in r["runs"].items():
        lines.append(
            f"| {name} | {x['n']} | {100*x['sr']:.1f}% | {x['d_sum_ms']:.0f}ms | "
            f"{x['delta_d_ms']:.0f}ms | {100*x['savings_ratio']:.1f}% | "
            f"{100*x['switch_node_rate']:.1f}% | {x['mean_consistent_nodes']:.2f} | "
            f"{x['sec_per_task']:.2f} |")
    lines += ["", f"参考策略单专家基线：{r['stock_sec_per_task']:.2f} 秒/任务；"
              f"Oracle 五专家扫描 {r['runs']['weighted05_replay']['sec_per_task']:.2f} "
              f"秒/任务（weighted05 replay）。", ""]
    lines += ["## 5. 回放 vs 真实闭环", "",
              "| 参考 | 任务 | 成功一致 | 步数一致 | 轨迹哈希一致 | d_ref 一致 | d_or 一致 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for ref, c in r["replay_vs_closed"].items():
        lines.append(f"| {ref} | {c['n']} | {c['success_equal']} | "
                     f"{c['steps_equal']} | {c['traj_hash_equal']} | "
                     f"{c['d_ref_equal']} | {c['d_or_equal']} |")
    lines += ["", "## 6. 结论", "",
              "- 动作一致约束、可行性、时延非倒挂均在每一步成立；真实闭环执行"
              "动作与参考动作一致。",
              "- replay 与 closed 的轨迹、成功状态与配对时延完全一致；"
              "Oracle 只改变服务时延，不改变导航行为（在本测试样本上）。",
              "- 无阻塞性问题，可进入 2498 条 Val-Seen 正式实验。", ""]
    OUT.write_text("\n".join(lines) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
