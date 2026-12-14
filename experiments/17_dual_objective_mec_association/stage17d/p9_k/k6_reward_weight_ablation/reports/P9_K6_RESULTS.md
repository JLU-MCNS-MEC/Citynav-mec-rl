# P9-K6 奖励权重敏感性实验结果

日期：2026-12-14。六个 Run（A/B/C × DQN/SAC）均从 Episode 1 随机初始化训练
5000 Episode，未加载 K2/K5 权重、Replay 或 Optimizer，mu 恒为 0。

## 1. 配置

- 状态：159 维（K2 原始预测增强状态，不含 K4-D 适用性 5 维）。
- 奖励：K5 SR 加权形式 `G = a·S + b·(1 − D/(80000·SR_est))`，
  `SR_est` 为最近 100 Episode 成功率的 Beta 平滑（先验 0.5、权重 20），
  Episode 内固定；无 SR≥50% 约束。
- 权重：A 0.01/0.99，B 0.10/0.90，C 0.20/0.80。
- 训练：5000 Episode，schedule 4000，seed 42，warmup 2000，batch 128，
  update_every 4，replay 50000；每 100 Episode 保存，每 500 Episode 另存
  stage 检查点。
- 并行：A→GPU0、B→GPU1、C→GPU2，每卡 DQN+SAC 两个 Run。

## 2. 最终结果

最近 500 Episode（比最近 100 更稳定；括号内为最近 100）：

| Run | SR | 累积 E2E | 公用参考 Reward | Regret |
|---|---:|---:|---:|---:|
| K6-A DQN | 40.2%（33.0%） | 6388 ms | 0.8018（0.7776） | 35.8 ms |
| K6-A SAC | 40.0%（27.0%） | 5785 ms | 0.8187（0.7816） | 27.6 ms |
| K6-B DQN | 44.0%（29.0%） | 7216 ms | 0.7913（0.7221） | 48.5 ms |
| K6-B SAC | 37.2%（29.0%） | 5392 ms | 0.8211（0.8081） | 21.1 ms |
| K6-C DQN | 44.0%（39.0%） | 8000 ms | 0.7698（0.7278） | 55.8 ms |
| K6-C SAC | 39.6%（27.0%） | 5966 ms | 0.8140（0.7809） | 29.8 ms |

“公用参考 Reward”统一按 0.01S+0.99(1−D/80000) 重算，便于跨权重比较；
各组实际训练 Reward 使用自身 a/b，B、C 组数值不可与 A 组直接比较。

## 3. 组间比较

- DQN：B/C 的最近 500 Episode SR 均为 44.0%，高于 A 的 40.2%；但 C 的 E2E
  和 Regret 明显更大，公用参考 Reward 反而最低。
- SAC：A 组 SR 40.0%、公用 Reward 0.8187，优于 B（37.2%）与 C（39.6%）；
  B 组 E2E 5392 ms、Regret 21.1 ms 最低。
- 权重效应不显著：最近 500 Episode 的 SR 差异最大约 4 pp，按 n=500 估计的
  标准误约 2.2 pp，组间差异在噪声范围内；没有一组达到 SR≥50%。
- 末段不稳定：六个 Run 的最近 100 Episode SR（27%–39%）均低于最近 500
  Episode（37.2%–44.0%），且近 700 Episode 窗口内反复出现 10 pp 级波动，
  说明训练末期策略仍在震荡，最后 100 Episode 不宜作为选型唯一依据。
- 与 K5 一致，所有 Run 仍呈“低 SR、低 E2E”方向，提高成功权重 a 到 0.10/0.20
  并未系统性提升 SR。

## 4. 历史对比（共同区间 4501–5000）

| 实验 | SR 范围 | 公用参考 Reward 范围 |
|---|---:|---:|
| K1（129 维） | 36.8%–56.2% | 0.8444–0.9072 |
| K2（159 维） | 37.0%–48.2% | 0.8960–0.9194 |
| K5（164 维） | 33.6%–41.6% | 0.9017–0.9231 |
| K6（159 维） | 36.4%–44.1% | 0.8955–0.9270 |

K6 的公用参考 Reward 与 K5 相当或略高，SR 与 K5 同档，低于 K1/K2 的最好
算法。权重调整没有改变总体格局。完整 21 行对比见
`K6_HISTORICAL_COMPARISON.md`。

## 5. 推荐

- 若继续 DRL：DQN 优先选 K6-B（0.10/0.90，SR 44.0%、参考 Reward 0.791），
  SAC 优先选 K6-A（0.01/0.99，SR 40.0%、参考 Reward 0.819、E2E 5785 ms）；
  C 组 DQN 虽同为 44.0%，但 E2E 8.0 s、Regret 55.8 ms 偏高。
- 选型应基于 4500/5000 检查点的独立 Val-Seen 闭环评价，而不是最后 100
  Episode；末段震荡幅度与组间差异同量级。
- 三组权重均未解决 SR<50% 的问题，后续若追求 SR，需要回到约束/双价值或
  数据/状态设计层面，而不是继续细调 a/b。
- 本实验不启动 K7；K6 检查点保留，未覆盖 K1/K2/K5。

## 6. 文件

- 最终指标：`reports/k6_final_metrics.csv`（last100/500/1000）
- 九面板 MA100：`plots/k6_ma100_9panel.png`（300 dpi）、`.pdf`
- 单指标图：`plots/k6_reward_ma100.png`、`k6_sr_ma100.png`、`k6_e2e_ma100.png`
- 500 Episode 趋势：`reports/K6_TREND_ANALYSIS.md`
- 历史对比：`reports/K6_HISTORICAL_COMPARISON.md`
- 检查点 SHA256：`reports/K6_CHECKPOINT_MANIFEST.json`
- Smoke/GPU 报告：`reports/K6_SMOKE_TEST_REPORT.md`、`K6_GPU_RESOURCE_REPORT.md`
