# K11 Pareto 与 LCSR 分析报告

**数据**：Val-Seen 2498 条任务；统一指标定义。Pareto 关系在 SR（最大化）与成功任务平均单步时延（最小化）两目标上判定：点 q 支配 p 当且仅当 `SR_q>=SR_p`、`Lat_q<=Lat_p` 且至少一项严格，不将连线简单称为前沿。

## 1. SR-Latency 非支配集合（22 个正式点：11 Weighted alpha + 5 K10-A DRL + 3 K11-A DRL + 3 K11-B DRL）

| Point | Category | Strategy | Ep | Alpha | SR | Single-step L(ms) | Avg Reward | Non-dominated | Key mark |
|---|---|---|---|---|---|---|---|---|---|
| K10A_ddpg | K10-A | ddpg | 1500 | None | 48.04% | 108.21 | 0.702846 | no |  |
| K10A_dqn | K10-A | dqn | 4000 | None | 50.96% | 118.23 | 0.681759 | no |  |
| K10A_ppo | K10-A | ppo | 5000 | None | 50.36% | 127.80 | 0.651945 | no |  |
| K10A_sac | K10-A | sac | 5000 | None | 42.07% | 104.44 | 0.702471 | no |  |
| K10A_td3 | K10-A | td3 | 3000 | None | 39.87% | 113.99 | 0.681417 | no |  |
| K11-A_ddpg | K11-A | ddpg | 5000 | None | 51.40% | 111.19 | 0.700394 | no |  |
| K11-A_dqn | K11-A | dqn | 5000 | None | 51.64% | 113.92 | 0.690177 | no |  |
| K11-A_ppo | K11-A | ppo | 5000 | None | 54.00% | 119.35 | 0.682687 | no | Best DRL (highest SR) |
| K11-B_ddpg | K11-B | ddpg | 1000 | None | 35.43% | 186.17 | 0.517409 | no |  |
| K11-B_dqn | K11-B | dqn | 5000 | None | 50.00% | 113.95 | 0.686321 | no |  |
| K11-B_ppo | K11-B | ppo | 5000 | None | 47.68% | 122.68 | 0.672234 | no |  |
| weighted_a0.0 | weighted | weighted_alpha_0.0 | None | 0.0 | 48.24% | 91.03 | 0.745031 | YES | Min-Latency |
| weighted_a0.1 | weighted | weighted_alpha_0.1 | None | 0.1 | 49.52% | 91.30 | 0.744584 | YES |  |
| weighted_a0.2 | weighted | weighted_alpha_0.2 | None | 0.2 | 51.68% | 92.71 | 0.742351 | YES |  |
| weighted_a0.3 | weighted | weighted_alpha_0.3 | None | 0.3 | 53.40% | 95.86 | 0.736212 | YES |  |
| weighted_a0.4 | weighted | weighted_alpha_0.4 | None | 0.4 | 54.68% | 100.34 | 0.726918 | YES |  |
| weighted_a0.5 | weighted | weighted_alpha_0.5 | None | 0.5 | 55.76% | 107.90 | 0.711138 | YES | Weighted05-SR |
| weighted_a0.6 | weighted | weighted_alpha_0.6 | None | 0.6 | 56.61% | 113.97 | 0.697998 | YES |  |
| weighted_a0.7 | weighted | weighted_alpha_0.7 | None | 0.7 | 57.05% | 119.30 | 0.685195 | YES |  |
| weighted_a0.8 | weighted | weighted_alpha_0.8 | None | 0.8 | 58.21% | 136.61 | 0.647073 | YES |  |
| weighted_a0.9 | weighted | weighted_alpha_0.9 | None | 0.9 | 58.33% | 138.76 | 0.642877 | YES |  |
| weighted_a1.0 | weighted | weighted_alpha_1.0 | None | 1.0 | 58.33% | 186.82 | 0.536056 | no | Weighted alpha=1.0 (deterministic tie; not Max-Quality-SR) |

**真实非支配集合**：Weighted alpha=0.0 (SR=48.24%, L=91.03ms), Weighted alpha=0.1 (SR=49.52%, L=91.30ms), Weighted alpha=0.2 (SR=51.68%, L=92.71ms), Weighted alpha=0.3 (SR=53.40%, L=95.86ms), Weighted alpha=0.4 (SR=54.68%, L=100.34ms), Weighted alpha=0.5 (SR=55.76%, L=107.90ms), Weighted alpha=0.6 (SR=56.61%, L=113.97ms), Weighted alpha=0.7 (SR=57.05%, L=119.30ms), Weighted alpha=0.8 (SR=58.21%, L=136.61ms), Weighted alpha=0.9 (SR=58.33%, L=138.76ms)。

注：历史 Max-Quality-SR（随机并列规则）作为参考点在图 5 标注，但不在 K11-D 11 个加权 alpha 内（alpha=1.0 使用确定性首个并列，二者不等价）。

## 2. 加权 alpha 敏感性与 Pareto 边界（Val-Seen，仅事后观察）

- Val-Seen 权重敏感性曲线见 `plots/fig4_weight_sensitivity_2x2.png/.pdf`；11 个 alpha 中属于上述 22 点非支配集合的权重：alpha=0.0, alpha=0.1, alpha=0.2, alpha=0.3, alpha=0.4, alpha=0.5, alpha=0.6, alpha=0.7, alpha=0.8, alpha=0.9。
- Weighted05-SR（alpha=0.5）Val-Seen：SR=55.76%，单步时延=107.90ms，Avg Reward=0.711138；被其他加权 alpha 支配的点：无。
- Val-Seen 上同时 SR 更高且单步时延更低的加权 alpha（相比 alpha=0.5）：无（仅敏感性观察，不用于无偏选择）。

## 3. DRL Pareto 与 Weighted05-SR 对比

- 进入 22 点 SR-Latency 非支配集合的 DRL 策略：无。
- 按 SR 优先、时延次优定义的 Val-Seen 最佳 DRL：K11-A PPO (ep5000)，SR=54.00%，单步时延=119.35ms，Avg Reward=0.682687。
- 同时严格超过 Weighted05-SR 的 SR 与单步时延的 DRL 策略：无；弱支配（≥/≤且至少一项严格）Weighted05-SR 的 DRL：无。

## 4. LCSR@100/120/150/200 汇总（Val-Seen）

| Experiment | Strategy | Ep | LCSR@100 | LCSR@120 | LCSR@150 | LCSR@200 |
|---|---|---|---|---|---|---|
| K10-A | DQN | 4000 | 12.93% | 30.50% | 44.96% | 50.40% |
| K10-A | DDPG | 1500 | 20.26% | 35.19% | 45.04% | 47.96% |
| K10-A | TD3 | 3000 | 15.25% | 24.98% | 34.23% | 39.51% |
| K10-A | SAC | 5000 | 20.54% | 32.79% | 39.91% | 42.03% |
| K10-A | PPO | 5000 | 12.97% | 23.74% | 37.55% | 48.36% |
| K10-A | Min-Latency |  | 37.15% | 43.71% | 47.16% | 48.24% |
| K10-A | Max-Quality-SR |  | 1.88% | 7.21% | 17.93% | 43.03% |
| K10-A | Weighted05-SR |  | 22.70% | 41.55% | 53.00% | 55.76% |
| K11-A | DQN | 5000 | 18.49% | 35.71% | 46.20% | 50.52% |
| K11-A | DDPG | 5000 | 22.62% | 36.91% | 45.56% | 50.04% |
| K11-A | PPO | 5000 | 16.61% | 31.31% | 45.84% | 52.32% |
| K11-B | DQN | 5000 | 16.69% | 33.23% | 45.40% | 49.76% |
| K11-B | DDPG | 1000 | 2.76% | 4.92% | 9.61% | 20.98% |
| K11-B | PPO | 5000 | 12.37% | 25.34% | 38.39% | 46.68% |

完整 tau=0..400ms 步长 1ms 曲线见 `K11_LCSR_CURVES.csv` 与 `plots/fig6_lcsr_curves.png/.pdf`；图 6 包含 K10-A（5 DRL+3 启发式）、K11-A（3 DRL+3 启发式）、K11-B（3 DRL+3 启发式）及三组代表性结果合并对比，标注 100/120/150/200ms。
LCSR 定义为成功且任务平均单步服务时延 L_i<=tau 的任务占全部 N 的比例，不代表每个导航步都低于 tau，也不替代 K10-A 训练奖励。

## 5. 结论要点

- 图 5 展示 11 个加权 alpha 的 SR-Latency 权衡与真实非支配集合；历史 Max-Quality-SR 作为参考点单独标记，alpha=1.0 与它因并列规则不同而不等价。
- DRL 与三种启发式策略的相对位置表明是否进入 Pareto 前沿以及是否双指标超过 Weighted05-SR 需按上述数值结论回答，不以连线或单点 M100 替代。
