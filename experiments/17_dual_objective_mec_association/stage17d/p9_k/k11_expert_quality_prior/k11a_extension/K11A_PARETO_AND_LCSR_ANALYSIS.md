# K11-A Pareto 与 LCSR 分析报告

**Pareto 点**：Val-Seen 2498；23 个正式点 = K10-A 五算法 + K11-A 五算法 + K11-D 11 个 Weighted alpha + RAGA + 历史 Max-Quality-SR（参考点）。两个目标：最大化 SR、最小化成功任务平均单步时延；点 q 支配 p 当且仅当 SR_q≥SR_p、Lat_q≤Lat_p 且至少一项严格。不使用连线/凸包替代真实非支配判定。

## 1. 真实非支配集合

- 非支配点（11 个）：weighted_a0.0, weighted_a0.1, weighted_a0.2, weighted_a0.3, weighted_a0.4, weighted_a0.5, weighted_a0.6, weighted_a0.7, weighted_a0.8, weighted_a0.9, RAGA。
- 对应标签：Weighted alpha=0.0, Weighted alpha=0.1, Weighted alpha=0.2, Weighted alpha=0.3, Weighted alpha=0.4, Weighted alpha=0.5, Weighted alpha=0.6, Weighted alpha=0.7, Weighted alpha=0.8, Weighted alpha=0.9, RAGA (raw Q_SR, fixed 400ms)。
- 进入 Pareto 前沿的 DRL：无。
- 最佳 DRL（SR 优先、时延次优）：K11-A PPO (ep5000)（SR 54.0032%, L 119.35ms）。
- 同时严格超过 RAGA 的 DRL：无；同时严格超过 Weighted01：无；同时严格超过 Weighted05：无。
- 被任一启发式（含 RAGA/Max-Quality-SR/Weighted）支配的 DRL：K10A_dqn, K10A_ddpg, K10A_td3, K10A_sac, K10A_ppo, K11A_dqn, K11A_ddpg, K11A_td3, K11A_sac, K11A_ppo。
- RAGA 进入非支配集合（Avg Reward {:.6f}, SR {:.2f}%, L {:.2f}ms）；K10-A/K11-A 五种 DRL 全部未进入非支配集合。Weighted alpha=1.0（确定性并列）不在非支配集合；历史 Max-Quality-SR 随机并列作为参考点保留。

## 2. 全部 23 点（Val-Seen）

| Point | Category | Strategy | Ep | Alpha | SR | 单步时延(ms) | Avg Reward | 非支配 | Key mark |
|---|---|---|---|---|---|---|---|---|---|
| weighted_a0.0 | weighted | weighted_alpha_0.0 |  | 0.0 | 48.2386% | 91.03 | 0.745031 | YES | Min-Latency equivalent |
| weighted_a0.1 | weighted | weighted_alpha_0.1 |  | 0.1 | 49.5196% | 91.30 | 0.744584 | YES | Weighted01-SR |
| weighted_a0.2 | weighted | weighted_alpha_0.2 |  | 0.2 | 51.6813% | 92.71 | 0.742351 | YES |  |
| weighted_a0.3 | weighted | weighted_alpha_0.3 |  | 0.3 | 53.4027% | 95.86 | 0.736212 | YES | Weighted03-SR |
| weighted_a0.4 | weighted | weighted_alpha_0.4 |  | 0.4 | 54.6837% | 100.34 | 0.726918 | YES |  |
| weighted_a0.5 | weighted | weighted_alpha_0.5 |  | 0.5 | 55.7646% | 107.90 | 0.711138 | YES | Weighted05-SR |
| weighted_a0.6 | weighted | weighted_alpha_0.6 |  | 0.6 | 56.6053% | 113.97 | 0.697998 | YES |  |
| weighted_a0.7 | weighted | weighted_alpha_0.7 |  | 0.7 | 57.0456% | 119.30 | 0.685195 | YES |  |
| weighted_a0.8 | weighted | weighted_alpha_0.8 |  | 0.8 | 58.2066% | 136.61 | 0.647073 | YES |  |
| weighted_a0.9 | weighted | weighted_alpha_0.9 |  | 0.9 | 58.3267% | 138.76 | 0.642877 | YES |  |
| weighted_a1.0 | weighted | weighted_alpha_1.0 |  | 1.0 | 58.3267% | 186.82 | 0.536056 | no | alpha=1.0 deterministic tie |
| K10A_dqn | K10-A | dqn | 4000 |  | 50.9608% | 118.23 | 0.681759 | no |  |
| K10A_ddpg | K10-A | ddpg | 1500 |  | 48.0384% | 108.21 | 0.702846 | no |  |
| K10A_td3 | K10-A | td3 | 3000 |  | 39.8719% | 113.99 | 0.681417 | no |  |
| K10A_sac | K10-A | sac | 5000 |  | 42.0737% | 104.44 | 0.702471 | no |  |
| K10A_ppo | K10-A | ppo | 5000 |  | 50.3603% | 127.80 | 0.651945 | no |  |
| K11A_dqn | K11-A | dqn | 5000 |  | 51.6413% | 113.92 | 0.690177 | no |  |
| K11A_ddpg | K11-A | ddpg | 5000 |  | 51.4011% | 111.19 | 0.700394 | no |  |
| K11A_td3 | K11-A | td3 | 4000 |  | 37.9504% | 116.69 | 0.674887 | no |  |
| K11A_sac | K11-A | sac | 5000 |  | 42.8343% | 102.10 | 0.713284 | no |  |
| K11A_ppo | K11-A | ppo | 5000 |  | 54.0032% | 119.35 | 0.682687 | no | Best DRL by SR |
| RAGA | RAGA | raga |  |  | 49.0392% | 91.07 | 0.744879 | YES |  |
| MaxQualitySR | heuristic_reference | max_quality_sr |  |  | 58.3267% | 171.99 | 0.567215 | no |  |

## 3. K11-A 五算法 vs 启发式 LCSR@100/120/150/200（Val-Seen）

| 策略 | LCSR@100 | LCSR@120 | LCSR@150 | LCSR@200 |
|---|---|---|---|---|
| K11-A DQN | 18.4948% | 35.7086% | 46.1970% | 50.5204% |
| K11-A DDPG | 22.6181% | 36.9095% | 45.5564% | 50.0400% |
| K11-A TD3 | 13.7310% | 22.2178% | 31.5853% | 37.6301% |
| K11-A SAC | 23.2986% | 34.9480% | 40.9528% | 42.7942% |
| K11-A PPO | 16.6133% | 31.3050% | 45.8367% | 52.3219% |
| Min-Latency | 37.1497% | 43.7150% | 47.1577% | 48.2386% |
| Max-Quality-SR | 1.8815% | 7.2058% | 17.9343% | 43.0344% |
| Weighted01-SR | 38.1105% | 44.8359% | 48.4788% | 49.5196% |
| Weighted03-SR | 36.8695% | 47.2378% | 52.2018% | 53.4027% |
| Weighted05-SR | 22.6982% | 41.5532% | 53.0024% | 55.7646% |
| RAGA | 37.9904% | 44.4355% | 47.9584% | 49.0392% |

完整 tau=0..400ms 步长 1ms 曲线见 `K11A_EXTENSION_LCSR_CURVES.csv`；图 6（Pareto）与图 7（LCSR）源数据在 `plots/data/fig6_source.csv`, `fig7_source.csv`。LCSR(tau)=sum_i[S_i*I(L_i<=tau)]/N，分母为全部 2498。

## 4. 结论要点
- 本阶段 23 点真实非支配集合由 Weighted alpha=0.0–0.9 与 RAGA 构成；无 DRL 进入 Pareto 前沿，也无 DRL 同时在 SR 与时延上超过 RAGA/Weighted01/Weighted05。
- RAGA 固定 400ms 分母与原始 Q_SR 权重使其在 Val-Seen 上 SR 49.04%、L 91.07ms，成为 Min-Latency 与 Weighted01 之间的一个非支配点；但 SR 仍低于 Weighted01/03/05/Max-Quality-SR，说明与奖励同形的贪心规则不保证在每个 SR-Latency 位置都占优。

