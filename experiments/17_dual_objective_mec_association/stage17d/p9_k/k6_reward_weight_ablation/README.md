# P9-K6 奖励权重敏感性实验

三组奖励权重 × DQN/SAC，共六个独立 5000-Episode 训练：

| 实验 | 状态 | SR 权重 | 时延权重 | 算法 |
|---|---:|---:|---:|---|
| K6-A | 159 | 0.01 | 0.99 | DQN/SAC |
| K6-B | 159 | 0.10 | 0.90 | DQN/SAC |
| K6-C | 159 | 0.20 | 0.80 | DQN/SAC |

奖励保持 K5 的 SR 加权形式：`G = a·S + b·(1 − D/(80000·SR_est))`，
无 SR≥50% 约束，mu=0；所有 Run 随机初始化，从 Episode 1 训练 5000。

目录：`scripts/`（训练/队列/监控/趋势）、`configs/`、`tests/`、`reports/`、`plots/`。
训练输出：`/data/citynav_mec/runs/p9_k/k6/`；日志：`/data/citynav_mec/logs/p9_k6/`。
