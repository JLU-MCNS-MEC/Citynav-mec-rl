# K6-D 五算法训练最终结果

配置：159维，K6-D 0.30/0.70 历史SR加权奖励，5000 Episodes，Seed=42。Actual为实际训练奖励（动态历史SR分母）；Ref为统一定义 Fixed Reference=0.1S+0.9(1-D/80000)。

| 算法 | 已记录Episode | last500 Actual | last500 Ref | last500 SR | last500 E2E ms | last500 Regret ms |
|---|---:|---:|---:|---:|---:|---:|
| DQN | 5000 | 0.6991 | 0.8515 | 51.8% | 8915 | 55.2 |
| SAC | 5000 | 0.6853 | 0.8681 | 40.4% | 6426 | 37.0 |
| TD3 | 5000 | 0.6755 | 0.8649 | 39.2% | 6607 | 41.7 |
| DDPG | 5000 | 0.7173 | 0.8515 | 55.6% | 9257 | 46.6 |
| PPO | 5000 | 0.6836 | 0.8363 | 53.0% | 10377 | 77.5 |

状态：五算法均已完成5000 Episodes。

完整趋势与同区间对比见 `K6D_FIVE_ALGORITHMS_TREND_ANALYSIS.md`；MA100 三面板曲线见 `k6d_five_algorithms_ma100_3panel.png/pdf`。
