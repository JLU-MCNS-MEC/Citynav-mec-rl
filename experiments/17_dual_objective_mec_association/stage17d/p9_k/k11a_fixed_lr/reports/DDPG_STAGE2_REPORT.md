# K11-A-FixedLR 阶段二报告：K11-A-FixedLR-DDPG

- 生成时间：2026-12-25 19:12:12
- 算法：DDPG（5000 Episode 已完成）；FixedLR Actor/Critic LR 全程 1e-4，SAC alpha LR=3e-4（如适用）。
- 学习率审计：{"algo": "ddpg", "expected_actor_lr": 0.0001, "expected_critic_lr": 0.0001, "expected_alpha_lr": null, "actor_lr_stats": {"min": 0.0001, "max": 0.0001, "mean": 0.0001, "n": 5000}, "critic_lr_stats": {"min": 0.0001, "max": 0.0001, "mean": 0.0001, "n": 5000}, "alpha_lr_stats": null, "abnormal_episode_count": 0, "abnormal_episodes_first20": [], "all_ok": true}

## 窗口指标（原始 K11-A 5000 vs FixedLR 5000）

| 条件 | 窗口 | n | 平均奖励 | SR | 成功任务平均单步时延(ms) | 成功任务平均累积时延(ms) |
|---|---|---|---|---|---|---|
| Original K11-A | 1-500 | 500 | 0.54846 | 46.80% | 176.871 | 7791.72 |
| Original K11-A | 1501-2000 | 500 | 0.61159 | 50.20% | 147.375 | 6736.19 |
| Original K11-A | 3501-4000 | 500 | 0.66190 | 52.00% | 131.005 | 5600.94 |
| Original K11-A | 4501-5000 | 500 | 0.69293 | 51.80% | 113.211 | 5385.61 |
| Original K11-A | last1000 | 1000 | 0.68197 | 48.20% | 117.697 | 5230.21 |
| Original K11-A | all_1-5000 | 5000 | 0.62600 | 49.78% | 142.696 | 6345.29 |
| K11A-FixedLR | 1-500 | 500 | 0.54879 | 49.00% | 175.785 | 7693.99 |
| K11A-FixedLR | 1501-2000 | 500 | 0.60275 | 50.40% | 152.814 | 7094.46 |
| K11A-FixedLR | 3501-4000 | 500 | 0.65241 | 53.20% | 136.835 | 5940.56 |
| K11A-FixedLR | 4501-5000 | 500 | 0.67623 | 56.20% | 125.931 | 5574.83 |
| K11A-FixedLR | last1000 | 1000 | 0.66394 | 52.50% | 129.749 | 5509.31 |
| K11A-FixedLR | all_1-5000 | 5000 | 0.61501 | 51.48% | 149.034 | 6643.08 |

## 修改前后主要变化

- 奖励提升幅度：Original=0.14447 → Fixed=0.12744
- SR 变化：Original=5.00pp → Fixed=7.20pp；末500 SR Original=51.80% vs Fixed=56.20%
- 成功任务时延降低幅度：Original=63.660ms → Fixed=49.855ms；末500时延 Original=113.211ms vs Fixed=125.931ms
- 后期 M100 奖励标准差：Original=0.01375 vs Fixed=0.01340；斜率 Original=0.0000241 vs Fixed=0.0000336
- 动作集中度(last1000)：归一化动作熵 last1000：Original=0.4156 / Fixed=0.4019；最大单节点份额：Original=0.6140 / Fixed=0.6244；坍塌Episode比例(max_share>=0.8或norm熵<=0.3)：Original=29.20% / Fixed=26.80%

- 数据快照：`ddpg/history.jsonl.gz`、`ddpg/window_metrics.csv`、`ddpg/window_improvements.csv`、`ddpg/m100_curves.csv`、`ddpg/checkpoints_manifest.csv`。
