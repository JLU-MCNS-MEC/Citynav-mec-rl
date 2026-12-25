# K11-A-FixedLR 阶段二报告：K11-A-FixedLR-TD3

- 生成时间：2026-12-25 18:44:49
- 算法：TD3（5000 Episode 已完成）；FixedLR Actor/Critic LR 全程 1e-4，SAC alpha LR=3e-4（如适用）。
- 学习率审计：{"algo": "td3", "expected_actor_lr": 0.0001, "expected_critic_lr": 0.0001, "expected_alpha_lr": null, "actor_lr_stats": {"min": 0.0001, "max": 0.0001, "mean": 0.0001, "n": 5000}, "critic_lr_stats": {"min": 0.0001, "max": 0.0001, "mean": 0.0001, "n": 5000}, "alpha_lr_stats": null, "abnormal_episode_count": 0, "abnormal_episodes_first20": [], "all_ok": true}

## 窗口指标（原始 K11-A 5000 vs FixedLR 5000）

| 条件 | 窗口 | n | 平均奖励 | SR | 成功任务平均单步时延(ms) | 成功任务平均累积时延(ms) |
|---|---|---|---|---|---|---|
| Original K11-A | 1-500 | 500 | 0.54999 | 47.80% | 175.343 | 7497.14 |
| Original K11-A | 1501-2000 | 500 | 0.59712 | 44.60% | 151.811 | 6222.85 |
| Original K11-A | 3501-4000 | 500 | 0.65244 | 36.40% | 125.729 | 4137.71 |
| Original K11-A | 4501-5000 | 500 | 0.67386 | 38.60% | 116.499 | 3793.73 |
| Original K11-A | last1000 | 1000 | 0.66929 | 37.90% | 117.915 | 3761.47 |
| Original K11-A | all_1-5000 | 5000 | 0.61754 | 42.86% | 144.863 | 5571.41 |
| K11A-FixedLR | 1-500 | 500 | 0.54737 | 45.60% | 174.911 | 7509.99 |
| K11A-FixedLR | 1501-2000 | 500 | 0.60956 | 47.80% | 146.763 | 6193.64 |
| K11A-FixedLR | 3501-4000 | 500 | 0.66298 | 38.00% | 118.605 | 4351.13 |
| K11A-FixedLR | 4501-5000 | 500 | 0.68236 | 40.60% | 113.081 | 4067.85 |
| K11A-FixedLR | last1000 | 1000 | 0.67783 | 39.40% | 114.350 | 3924.64 |
| K11A-FixedLR | all_1-5000 | 5000 | 0.62460 | 44.28% | 141.328 | 5675.83 |

## 修改前后主要变化

- 奖励提升幅度：Original=0.12387 → Fixed=0.13499
- SR 变化：Original=-9.20pp → Fixed=-5.00pp；末500 SR Original=38.60% vs Fixed=40.60%
- 成功任务时延降低幅度：Original=58.844ms → Fixed=61.830ms；末500时延 Original=116.499ms vs Fixed=113.081ms
- 后期 M100 奖励标准差：Original=0.00785 vs Fixed=0.00788；斜率 Original=0.0000147 vs Fixed=0.0000112
- 动作集中度(last1000)：归一化动作熵 last1000：Original=0.3147 / Fixed=0.3083；最大单节点份额：Original=0.6922 / Fixed=0.7059；坍塌Episode比例(max_share>=0.8或norm熵<=0.3)：Original=40.80% / Fixed=44.60%

- 数据快照：`td3/history.jsonl.gz`、`td3/window_metrics.csv`、`td3/window_improvements.csv`、`td3/m100_curves.csv`、`td3/checkpoints_manifest.csv`。
