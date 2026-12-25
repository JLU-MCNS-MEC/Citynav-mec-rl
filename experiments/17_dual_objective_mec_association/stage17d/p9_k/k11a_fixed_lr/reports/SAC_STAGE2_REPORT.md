# K11-A-FixedLR 阶段二报告：K11-A-FixedLR-SAC

- 生成时间：2026-12-25 19:08:20
- 算法：SAC（5000 Episode 已完成）；FixedLR Actor/Critic LR 全程 1e-4，SAC alpha LR=3e-4（如适用）。
- 学习率审计：{"algo": "sac", "expected_actor_lr": 0.0001, "expected_critic_lr": 0.0001, "expected_alpha_lr": 0.0003, "actor_lr_stats": {"min": 0.0001, "max": 0.0001, "mean": 0.0001, "n": 5000}, "critic_lr_stats": {"min": 0.0001, "max": 0.0001, "mean": 0.0001, "n": 5000}, "alpha_lr_stats": {"min": 0.0003, "max": 0.0003, "mean": 0.0003, "n": 5000}, "abnormal_episode_count": 0, "abnormal_episodes_first20": [], "all_ok": true}

## 窗口指标（原始 K11-A 5000 vs FixedLR 5000）

| 条件 | 窗口 | n | 平均奖励 | SR | 成功任务平均单步时延(ms) | 成功任务平均累积时延(ms) |
|---|---|---|---|---|---|---|
| Original K11-A | 1-500 | 500 | 0.59039 | 39.80% | 156.183 | 5959.18 |
| Original K11-A | 1501-2000 | 500 | 0.68303 | 43.20% | 111.336 | 4427.41 |
| Original K11-A | 3501-4000 | 500 | 0.70011 | 40.40% | 106.686 | 4022.30 |
| Original K11-A | 4501-5000 | 500 | 0.70302 | 43.20% | 104.220 | 4006.05 |
| Original K11-A | last1000 | 1000 | 0.69954 | 41.60% | 106.577 | 4008.57 |
| Original K11-A | all_1-5000 | 5000 | 0.67541 | 41.56% | 115.742 | 4375.00 |
| K11A-FixedLR | 1-500 | 500 | 0.58435 | 36.20% | 155.100 | 6572.17 |
| K11A-FixedLR | 1501-2000 | 500 | 0.67275 | 39.40% | 112.233 | 4406.45 |
| K11A-FixedLR | 3501-4000 | 500 | 0.68533 | 42.20% | 109.767 | 4440.16 |
| K11A-FixedLR | 4501-5000 | 500 | 0.69013 | 45.80% | 109.091 | 4555.99 |
| K11A-FixedLR | last1000 | 1000 | 0.68908 | 44.00% | 109.951 | 4445.14 |
| K11A-FixedLR | all_1-5000 | 5000 | 0.66642 | 42.50% | 118.992 | 4828.80 |

## 修改前后主要变化

- 奖励提升幅度：Original=0.11263 → Fixed=0.10578
- SR 变化：Original=3.40pp → Fixed=9.60pp；末500 SR Original=43.20% vs Fixed=45.80%
- 成功任务时延降低幅度：Original=51.963ms → Fixed=46.009ms；末500时延 Original=104.220ms vs Fixed=109.091ms
- 后期 M100 奖励标准差：Original=0.00591 vs Fixed=0.00739；斜率 Original=0.0000045 vs Fixed=-0.0000060
- 动作集中度(last1000)：归一化动作熵 last1000：Original=0.4493 / Fixed=0.4596；最大单节点份额：Original=0.5574 / Fixed=0.5561；坍塌Episode比例(max_share>=0.8或norm熵<=0.3)：Original=22.80% / Fixed=22.10%

- 数据快照：`sac/history.jsonl.gz`、`sac/window_metrics.csv`、`sac/window_improvements.csv`、`sac/m100_curves.csv`、`sac/checkpoints_manifest.csv`。
