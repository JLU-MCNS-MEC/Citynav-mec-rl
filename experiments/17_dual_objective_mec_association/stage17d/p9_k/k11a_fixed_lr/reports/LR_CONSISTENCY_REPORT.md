# K11-A-FixedLR 学习率一致性检查报告

- 生成时间：2026-12-25 19:13:36
- 检查对象：三个算法全部 5000 Episode 的训练日志与实际优化器 param_groups 逐 Episode 检查记录。
- 预期：DDPG/TD3 Actor=1e-4, Critic=1e-4；SAC Actor=1e-4, Critic=1e-4, Alpha optimizer=3e-4；无任何衰减。

| 算法 | expected actor/critic/alpha | actual actor min/max/mean | actual critic min/max/mean | actual alpha min/max/mean | 异常 Episode 数 | all_ok |
|---|---|---|---|---|---|---|
| ddpg | 0.0001/0.0001/None | 0.0001/0.0001/0.00010000 | 0.0001/0.0001/0.00010000 | N/A | 0 | True |
| td3 | 0.0001/0.0001/None | 0.0001/0.0001/0.00010000 | 0.0001/0.0001/0.00010000 | N/A | 0 | True |
| sac | 0.0001/0.0001/0.0003 | 0.0001/0.0001/0.00010000 | 0.0001/0.0001/0.00010000 | 0.0003/0.0003/0.00030000 | 0 | True |

- 详细原始逐 Episode 字段保存在服务器 `runs/{ddpg,td3,sac}/history.jsonl` 及仓库 `{algo}/history.jsonl.gz`。
