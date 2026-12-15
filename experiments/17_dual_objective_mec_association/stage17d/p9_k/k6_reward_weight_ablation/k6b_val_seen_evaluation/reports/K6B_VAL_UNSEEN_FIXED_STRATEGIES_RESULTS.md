# 三种固定策略 Val-Unseen 结果

评测任务：Val-Unseen 2826 条（manifest SHA 2da37816…123446 的 split=val_unseen），双片区合并校验 2826 唯一、0 重复、0 缺失。
评价协议与 Val-Seen 完全相同：159 维冻结策略（DQN greedy；SAC/PPO/TD3/DDPG 确定动作）；策略状态历史SR固定共同先验0.5；
主要 Average Reward = 按原始任务顺序离线顺序计算的 K6-B 奖励（0.10/0.90，历史SR分母，最近100 Beta先验0.5/权重20，截断[0.2,1.0]）；
SR=成功任务数/2826；平均累积E2E包含成功与失败；SR加权平均累积E2E=平均累积E2E/SR（SR为0–1小数）。
DRL 使用与 Val-Seen 相同的 checkpoint：DQN ep4500、SAC ep4500、TD3 ep1000、DDPG ep4500、PPO ep4500；固定策略 min_latency/max_quality/weighted05。
| 方法 | 类型 | 选中Ckpt | 平均奖励 ↑ | SR ↑ | 成功任务数 | 平均累积E2E (ms) ↓ | SR加权E2E (ms) ↓ | Fixed Ref | 平均步数 | Regret (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| min_latency | Fixed | 固定 | 0.7718 | 41.37% | 1169/2826 | 6076 | 14689 | 0.8730 | 69.9 | 0.0 |
| max_quality | Fixed | 固定 | 0.6876 | 51.59% | 1458/2826 | 11798 | 22867 | 0.8189 | 89.8 | 40.4 |
| weighted05 | Fixed | 固定 | 0.7290 | 50.28% | 1421/2826 | 9685 | 19261 | 0.8413 | 90.4 | 17.3 |
