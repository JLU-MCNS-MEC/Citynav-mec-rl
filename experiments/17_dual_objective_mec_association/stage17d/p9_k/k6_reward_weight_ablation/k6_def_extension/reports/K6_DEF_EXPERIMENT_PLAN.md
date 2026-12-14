# P9-K6 拓展实验计划

日期：2026-12-14。延续 K6（历史 SR 加权奖励 `G=αS+β[1−D/(80000·SR_est)]`，
159 维状态，无 SR 约束），完成三部分工作：

1. **K6-D/E/F 权重拓展（仅 DQN，各 5000 Episode，随机初始化）**：
   D=0.30/0.70，E=0.40/0.60，F=0.50/0.50；使用原 `train_p9k6.py` 与
   `kc.SRWeightedReward`，不改奖励实现、历史 SR 平滑（最近100、Beta 先验
   0.5/权重20、截断 [0.2,1.0]）与逐步反馈。
2. **K6-B 五算法补全**：新增 TD3、DDPG、PPO（0.10/0.90、159 维、5000
   Episode、Seed 42、随机初始化），与已有 K6-B-DQN/SAC 构成五算法；超参数
   继承 K5 实际配置（与 K6 trainer 默认一致：warmup 2000、batch 128、
   replay 50000、update_every 4、target_sync 200、gamma 1.0、schedule 4000、
   PPO rollout 2048 / minibatch 128 / entropy 0.001 / target_kl 0.02 /
   gae_lambda 0.99）。
3. **K6-B 冻结评测与 Val-Seen**：Dev-300 选 checkpoint（1000–5000）；
   五算法与三种固定策略（min_latency、max_quality、weighted05）在 2498 条
   Val-Seen 上做双片区（tasks[shard::2]）冻结评测，四指标：平均 K6-B
   Reward、SR、平均累积 E2E、SR 加权平均累积 E2E。按最新指示开展 Val-Seen。

资源：三卡各 DQN + 一个 K6-B 算法（建议映射 GPU0 D-DQN+TD3，GPU1 E-DQN+DDPG，
GPU2 F-DQN+PPO）；单卡双进程约 23.9 GB；动态评测队列只在显存允许时启动。
K6-D/E/F 完成后自动筛选权重（训练趋势 + Dev-300），合格则自动训练对应
SAC 5000 Episode 并做 Dev-300 验证；不合格则跳过并记录原因。不启动 K8。
