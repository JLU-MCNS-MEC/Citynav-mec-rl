# K11 进度汇报（2026-12-20 06:18:44 CST）
触发方式：scheduled_30min

【当前时间】
2026-12-20 06:18:44

【K11-A 训练进度】
DQN：5000 / 5000（completed，ETA None）
DDPG：5000 / 5000（completed，ETA None）
PPO：5000 / 5000（completed，ETA None）

【K11-B 训练进度】
DQN：5000 / 5000（completed，ETA None）
DDPG：5000 / 5000（completed，ETA None）
PPO：5000 / 5000（completed，ETA None）

【K11-C checkpoint 重筛进度】
已读取候选数量：45（45 组 Dev-300 历史 journal）
已完成指标计算数量：45
已完成闭环验证数量：历史复用 2 + 本次新增 1/1（ddpg ep3500 已完成 2498/2498 条）
剩余任务数量：0（Val-Seen 2498 - 已完成；选中唯一 checkpoint 3 个：dqn ep4000、sac ep5000 历史复用；ddpg ep3500 新增）

【K11-D 权重敏感性进度】
Dev-300：已完成 alpha [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]（11/11），正在运行 []，总完成任务数 3300/3300，剩余权重数量 0
Val-Seen：历史复用 alpha [0.0, 0.5]；本次已完成 [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9, 1.0]（9/9 新增），正在运行 []，已完成任务数 27478/27478，剩余权重数量 0（含新增 9 个）

【当前训练指标】
K11A_dqn: Reward M100=0.6640 SR M100=0.4500 成功任务平均单步时延 M100=121.21 ms (窗口 100) 最新Episode=5000
K11A_ddpg: Reward M100=0.6776 SR M100=0.4000 成功任务平均单步时延 M100=116.41 ms (窗口 100) 最新Episode=5000
K11A_ppo: Reward M100=0.6574 SR M100=0.4600 成功任务平均单步时延 M100=127.01 ms (窗口 100) 最新Episode=5000
K11B_dqn: Reward M100=0.6666 SR M100=0.4200 成功任务平均单步时延 M100=117.44 ms (窗口 100) 最新Episode=5000
K11B_ddpg: Reward M100=0.5316 SR M100=0.3100 成功任务平均单步时延 M100=190.00 ms (窗口 100) 最新Episode=5000
K11B_ppo: Reward M100=0.6522 SR M100=0.4700 成功任务平均单步时延 M100=129.32 ms (窗口 100) 最新Episode=5000

【GPU 使用情况】
GPU 0 NVIDIA GeForce RTX 5090：总量 32607 MiB，已用 12 MiB，剩余 32100 MiB，利用率 0%
GPU 1 NVIDIA GeForce RTX 5090：总量 32607 MiB，已用 8 MiB，剩余 32103 MiB，利用率 0%
GPU 2 NVIDIA GeForce RTX 5090：总量 32607 MiB，已用 642 MiB，剩余 31470 MiB，利用率 0%
当前本用户进程：
  （无运行中的本用户 GPU 进程）

【运行速度】
K11A_dqn：最近30分钟约 634 episodes，平均每 Episode 2.84 秒
K11A_ddpg：最近30分钟约 601 episodes，平均每 Episode 2.99 秒
K11A_ppo：最近30分钟约 670 episodes，平均每 Episode 2.69 秒
K11B_dqn：最近30分钟约 669 episodes，平均每 Episode 2.69 秒
K11B_ddpg：最近30分钟约 1099 episodes，平均每 Episode 1.64 秒
K11B_ppo：最近30分钟约 751 episodes，平均每 Episode 2.40 秒
闭环测试吞吐量：活跃 worker 0 个，平均每 worker 20.0 任务/分钟，平均速率列表 []

【预计完成时间】
K11A_dqn 预计完成：None（动态 ETA，剩余 0 eps）
K11A_ddpg 预计完成：None（动态 ETA，剩余 0 eps）
K11A_ppo 预计完成：None（动态 ETA，剩余 0 eps）
K11B_dqn 预计完成：None（动态 ETA，剩余 0 eps）
K11B_ddpg 预计完成：None（动态 ETA，剩余 0 eps）
K11B_ppo 预计完成：None（动态 ETA，剩余 0 eps）
全部训练预计完成：2026-12-20 06:18:44
checkpoint 评估预计完成：2026-12-20 06:18:44（当前队列含 K11-C/K11-D/K11-A/B，按动态吞吐与训练结束后 8 worker 槽位估计）
Weighted 敏感性分析预计完成：2026-12-20 06:18:44（与评估队列共享资源；DEV 已完成 11/11，VAL 新完成 9/9）
全部实验预计完成：2026-12-20 06:18:44

【异常与处理】
当前未检测到异常（训练/评估进程存活，日志与 checkpoint 正常更新）。
最近恢复记录：
- RECOVERY 2026-12-19 22:33:26 K11A_ddpg initial OOM during simultaneous pool load on shared GPU1 (other user 10.5GB + K11B load peak); added K11 CPU-staged pool loader (same model/SHA/weights, reduced transient GPU peak) and relaunched; no episode lost (0 history rows).
- 2026-12-20 03:51:29 eval worker K11B_DEV_ddpg_ep3000 exited without DONE pid=2634913 gpu=1; log_tail=rch but unallocated. If reserved but unallocated memory is large try setting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to avoid fragmentation.  See documentation for Memory Management  (https://docs.pytorch.org/docs/stable/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf) 
- 2026-12-20 03:51:29 eval worker K11B_DEV_ddpg_ep3500 exited without DONE pid=2634914 gpu=1; log_tail=rch but unallocated. If reserved but unallocated memory is large try setting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to avoid fragmentation.  See documentation for Memory Management  (https://docs.pytorch.org/docs/stable/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf)

【下一阶段任务】
- 训练完成后自动执行 K11-A/B 9 个候选 checkpoint × 3 算法 × 2 变体 Dev-300 评估、C1 筛选与 Val-Seen 选定 checkpoint 评估；随后生成统计、7 张图、全部报告并分阶段提交 GitHub。
