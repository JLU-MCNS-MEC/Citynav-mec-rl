# K12-A 阶段进度报告 2026-12-20 20:52:34 (CST)

【当前时间】2026-12-20 20:52:34（Asia/Shanghai）

【状态空间修正情况】
- 历史时延口径检查：K11-A legacy base74 保留作预测器输入分支；DRL 分支 base[7+7i]/[8+7i]/[9+7i] 使用当前 Stage17 candidate_table 实际上行/推理/服务时延；预训练代码/数据/checkpoint 审计 PASS（`K12A_PRETRAIN_CODE_AUDIT.md`）。
- 预测器兼容性：4408 个真实环境状态配对检查，legacy state129/动作概率/一致性/分歧/q_SR 与 K11-A 最大差 0.0（`K12A_PREDICTOR_COMPATIBILITY_AUDIT.md`）。
- 特征恒等式：base[9+7i]*100 与候选 d_coll 最大误差 1.19e-5 ms，state[77+i]*400 最大误差 2.67e-5 ms，最低时延节点一致率 100%，排序反转 0.0（`K12A_STATE_CONSISTENCY_AUDIT.md`）。
- 奖励恒等式：5 条固定轨迹 K10-A/K11-A/K12-A 奖励序列完全一致（最大差 0.0）；`K12A_REWARD_IDENTITY_AUDIT.md`。
- 单元测试：6/6 PASS（`data/k12a_unit_tests.txt`）。
- 当前异常：无。

【训练进度】
- **DQN**：5000/5000（100.00%），状态 completed，GPU 0；Reward M100=0.6728, SR M100=43.00%, 成功单步时延 M100=120.01 ms。
- **DDPG**：5000/5000（100.00%），状态 completed，GPU 2；Reward M100=0.6300, SR M100=32.00%, 成功单步时延 M100=135.19 ms。
- **TD3**：5000/5000（100.00%），状态 completed，GPU 2；Reward M100=0.6859, SR M100=31.00%, 成功单步时延 M100=105.54 ms。
- **SAC**：5000/5000（100.00%），状态 completed，GPU 1；Reward M100=0.5965, SR M100=36.00%, 成功单步时延 M100=149.04 ms。
- **PPO**：5000/5000（100.00%），状态 completed，GPU 0；Reward M100=0.6678, SR M100=37.00%, 成功单步时延 M100=119.44 ms。

【Dev-300进度】
- **DQN**：完成候选 9/9；当前评估：无活动任务；已评估候选中最高平均奖励：0.696744（ep4000）。
- **DDPG**：完成候选 9/9；当前评估：无活动任务；已评估候选中最高平均奖励：0.673672（ep4500）。
- **TD3**：完成候选 9/9；当前评估：无活动任务；已评估候选中最高平均奖励：0.699120（ep4000）。
- **SAC**：完成候选 9/9；当前评估：无活动任务；已评估候选中最高平均奖励：0.622921（ep1000）。
- **PPO**：完成候选 9/9；当前评估：无活动任务；已评估候选中最高平均奖励：0.703051（ep5000）。

【Val-Seen进度】
- **DQN**：2419/2498。
- **DDPG**：2498/2498。
- **TD3**：2498/2498。
- **SAC**：2498/2498。
- **PPO**：2410/2498。

【诊断结果】
- 诊断来源：Val-Seen DDPG；同专家最低时延选择率 90.7750%；平均同专家时延损失 5.06 ms；Top-4 动作占比 100.0000%；状态时延最大一致性误差 4.76837158203125e-05 ms。

【GPU使用情况】
- GPU0 NVIDIA GeForce RTX 5090：利用率 28%，显存总 32607 MiB / 已用 8197 MiB / 剩余 23915 MiB；本用户运行进程：K12A_VAL_SEEN_dqn_ep4000 (eval, pid 3562057)；非本实验进程：无。
- GPU1 NVIDIA GeForce RTX 5090：利用率 35%，显存总 32607 MiB / 已用 8192 MiB / 剩余 23920 MiB；本用户运行进程：K12A_VAL_SEEN_ppo_ep5000 (eval, pid 3566146)；非本实验进程：无。
- GPU2 NVIDIA GeForce RTX 5090：利用率 0%，显存总 32607 MiB / 已用 642 MiB / 剩余 31470 MiB；本用户运行进程：无；非本实验进程：无。

【运行速度】
- 最近约40分钟每算法样本速率：DQN 26.35 ep/min; DDPG 35.44 ep/min; TD3 39.70 ep/min; SAC 32.08 ep/min; PPO 25.45 ep/min。
- 平均每 Episode 耗时：DQN 2.33s; DDPG 2.22s; TD3 2.07s; SAC 2.04s; PPO 2.25s。
- 闭环任务吞吐量：活动评估任务 2 个，测得聚合速率 42.96 tasks/min（无活动评估时为 N/A）；已完成闭环任务 25823/25990。
- 队列中待执行任务数：训练待排队 0，评估待执行（含未满足依赖候选/Val）2。

【预计完成时间】
- DQN 训练完成：2026-12-20 20:52:34（completed）
- DDPG 训练完成：2026-12-20 20:52:34（completed）
- TD3 训练完成：2026-12-20 20:52:34（completed）
- SAC 训练完成：2026-12-20 20:52:34（completed）
- PPO 训练完成：2026-12-20 20:52:34（completed）
- 全部训练完成：2026-12-20 20:52:34
- 全部 Dev-300 完成：2026-12-20 20:56:27
- 全部 Val-Seen 完成：2026-12-20 20:56:27
- 绘图与分析完成：2026-12-20 21:26:27
- 整体实验最终完成：2026-12-20 21:26:27（动态更新；measured aggregate active-eval throughput）

【异常与自动修复】
- 最近自动修复记录：[2026-12-20 15:57:28] WATCHDOG ops heartbeat read fail [Errno 2] No such file or directory: '/data/citynav_mec/logs/p9_k12a/k12a_ops_heartbeat.json'; checking processes。

【GitHub同步】
- 已推送阶段：{'stage1': '26847e1b1c54', 'stage1_supplement': '16eeec8be260', 'stage2': 'f63bd08b9b3c', 'stage3_sac': '986f5a71fa39', 'stage3_td3': 'd3a87e17c3da', 'stage3_ddpg': '26fbdf3990c3', 'stage3_dqn': 'e579a0232e23', 'stage3_ppo': '5a59653dd538', 'stage4_dqn': 'bbddaa1fde45', 'stage4_ddpg': '58e1e5146f08', 'stage4_td3': '2f18529f36ba', 'stage4_sac': 'cdc28db26abb', 'stage4_ppo': 'e98aa391a43e', 'stage5_ddpg': '57bd5cc6f891', 'stage5_td3': 'fe8530a1f924', 'stage5_sac': '90e721e4943f'}; 最新 commit：90e721e4943f9af0e794dd8510c841cca6050c9e; 链接：{'final_report': 'https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/exp/citynav-mec-fixed50m-topdown/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_unified_latency_state/k12a/K12A_FINAL_COMPARATIVE_REPORT.md'}

【下一阶段任务】
- 自动接续：调度器按安全GPU容量继续训练（当前GPU1如被他人占用则仅用GPU0/GPU2，每卡最多2个本实验主进程），候选 checkpoint 完成后自动进入 Dev-300 队列；9个候选完成自动C1选择并启动 Val-Seen；全部完成后自动统计、12张图、最终报告与GitHub验证。

说明：本报告由持久化守护进程写入服务器报告目录；未向外部发送通知。
