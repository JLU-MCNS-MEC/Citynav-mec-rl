# K12-B 自动实验进展报告 2026-12-21 03:45:25 (CST)

【K12-B 自动实验进展】
- 当前北京时间：2026-12-21 03:45:25（Asia/Shanghai）
- 实验开始时间：2026-12-20 22:00:26（首次托管启动）
- 已运行时长：05:44:59（约 5.75 小时）

【训练进度】
- **DQN**：5000/5000（100.00%），状态 completed，GPU 0；Reward M100=0.6948, SR M100=44.00%, 成功单步时延 M100=106.96 ms。
- **DDPG**：5000/5000（100.00%），状态 completed，GPU 0；Reward M100=0.6949, SR M100=47.00%, 成功单步时延 M100=109.80 ms。
- **TD3**：5000/5000（100.00%），状态 completed，GPU 1；Reward M100=0.7029, SR M100=30.00%, 成功单步时延 M100=97.40 ms。
- **SAC**：5000/5000（100.00%），状态 completed，GPU 1；Reward M100=0.6190, SR M100=36.00%, 成功单步时延 M100=143.78 ms。
- **PPO**：5000/5000（100.00%），状态 completed，GPU 2；Reward M100=0.6874, SR M100=39.00%, 成功单步时延 M100=110.30 ms。

【Dev-300 与 C1 选择】
- Dev-300 候选总完成：45/45（每候选300任务，共13500任务）。
- **DQN**：完成候选 9/9；当前评估：无活动任务；C1状态：已完成 C1，选中 ep4500（Dev-300 avg_reward=0.710655，SR=54.3333%）；已完成候选中最高 Dev avg_reward=0.710655（ep4500）。
- **DDPG**：完成候选 9/9；当前评估：无活动任务；C1状态：已完成 C1，选中 ep1500（Dev-300 avg_reward=0.713712，SR=53.3333%）；已完成候选中最高 Dev avg_reward=0.713712（ep1500）。
- **TD3**：完成候选 9/9；当前评估：无活动任务；C1状态：已完成 C1，选中 ep5000（Dev-300 avg_reward=0.721234，SR=38.3333%）；已完成候选中最高 Dev avg_reward=0.721234（ep5000）。
- **SAC**：完成候选 9/9；当前评估：无活动任务；C1状态：已完成 C1，选中 ep1000（Dev-300 avg_reward=0.648639，SR=46.3333%）；已完成候选中最高 Dev avg_reward=0.648639（ep1000）。
- **PPO**：完成候选 9/9；当前评估：无活动任务；C1状态：已完成 C1，选中 ep5000（Dev-300 avg_reward=0.704567，SR=46.3333%）；已完成候选中最高 Dev avg_reward=0.704567（ep5000）。

【Val-Seen 闭环】
- 选中检查点 Val-Seen 完成：5/5（每个2498任务，共12490任务）。
- **DQN**：2498/2498（选中 ep4500）。
- **DDPG**：2498/2498（选中 ep1500）。
- **TD3**：2498/2498（选中 ep5000）。
- **SAC**：2498/2498（选中 ep1000）。
- **PPO**：2498/2498（选中 ep5000）。

【GPU 使用情况】
- GPU0 NVIDIA GeForce RTX 5090：利用率 0%，温度 26.0°C，显存 已用 12 MiB / 总 32607 MiB / 剩余 32100 MiB；任务：无；非本实验进程：无；OOM风险：低。
- GPU1 NVIDIA GeForce RTX 5090：利用率 0%，温度 28.0°C，显存 已用 11 MiB / 总 32607 MiB / 剩余 32101 MiB；任务：无；非本实验进程：无；OOM风险：低。
- GPU2 NVIDIA GeForce RTX 5090：利用率 0%，温度 27.0°C，显存 已用 642 MiB / 总 32607 MiB / 剩余 31470 MiB；任务：无；非本实验进程：无；OOM风险：低。

【异常与自动修复】
- 当前异常：无。
- 最近自动修复记录：[2026-12-20 22:00:26] WATCHDOG ops heartbeat read fail [Errno 2] No such file or directory: '/data/citynav_mec/logs/p9_k12b/k12b_ops_heartbeat.json'; checking processes。

【预计完成时间】
- DQN 训练完成：2026-12-21 03:45:25（completed）
- DDPG 训练完成：2026-12-21 03:45:25（completed）
- TD3 训练完成：2026-12-21 03:45:25（completed）
- SAC 训练完成：2026-12-21 03:45:25（completed）
- PPO 训练完成：2026-12-21 03:45:25（completed）
- 全部训练完成：2026-12-21 03:45:25
- 全部 Dev-300 完成：等待评估worker速率测量/队列
- 全部 Val-Seen 完成：等待评估worker速率测量/队列
- 整体实验最终完成：N/A（动态更新；剩余评估任务 0；awaiting eval workers/GPU availability; no fabricated exact ETA）
- 当前剩余闭环任务数：0（Dev-300 剩余 0；Val-Seen 剩余 0）。

【GitHub 同步】
- 最新远端已核验 commit：d9650dee88a1ac6e4647b84dec77d7844ddc9aa8（远端 SHA=d9650dee88a1ac6e4647b84dec77d7844ddc9aa8，成功=True）
- 最近推送时间：2026-12-21 03:18:28
- 已推送结果/阶段：['stage3:2f278cf5', 'stage2:6840b84c', 'stage1:ba8ceadf', 'stage4_ppo:4cd0c5cb', 'stage4_dqn:9520bce6', 'stage4_sac:6cf618cd', 'stage4_td3:58224409', 'stage4_ddpg:906c0265', 'stage5_sac:bf760788', 'stage5_ppo:37ffc790', 'stage5_td3:bd651f27', 'stage5_dqn:57bc5632', 'stage5_ddpg:d9650dee']
- 尚未完成阶段：['stage6', 'stage7']

【下一阶段任务】
- 自动接续：调度器按安全GPU容量继续训练（每卡最多2个本实验计算进程，尊重其他用户GPU占用），候选 checkpoint 完成后自动进入 Dev-300 队列；9个候选完成自动 C1 选择并启动 Val-Seen；全部完成后自动统计、6张图、10份报告+manifest 与 GitHub 分阶段推送和远端校验。

说明：本报告由持久化守护进程每30分钟写入服务器报告目录；本聊天窗口不保证主动推送消息，未虚假宣称已向聊天窗口发送。
