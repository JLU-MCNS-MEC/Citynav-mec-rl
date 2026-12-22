# K10-A / K11-A 6000-Episode 统一闭环评估自动进展报告

- 生成时间（北京时间）：2026-12-22 22:29:17（Asia/Shanghai）；触发：scheduler_loop
- 实验整体进度：143/172 units（83.14%），已完成=143（其中新完成=47，历史复用=96），运行中=6，等待中=23；154 Dev300 candidate checkpoints (14 strategies x 11) + 14 DRL Val-Seen policies + 4 fixed Val-Seen policies = 172 units; reused historical results count as completed

## 一、Dev-300 逐组逐算法进度（11候选/算法，Ep1000–6000）
### K10-A
- **DQN**：已完成候选 11/11（历史复用 0，新完成 11）；已完成最高 Dev avg_reward=0.699029909825（ep5500），已完成平均=0.649194；当前评估：无活动；C1状态：已选C1 ep5500
- **DDQN**：已完成候选 11/11（历史复用 9，新完成 2）；已完成最高 Dev avg_reward=0.700594661745（ep4000），已完成平均=0.653667；当前评估：无活动；C1状态：已选C1 ep4000
- **Dueling DQN**：已完成候选 11/11（历史复用 0，新完成 11）；已完成最高 Dev avg_reward=0.690192628011（ep6000），已完成平均=0.655331；当前评估：无活动；C1状态：已选C1 ep6000
- **PPO**：已完成候选 11/11（历史复用 9，新完成 2）；已完成最高 Dev avg_reward=0.665012694930（ep5500），已完成平均=0.647955；当前评估：无活动；C1状态：已选C1 ep5500
- **SAC**：已完成候选 11/11（历史复用 9，新完成 2）；已完成最高 Dev avg_reward=0.716338031808（ep6000），已完成平均=0.697709；当前评估：无活动；C1状态：已选C1 ep6000
- **TD3**：已完成候选 11/11（历史复用 9，新完成 2）；已完成最高 Dev avg_reward=0.686909837804（ep6000），已完成平均=0.672707；当前评估：无活动；C1状态：已选C1 ep6000
- **DDPG**：已完成候选 11/11（历史复用 9，新完成 2）；已完成最高 Dev avg_reward=0.712243669658（ep6000），已完成平均=0.698424；当前评估：无活动；C1状态：已选C1 ep6000
### K11-A
- **DQN**：已完成候选 6/11（历史复用 0，新完成 6）；已完成最高 Dev avg_reward=0.670460061219（ep3500），已完成平均=0.613778；当前评估：ep4000 running 209/300 (pid 1789508); ep4500 running 165/300 (pid 1792403); ep5000 running 112/300 (pid 1797156); ep5500 running 2/300 (pid 1803403)；C1状态：pending
- **DDQN**：已完成候选 11/11（历史复用 9，新完成 2）；已完成最高 Dev avg_reward=0.694524953683（ep5000），已完成平均=0.660384；当前评估：无活动；C1状态：已选C1 ep5000
- **Dueling DQN**：已完成候选 0/11（历史复用 0，新完成 0）；已完成最高 Dev avg_reward=N/A，已完成平均=N/A；当前评估：无活动；C1状态：pending
- **PPO**：已完成候选 9/11（历史复用 9，新完成 0）；已完成最高 Dev avg_reward=0.681547592448（ep5000），已完成平均=0.646748；当前评估：无活动；C1状态：pending
- **SAC**：已完成候选 9/11（历史复用 9，新完成 0）；已完成最高 Dev avg_reward=0.716207737636（ep5000），已完成平均=0.695206；当前评估：无活动；C1状态：pending
- **TD3**：已完成候选 9/11（历史复用 9，新完成 0）；已完成最高 Dev avg_reward=0.687844303185（ep4000），已完成平均=0.671087；当前评估：无活动；C1状态：pending
- **DDPG**：已完成候选 11/11（历史复用 9，新完成 2）；已完成最高 Dev avg_reward=0.705688417437（ep5000），已完成平均=0.688813；当前评估：无活动；C1状态：已选C1 ep5000

## 二、Val-Seen 闭环进度（每策略完整连续2498任务，禁止分片）
- K10-A / DQN（选中 ep5500）：2498/2498，状态=completed 【已完成】 SR=51.72%, avg_reward=0.682620, L_succ=115.29ms, SWSE=0.383053, pid=-
- K10-A / DDQN（ep4000）：历史复用完整2498；avg_reward=0.681759, SR=50.96%, L_succ=118.23ms, SWSE=0.374038
- K10-A / Dueling DQN（选中 ep6000）：2306/2498，状态=running 【临时值，未完成】 SR=53.04%, avg_reward=0.686426, L_succ=115.73ms, SWSE=0.392255, pid=1635442
- K10-A / PPO（选中 ep5500）：2278/2498，状态=running 【临时值，未完成】 SR=51.01%, avg_reward=0.657099, L_succ=126.56ms, SWSE=0.364836, pid=1639977
- K10-A / SAC（选中 ep6000）：2498/2498，状态=completed 【已完成】 SR=42.11%, avg_reward=0.706578, L_succ=102.42ms, SWSE=0.324089, pid=-
- K10-A / TD3（选中 ep6000）：2498/2498，状态=completed 【已完成】 SR=38.75%, avg_reward=0.680233, L_succ=114.47ms, SWSE=0.287705, pid=-
- K10-A / DDPG（选中 ep6000）：2498/2498，状态=completed 【已完成】 SR=50.68%, avg_reward=0.708983, L_succ=105.79ms, SWSE=0.386174, pid=-
- K11-A / DQN：尚未C1选择（等待全部11 Dev-300候选）
- K11-A / DDQN（ep5000）：历史复用完整2498；avg_reward=0.690177, SR=51.64%, L_succ=113.92ms, SWSE=0.384044
- K11-A / Dueling DQN：尚未C1选择（等待全部11 Dev-300候选）
- K11-A / PPO：尚未C1选择（等待全部11 Dev-300候选）
- K11-A / SAC：尚未C1选择（等待全部11 Dev-300候选）
- K11-A / TD3：尚未C1选择（等待全部11 Dev-300候选）
- K11-A / DDPG（ep5000）：历史复用完整2498；avg_reward=0.700394, SR=51.40%, L_succ=111.19ms, SWSE=0.385412
- 固定策略 / Min-Latency：历史复用完整2498（两实验组共享同一环境/任务）；avg_reward=0.745031, SR=48.24%, L_succ=91.03ms, SWSE=0.383583
- 固定策略 / Max-Quality-SR：历史复用完整2498（两实验组共享同一环境/任务）；avg_reward=0.567215, SR=58.33%, L_succ=171.99ms, SWSE=0.357556
- 固定策略 / RAGA-SR：历史复用完整2498（两实验组共享同一环境/任务）；avg_reward=0.744879, SR=49.04%, L_succ=91.07ms, SWSE=0.389910
- 固定策略 / RAGA-F1：2498/2498，状态=completed 【已完成】 SR=48.44%, avg_reward=0.745129, L_succ=90.99ms, SWSE=0.385218, pid=-

## 三、GPU 状态与进程
- GPU0 NVIDIA GeForce RTX 5090：利用率 73%，显存 已用 16596 / 总 32607 / 剩余 15516 MiB；本实验进程：PID 1639977 VAL_SEEN_K10-A_ppo 8392MiB; PID 1803403 DEV300_K11-A_dqn_ep5500 8182MiB；其他用户进程：无
- GPU1 NVIDIA GeForce RTX 5090：利用率 67%，显存 已用 16595 / 总 32607 / 剩余 15517 MiB；本实验进程：PID 1635442 VAL_SEEN_K10-A_dueling_dqn 8392MiB; PID 1792403 DEV300_K11-A_dqn_ep4500 8182MiB；其他用户进程：无
- GPU2 NVIDIA GeForce RTX 5090：利用率 69%，显存 已用 17017 / 总 32607 / 剩余 15095 MiB；本实验进程：PID 1789508 DEV300_K11-A_dqn_ep4000 8182MiB; PID 1797156 DEV300_K11-A_dqn_ep5000 8182MiB；其他用户进程：PID 859489 /usr/libexec/gnome-remote-desktop-daemon 506MiB

## 四、异常与自动修复记录
- [2026-12-22 19:14:02] raga_f1_restart_exact_qf1: Restarted RAGA-F1 Val-Seen from task 0 with exact raw JSON double Q_F1 values instead of float32-truncated table; previous partial output preserved in diagnostics/raga_f1_float32_aborted_20261222_191235 (no completed result overwritten).（原因: Strict provenance requirement: Q_F1 must be exact dev_macro_f1 values read from original expert_pool_stage14r.json (float32 difference <=1.8e-8)；修复: Evaluator now reads exact JSON doubles for RAGA-F1 prior; complete previous partial dir moved to diagnostics; full job restarted (not resumed with changed prior).；恢复: True）
- [2026-12-22 19:14:02] historical_dqn_audit: Historical DQN confirmed DDQN via code/checkpoint audit; 154 candidate checkpoints audited pass; 90 historical Dev300 + 10 historical ValSeen DRL + 3 fixed journals audit pass; unified C1 tie rule pre-registered（原因: Initial task setup；修复: Read-only audit; no historical data modified；恢复: True）
- [2026-12-22 19:16:47] watchdog_restart_final_pipeline: pid=1453926 log=/data/citynav_mec/logs/k10a_k11a_6000_closed_loop_evaluation/final_pipeline_restart.log（原因: final pipeline waiter not alive；修复: relaunch co_finalize.py --wait-run；恢复: True）
- [2026-12-22 19:46:49] watchdog_restart_daemon: push_daemon pid=1509934 log=/data/citynav_mec/logs/k10a_k11a_6000_closed_loop_evaluation/push_restart.log（原因: heartbeat stale 229s；修复: relaunch co_push_daemon.py without affecting others；恢复: True）
- 最新监控摘要：{"time": "2026-12-22 22:26:31", "anomalies": []}

## 五、动态 ETA（基于实测吞吐量）
- 实测单槽中位吞吐量：28.28 tasks/min；观测 Dev-300 速率=['28.28', '28.32', '31.57'] tasks/min；Val-Seen 速率=['24.49', '24.79'] tasks/min
- 已知剩余任务动态 ETA：约 41.3 min（约 0.69 h）；若尚未C1选择的 5 个DRL策略全部需新跑Val-Seen，上限约 114.9 min（约 1.92 h）；未选Val-Seen任务上限=12490。
- 当前活动任务 ETA：
  - Val-Seen:K10-A:Dueling DQN:ep6000: 2306/2498，rate=24.49/min，剩余 192 tasks，ETA≈7.8 min
  - Val-Seen:K10-A:PPO:ep5500: 2278/2498，rate=24.79/min，剩余 220 tasks，ETA≈8.9 min
  - Dev-300:K11-A:DQN:ep4000: 210/300，rate=28.28/min，剩余 90 tasks，ETA≈3.2 min
  - Dev-300:K11-A:DQN:ep4500: 165/300，rate=28.32/min，剩余 135 tasks，ETA≈4.8 min
  - Dev-300:K11-A:DQN:ep5000: 112/300，rate=31.57/min，剩余 188 tasks，ETA≈6.0 min
  - Dev-300:K11-A:DQN:ep5500: 2/300，rate=16.59/min，剩余 298 tasks，ETA≈18.0 min

## 六、GitHub 同步状态
- 最近成功时间：2026-12-22 21:59:30；commit：0aaec38b0f8d0a7f82aca9f7a4c96d6cc3f9ea99；已同步阶段：[1]；最近错误：None

## 七、下一步自动任务
- 调度器持续按安全GPU容量运行缺失 Dev-300；每算法11候选完成后立即统一C1选择；若新选中与历史一致且审计通过则复用历史Val-Seen，否则自动启动完整2498连续任务；RAGA-F1完整Val-Seen已优先运行；全部完成后自动指标重算、Bootstrap、7图、中文报告、验收与GitHub分阶段推送。

