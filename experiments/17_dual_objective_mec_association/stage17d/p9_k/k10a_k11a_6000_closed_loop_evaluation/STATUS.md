# K10-A / K11-A 6000-Episode 统一闭环评估自动进展报告

- 生成时间（北京时间）：2026-12-22 22:59:32（Asia/Shanghai）；触发：scheduler_loop
- 实验整体进度：157/172 units（91.28%），已完成=157（其中新完成=61，历史复用=96），运行中=6，等待中=9；154 Dev300 candidate checkpoints (14 strategies x 11) + 14 DRL Val-Seen policies + 4 fixed Val-Seen policies = 172 units; reused historical results count as completed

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
- **DQN**：已完成候选 11/11（历史复用 0，新完成 11）；已完成最高 Dev avg_reward=0.695048062797（ep5500），已完成平均=0.644151；当前评估：无活动；C1状态：已选C1 ep5500
- **DDQN**：已完成候选 11/11（历史复用 9，新完成 2）；已完成最高 Dev avg_reward=0.694524953683（ep5000），已完成平均=0.660384；当前评估：无活动；C1状态：已选C1 ep5000
- **Dueling DQN**：已完成候选 7/11（历史复用 0，新完成 7）；已完成最高 Dev avg_reward=0.681713779168（ep4000），已完成平均=0.617271；当前评估：ep4500 running 242/300 (pid 1844044); ep5000 running 241/300 (pid 1844619); ep5500 running 233/300 (pid 1845399); ep6000 running 108/300 (pid 1853251)；C1状态：pending
- **PPO**：已完成候选 9/11（历史复用 9，新完成 0）；已完成最高 Dev avg_reward=0.681547592448（ep5000），已完成平均=0.646748；当前评估：ep5500 running 33/300 (pid 1857792)；C1状态：pending
- **SAC**：已完成候选 9/11（历史复用 9，新完成 0）；已完成最高 Dev avg_reward=0.716207737636（ep5000），已完成平均=0.695206；当前评估：无活动；C1状态：pending
- **TD3**：已完成候选 9/11（历史复用 9，新完成 0）；已完成最高 Dev avg_reward=0.687844303185（ep4000），已完成平均=0.671087；当前评估：无活动；C1状态：pending
- **DDPG**：已完成候选 11/11（历史复用 9，新完成 2）；已完成最高 Dev avg_reward=0.705688417437（ep5000），已完成平均=0.688813；当前评估：无活动；C1状态：已选C1 ep5000

## 二、Val-Seen 闭环进度（每策略完整连续2498任务，禁止分片）
- K10-A / DQN（选中 ep5500）：2498/2498，状态=completed 【已完成】 SR=51.72%, avg_reward=0.682620, L_succ=115.29ms, SWSE=0.383053, pid=-
- K10-A / DDQN（ep4000）：历史复用完整2498；avg_reward=0.681759, SR=50.96%, L_succ=118.23ms, SWSE=0.374038
- K10-A / Dueling DQN（选中 ep6000）：2498/2498，状态=completed 【已完成】 SR=52.44%, avg_reward=0.684801, L_succ=116.20ms, SWSE=0.387315, pid=-
- K10-A / PPO（选中 ep5500）：2498/2498，状态=completed 【已完成】 SR=50.12%, avg_reward=0.655586, L_succ=126.87ms, SWSE=0.358126, pid=-
- K10-A / SAC（选中 ep6000）：2498/2498，状态=completed 【已完成】 SR=42.11%, avg_reward=0.706578, L_succ=102.42ms, SWSE=0.324089, pid=-
- K10-A / TD3（选中 ep6000）：2498/2498，状态=completed 【已完成】 SR=38.75%, avg_reward=0.680233, L_succ=114.47ms, SWSE=0.287705, pid=-
- K10-A / DDPG（选中 ep6000）：2498/2498，状态=completed 【已完成】 SR=50.68%, avg_reward=0.708983, L_succ=105.79ms, SWSE=0.386174, pid=-
- K11-A / DQN（选中 ep5500）：567/2498，状态=running 【临时值，未完成】 SR=61.73%, avg_reward=0.705518, L_succ=112.70ms, SWSE=0.460762, pid=1829529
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
- GPU0 NVIDIA GeForce RTX 5090：利用率 60%，显存 已用 16386 / 总 32607 / 剩余 15726 MiB；本实验进程：PID 1844619 DEV300_K11-A_dueling_dqn_ep5000 8182MiB; PID 1845399 DEV300_K11-A_dueling_dqn_ep5500 8182MiB；其他用户进程：无
- GPU1 NVIDIA GeForce RTX 5090：利用率 66%，显存 已用 16385 / 总 32607 / 剩余 15727 MiB；本实验进程：PID 1844044 DEV300_K11-A_dueling_dqn_ep4500 8182MiB; PID 1853251 DEV300_K11-A_dueling_dqn_ep6000 8182MiB；其他用户进程：无
- GPU2 NVIDIA GeForce RTX 5090：利用率 35%，显存 已用 17015 / 总 32607 / 剩余 15097 MiB；本实验进程：PID 1829529 VAL_SEEN_K11-A_dqn 8182MiB; PID 1857792 DEV300_K11-A_ppo_ep5500 8180MiB；其他用户进程：PID 859489 /usr/libexec/gnome-remote-desktop-daemon 506MiB

## 四、异常与自动修复记录
- [2026-12-22 19:14:02] raga_f1_restart_exact_qf1: Restarted RAGA-F1 Val-Seen from task 0 with exact raw JSON double Q_F1 values instead of float32-truncated table; previous partial output preserved in diagnostics/raga_f1_float32_aborted_20261222_191235 (no completed result overwritten).（原因: Strict provenance requirement: Q_F1 must be exact dev_macro_f1 values read from original expert_pool_stage14r.json (float32 difference <=1.8e-8)；修复: Evaluator now reads exact JSON doubles for RAGA-F1 prior; complete previous partial dir moved to diagnostics; full job restarted (not resumed with changed prior).；恢复: True）
- [2026-12-22 19:14:02] historical_dqn_audit: Historical DQN confirmed DDQN via code/checkpoint audit; 154 candidate checkpoints audited pass; 90 historical Dev300 + 10 historical ValSeen DRL + 3 fixed journals audit pass; unified C1 tie rule pre-registered（原因: Initial task setup；修复: Read-only audit; no historical data modified；恢复: True）
- [2026-12-22 19:16:47] watchdog_restart_final_pipeline: pid=1453926 log=/data/citynav_mec/logs/k10a_k11a_6000_closed_loop_evaluation/final_pipeline_restart.log（原因: final pipeline waiter not alive；修复: relaunch co_finalize.py --wait-run；恢复: True）
- [2026-12-22 19:46:49] watchdog_restart_daemon: push_daemon pid=1509934 log=/data/citynav_mec/logs/k10a_k11a_6000_closed_loop_evaluation/push_restart.log（原因: heartbeat stale 229s；修复: relaunch co_push_daemon.py without affecting others；恢复: True）
- 最新监控摘要：{"time": "2026-12-22 22:56:31", "anomalies": []}

## 五、动态 ETA（基于实测吞吐量）
- 实测单槽中位吞吐量：30.05 tasks/min；观测 Dev-300 速率=['28.78', '30.05', '29.76', '30.43', '27.73'] tasks/min；Val-Seen 速率=['34.54'] tasks/min
- 已知剩余任务动态 ETA：约 27.3 min（约 0.46 h）；若尚未C1选择的 4 个DRL策略全部需新跑Val-Seen，上限约 82.8 min（约 1.38 h）；未选Val-Seen任务上限=9992。
- 当前活动任务 ETA：
  - Val-Seen:K11-A:DQN:ep5500: 567/2498，rate=34.54/min，剩余 1931 tasks，ETA≈55.9 min
  - Dev-300:K11-A:Dueling DQN:ep4500: 242/300，rate=28.78/min，剩余 58 tasks，ETA≈2.0 min
  - Dev-300:K11-A:Dueling DQN:ep5000: 241/300，rate=30.05/min，剩余 59 tasks，ETA≈2.0 min
  - Dev-300:K11-A:Dueling DQN:ep5500: 233/300，rate=29.76/min，剩余 67 tasks，ETA≈2.3 min
  - Dev-300:K11-A:Dueling DQN:ep6000: 109/300，rate=30.43/min，剩余 191 tasks，ETA≈6.3 min
  - Dev-300:K11-A:PPO:ep5500: 33/300，rate=27.73/min，剩余 267 tasks，ETA≈9.6 min

## 六、GitHub 同步状态
- 最近成功时间：2026-12-22 22:32:50；commit：d7a0ecf4cb6e72e47dc9bcbe601b44a4ba6051c1；已同步阶段：[1]；最近错误：None

## 七、下一步自动任务
- 调度器持续按安全GPU容量运行缺失 Dev-300；每算法11候选完成后立即统一C1选择；若新选中与历史一致且审计通过则复用历史Val-Seen，否则自动启动完整2498连续任务；RAGA-F1完整Val-Seen已优先运行；全部完成后自动指标重算、Bootstrap、7图、中文报告、验收与GitHub分阶段推送。

