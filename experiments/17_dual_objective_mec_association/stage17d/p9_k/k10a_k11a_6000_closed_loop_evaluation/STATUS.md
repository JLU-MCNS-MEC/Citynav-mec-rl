# K10-A / K11-A 6000-Episode 统一闭环评估自动进展报告

- 生成时间（北京时间）：2026-12-22 19:12:58（Asia/Shanghai）；触发：scheduler_loop
- 实验整体进度：93/172 units（54.07%），已完成=93（其中新完成=0，历史复用=93），运行中=2，等待中=77；154 Dev300 candidate checkpoints (14 strategies x 11) + 14 DRL Val-Seen policies + 4 fixed Val-Seen policies = 172 units; reused historical results count as completed

## 一、Dev-300 逐组逐算法进度（11候选/算法，Ep1000–6000）
### K10-A
- **DQN**：已完成候选 0/11（历史复用 0，新完成 0）；已完成最高 Dev avg_reward=N/A，已完成平均=N/A；当前评估：ep1000 running 242/300 (pid 1427509)；C1状态：pending
- **DDQN**：已完成候选 9/11（历史复用 9，新完成 0）；已完成最高 Dev avg_reward=0.700594661745（ep4000），已完成平均=0.645789；当前评估：无活动；C1状态：pending
- **Dueling DQN**：已完成候选 0/11（历史复用 0，新完成 0）；已完成最高 Dev avg_reward=N/A，已完成平均=N/A；当前评估：无活动；C1状态：pending
- **PPO**：已完成候选 9/11（历史复用 9，新完成 0）；已完成最高 Dev avg_reward=0.661975312868（ep5000），已完成平均=0.644286；当前评估：无活动；C1状态：pending
- **SAC**：已完成候选 9/11（历史复用 9，新完成 0）；已完成最高 Dev avg_reward=0.711985816579（ep5000），已完成平均=0.694198；当前评估：无活动；C1状态：pending
- **TD3**：已完成候选 9/11（历史复用 9，新完成 0）；已完成最高 Dev avg_reward=0.685837259441（ep3000），已完成平均=0.670266；当前评估：无活动；C1状态：pending
- **DDPG**：已完成候选 9/11（历史复用 9，新完成 0）；已完成最高 Dev avg_reward=0.703897334355（ep1500），已完成平均=0.696954；当前评估：无活动；C1状态：pending
### K11-A
- **DQN**：已完成候选 0/11（历史复用 0，新完成 0）；已完成最高 Dev avg_reward=N/A，已完成平均=N/A；当前评估：无活动；C1状态：pending
- **DDQN**：已完成候选 9/11（历史复用 9，新完成 0）；已完成最高 Dev avg_reward=0.694524953683（ep5000），已完成平均=0.655039；当前评估：无活动；C1状态：pending
- **Dueling DQN**：已完成候选 0/11（历史复用 0，新完成 0）；已完成最高 Dev avg_reward=N/A，已完成平均=N/A；当前评估：无活动；C1状态：pending
- **PPO**：已完成候选 9/11（历史复用 9，新完成 0）；已完成最高 Dev avg_reward=0.681547592448（ep5000），已完成平均=0.646748；当前评估：无活动；C1状态：pending
- **SAC**：已完成候选 9/11（历史复用 9，新完成 0）；已完成最高 Dev avg_reward=0.716207737636（ep5000），已完成平均=0.695206；当前评估：无活动；C1状态：pending
- **TD3**：已完成候选 9/11（历史复用 9，新完成 0）；已完成最高 Dev avg_reward=0.687844303185（ep4000），已完成平均=0.671087；当前评估：无活动；C1状态：pending
- **DDPG**：已完成候选 9/11（历史复用 9，新完成 0）；已完成最高 Dev avg_reward=0.705688417437（ep5000），已完成平均=0.689117；当前评估：无活动；C1状态：pending

## 二、Val-Seen 闭环进度（每策略完整连续2498任务，禁止分片）
- K10-A / DQN：尚未C1选择（等待全部11 Dev-300候选）
- K10-A / DDQN：尚未C1选择（等待全部11 Dev-300候选）
- K10-A / Dueling DQN：尚未C1选择（等待全部11 Dev-300候选）
- K10-A / PPO：尚未C1选择（等待全部11 Dev-300候选）
- K10-A / SAC：尚未C1选择（等待全部11 Dev-300候选）
- K10-A / TD3：尚未C1选择（等待全部11 Dev-300候选）
- K10-A / DDPG：尚未C1选择（等待全部11 Dev-300候选）
- K11-A / DQN：尚未C1选择（等待全部11 Dev-300候选）
- K11-A / DDQN：尚未C1选择（等待全部11 Dev-300候选）
- K11-A / Dueling DQN：尚未C1选择（等待全部11 Dev-300候选）
- K11-A / PPO：尚未C1选择（等待全部11 Dev-300候选）
- K11-A / SAC：尚未C1选择（等待全部11 Dev-300候选）
- K11-A / TD3：尚未C1选择（等待全部11 Dev-300候选）
- K11-A / DDPG：尚未C1选择（等待全部11 Dev-300候选）
- 固定策略 / Min-Latency：历史复用完整2498（两实验组共享同一环境/任务）；avg_reward=0.745031, SR=48.24%, L_succ=91.03ms, SWSE=0.383583
- 固定策略 / Max-Quality-SR：历史复用完整2498（两实验组共享同一环境/任务）；avg_reward=0.567215, SR=58.33%, L_succ=171.99ms, SWSE=0.357556
- 固定策略 / RAGA-SR：历史复用完整2498（两实验组共享同一环境/任务）；avg_reward=0.744879, SR=49.04%, L_succ=91.07ms, SWSE=0.389910
- 固定策略 / RAGA-F1：4/2498，状态=running 【临时值，未完成】 SR=50.00%, avg_reward=0.753559, L_succ=90.58ms, SWSE=0.398097, pid=1444381

## 三、GPU 状态与进程
- GPU0 NVIDIA GeForce RTX 5090：利用率 27%，显存 已用 28761 / 总 32607 / 剩余 3351 MiB；本实验进程：无；其他用户进程：PID 1278875 VLLM::Worker_TP0 28744MiB
- GPU1 NVIDIA GeForce RTX 5090：利用率 100%，显存 已用 28760 / 总 32607 / 剩余 3352 MiB；本实验进程：无；其他用户进程：PID 1278876 VLLM::Worker_TP1 28744MiB
- GPU2 NVIDIA GeForce RTX 5090：利用率 68%，显存 已用 22765 / 总 32607 / 剩余 9347 MiB；本实验进程：PID 1427509 DEV300_K10-A_dqn_ep1000 8392MiB; PID 1444381 VAL_SEEN_SHARED_raga_f1 13720MiB；其他用户进程：PID 859489 /usr/libexec/gnome-remote-desktop-daemon 506MiB

## 四、异常与自动修复记录
- 当前异常：无。最近自动修复记录：无。
- 最新监控摘要：{"time": "2026-12-22 19:12:48", "anomalies": []}

## 五、动态 ETA（基于实测吞吐量）
- 实测单槽中位吞吐量：83.88 tasks/min；观测 Dev-300 速率=['27.59'] tasks/min；Val-Seen 速率=['83.88'] tasks/min
- 已知剩余任务动态 ETA：约 129.3 min（约 2.16 h）；若尚未C1选择的 14 个DRL策略全部需新跑Val-Seen，上限约 337.8 min（约 5.63 h）；未选Val-Seen任务上限=34972。
- 当前活动任务 ETA：
  - Val-Seen-Fixed:SHARED:RAGA-F1:epNone: 4/2498，rate=83.88/min，剩余 2494 tasks，ETA≈29.7 min
  - Dev-300:K10-A:DQN:ep1000: 242/300，rate=27.59/min，剩余 58 tasks，ETA≈2.1 min

## 六、GitHub 同步状态
- 最近成功时间：2026-12-22 19:12:53；commit：9295481cd29cac8a73201e0ec168d743dd69e149；已同步阶段：[1]；最近错误：None

## 七、下一步自动任务
- 调度器持续按安全GPU容量运行缺失 Dev-300；每算法11候选完成后立即统一C1选择；若新选中与历史一致且审计通过则复用历史Val-Seen，否则自动启动完整2498连续任务；RAGA-F1完整Val-Seen已优先运行；全部完成后自动指标重算、Bootstrap、7图、中文报告、验收与GitHub分阶段推送。

