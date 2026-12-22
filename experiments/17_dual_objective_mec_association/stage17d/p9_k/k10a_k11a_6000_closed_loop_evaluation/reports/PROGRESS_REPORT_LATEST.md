# K10-A / K11-A 6000-Episode 统一闭环评估自动进展报告

- 生成时间（北京时间）：2026-12-23 00:52:59（Asia/Shanghai）；触发：finalization_pre_stage6
- 实验整体进度：172/172 units（100.00%），已完成=172（其中新完成=75，历史复用=97），运行中=0，等待中=0；154 Dev300 candidate checkpoints (14 strategies x 11) + 14 DRL Val-Seen policies + 4 fixed Val-Seen policies = 172 units; reused historical results count as completed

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
- **Dueling DQN**：已完成候选 11/11（历史复用 0，新完成 11）；已完成最高 Dev avg_reward=0.691055257471（ep6000），已完成平均=0.643356；当前评估：无活动；C1状态：已选C1 ep6000
- **PPO**：已完成候选 11/11（历史复用 9，新完成 2）；已完成最高 Dev avg_reward=0.690669217948（ep6000），已完成平均=0.653937；当前评估：无活动；C1状态：已选C1 ep6000
- **SAC**：已完成候选 11/11（历史复用 9，新完成 2）；已完成最高 Dev avg_reward=0.716207737636（ep5000），已完成平均=0.698235；当前评估：无活动；C1状态：已选C1 ep5000
- **TD3**：已完成候选 11/11（历史复用 9，新完成 2）；已完成最高 Dev avg_reward=0.691070164945（ep5500），已完成平均=0.674427；当前评估：无活动；C1状态：已选C1 ep5500
- **DDPG**：已完成候选 11/11（历史复用 9，新完成 2）；已完成最高 Dev avg_reward=0.705688417437（ep5000），已完成平均=0.688813；当前评估：无活动；C1状态：已选C1 ep5000

## 二、Val-Seen 闭环进度（每策略完整连续2498任务，禁止分片）
- K10-A / DQN（选中 ep5500）：2498/2498，状态=completed 【已完成】 SR=51.72%, avg_reward=0.682620, L_succ=115.29ms, SWSE=0.383053, pid=-
- K10-A / DDQN（ep4000）：历史复用完整2498；avg_reward=0.681759, SR=50.96%, L_succ=118.23ms, SWSE=0.374038
- K10-A / Dueling DQN（选中 ep6000）：2498/2498，状态=completed 【已完成】 SR=52.44%, avg_reward=0.684801, L_succ=116.20ms, SWSE=0.387315, pid=-
- K10-A / PPO（选中 ep5500）：2498/2498，状态=completed 【已完成】 SR=50.12%, avg_reward=0.655586, L_succ=126.87ms, SWSE=0.358126, pid=-
- K10-A / SAC（选中 ep6000）：2498/2498，状态=completed 【已完成】 SR=42.11%, avg_reward=0.706578, L_succ=102.42ms, SWSE=0.324089, pid=-
- K10-A / TD3（选中 ep6000）：2498/2498，状态=completed 【已完成】 SR=38.75%, avg_reward=0.680233, L_succ=114.47ms, SWSE=0.287705, pid=-
- K10-A / DDPG（选中 ep6000）：2498/2498，状态=completed 【已完成】 SR=50.68%, avg_reward=0.708983, L_succ=105.79ms, SWSE=0.386174, pid=-
- K11-A / DQN（选中 ep5500）：2498/2498，状态=completed 【已完成】 SR=53.72%, avg_reward=0.689833, L_succ=115.32ms, SWSE=0.397836, pid=-
- K11-A / DDQN（ep5000）：历史复用完整2498；avg_reward=0.690177, SR=51.64%, L_succ=113.92ms, SWSE=0.384044
- K11-A / Dueling DQN（选中 ep6000）：2498/2498，状态=completed 【已完成】 SR=53.52%, avg_reward=0.686028, L_succ=114.65ms, SWSE=0.397161, pid=-
- K11-A / PPO（选中 ep6000）：2498/2498，状态=completed 【已完成】 SR=54.24%, avg_reward=0.689099, L_succ=116.76ms, SWSE=0.399928, pid=-
- K11-A / SAC（ep5000）：历史复用完整2498；avg_reward=0.713284, SR=42.83%, L_succ=102.10ms, SWSE=0.329939
- K11-A / TD3（选中 ep5500）：2498/2498，状态=completed 【已完成】 SR=39.75%, avg_reward=0.677462, L_succ=116.72ms, SWSE=0.293120, pid=-
- K11-A / DDPG（ep5000）：历史复用完整2498；avg_reward=0.700394, SR=51.40%, L_succ=111.19ms, SWSE=0.385412
- 固定策略 / Min-Latency：历史复用完整2498（两实验组共享同一环境/任务）；avg_reward=0.745031, SR=48.24%, L_succ=91.03ms, SWSE=0.383583
- 固定策略 / Max-Quality-SR：历史复用完整2498（两实验组共享同一环境/任务）；avg_reward=0.567215, SR=58.33%, L_succ=171.99ms, SWSE=0.357556
- 固定策略 / RAGA-SR：历史复用完整2498（两实验组共享同一环境/任务）；avg_reward=0.744879, SR=49.04%, L_succ=91.07ms, SWSE=0.389910
- 固定策略 / RAGA-F1：2498/2498，状态=completed 【已完成】 SR=48.44%, avg_reward=0.745129, L_succ=90.99ms, SWSE=0.385218, pid=-

## 三、GPU 状态与进程
- GPU0 NVIDIA GeForce RTX 5090：利用率 0%，显存 已用 12 / 总 32607 / 剩余 32100 MiB；本实验进程：无；其他用户进程：无
- GPU1 NVIDIA GeForce RTX 5090：利用率 0%，显存 已用 28300 / 总 32607 / 剩余 3812 MiB；本实验进程：无；其他用户进程：PID 2034040 VLLM::Worker_TP0 28284MiB
- GPU2 NVIDIA GeForce RTX 5090：利用率 0%，显存 已用 28931 / 总 32607 / 剩余 3181 MiB；本实验进程：无；其他用户进程：PID 859489 /usr/libexec/gnome-remote-desktop-daemon 506MiB; PID 2034041 VLLM::Worker_TP1 28284MiB

## 四、异常与自动修复记录
- [2026-12-23 00:49:45] final_pipeline_error: TypeError: bad operand type for unary -: 'str'（原因: finalize retry；修复: retry after 30s；恢复: False）
- [2026-12-23 00:50:16] final_pipeline_error: TypeError: bad operand type for unary -: 'str'（原因: finalize retry；修复: retry after 30s；恢复: False）
- [2026-12-23 00:50:46] final_pipeline_error: TypeError: bad operand type for unary -: 'str'（原因: finalize retry；修复: retry after 30s；恢复: False）
- [2026-12-23 00:51:16] final_pipeline_error: TypeError: bad operand type for unary -: 'str'（原因: finalize retry；修复: retry after 30s；恢复: False）
- [2026-12-23 00:51:47] final_pipeline_error: TypeError: bad operand type for unary -: 'str'（原因: finalize retry；修复: retry after 30s；恢复: False）
- 最新监控摘要：{"time": "2026-12-23 00:51:31", "anomalies": []}

## 五、动态 ETA（基于实测吞吐量）
- 实测单槽中位吞吐量：29.28 tasks/min；观测 Dev-300 速率=[] tasks/min；Val-Seen 速率=[] tasks/min
- 已知剩余任务动态 ETA：约 0.0 min（约 0.00 h）；若尚未C1选择的 0 个DRL策略全部需新跑Val-Seen，上限约 0.0 min（约 0.00 h）；未选Val-Seen任务上限=0。
- 当前活动任务 ETA：

## 六、GitHub 同步状态
- 最近成功时间：2026-12-23 00:41:19；commit：d2869aa3943370e14313531b7a74dd3fd6367108；已同步阶段：[1, 2, 3, 4, 5]；最近错误：None

## 七、下一步自动任务
- 调度器持续按安全GPU容量运行缺失 Dev-300；每算法11候选完成后立即统一C1选择；若新选中与历史一致且审计通过则复用历史Val-Seen，否则自动启动完整2498连续任务；RAGA-F1完整Val-Seen已优先运行；全部完成后自动指标重算、Bootstrap、7图、中文报告、验收与GitHub分阶段推送。

