# K10 训练进展记录

最近更新：2026-12-18 20:54:47 北京时间。

## 2026-12-18 20:48 正式启动（Phase2）

- 六 Run 从 Episode 0 随机初始化启动：K10-A/K10-B × DQN/DDPG/SAC，各 5000 Episode，共 30000；GPU0 DQN 对、GPU1 DDPG 对、GPU2 SAC 对（每卡 2 进程）。
- Phase1 提交 `0132cde59386756515de571f19c75b818b5c5fa2` 已推送并远端核对；启动时 GPU 快照见 data/k10_gpu_initial_snapshot.json（GPU0/1/2 空闲 32100/32103/31470 MiB，无其他训练占用）。
- 启动后 GPU0 观察到其他用户 qiuyh 的 AirVLN 仿真进程（pid 3135424，约 825 MiB），启动前快照未占用显存；本实验未触碰该进程，GPU0 仍有约 3.7 GiB 余量，持续监控显存压力。
- 单元测试 ALL_K10_REWARD_TESTS_PASSED；smoke 6/6 PASS；checkpoint 隔离与恢复 ALL_K10_CHECKPOINT_RESUME_TESTS_PASSED。
- 独立托管：tmux `citynav_k10_ab_training`（queue/monitor/watchdog/gpu/final）、30分钟持久 cron `23c150b1`、watchdog 每5分钟、GPU 只读采样每45秒。


## 2026-12-18 21:10 进展汇报（训练中）

- 已运行 21.6 分钟；总完成 2913/30000（9.71%）；六 run 均 running；无异常/OOM/NaN；零服务=0；episode 连续；奖励恒等误差≤9.99e-16。
- K10-A-DQN: 441/5000（未到500），M100 actual=0.5488，R_ref_A=0.5488，R_ref_9A=0.3259，R_ref_9C=0.2642，SR=47.0%，成功单步=175.2ms，零服务=0，失败平均步数=98.7，ETA 00:28（约198分）。
- K10-A-DDPG: 448/5000（未到500），M100 actual=0.5526，R_ref_A=0.5526，R_ref_9A=0.3194，R_ref_9C=0.2591，SR=46.0%，成功单步=174.7ms，零服务=0，失败平均步数=82.9，ETA 00:17（约187分）。
- K10-A-SAC: 572/5000（stage_500.pt已生成），M100 actual=0.5928，R_ref_A=0.5928，R_ref_9A=0.3335，R_ref_9C=0.2836，SR=45.0%，成功单步=147.9ms，零服务=0，失败平均步数=59.3，ETA 23:09（约119分）。
- K10-B-DQN: 449/5000（未到500），M100 actual=0.4196，R_ref_A=0.5545，R_ref_9A=0.3359，R_ref_9C=0.2741，SR=48.0%，成功单步=171.6ms，零服务=0，失败平均步数=85.8，ETA 00:18（约188分）。
- K10-B-DDPG: 449/5000（未到500），M100 actual=0.4083，R_ref_A=0.5504，R_ref_9A=0.3503，R_ref_9C=0.2818，SR=51.0%，成功单步=178.9ms，零服务=0，失败平均步数=94.6，ETA 00:35（约205分）。
- K10-B-SAC: 554/5000（stage_500.pt已生成），M100 actual=0.4252，R_ref_A=0.5843，R_ref_9A=0.3268，R_ref_9C=0.2740，SR=45.0%，成功单步=156.5ms，零服务=0，失败平均步数=66.1，ETA 23:22（约132分）。
- 预计训练最晚约 2026-12-19 00:35 完成，全部交付约 2026-12-19 01:20–01:35；GitHub 远端 HEAD `94bf671cadf464a5c9dff04c6dc93f955bfd22cc`。
