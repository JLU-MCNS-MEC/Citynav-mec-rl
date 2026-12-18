# K10 训练进展记录

最近更新：2026-12-18 20:54:47 北京时间。

## 2026-12-18 20:48 正式启动（Phase2）

- 六 Run 从 Episode 0 随机初始化启动：K10-A/K10-B × DQN/DDPG/SAC，各 5000 Episode，共 30000；GPU0 DQN 对、GPU1 DDPG 对、GPU2 SAC 对（每卡 2 进程）。
- Phase1 提交 `0132cde59386756515de571f19c75b818b5c5fa2` 已推送并远端核对；启动时 GPU 快照见 data/k10_gpu_initial_snapshot.json（GPU0/1/2 空闲 32100/32103/31470 MiB，无其他训练占用）。
- 启动后 GPU0 观察到其他用户 qiuyh 的 AirVLN 仿真进程（pid 3135424，约 825 MiB），启动前快照未占用显存；本实验未触碰该进程，GPU0 仍有约 3.7 GiB 余量，持续监控显存压力。
- 单元测试 ALL_K10_REWARD_TESTS_PASSED；smoke 6/6 PASS；checkpoint 隔离与恢复 ALL_K10_CHECKPOINT_RESUME_TESTS_PASSED。
- 独立托管：tmux `citynav_k10_ab_training`（queue/monitor/watchdog/gpu/final）、30分钟持久 cron `23c150b1`、watchdog 每5分钟、GPU 只读采样每45秒。

