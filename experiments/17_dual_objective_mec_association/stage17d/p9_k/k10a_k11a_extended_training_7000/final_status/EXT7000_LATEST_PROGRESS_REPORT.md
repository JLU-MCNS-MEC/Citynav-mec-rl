# 【K10-A / K11-A 7000 Episode续训进展】

当前北京时间：2026-12-21 13:11:08（Asia/Shanghai）
启动时间：2026-12-21 10:33:46
累计运行时间：02:37:22

一、断点恢复情况
- 完整恢复成功：10/10（原始 Episode 5000 last.pt 全训练状态；验证见 EXT7000_RESUME_AUDIT.md / diagnostics/ext7000_resume_verify.json）
- 正在检查：无（预检与独立 1-episode 恢复 smoke 10/10 PASS）
- 存在缺失：无

二、K10-A训练进度
- DQN：7000/7000，新增2000/2000，状态 completed，GPU -；预计完成 2026-12-21 13:11:08
- DDPG：7000/7000，新增2000/2000，状态 completed，GPU -；预计完成 2026-12-21 13:11:08
- TD3：6102/7000，新增1102/2000，状态 running，GPU 1；最近100轮平均奖励 0.6691；最近100轮SR 31.00%；最近100轮成功任务平均单步时延 112.34 ms；当前速度 41.22 ep/min；最近学习率 9.999999999999999e-05；探索参数 {'type': 'epsilon_greedy', 'epsilon_schedule': 'linear 1.0->0.05 over 4000 (train_p6.epsilon)', 'policy_delay': 2}；预计完成 2026-12-21 13:32:55
- SAC：7000/7000，新增2000/2000，状态 completed，GPU -；预计完成 2026-12-21 13:11:08
- PPO：7000/7000，新增2000/2000，状态 completed，GPU -；预计完成 2026-12-21 13:11:08

三、K11-A训练进度
- DQN：7000/7000，新增2000/2000，状态 completed，GPU -；预计完成 2026-12-21 13:11:08
- DDPG：7000/7000，新增2000/2000，状态 completed，GPU -；预计完成 2026-12-21 13:11:08
- TD3：6043/7000，新增1043/2000，状态 running，GPU 1；最近100轮平均奖励 0.6674；最近100轮SR 36.00%；最近100轮成功任务平均单步时延 116.36 ms；当前速度 40.82 ep/min；最近学习率 9.999999999999999e-05；探索参数 {'type': 'epsilon_greedy', 'epsilon_schedule': 'linear 1.0->0.05 over 4000 (train_p6.epsilon)'}；预计完成 2026-12-21 13:34:35
- SAC：7000/7000，新增2000/2000，状态 completed，GPU -；预计完成 2026-12-21 13:11:08
- PPO：7000/7000，新增2000/2000，状态 completed，GPU -；预计完成 2026-12-21 13:11:08

四、GPU使用情况
- GPU0 NVIDIA GeForce RTX 5090：本实验任务：无；利用率 0%；显存 已用 5838 / 32607 MiB（剩余 26273 MiB）；温度 27°C；进程状态：空闲/无本实验进程；其他用户进程：pid 4142805 /home/qiuyh/miniconda3/envs/openflyv2-eval/bin/python (3456 MiB); pid 4142990 /data/openflyv2/runs/R1.1.7/20261218-r117v2-main/venues/phase1_air26_candidate/upstream/envs/airsim/env_airsim_26/LinuxNoEditor/AirVLN/Binaries/Linux/AirVLN-Linux-Shipping (2279 MiB)；资源冲突：有外部进程，本实验不占用该卡。
- GPU1 NVIDIA GeForce RTX 5090：本实验任务：K10-A-7000_td3 ep6102 pid4135248; K11-A-7000_td3 ep6042 pid4136263；利用率 67%；显存 已用 21969 / 32607 MiB（剩余 10143 MiB）；温度 42°C；进程状态：本实验运行中；其他用户进程：无；资源冲突：无。
- GPU2 NVIDIA GeForce RTX 5090：本实验任务：无；利用率 0%；显存 已用 642 / 32607 MiB（剩余 31470 MiB）；温度 28°C；进程状态：空闲/无本实验进程；其他用户进程：无；资源冲突：无。

五、总体进度
- 已完成新增Episode数：18145/20000。
- 已完成训练任务数：8/10。
- 正在运行任务：['K10-A-7000_td3', 'K11-A-7000_td3']。
- 等待队列：无。
- 异常情况：无。
- 自动恢复：K10-A-7000_ppo recovered x1; K11-A-7000_ppo recovered x1。

六、预计完成时间
- 第一批任务预计完成时间：2026-12-21 13:34:35（动态基于真实运行吞吐量与剩余任务）
- 剩余训练预计完成时间：2026-12-21 13:34:35（剩余 1855 Episode；当前活动吞吐 1.3673 ep/s）
- 绘图分析预计完成时间：2026-12-21 14:14:35
- 全部实验及GitHub推送预计完成时间：2026-12-21 14:14:35

七、GitHub同步情况
- 最新阶段性提交：{'stage2': '3cb9462a952b', 'stage1': '77e3f24275d1', 'stage3_dqn': '8e4191c0a885', 'stage3_ddpg': '5bd1be045729', 'stage3_ppo': 'd09b7b2572ff', 'stage3_sac': 'a48ddb7873e6'}
- 最新Commit SHA：a48ddb7873e6a18078e09b94744f9ca2214fa8e8
- 待推送内容：无（已推送）

说明：本报告由服务器持久化 ops 守护进程每30分钟自动生成并写入独立进度日志；聊天窗口定时汇报由 cron 触发，仅在会话空闲时发送。
