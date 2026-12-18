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

## 2026-12-18 21:40 进展汇报（训练中，1000 milestone）

- 已运行 51.6 分钟；总完成 8268/30000（27.56%）；六 run 均 running；1000 milestone 全部 6/6 生成并核对；零服务=0；episode 连续；奖励恒等误差≤1.39e-15。
- K10-A-DQN: 1260/5000，M100 actual=0.5699，R_ref_A=0.5699，R_ref_9A=0.4054，R_ref_9C=0.3306，SR=58.0%，成功单步=172.0ms，ETA 00:02（约142分），first500→当前M100: actual 0.5477→0.5699，R_ref_A 0.5477→0.5699，SR 46.2%→58.0%，成功单步 176.4→172.0ms。
- K10-A-DDPG: 1256/5000，M100 actual=0.5959，R_ref_A=0.5959，R_ref_9A=0.3947，R_ref_9C=0.3281，SR=55.0%，成功单步=161.4ms，ETA 23:56（约136分），first500→当前M100: actual 0.5498→0.5959，R_ref_A 0.5498→0.5959，SR 47.8%→55.0%，成功单步 175.1→161.4ms。
- K10-A-SAC: 1636/5000，M100 actual=0.6667，R_ref_A=0.6667，R_ref_9A=0.2720，R_ref_9C=0.2428，SR=34.0%，成功单步=114.4ms，ETA 23:04（约85分），first500→当前M100: actual 0.5822→0.6667，R_ref_A 0.5822→0.6667，SR 36.2%→34.0%，成功单步 155.1→114.4ms。
- K10-B-DQN: 1296/5000，M100 actual=0.4490，R_ref_A=0.5684，R_ref_9A=0.3730，R_ref_9C=0.3056，SR=53.0%，成功单步=169.3ms，ETA 23:53（约133分），first500→当前M100: actual 0.3978→0.4490，R_ref_A 0.5453→0.5684，SR 45.6%→53.0%，成功单步 176.4→169.3ms。
- K10-B-DDPG: 1233/5000，M100 actual=0.4207，R_ref_A=0.5607，R_ref_9A=0.3223，R_ref_9C=0.2633，SR=46.0%，成功单步=171.0ms，ETA 23:50（约130分），first500→当前M100: actual 0.4033→0.4207，R_ref_A 0.5477→0.5607，SR 47.0%→46.0%，成功单步 177.8→171.0ms。
- K10-B-SAC: 1587/5000，M100 actual=0.4269，R_ref_A=0.5816，R_ref_9A=0.2433，R_ref_9C=0.2019，SR=34.0%，成功单步=162.5ms，ETA 23:06（约86分），first500→当前M100: actual 0.4486→0.4269，R_ref_A 0.5953→0.5816，SR 37.0%→34.0%，成功单步 150.9→162.5ms。
- 预计训练最晚约 2026-12-19 00:02 完成，全部交付约 2026-12-19 00:47–01:02；GitHub 最近成功 commit `c2722239899f765d1e1f5237e05cdec1ad548734`。

## 2026-12-18 21:59 用户追加指令：TD3/PPO 扩展训练编排已就绪

- 用户追加授权：基础 6 Run（K10-A/B × DQN/DDPG/SAC，各5000）完成后，将剩余两 DRL（TD3、PPO）在 K10-A/K10-B 上从零各训练 5000 Episode（共4个扩展 Run，三卡并行），并将全部 10 Run（5 DRL×2配置，共50,000 Episode）结果、图、报告一并交付。
- 已完成扩展代码：`scripts/k10_ext_common.py`（K10 PPO rollout buffer 与 K10 逐步奖励/零服务/T=0 审计）、`scripts/train_p9k10_ext.py`（TD3/PPO，奖励/159维状态/环境/任务/seed=42/网络/lr/更新/rollout与基础阶段严格一致，从 Episode0 随机初始化，不加载基础权重/Replay/优化器）、`scripts/k10_ext_orchestrator.py`（等待基础6 DONE 后自动三卡并行启动：GPU0 K10-A/B-TD3、GPU1 K10-A-PPO、GPU2 K10-B-PPO；自动恢复自身 run；完成后运行5算法合并分析/绘图/报告/推送/远端验证）。
- 扩展测试：CPU 单元测试 `ALL_K10_EXTENSION_UNIT_TESTS_PASSED`（PPO buffer K10-A/B 恒等/零服务/非法行校验、PPO 更新、TD3 replay/更新）；CPU 1-Episode 端到端 smoke TD3/PPO 均 PASS（max_identity_diff 5.55e-17/1.67e-16，final_buffer_audit pass，全部必需日志字段存在，PPO 正步时延反馈修正后通过）。
- 分析与绘图/报告脚本已扩展支持 5 算法（K10-A/B × DQN/DDPG/SAC/TD3/PPO，10 Run；K9-A/K9-C 历史仅3算法，对比报告同时给出匹配3算法子集公平对比）。
- 当前编排守护已启动（pid 见 ext_state.json，tmux `citynav_k10_ab_training` 窗口 `ext`），处于 waiting_base_six；基础 6 Run 完成并退出后自动启动扩展 4 Run。旧基础阶段 30 分钟 cron 已替换为包含扩展阶段的新 cron `171fda34`；旧 stage daemon 已停止以避免提前终止服务。
- 原基础 Phase1/Phase2 commit（`0132cde59`、`71bfe39e4`、`c27222398`、`c4535ca51`）保持不变。

## 2026-12-18 22:09 进展汇报（基础训练中，2000 milestone；TD3/PPO 扩展待基础完成后自动启动）

- 已运行 80.6 分钟；基础总完成 13400/30000（44.67%），总目标50,000；基础六 run 均 running，2000 milestone 全部6/6生成；零服务=0；episode 连续；奖励恒等误差≤1.39e-15。
- K10-A-DQN: 2039/5000，M100 actual=0.5841，R_ref_A=0.5841，R_ref_9A=0.3786，R_ref_9C=0.3137，SR=53.0%，成功单步=163.3ms，ETA 23:57（约108分），first500→当前M100: actual 0.5477→0.5841，R_ref_A 0.5477→0.5841，SR 46.2%→53.0%，成功单步 176.4→163.3ms。
- K10-A-DDPG: 2028/5000，M100 actual=0.6179，R_ref_A=0.6179，R_ref_9A=0.3584，R_ref_9C=0.3064，SR=48.0%，成功单步=144.7ms，ETA 00:03（约114分），first500→当前M100: actual 0.5498→0.6179，R_ref_A 0.5498→0.6179，SR 47.8%→48.0%，成功单步 175.1→144.7ms。
- K10-A-SAC: 2660/5000，M100 actual=0.6803，R_ref_A=0.6803，R_ref_9A=0.3008，R_ref_9C=0.2711，SR=37.0%，成功单步=106.9ms，ETA 23:16（约67分），first500→当前M100: actual 0.5822→0.6803，R_ref_A 0.5822→0.6803，SR 36.2%→37.0%，成功单步 155.1→106.9ms。
- K10-A-TD3: 待启动（基础6完成后自动三卡并行启动，5000 Episode 从零训练）。
- K10-A-PPO: 待启动（基础6完成后自动三卡并行启动，5000 Episode 从零训练）。
- K10-B-DQN: 2066/5000，M100 actual=0.4667，R_ref_A=0.5817，R_ref_9A=0.3431，R_ref_9C=0.2845，SR=48.0%，成功单步=162.9ms，ETA 23:53（约104分），first500→当前M100: actual 0.3978→0.4667，R_ref_A 0.5453→0.5817，SR 45.6%→48.0%，成功单步 176.4→162.9ms。
- K10-B-DDPG: 2057/5000，M100 actual=0.4747，R_ref_A=0.5920，R_ref_9A=0.3301，R_ref_9C=0.2787，SR=45.0%，成功单步=152.3ms，ETA 23:49（约101分），first500→当前M100: actual 0.4033→0.4747，R_ref_A 0.5477→0.5920，SR 47.0%→45.0%，成功单步 177.8→152.3ms。
- K10-B-SAC: 2550/5000，M100 actual=0.4505，R_ref_A=0.5937，R_ref_9A=0.2431，R_ref_9C=0.2059，SR=33.0%，成功单步=150.5ms，ETA 23:14（约65分），first500→当前M100: actual 0.4486→0.4505，R_ref_A 0.5953→0.5937，SR 37.0%→33.0%，成功单步 150.9→150.5ms。
- K10-B-TD3: 待启动（基础6完成后自动三卡并行启动，5000 Episode 从零训练）。
- K10-B-PPO: 待启动（基础6完成后自动三卡并行启动，5000 Episode 从零训练）。
- 基础训练最晚预计 2026-12-19 00:03 完成；扩展4 Run 将自动启动（三卡并行：GPU0 K10-A/B-TD3、GPU1 K10-A-PPO、GPU2 K10-B-PPO），扩展 ETA 启动后按实测更新；GitHub 最近成功 commit `e12ab048be5dcbd2321f25fb45af22b993e6d0ad`。
