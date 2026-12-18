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

- 已运行 80.6 分钟；基础总完成 13400/30000（44.67%），总目标50,000；SAC 两 run 已 DONE 5000 并通过 final_buffer_audit/Replay/checkpoint 审计；其余4个基础 run 仍 running；stage_4500 已生成（K10-A-SAC/K10-B-DQN/K10-B-DDPG/K10-B-SAC），milestone_4000 全部6/6；零服务=0；episode 连续；奖励恒等误差≤1.39e-15。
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

## 2026-12-18 22:09 进展汇报（基础训练中，2000 milestone；TD3/PPO 扩展待基础完成后自动启动）

- 已运行 110.3 分钟；基础总完成 18698/30000（62.33%），总目标50,000；SAC 两 run 已 DONE 5000 并通过 final_buffer_audit/Replay/checkpoint 审计；其余4个基础 run 仍 running；stage_4500 已生成（K10-A-SAC/K10-B-DQN/K10-B-DDPG/K10-B-SAC），milestone_4000 全部6/6；零服务=0；episode 连续；奖励恒等误差≤1.39e-15。
- K10-A-DQN: 2848/5000，M100 actual=0.5933，R_ref_A=0.5933，R_ref_9A=0.3277，R_ref_9C=0.2753，SR=45.0%，成功单步=155.3ms，ETA 23:57（约79分），first500→当前M100: actual 0.5477→0.5933，R_ref_A 0.5477→0.5933，SR 46.2%→45.0%，成功单步 176.4→155.3ms。
- K10-A-DDPG: 2791/5000，M100 actual=0.6332，R_ref_A=0.6332，R_ref_9A=0.3740，R_ref_9C=0.3243，SR=49.0%，成功单步=135.3ms，ETA 00:11（约93分），first500→当前M100: actual 0.5498→0.6332，R_ref_A 0.5498→0.6332，SR 47.8%→49.0%，成功单步 175.1→135.3ms。
- K10-A-SAC: 3692/5000，M100 actual=0.6895，R_ref_A=0.6895，R_ref_9A=0.3070，R_ref_9C=0.2757，SR=38.0%，成功单步=109.8ms，ETA 23:15（约36分），first500→当前M100: actual 0.5822→0.6895，R_ref_A 0.5822→0.6895，SR 36.2%→38.0%，成功单步 155.1→109.8ms。
- K10-A-TD3: 待启动（基础6完成后自动三卡并行启动，5000 Episode 从零训练）。
- K10-A-PPO: 待启动（基础6完成后自动三卡并行启动，5000 Episode 从零训练）。
- K10-B-DQN: 2889/5000，M100 actual=0.5167，R_ref_A=0.6248，R_ref_9A=0.3636，R_ref_9C=0.3137，SR=48.0%，成功单步=138.6ms，ETA 23:43（约65分），first500→当前M100: actual 0.3978→0.5167，R_ref_A 0.5453→0.6248，SR 45.6%→48.0%，成功单步 176.4→138.6ms。
- K10-B-DDPG: 2906/5000，M100 actual=0.5345，R_ref_A=0.6400，R_ref_9A=0.4023，R_ref_9C=0.3476，SR=53.0%，成功单步=137.6ms，ETA 23:38（约59分），first500→当前M100: actual 0.4033→0.5345，R_ref_A 0.5477→0.6400，SR 47.0%→53.0%，成功单步 177.8→137.6ms。
- K10-B-SAC: 3572/5000，M100 actual=0.4683，R_ref_A=0.6081，R_ref_9A=0.2848，R_ref_9C=0.2441，SR=38.0%，成功单步=143.1ms，ETA 23:19（约40分），first500→当前M100: actual 0.4486→0.4683，R_ref_A 0.5953→0.6081，SR 37.0%→38.0%，成功单步 150.9→143.1ms。
- K10-B-TD3: 待启动（基础6完成后自动三卡并行启动，5000 Episode 从零训练）。
- K10-B-PPO: 待启动（基础6完成后自动三卡并行启动，5000 Episode 从零训练）。
- 基础训练最晚预计 2026-12-19 00:11 完成；扩展4 Run 将自动启动（三卡并行：GPU0 K10-A/B-TD3、GPU1 K10-A-PPO、GPU2 K10-B-PPO），扩展 ETA 启动后按实测更新；GitHub 最近成功 commit `7abb1a5089fd037d99bf1eb72fb28191b54b1e94`。

## 2026-12-18 23:09 进展汇报（基础训练中，3000 milestone；SAC milestone_4000；TD3/PPO 扩展待基础完成后自动启动）

- 已运行 140.3 分钟；基础总完成 23834/30000（79.45%），总目标50,000；SAC 两 run 已 DONE 5000 并通过 final_buffer_audit/Replay/checkpoint 审计；其余4个基础 run 仍 running；stage_4500 已生成（K10-A-SAC/K10-B-DQN/K10-B-DDPG/K10-B-SAC），milestone_4000 全部6/6；零服务=0；episode 连续；奖励恒等误差≤1.39e-15。
- K10-A-DQN: 3641/5000，M100 actual=0.6456，R_ref_A=0.6456，R_ref_9A=0.4700，R_ref_9C=0.4057，SR=62.0%，成功单步=138.3ms，ETA 23:56（约48分），first500→当前M100: actual 0.5477→0.6456，R_ref_A 0.5477→0.6456，SR 46.2%→62.0%，成功单步 176.4→138.3ms。
- K10-A-DDPG: 3519/5000，M100 actual=0.6658，R_ref_A=0.6658，R_ref_9A=0.4361，R_ref_9C=0.3830，SR=56.0%，成功单步=126.4ms，ETA 00:10（约61分），first500→当前M100: actual 0.5498→0.6658，R_ref_A 0.5498→0.6658，SR 47.8%→56.0%，成功单步 175.1→126.4ms。
- K10-A-SAC: 4742/5000，M100 actual=0.6992，R_ref_A=0.6992，R_ref_9A=0.3344，R_ref_9C=0.3020，SR=41.0%，成功单步=105.4ms，ETA 23:15（约7分），first500→当前M100: actual 0.5822→0.6992，R_ref_A 0.5822→0.6992，SR 36.2%→41.0%，成功单步 155.1→105.4ms。
- K10-A-TD3: 待启动（基础6完成后自动三卡并行启动，5000 Episode 从零训练）。
- K10-A-PPO: 待启动（基础6完成后自动三卡并行启动，5000 Episode 从零训练）。
- K10-B-DQN: 3661/5000，M100 actual=0.5356，R_ref_A=0.6432，R_ref_9A=0.4102，R_ref_9C=0.3545，SR=54.0%，成功单步=137.4ms，ETA 00:01（约52分），first500→当前M100: actual 0.3978→0.5356，R_ref_A 0.5453→0.6432，SR 45.6%→54.0%，成功单步 176.4→137.4ms。
- K10-B-DDPG: 3681/5000，M100 actual=0.4986，R_ref_A=0.6106，R_ref_9A=0.3622，R_ref_9C=0.3031，SR=50.0%，成功单步=157.5ms，ETA 23:59（约51分），first500→当前M100: actual 0.4033→0.4986，R_ref_A 0.5477→0.6106，SR 47.0%→50.0%，成功单步 177.8→157.5ms。
- K10-B-SAC: 4590/5000，M100 actual=0.4678，R_ref_A=0.6057，R_ref_9A=0.3837，R_ref_9C=0.3252，SR=52.0%，成功单步=149.8ms，ETA 23:19（约11分），first500→当前M100: actual 0.4486→0.4678，R_ref_A 0.5953→0.6057，SR 37.0%→52.0%，成功单步 150.9→149.8ms。
- K10-B-TD3: 待启动（基础6完成后自动三卡并行启动，5000 Episode 从零训练）。
- K10-B-PPO: 待启动（基础6完成后自动三卡并行启动，5000 Episode 从零训练）。
- 基础训练最晚预计 2026-12-19 00:10 完成；扩展4 Run 将自动启动（三卡并行：GPU0 K10-A/B-TD3、GPU1 K10-A-PPO、GPU2 K10-B-PPO），扩展 ETA 启动后按实测更新；GitHub 最近成功 commit `934e52c15f5148f805be6ffb89eed5d22ae2e7b2`。

## 2026-12-18 23:39 进展汇报（基础训练中，SAC A/B 已完成 5000；DQN/DDPG 约 85-91%；TD3/PPO 扩展待启动）

- 已运行 170.5 分钟；基础总完成 27789/30000（92.63%），总目标50,000；SAC 两 run 已 DONE 5000 并通过 final_buffer_audit/Replay/checkpoint 审计；其余4个基础 run 仍 running；stage_4500 已生成（K10-A-SAC/K10-B-DQN/K10-B-DDPG/K10-B-SAC），milestone_4000 全部6/6；零服务=0；episode 连续；奖励恒等误差≤1.39e-15。
- K10-A-DQN: 4457/5000，M100 actual=0.6688，R_ref_A=0.6688，R_ref_9A=0.4061，R_ref_9C=0.3573，SR=52.0%，成功单步=125.2ms，ETA 23:57（约19分），first500→当前M100: actual 0.5477→0.6688，R_ref_A 0.5477→0.6688，SR 46.2%→52.0%，成功单步 176.4→125.2ms。
- K10-A-DDPG: 4260/5000，M100 actual=0.6708，R_ref_A=0.6708，R_ref_9A=0.3470，R_ref_9C=0.3072，SR=44.0%，成功单步=120.8ms，ETA 00:09（约30分），first500→当前M100: actual 0.5498→0.6708，R_ref_A 0.5498→0.6708，SR 47.8%→44.0%，成功单步 175.1→120.8ms。
- K10-A-SAC: 5000/5000，M100 actual=0.6830，R_ref_A=0.6830，R_ref_9A=0.2526，R_ref_9C=0.2280，SR=31.0%，成功单步=105.8ms，ETA 已完成（约0分），first500→当前M100: actual 0.5822→0.6830，R_ref_A 0.5822→0.6830，SR 36.2%→31.0%，成功单步 155.1→105.8ms。
- K10-A-TD3: 待启动（基础6完成后自动三卡并行启动，5000 Episode 从零训练）。
- K10-A-PPO: 待启动（基础6完成后自动三卡并行启动，5000 Episode 从零训练）。
- K10-B-DQN: 4510/5000，M100 actual=0.5565，R_ref_A=0.6647，R_ref_9A=0.3432，R_ref_9C=0.3018，SR=44.0%，成功单步=125.7ms，ETA 23:58（约19分），first500→当前M100: actual 0.3978→0.5565，R_ref_A 0.5453→0.6647，SR 45.6%→44.0%，成功单步 176.4→125.7ms。
- K10-B-DDPG: 4562/5000，M100 actual=0.5467，R_ref_A=0.6646，R_ref_9A=0.4180，R_ref_9C=0.3657，SR=54.0%，成功单步=129.1ms，ETA 23:50（约12分），first500→当前M100: actual 0.4033→0.5467，R_ref_A 0.5477→0.6646，SR 47.0%→54.0%，成功单步 177.8→129.1ms。
- K10-B-SAC: 5000/5000，M100 actual=0.4430，R_ref_A=0.5965，R_ref_9A=0.2661，R_ref_9C=0.2259，SR=36.0%，成功单步=149.0ms，ETA 已完成（约0分），first500→当前M100: actual 0.4486→0.4430，R_ref_A 0.5953→0.5965，SR 37.0%→36.0%，成功单步 150.9→149.0ms。
- K10-B-TD3: 待启动（基础6完成后自动三卡并行启动，5000 Episode 从零训练）。
- K10-B-PPO: 待启动（基础6完成后自动三卡并行启动，5000 Episode 从零训练）。
- 基础训练最晚预计 2026-12-19 00:09 完成（剩余 DQN/DDPG 4 Run）；扩展4 Run 将自动启动（三卡并行：GPU0 K10-A/B-TD3、GPU1 K10-A-PPO、GPU2 K10-B-PPO；GPU2 现有其他用户 qiuyh 进程约11.1GB，编排器启动前检查 free≥15000MiB 且不触碰该进程），扩展 ETA 启动后按实测更新；GitHub 最近成功 commit `208b9df82131841f4c43871212e06c1457549e8c`。

## 2026-12-19 00:09 进展汇报（基础 6 Run 全部完成；扩展 TD3/PPO 动态三卡并行启动，3 运行+1 排队）

- 基础 6 Run 全部 DONE 5000/5000（30,000 Episode）并通过 final_buffer_audit/Replay/checkpoint/历史SR 审计（max_id≤1.39e-15，zero_service=0，Replay size=50000，milestone_5000/stage_5000/stage_stats_ep5000 齐全）；基础完成时间：DQN A 23:58:21、DQN B 23:55:46、DDPG A 00:06:08、DDPG B 23:54:58、SAC A 23:16:05、SAC B 23:20:15。
- 因其他用户 qiuyh 于 00:03–00:10 在 GPU0/1/2 各占约 11GB，原定 GPU0 双 TD3 不可行；动态调度调整为三卡并行各 1 个扩展 Run：GPU1 K10-A-TD3、GPU0 K10-B-TD3、GPU2 K10-A-PPO；K10-B-PPO 排队等待 GPU 可用显存≥15GB（当某 GPU 释放显存或某扩展 Run 完成后自动启动）。
- 启动瞬间调度器曾误启动第4个 PPO，在未写数据前已立即停止并清理空目录，同时加入“加载中进程预留13750MiB”安全规则避免 OOM；未触碰其他用户进程，未影响其训练。
- 扩展 3 Run 已开始写入 Episode（截至 00:11 各约4 Episode，无报错）；后续30分钟报告按实测更新 ETA。GitHub 网络 23:39–00:09 超时，本地提交 fb01800f1/fb6944521 与动态调度修复待推送重试。

## 2026-12-19 00:39 进展汇报（基础6 DONE；扩展三卡并行3运行+1排队）

- 已运行 230.7 分钟；基础 6 Run 全部 DONE 5000/5000 审计 PASS；扩展运行中3 Run 共 1906 Episode（A-TD3 619、B-TD3 655、A-PPO 610），K10-B-PPO pending 排队；总 10 Run 进度 31906/50000（63.81%）。
- 扩展 3 Run episode 连续、零服务=0、奖励恒等误差≤1.17e-15、Buffer 一致、历史SR无泄漏；均已到达 1000 milestone（milestone_1000.pt/stage_1000.pt/stage_stats_ep1000.json 已生成并核对）。
- 动态原因：其他用户 qiuyh 三卡各占约11.2–11.6GB，单卡无法容纳第2个本实验进程，故动态排为 GPU1 A-TD3、GPU0 B-TD3、GPU2 A-PPO 三卡并行，B-PPO 排队待显存；未触碰其他用户进程。
- 预计 3 个运行中 Run 约 2026-12-19 03:48–04:05 完成；若其他用户持续占卡，B-PPO 约04:00启动，扩展全部完成约07:15–07:45，全部交付约08:00–08:45（动态更新）；GitHub 最近成功 commit `666c7034a1e8208d73b2bc7133ad9aac92d16b9d`。

## 2026-12-19 01:09 进展汇报（基础6 DONE；扩展3运行到达1000 milestone，K10-B-PPO排队）

- 已运行 260.4 分钟；基础 6 Run 全部 DONE 5000/5000 审计 PASS；扩展运行中3 Run 共 4053 Episode（A-TD3 1337、B-TD3 1423、A-PPO 1277），K10-B-PPO pending 排队；总 10 Run 进度 34053/50000（68.11%）。
- 扩展 3 Run episode 连续、零服务=0、奖励恒等误差≤1.17e-15、Buffer 一致、历史SR无泄漏；均已到达 1000 milestone（milestone_1000.pt/stage_1000.pt/stage_stats_ep1000.json 已生成并核对）。
- 动态原因：其他用户 qiuyh 三卡各占约11.2–11.6GB，单卡无法容纳第2个本实验进程，故动态排为 GPU1 A-TD3、GPU0 B-TD3、GPU2 A-PPO 三卡并行，B-PPO 排队待显存；未触碰其他用户进程。
- 预计 3 个运行中 Run 约 2026-12-19 03:35–03:59 完成；若其他用户持续占卡，B-PPO 约03:35–03:59启动，扩展全部完成约07:15–07:45，全部交付约08:00–08:45（动态更新）；GitHub 最近成功 commit `387e0b1ba8a6830f02ead60db9b8dc6f29bf2bde`。

## 2026-12-19 01:39 进展汇报（基础6 DONE；扩展3运行到达2000 milestone，B-PPO排队）

- 已运行 295.4 分钟（截至 01:43:47）；基础 6 Run 全部 DONE 5000/5000 审计 PASS；扩展运行中 3 Run 共 6,712 Episode（A-TD3 2209、B-TD3 2390、A-PPO 2113），K10-B-PPO pending 排队；总 10 Run 进度 36,712/50,000（73.42%）。
- 扩展 3 Run 均已到达 2000 milestone（`stage_2000.pt`、`checkpoints/milestone_2000.pt`、`stage_stats_ep2000.json` 已生成并核对；stage_500/1000/1500/2000 齐全）；episode 连续、零服务=0、奖励恒等误差≤1.28e-15、步和恒等 2.22e-16、Buffer 一致、逐行历史SR无泄漏 0 错误。
- 扩展当前 M100：A-TD3 actual 0.6102 / R_ref_A 0.6102 / R_ref_9A 0.3420 / R_ref_9C 0.2914 / SR 46.0% / 成功单步 146.6ms；A-PPO 0.5954 / 0.5954 / 0.3114 / 0.2649 / 42.0% / 147.7ms；B-TD3 actual 0.5122 / R_ref_A 0.6265 / R_ref_9A 0.3174 / R_ref_9C 0.2735 / SR 42.0% / 139.5ms（均约2100–2400 Episode 阶段性）。
- 动态原因：其他用户 qiuyh 三卡各占约11.2–11.6GB，单卡无法容纳第2个本实验进程，保持 GPU1 A-TD3、GPU0 B-TD3、GPU2 A-PPO 三卡并行，B-PPO 排队待显存；未触碰其他用户进程。
- 自检：在临时副本上以部分数据运行 5 算法合并 `k10_analysis.py`（rc=0）、`k10_plots.py`（rc=0，8 图 stem 齐全）、`k10_final_report.py --stage draft`（rc=4 仅因数据未完成，无异常）；未发布半成品，临时副本已清理。
- 预计 B-TD3 03:08–03:25、A-TD3 03:33–03:41、A-PPO 03:51–04:01 完成；B-PPO 约 03:08–03:25 自动启动、约 06:45–07:30 完成；全部 10 Run 交付约 2026-12-19 07:15–08:00（动态更新）；GitHub 上一轮远端 HEAD `a150798a366cafbe3865387080be5b3d84ddab4d`，本轮进度增量提交推送中。

## 2026-12-19 02:09 进展汇报（扩展3运行 2500–3000 milestone，B-PPO排队）

- 已运行 320.2 分钟（截至 02:08:35）；基础 6 Run 全部 DONE 5000/5000 审计 PASS；扩展运行中 3 Run 共 8,686 Episode（A-TD3 2913、B-TD3 3141、A-PPO 2632），K10-B-PPO pending 排队；总 10 Run 进度 38,686/50,000（77.37%）。
- 里程碑：A-TD3/A-PPO 已达 2500（stage_2500.pt，stage_stats 至 ep2000），B-TD3 已达 3000（stage_3000.pt、milestone_3000.pt、stage_stats_ep3000.json）；stage_500.. 齐全；episode 连续、零服务=0、奖励恒等误差≤1.28e-15、步和恒等 2.22e-16、Buffer 一致、逐行历史SR无泄漏0错误、checkpoint 体积正常。
- 扩展当前 M100：A-TD3 actual 0.6340 / R_ref_A 0.6340 / R_ref_9A 0.2752 / R_ref_9C 0.2388 / SR 36.0% / 成功单步 134.7ms；A-PPO 0.6098 / 0.6098 / 0.3912 / 0.3317 / 53.0% / 149.6ms；B-TD3 actual 0.5234 / R_ref_A 0.6418 / R_ref_9A 0.2963 / R_ref_9C 0.2605 / SR 38.0% / 125.8ms（均约2600–3100 Episode 阶段性；A-TD3/B-TD3 M100 SR 较 first500 下降，奖励与时延均改善，继续观察）。
- 动态调度：其他用户 qiuyh 三卡各占约11.2–11.6GB，保持 GPU1 A-TD3、GPU0 B-TD3、GPU2 A-PPO 三卡并行，B-PPO 排队待显存；未触碰其他用户进程。
- 预计 B-TD3 03:05–03:18、A-TD3 03:14–03:33、A-PPO 03:55–04:04 完成；B-PPO 约 03:05–03:18 自动启动、约 06:50–07:15 完成；全部 10 Run 交付约 2026-12-19 07:10–07:45（动态更新）；GitHub 上一轮远端 HEAD `b7d4b291903a2485d21cadbc6c75d012e98ab6ae`，本轮进度增量提交推送中。

## 2026-12-19 02:39 进展汇报（扩展3运行 3000–4000 milestone，B-PPO排队）

- 已运行 350.3 分钟（截至 02:38:39）；基础 6 Run 全部 DONE 5000/5000 审计 PASS；扩展运行中 3 Run 共 11,168 Episode（A-TD3 3812、B-TD3 4095、A-PPO 3261），K10-B-PPO pending 排队；总 10 Run 进度 41,168/50,000（82.34%）。
- 里程碑：A-TD3 已过 3500（stage_3500.pt；milestone_3000/stage_stats_ep3000 为最新千位里程碑），A-PPO 已过 3000（stage_3000.pt、milestone_3000.pt、stage_stats_ep3000.json），B-TD3 已过 4000（stage_4000.pt、milestone_4000.pt、stage_stats_ep4000.json）；checkpoint/JSON 体积正常；episode 连续、零服务=0、奖励恒等误差≤1.28e-15、步和恒等 2.22e-16、Buffer 一致、逐行历史SR无泄漏0错误。
- 扩展当前 M100：A-TD3 actual 0.6627 / R_ref_A 0.6627 / R_ref_9A 0.2931 / R_ref_9C 0.2601 / SR 37.0% / 成功单步 118.8ms；A-PPO 0.6338 / 0.6338 / 0.3688 / 0.3169 / 49.0% / 141.3ms；B-TD3 actual 0.5417 / R_ref_A 0.6614 / R_ref_9A 0.2643 / R_ref_9C 0.2319 / SR 34.0% / 127.2ms（均约3260–4100 Episode 阶段性；奖励与时延改善，A-TD3/B-TD3 M100 SR 偏低，继续观察）。
- 动态调度：其他用户 qiuyh 三卡各占约11.2–11.6GB，保持 GPU1 A-TD3、GPU0 B-TD3、GPU2 A-PPO 三卡并行，B-PPO 排队待显存；未触碰其他用户进程。
- 预计 B-TD3 03:05–03:12、A-TD3 03:17–03:25、A-PPO 03:53–03:58 完成；B-PPO 约 03:05–03:12 自动启动、约 06:50–07:00 完成；全部 10 Run 交付约 2026-12-19 07:05–07:40（动态更新）；GitHub 上一轮远端 HEAD `0ad624a97689699ba98ac054841cffcc403e1b6a`，本轮进度增量提交推送中。

## 2026-12-19 03:09 进展汇报（K10-B-TD3 完成 5000；K10-B-PPO 自动启动；扩展 3 Run 运行中）

- 已运行 380.3 分钟（截至 03:08:39）；基础 6 Run 全部 DONE 5000/5000 审计 PASS；**K10-B-TD3 已完成 5000/5000 并 DONE/最终审计 PASS（03:05:09；M100 actual 0.5666、R_ref_A 0.6773、SR 35.0%、成功单步 112.6ms；final_buffer_audit pass=true size=50000）**；扩展剩余 3 Run 共 8,677 Episode（A-TD3 4798、A-PPO 3840、B-PPO 39），总 10 Run 进度 43,677/50,000（87.35%）。
- K10-B-PPO 由编排器于 03:05:33 自动在 GPU0 启动（pid=1451163，attempt=1，resume=None 从零训练，free_before=20841 MiB，scheduled_avail_after=7091 MiB）；前39局 episode 连续、zero_service=0、maxid=8.33e-16、Buffer 一致、日志无异常；因 save-every=100，last.pt/training_state 将在 ep100 首次落盘。
- 运行中：A-TD3 4798/5000（M100 actual 0.6792/SR 39.0%/单步 113.5ms，ETA 03:15–03:20）；A-PPO 3840/5000（0.6366/SR 56.0%/单步 136.7ms，ETA 04:03–04:07）；B-PPO 39/5000（ETA 06:25–06:55）。
- 预计全部 10 Run 交付约 2026-12-19 06:45–07:25（动态更新）；GitHub 上一轮远端 HEAD `94c00a5cf6072284e53a1de2e1b03d7f3b6f6c36`，本轮进度增量提交推送中。

## 2026-12-19 03:39 进展汇报（K10-A-TD3 完成 5000；扩展 2/4 DONE，A-PPO 与 B-PPO 运行中）

- 已运行 410.3 分钟（截至 03:38:38）；基础 6 Run 全部 DONE 5000/5000 审计 PASS；**K10-A-TD3 已完成 5000/5000 并 DONE/最终审计 PASS（03:15:04；M100 actual 0.6718、R_ref_A 0.6718、SR 32.0%、成功单步 111.2ms；final_buffer_audit pass=true size=50000）**；加上 K10-B-TD3（03:05:09），扩展 2/4 Run 已 DONE。
- 运行中：A-PPO 4451/5000（M100 actual 0.6185 / SR 40.0% / 单步 138.9ms；last500 SR 48.2%、last1000 50.3%；ETA 04:04–04:07）；B-PPO 764/5000（M100 actual 0.5071 / R_ref_A 0.6040 / SR 60.0% / 单步 155.2ms，早期阶段；已落盘 stage_500.pt/last.pt/prev.pt/training_state；ETA 06:25–06:45）。总 10 Run 进度 45,215/50,000（90.43%）。
- 检查点/审计：A-TD3/K10-B-TD3 stage_500..5000、milestone_1000..5000、stage_stats_ep1000..5000、final_buffer_audit/training_summary/DONE 齐全；A-PPO stage_500..4000、milestone_1000..4000、stats ep1000..4000；B-PPO stage_500.pt；全部 episode 连续、zero_service=0、maxid≤1.28e-15、maxstep=2.22e-16、Buffer 一致、历史SR逐行无泄漏0错误；train 日志无异常。
- 预计全部 10 Run 交付约 2026-12-19 06:45–07:15（动态更新）；GitHub 上一轮远端 HEAD `d95e55f5e1ef0318c8edf47df29ae037681c1600`，本轮进度增量提交推送中。

## 2026-12-19 04:09 进展汇报（K10-A-PPO 完成 5000；扩展 3/4 DONE，仅剩 K10-B-PPO 运行中）

- 已运行 440.3 分钟（截至 04:08:39）；基础 6 Run 全部 DONE 5000/5000 审计 PASS；**K10-A-PPO 已完成 5000/5000 并 DONE/最终审计 PASS（04:05:55；M100 actual 0.6290、R_ref_A 0.6290、SR 45.0%、成功单步 135.9ms；末500 SR 57.4%/单步 132.1ms；final_buffer_audit pass=true）**；扩展已完成 3/4（B-TD3、A-TD3、A-PPO）。
- 仅剩 K10-B-PPO 运行中：1490/5000（29.8%），M100 actual 0.5099 / R_ref_A 0.6128 / SR 51.0% / 单步 150.1ms（末1000 SR 53.1%/实际 0.4846）；stage_500/1000、milestone_1000、stage_stats_ep1000 已落盘；ETA 06:20–06:40。总 10 Run 进度 46,490/50,000（92.98%）。
- 运行/审计：编排器 n_ext_done=3/n_ext_running=1/n_ext_pending=0，blocked=false；仅 B-PPO PID 1451163 存活（GPU0）；queue/monitor/watchdog/gpu_sampler/orchestrator 存活；全部 episode 连续、zero_service=0、maxid≤1.39e-15（base）/≤1.17e-15（ext）、Buffer 一致、历史SR无泄漏；train 日志无异常。
- 预计全部 10 Run 交付约 2026-12-19 06:35–07:10（动态更新）；GitHub 上一轮远端 HEAD `20e1cedd277f0ba32e3484a28e96374cacd5c5e1`，本轮进度增量提交推送中。

## 2026-12-19 04:39 进展汇报（仅剩 K10-B-PPO 运行中，2286/5000，已过 2000 milestone）

- 已运行 470.3 分钟（截至 04:38:38）；基础 6 Run 全部 DONE 5000/5000 审计 PASS；扩展 A-TD3、B-TD3、A-PPO 已 DONE 5000/5000 最终审计 PASS；仅 K10-B-PPO 运行中 2286/5000（45.7%），已落盘 stage_1500/2000、milestone_2000、stage_stats_ep2000。
- K10-B-PPO M100 actual 0.5403 / R_ref_A 0.6457 / R_ref_9A 0.4272 / R_ref_9C 0.3703 / SR 56.0% / 成功单步 135.5ms；first500→M100 actual +0.1355、R_ref_A +0.0985、SR 47.2%→56.0%、单步 176.9→135.5ms；末500 actual 0.5145/SR 51.0%、末1000 actual 0.5071/SR 50.0%。总 10 Run 进度 47,286/50,000（94.57%）。
- 运行/审计：编排器 n_ext_done=3/n_ext_running=1/n_ext_pending=0，blocked=false；仅 B-PPO PID 1451163（GPU0）存活；B-PPO episode 连续、zero_service=0、maxid=1.05e-15、maxstep=2.22e-16、Buffer 一致、历史SR无泄漏；queue/monitor/watchdog/gpu_sampler/orchestrator 存活；train 日志无异常。
- 预计 B-PPO 06:10–06:30 完成，随后自动合并分析/绘图/报告/推送/远端验证，全部 10 Run 交付约 2026-12-19 06:25–07:00（动态更新）；GitHub 上一轮远端 HEAD `9d48c97735b0d0b8e823ce3fc17b53940a5a2df4`，本轮进度增量提交推送中。

## 2026-12-19 05:09 进展汇报（仅剩 K10-B-PPO 运行中，3107/5000，已过 3000 milestone）

- 已运行 500.2 分钟（截至 05:08:35）；基础 6 Run 全部 DONE 5000/5000 审计 PASS；扩展 A-TD3、B-TD3、A-PPO 已 DONE 5000/5000 最终审计 PASS；仅 K10-B-PPO 运行中 3107/5000（62.1%），已落盘 stage_500..3000、milestone_1000/2000/3000、stage_stats_ep1000/2000/3000。
- K10-B-PPO M100 actual 0.5568 / R_ref_A 0.6590 / R_ref_9A 0.4143 / R_ref_9C 0.3647 / SR 53.0% / 成功单步 124.8ms；first500→M100 actual +0.1520、R_ref_A +0.1118、SR 47.2%→53.0%、单步 176.9→124.8ms；末500 actual 0.5307/SR 47.4%、末1000 actual 0.5262/SR 48.1%。总 10 Run 进度 48,107/50,000（96.21%）。
- 运行/审计：编排器 n_ext_done=3/n_ext_running=1/n_ext_pending=0，blocked=false；仅 B-PPO PID 1451163（GPU0）存活；B-PPO episode 连续、zero_service=0、maxid=1.11e-15、maxstep=2.22e-16、Buffer 一致、历史SR无泄漏；queue/monitor(pid 1526474)/watchdog/gpu_sampler/orchestrator 存活；train 日志无异常；monitor 报告写入冲突修复保持正常。
- 预计 B-PPO 06:10–06:25 完成，随后自动合并分析/绘图/报告/推送/远端验证，全部 10 Run 交付约 2026-12-19 06:25–06:55（动态更新）；GitHub 上一轮远端 HEAD `c22db2dad308b19cb2bd05ed6368baf02b198bbd`，本轮进度增量提交推送中。

## 2026-12-19 05:39 进展汇报（仅剩 K10-B-PPO 运行中，3905/5000，已过 3500 milestone）

- 已运行 530.3 分钟（截至 05:38:38）；基础 6 Run 全部 DONE 5000/5000 审计 PASS；扩展 A-TD3、B-TD3、A-PPO 已 DONE 5000/5000 最终审计 PASS；仅 K10-B-PPO 运行中 3905/5000（78.1%），已落盘 stage_3500.pt，milestone_1000/2000/3000、stage_stats_ep1000/2000/3000 齐全，下一 milestone 4000 临近。
- K10-B-PPO M100 actual 0.5691 / R_ref_A 0.6613 / R_ref_9A 0.4303 / R_ref_9C 0.3747 / SR 56.0% / 成功单步 132.4ms；first500→M100 actual +0.1643、R_ref_A +0.1141、SR 47.2%→56.0%、单步 176.9→132.4ms；末500 actual 0.5374/SR 47.4%、末1000 actual 0.5374/SR 46.8%。总 10 Run 进度 48,905/50,000（97.81%）。
- 运行/审计：编排器 n_ext_done=3/n_ext_running=1/n_ext_pending=0，blocked=false；仅 B-PPO PID 1451163（GPU0）存活；B-PPO episode 连续、zero_service=0、maxid=1.11e-15、maxstep=2.22e-16、Buffer 一致、历史SR无泄漏；queue/monitor(pid 1526474)/watchdog/gpu_sampler/orchestrator 存活；train 日志无异常；GPU 采样瞬时低为 PPO rollout 阶段特性，CPU 383.7%、history 持续推进无挂起。
- 预计 B-PPO 06:15–06:25 完成，随后自动合并分析/绘图/报告/推送/远端验证，全部 10 Run 交付约 2026-12-19 06:30–06:55（动态更新）；GitHub 上一轮远端 HEAD `5963d152cf45744c87410e405d2c37930b2dff35`，本轮进度增量提交推送中。

## 2026-12-19 06:09 进展汇报（仅剩 K10-B-PPO 运行中，4688/5000 即将完成）

- 已运行 560.2 分钟（截至 06:08:34）；基础 6 Run 全部 DONE 5000/5000 审计 PASS；扩展 A-TD3、B-TD3、A-PPO 已 DONE 5000/5000 最终审计 PASS；仅 K10-B-PPO 运行中 4688/5000（93.8%），已落盘 stage_500..4500、milestone_1000..4000、stage_stats_ep1000..4000，预计约 10–12 分钟完成。
- K10-B-PPO M100 actual 0.5809 / R_ref_A 0.6627 / R_ref_9A 0.3461 / R_ref_9C 0.3059 / SR 44.0% / 成功单步 121.9ms；first500→M100 actual +0.1761、R_ref_A +0.1155、SR 47.2%→44.0%、单步 176.9→121.9ms；末500 actual 0.5619/SR 48.4%、末1000 actual 0.5574/SR 48.4%。总 10 Run 进度 49,688/50,000（99.38%）。
- 运行/审计：编排器 n_ext_done=3/n_ext_running=1/n_ext_pending=0，blocked=false；仅 B-PPO PID 1451163（GPU0）存活；B-PPO episode 连续、zero_service=0、maxid=1.11e-15、maxstep=2.22e-16、Buffer 一致、历史SR无泄漏；queue/monitor(pid 1526474)/watchdog/gpu_sampler/orchestrator 存活；train 日志无异常。
- 预计 B-PPO 06:15–06:22 完成，随后自动合并分析/绘图/报告/推送/远端验证，全部 10 Run 交付约 2026-12-19 06:30–06:55（动态更新）；GitHub 上一轮远端 HEAD `7aaa7953f5d031ac05e5d93ee1c69bb667842d7d`，本轮进度增量提交推送中。
