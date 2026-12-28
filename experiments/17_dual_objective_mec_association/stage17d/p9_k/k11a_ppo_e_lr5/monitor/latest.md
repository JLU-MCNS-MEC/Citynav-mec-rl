【K11-A-PPO-E-LR5 实验进展】
北京时间：2026-12-28 08:00:02；累计运行时间：11小时7分13秒；触发：cron_30min

一、三组训练进度
PPO-E（K11-A-PPO-E）：
- Episode 6000 / 6000（100.00%，训练已完成）
- 实际学习率：9.999999999999999e-05（linear_decay_3e-4_to_1e-4_over_4000_then_1e-4）；实际结构：[256,256]；实际Batch沿用PPO mini-batch=128（无batch变量修改）
- Reward M100：0.6772330677726892; M200：0.6753394639687067（窗口样本数 100/200）
- SR M100：51.0%；成功单步时延M100：125.20107572317526 ms
- 当前训练速度：21.300232789490444 ep/min（近期均值 2.816870622634888 s/ep）
- PPO-E 掩码触发：最近episode触发率 1.0（仅可行步）/ 1.0（全部步）；近100ep均值 1.0；同专家最低时延命中率 1.0；非最低比例 0.0；平均遗憾 0.0 ms；可行动作均值 10.0→5.0
- 预计完成时间：已完成
PPO-LR5-Decay（K11-A-PPO-LR5-Decay）：
- Episode 6000 / 6000（100.00%，训练已完成）
- 实际学习率：9.999999999999999e-05（linear_decay_5e-4_to_1e-4_over_4000_then_1e-4）；实际结构：[256,256]；实际Batch沿用PPO mini-batch=128（无batch变量修改）
- Reward M100：0.6707127762748047; M200：0.6650579992584389（窗口样本数 100/200）
- SR M100：56.0%；成功单步时延M100：129.5896353052024 ms
- 当前训练速度：18.660661357001306 ep/min（近期均值 3.21532012462616 s/ep）
- 预计完成时间：已完成
PPO-LR5-Fixed（K11-A-PPO-LR5-Fixed）：
- Episode 6000 / 6000（100.00%，训练已完成）
- 实际学习率：0.0005（fixed_5e-4）；实际结构：[256,256]；实际Batch沿用PPO mini-batch=128（无batch变量修改）
- Reward M100：0.6453414723959416; M200：0.6511607153179368（窗口样本数 100/200）
- SR M100：44.0%；成功单步时延M100：132.25326980959838 ms
- 当前训练速度：26.99383738160203 ep/min（近期均值 2.222729549407959 s/ep）
- 预计完成时间：已完成

二、GPU资源
快照时间：2026-12-28 08:00:02
GPU0：利用率 0.0%；显存 2.0/32607.0 MiB（free 32110.0 MiB）；本实验：无本实验任务；其他进程0个(显存0MiB)
GPU1：利用率 0.0%；显存 2.0/32607.0 MiB（free 32110.0 MiB）；本实验：无本实验任务；其他进程0个(显存0MiB)
GPU2：利用率 0.0%；显存 2.0/32607.0 MiB（free 32110.0 MiB）；本实验：无本实验任务；其他进程0个(显存0MiB)

三、此前实验资源占用及运行状态（只读观察，不受本次影响）
- K11-A-Baseline-Final：{"status": "all_eval_done", "counts": {"queued": 0, "running": 0, "done": 48, "failed": 0}, "dev300_done": 44, "dev300_total": 44, "val_seen_done": 4, "val_seen_total": 4, "last_ops_log_time": null}
- K11-A-DDQN-DDPG-B64-LR5e5：{"DDQN-B64-LR5e5": {"rows": 5000, "done": true}, "DDPG-B64-LR5e5": {"rows": 5000, "done": true}}

四、本次准备状态/阶段/下一阶段计划
- 三组实验设计/代码/单元测试已完成（11/11 pass）；配置一致性审计通过；PPO-E 10维动作空间不变；PPO-E 已按要求始终执行闭环，两组LR5在训练完成后按预设条件自动判定是否进入C1/Val-Seen。
- 说明：状态 recover/smoke_retry/waiting_gpu 且尚无正式 Episode 记录均视为尚未正式启动（显存安全余量不足等待/恢复排队）；当前正式训练运行中的组：无；已完成训练的组：['PPO-E', 'PPO-LR5-Decay', 'PPO-LR5-Fixed']
- 已启动：['PPO-E', 'PPO-LR5-Decay', 'PPO-LR5-Fixed']；等待资源：无
- 已完成阶段：['1', '1b', '1c', '1d', '1e', '1f', '2_ppo_e', '2_ppo_lr5_decay', '2_ppo_lr5_fixed', '3_ppo_e', '3_ppo_lr5_decay']；GitHub最后推送：3_ppo_lr5_decay commit=6376259bada5389e08c4da56c01476150af0fb3d remote_verified=True
- 下一阶段：三组训练均已完成；自动执行 Stage2 导出/审计/统计/推送、LR5 决策、PPO-E/达标 LR5 的 Dev-300 C1 与 Val-Seen 闭环、统计绘图报告、GitHub Stage2–4 推送并关闭本实验自身服务。

五、闭环/评估进度
- Dev-300 C1：{'queued': 0, 'running': 0, 'done': 22, 'failed': 0, 'blocked_error': 0, 'checkpoint_missing': 0}；Val-Seen：{'queued': 0, 'running': 0, 'done': 2, 'failed': 0, 'blocked_error': 0}
- PPO-E：dev300={'queued': 0, 'running': 0, 'done': 11, 'failed': 0} best_so_far={'episode': 6000, 'avg_reward': 0.6935659760470446, 'sr': 0.48} C1={'done': True, 'rc': 0, 'selected_episode': 6000, 'checkpoint_path': '/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/runs/K11-A-PPO-E/stage_6000.pt', 'checkpoint_sha256': 'd584779e49acc92d867a441d9456f92f52a9636278483eb285849cebb6b6393d', 'time': '2026-12-28 04:38:28', 'all_candidates_csv': '/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_e_lr5/dev300/ppo_e_dev300_all_candidates.csv', 'selection_zero_sle_not_used': True} ValSeen={'status': 'done', 'episode': 6000, 'completed': 2498, 'total': 2498, 'in_progress_metrics_last_rows': {'n_last_rows': 300, 'avg_reward': 0.6676865830855483, 'sr_pct': 42.66666666666667, 'L_success_ms': 123.56538918761902, 'sle_proxy': 0.30804389304655244}} LR5决策=None
- PPO-LR5-Decay：dev300={'queued': 0, 'running': 0, 'done': 11, 'failed': 0} best_so_far={'episode': 5500, 'avg_reward': 0.7001124425284454, 'sr': 0.5066666666666667} C1={'done': True, 'rc': 0, 'selected_episode': 5500, 'checkpoint_path': '/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/runs/K11-A-PPO-LR5-Decay/stage_5500.pt', 'checkpoint_sha256': '8a94bfd8b90deebbfe58e6c612a1f7cbcaa38abd55367bac251da74dd4bd0eb9', 'time': '2026-12-28 05:28:19', 'all_candidates_csv': '/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_e_lr5/dev300/ppo_lr5_decay_dev300_all_candidates.csv', 'selection_zero_sle_not_used': True} ValSeen={'status': 'done', 'episode': 5500, 'completed': 2498, 'total': 2498, 'in_progress_metrics_last_rows': {'n_last_rows': 300, 'avg_reward': 0.6866524313003294, 'sr_pct': 47.66666666666667, 'L_success_ms': 117.4139912680466, 'sle_proxy': 0.3507401610316867}} LR5决策={'done': True, 'rc': 0, 'qualifies': True, 'time': '2026-12-28 04:20:19', 'report': '/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_e_lr5/LR5_DECAY_EVALUATION_DECISION.md', 'triggered_conditions': ['last500_5501_6000:D_joint_sle_train', 'F_mid_learning_potential:2501-3000+3001-3500;3001-3500+3501-4000']}
- PPO-LR5-Fixed：dev300={'queued': 0, 'running': 0, 'done': 0, 'failed': 0} best_so_far=None C1=None ValSeen=None LR5决策={'done': True, 'rc': 0, 'qualifies': False, 'time': '2026-12-28 04:34:06', 'report': '/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_e_lr5/LR5_FIXED_EVALUATION_DECISION.md', 'triggered_conditions': []}

六、整体预计完成时间
- 三组训练预计全部完成：待实测更新
- 绘图及结果统计预计完成：训练完成/Val-Seen结束后约20–40分钟（按实测更新）
- Val-Seen 闭环预计完成：待C1/Val-Seen启动后按实测速度更新（不虚构）
- GitHub 最终推送预计完成：最终统计完成后约5–15分钟（远程校验通过后）
- ETA 均按真实吞吐量与历史实测动态估算，不虚构；资源等待期间为区间估计。

七、异常情况
- ppo_e: 历史启动阶段曾退出/OOM（正式attempts=5，smoke_attempts=3，均发生在加载阶段或smoke）；当前正式已运行至Episode 6000，无正式数据丢失；已加固显存预留，详见 RECOVERY_LOG.md
- ppo_lr5_decay: 历史启动阶段曾退出/OOM（正式attempts=1，smoke_attempts=2，均发生在加载阶段或smoke）；当前正式已运行至Episode 6000，无正式数据丢失；已加固显存预留，详见 RECOVERY_LOG.md
- ppo_lr5_fixed: 历史启动阶段曾退出/OOM（正式attempts=1，smoke_attempts=1，均发生在加载阶段或smoke）；当前正式已运行至Episode 6000，无正式数据丢失；已加固显存预留，详见 RECOVERY_LOG.md
