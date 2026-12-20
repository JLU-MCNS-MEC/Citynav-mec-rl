# K11-A Extension 进度汇报（2026-12-20 12:00:12 CST）
触发方式：scheduled_30min

【当前时间】
2026-12-20 12:00:12

【训练进度】
K11-A SAC：5000 / 5000（100.00%，completed）；最新 Reward M100=0.7010，SR M100=0.4000，成功任务单步时延 M100=103.13 ms；ETA 2026-12-20 12:00:12
K11-A TD3：5000 / 5000（100.00%，completed）；最新 Reward M100=0.6664，SR M100=0.3300，成功任务单步时延 M100=118.74 ms；ETA 2026-12-20 12:00:12

【Dev-300 评估进度】
SAC：已完成 checkpoint 数量 9/9；当前评估 无正在评估；当前已评估候选中的最高平均奖励 0.716208
TD3：已完成 checkpoint 数量 9/9；当前评估 无正在评估；当前已评估候选中的最高平均奖励 0.687844

【RAGA 进度】
代码核查状态：PASS；单元测试状态：PASS
Dev-300：300/300（completed），当前阶段指标：{"n": 300, "n_success": 145, "n_failure": 155, "n_zero_service": 0, "sr": 0.48333333333333334, "avg_reward": 0.7441453146673548, "success_avg_single_step_latency_ms": 89.34049914521582, "success_avg_cumulative_latency_ms": 3958.463141165271, "success_avg_cumulative_latency_s": 3.9584631411652706, "sum_D_ms_success_only": 573977.1554689643, "sum_T_success_only": 6295.0, "lcsr_100": 0.37333333333333335, "lcsr_120": 0.45, "lcsr_150": 0.48, "lcsr_200": 0.48333333333333334, "lcsr_primary_tau_ms": 120, "lcsr_primary": 0.45}
Val-Seen：2498/2498（completed），当前阶段指标：{"n": 2498, "n_success": 1225, "n_failure": 1273, "n_zero_service": 0, "sr": 0.49039231385108084, "avg_reward": 0.744879345922876, "success_avg_single_step_latency_ms": 91.06767850684157, "success_avg_cumulative_latency_ms": 4256.592028314856, "success_avg_cumulative_latency_s": 4.256592028314857, "sum_D_ms_success_only": 5214325.2346856985, "sum_T_success_only": 56561.0, "lcsr_100": 0.3799039231385108, "lcsr_120": 0.44435548438751, "lcsr_150": 0.4795836669335468, "lcsr_200": 0.49039231385108084, "lcsr_primary_tau_ms": 120, "lcsr_primary": 0.44435548438751}

【Val-Seen 闭环测试】
SAC：2498 / 2498（1/1 completed，active=0）
TD3：2498 / 2498（1/1 completed，active=0）
RAGA：2498 / 2498

【GPU 使用情况】
GPU 0 NVIDIA GeForce RTX 5090：利用率 0%，已用 12 MiB，剩余 32100 MiB（总量 32607 MiB）
GPU 1 NVIDIA GeForce RTX 5090：利用率 39%，已用 10833 MiB，剩余 21279 MiB（总量 32607 MiB）
GPU 2 NVIDIA GeForce RTX 5090：利用率 0%，已用 642 MiB，剩余 31470 MiB（总量 32607 MiB）
当前本用户运行进程：
  （无运行中的本用户进程）
GPU compute-apps 快照（nvidia-smi）：[{'pid': 3031131, 'mem': '9386 MiB'}, {'pid': 3032338, 'mem': '1873 MiB'}, {'pid': 3514599, 'mem': '506 MiB'}]

【预计完成时间】
SAC 训练预计完成：2026-12-20 12:00:12
TD3 训练预计完成：2026-12-20 12:00:12
RAGA 预计完成：2026-12-20 12:00:12
全部 Dev-300 预计完成：2026-12-20 12:00:12
全部 Val-Seen 预计完成：2026-12-20 12:00:12
绘图及报告预计完成：auto after final Val-Seen DONE (~10 min)
全部实验预计最终完成：2026-12-20 12:00:12

【异常及处理】
当前未检测到异常。
最近处理记录：
- 2026-12-20 08:29:04 eval worker EXT_RAGA_DEV exited_without_DONE pid=2842568 gpu=2; requeued (attempt 1); log_tail=HA256]                           [--alpha ALPHA] [--device DEVICE] --out OUT                           [--job-id JOB_ID] [--seed SEED]                           [--max-tasks MAX_TASKS] ext_eval_worker.py: error: argument --variant: invalid choice: 'K11-A-EXT' (choose from 'K10-A', 'K11-A', 'K11-B') 
- 2026-12-20 08:29:04 eval worker EXT_RAGA_VAL exited_without_DONE pid=2842574 gpu=2; requeued (attempt 1); log_tail=HA256]                           [--alpha ALPHA] [--device DEVICE] --out OUT                           [--job-id JOB_ID] [--seed SEED]                           [--max-tasks MAX_TASKS] ext_eval_worker.py: error: argument --variant: invalid choice: 'K11-A-EXT' (choose from 'K10-A', 'K11-A', 'K11-B') 
- 2026-12-20 10:41:19 select td3 rc=0 out=68217777100382, "selection_file": "/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11a_extension/data/selection_td3.json"} err=
- 2026-12-20 10:42:23 select sac rc=0 out=26760419167024, "selection_file": "/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11a_extension/data/selection_sac.json"} err=

【GitHub 同步情况】
最新已推送阶段：none；commit：None

【下一步自动任务】
- SAC/TD3 9 个 Dev-300 checkpoint 完成后按 C1 最高 Dev-300 K10-A 平均奖励自动选最佳 checkpoint 并启动 Val-Seen 2498；全部完成后自动生成统计、8 张图、全部报告并分阶段提交推送 GitHub。
