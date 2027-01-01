【K12-Joint-E-DDPG-A-Eval进度汇报】

时间：2027-01-01 10:25:07（北京时间）

一、当前阶段

- 当前北京时间：2027-01-01 10:25:07
- 当前执行阶段：Val-Seen 完整闭环测试（单进程 2498 任务）
- 总体完成进度：1863/4298（43.35%；Dev-300 1800/1800 + Val-Seen 63/2498）

二、GPU资源

GPU0：
当前任务：K12E_DDPGA_val_seen_ep5000 [本实验]
- 利用率：88%
- 显存使用/总显存：22229/32607 MiB（剩余 10378 MiB）

GPU1：
当前任务：其他任务（非本实验）
- 利用率：86%
- 显存使用/总显存：13569/32607 MiB（剩余 19038 MiB）

GPU2：
当前任务：其他任务（非本实验）
- 利用率：89%
- 显存使用/总显存：14586/32607 MiB（剩余 18021 MiB）

三、Dev-300进度

- Ep3500：300/300（completed；已完成）
- Ep4000：300/300（completed；已完成）
- Ep4500：300/300（completed；已完成）
- Ep5000：300/300（completed；已完成）
- Ep5500：300/300（completed；已完成）
- Ep6000：300/300（completed；已完成）
- 合计完成数量/1800：1800/1800（100.00%）
- 当前测试速度：暂无（等待GPU/未运行）
- 预计Dev-300完成时间：已完成

四、C1筛选结果

- Ep3500：Reward 0.799499，SR 54.67%，Latency 66.37 ms，SLE 0.4650
- Ep4000：Reward 0.804037，SR 50.00%，Latency 63.84 ms，SLE 0.4282
- Ep4500：Reward 0.793728，SR 54.00%，Latency 71.14 ms，SLE 0.4536
- Ep5000：Reward 0.806703，SR 52.33%，Latency 64.91 ms，SLE 0.4469 ★C1入选
- Ep5500：Reward 0.800549，SR 52.00%，Latency 66.88 ms，SLE 0.4417
- Ep6000：Reward 0.805644，SR 50.67%，Latency 63.26 ms，SLE 0.4346
- C1 最终选中：Ep5000（Reward 0.80670277，SR 52.33%，Latency 64.91 ms，SLE 0.446901；规则=最大Dev-300平均奖励，平局SR高→时延低→Ep小；未使用Val-Seen/SLE）

五、Val-Seen进度

- 选中checkpoint：Ep5000；任务进度：63/2498（running）
- 当前速度：18.44 tasks/min
- 当前统计结果：暂定（63/2498）：Reward 0.7842，SR 50.79%，单步时延 75.78 ms，SLE 0.4213（未完成前不是正式结果）
- 预计 Val-Seen 完成时间：132.1 分钟（速率 18.44 tasks/min）

六、整体状态

- 当前异常情况：{"episode": 3500, "errors": ["candidate resource check 16"]}, {"episode": 4000, "errors": ["candidate resource check 30"]}, {"episode": 4500, "errors": ["candidate resource check 30"]}, {"episode": 5000, "errors": ["candidate resource check 30"]}, {"episode": 5500, "errors": ["candidate resource check 30"]}]}
；ALERT C1 selection failed rc=2: {"ready": false, "completed": 1, "missing": [{"episode": 3500, "errors": ["candidate resource check 16"]}, {"episode": 4000, "errors": ["candidate resource check 30"]}, {"episode": 4500, "errors": ["candidate resource check 30"]}, {"episode": 5000, "errors": ["candidate resource check 30"]}, {"episode": 5500, "errors": ["candidate resource check 30"]}]}

- 自动检查及修正情况：RECOVERY_LOG事件条目=1；watchdog最近心跳=2027-01-01 10:23:14；ops心跳stage=val_seen
- GitHub阶段性推送状态：{"last_stage": "Stage0_ddpg_a_eval_audit_smoke_scheduler", "last_commit": "9d8045c7cee966d6275e63cb127d2db9eaba77ff", "remote_verified": true, "time": "2027-01-01 09:34:50"}
- 下一阶段计划：Val-Seen完成后自动聚合、七算法对比、图表、报告与分阶段GitHub推送
- 预计全部完成时间：Val-Seen ETA：132.1 分钟（速率 18.44 tasks/min）；之后分析与推送约数十分钟
