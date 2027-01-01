【K12-Joint-E-DDPG-A-Eval进度汇报】

时间：2027-01-01 09:33:12（北京时间）

一、当前阶段

- 当前北京时间：2027-01-01 09:33:12
- 当前执行阶段：not_started
- 总体完成进度：0/4298（0.00%；Dev-300 0/1800 + Val-Seen 0/2498）

二、GPU资源

GPU0：
当前任务：其他任务（非本实验）
- 利用率：88%
- 显存使用/总显存：14419/32607 MiB（剩余 18188 MiB）

GPU1：
当前任务：其他任务（非本实验）
- 利用率：88%
- 显存使用/总显存：13836/32607 MiB（剩余 18771 MiB）

GPU2：
当前任务：其他任务（非本实验）
- 利用率：87%
- 显存使用/总显存：14197/32607 MiB（剩余 18410 MiB）

三、Dev-300进度

- Ep3500：0/300（未创建）
- Ep4000：0/300（未创建）
- Ep4500：0/300（未创建）
- Ep5000：0/300（未创建）
- Ep5500：0/300（未创建）
- Ep6000：0/300（未创建）
- 合计完成数量/1800：0/1800（0.00%）
- 当前测试速度：暂无（等待GPU/未运行）
- 预计Dev-300完成时间：等待GPU资源/暂无可测算速度（每约5分钟检查一次空闲显存，满足条件自动启动）

四、C1筛选结果

- 状态：六个候选点尚未全部完成，按规则暂不锁定最终 checkpoint。

五、Val-Seen进度

- 当前完成任务数/2498：0/2498（尚未启动）
- 当前测试速度：暂无
- 当前阶段统计结果：暂无
- 预计Val-Seen完成时间：尚未启动（等待C1完成后自动启动）

六、整体状态

- 当前异常情况：无
- 自动检查及修正情况：RECOVERY_LOG事件条目=0；watchdog最近心跳=—；ops心跳stage=None
- GitHub阶段性推送状态：{"last_stage": null, "last_commit": null, "remote_verified": null, "time": null}
- 下一阶段计划：等待调度器状态更新
- 预计全部完成时间：动态更新

================================================================================
【K12-Joint-E-DDPG-A-Eval进度汇报】

时间：2027-01-01 09:39:15（北京时间）

一、当前阶段

- 当前北京时间：2027-01-01 09:39:15
- 当前执行阶段：Dev-300 C1 checkpoint筛选（正在评测/等待GPU）
- 总体完成进度：363/4298（8.45%；Dev-300 363/1800 + Val-Seen 0/2498）

二、GPU资源

GPU0：
当前任务：K12E_DDPGA_dev300_ep3500 [本实验]
- 利用率：87%
- 显存使用/总显存：22337/32607 MiB（剩余 10270 MiB）

GPU1：
当前任务：K12E_DDPGA_dev300_ep4000 [本实验]
- 利用率：45%
- 显存使用/总显存：18808/32607 MiB（剩余 13799 MiB）

GPU2：
当前任务：K12E_DDPGA_dev300_ep4500 [本实验]
- 利用率：79%
- 显存使用/总显存：22412/32607 MiB（剩余 10195 MiB）

三、Dev-300进度

- Ep3500：122/300（running GPU0；速率 21.26 tasks/min）
- Ep4000：124/300（running GPU1；速率 21.44 tasks/min）
- Ep4500：117/300（running GPU2；速率 20.54 tasks/min）
- Ep5000：0/300（pending；等待GPU）
- Ep5500：0/300（pending；等待GPU）
- Ep6000：0/300（pending；等待GPU）
- 合计完成数量/1800：363/1800（20.17%）
- 当前测试速度：active 3 workers 合计 63.24 tasks/min
- 预计Dev-300完成时间：22.7 分钟（按当前并行总速率 63.24 tasks/min）

四、C1筛选结果

- Ep3500：评测中 122/300（暂定值，不作为C1锁定）：Reward 0.8144，SR 60.66%，Latency 63.33 ms，SLE 0.5201
- Ep4000：评测中 124/300（暂定值，不作为C1锁定）：Reward 0.8102，SR 54.03%，Latency 63.35 ms，SLE 0.4633
- Ep4500：评测中 117/300（暂定值，不作为C1锁定）：Reward 0.8024，SR 58.97%，Latency 70.50 ms，SLE 0.4962
- Ep5000：尚无结果（pending）
- Ep5500：尚无结果（pending）
- Ep6000：尚无结果（pending）
- 状态：六个候选点尚未全部完成，按规则暂不锁定最终 checkpoint。

五、Val-Seen进度

- 当前完成任务数/2498：0/2498（尚未启动）
- 当前测试速度：暂无
- 当前阶段统计结果：暂无
- 预计Val-Seen完成时间：尚未启动（等待C1完成后自动启动）

六、整体状态

- 当前异常情况：无
- 自动检查及修正情况：RECOVERY_LOG事件条目=0；watchdog最近心跳=2027-01-01 09:38:12；ops心跳stage=dev300
- GitHub阶段性推送状态：{"last_stage": "Stage0_ddpg_a_eval_audit_smoke_scheduler", "last_commit": "9d8045c7cee966d6275e63cb127d2db9eaba77ff", "remote_verified": true, "time": "2027-01-01 09:34:50"}
- 下一阶段计划：继续Dev-300 C1六个checkpoint评测（完成一个自动启动下一个，空闲显存满足安全阈值即启动）
- 预计全部完成时间：Dev-300 ETA：22.7 分钟（按当前并行总速率 63.24 tasks/min）；随后Val-Seen单进程2498任务及分析（待实测速度动态更新）

================================================================================
【K12-Joint-E-DDPG-A-Eval进度汇报】

时间：2027-01-01 09:55:00（北京时间）

一、当前阶段

- 当前北京时间：2027-01-01 09:55:00
- 当前执行阶段：Dev-300 C1 checkpoint筛选（正在评测/等待GPU）
- 总体完成进度：1221/4298（28.41%；Dev-300 1221/1800 + Val-Seen 0/2498）

二、GPU资源

GPU0：
当前任务：K12E_DDPGA_dev300_ep5500 [本实验]
- 利用率：89%
- 显存使用/总显存：22278/32607 MiB（剩余 10329 MiB）

GPU1：
当前任务：K12E_DDPGA_dev300_ep5000 [本实验]
- 利用率：88%
- 显存使用/总显存：21865/32607 MiB（剩余 10742 MiB）

GPU2：
当前任务：K12E_DDPGA_dev300_ep6000 [本实验]
- 利用率：91%
- 显存使用/总显存：22599/32607 MiB（剩余 10008 MiB）

三、Dev-300进度

- Ep3500：300/300（completed；已完成）
- Ep4000：300/300（completed；已完成）
- Ep4500：300/300（completed；已完成）
- Ep5000：129/300（running GPU1；速率 21.59 tasks/min）
- Ep5500：117/300（running GPU0；速率 21.02 tasks/min）
- Ep6000：75/300（running GPU2；速率 15.65 tasks/min）
- 合计完成数量/1800：1221/1800（67.83%）
- 当前测试速度：active 3 workers 合计 58.27 tasks/min
- 预计Dev-300完成时间：9.9 分钟（按当前并行总速率 58.27 tasks/min）

四、C1筛选结果

- Ep3500：Reward 0.799499，SR 54.67%，Latency 66.37 ms，SLE 0.4650
- Ep4000：Reward 0.804037，SR 50.00%，Latency 63.84 ms，SLE 0.4282
- Ep4500：Reward 0.793728，SR 54.00%，Latency 71.14 ms，SLE 0.4536
- Ep5000：评测中 129/300（暂定值，不作为C1锁定）：Reward 0.8073，SR 55.04%，Latency 67.49 ms，SLE 0.4668
- Ep5500：评测中 117/300（暂定值，不作为C1锁定）：Reward 0.8035，SR 56.41%，Latency 66.72 ms，SLE 0.4794
- Ep6000：评测中 75/300（暂定值，不作为C1锁定）：Reward 0.7968，SR 50.67%，Latency 66.23 ms，SLE 0.4312
- 状态：六个候选点尚未全部完成，按规则暂不锁定最终 checkpoint。

五、Val-Seen进度

- 当前完成任务数/2498：0/2498（尚未启动）
- 当前测试速度：暂无
- 当前阶段统计结果：暂无
- 预计Val-Seen完成时间：尚未启动（等待C1完成后自动启动）

六、整体状态

- 当前异常情况：无
- 自动检查及修正情况：RECOVERY_LOG事件条目=0；watchdog最近心跳=2027-01-01 09:53:13；ops心跳stage=dev300
- GitHub阶段性推送状态：{"last_stage": "Stage0_ddpg_a_eval_audit_smoke_scheduler", "last_commit": "9d8045c7cee966d6275e63cb127d2db9eaba77ff", "remote_verified": true, "time": "2027-01-01 09:34:50"}
- 下一阶段计划：继续Dev-300 C1六个checkpoint评测（完成一个自动启动下一个，空闲显存满足安全阈值即启动）
- 预计全部完成时间：Dev-300 ETA：9.9 分钟（按当前并行总速率 58.27 tasks/min）；随后Val-Seen单进程2498任务及分析（待实测速度动态更新）

================================================================================
【K12-Joint-E-DDPG-A-Eval进度汇报】

时间：2027-01-01 10:03:12（北京时间）

一、当前阶段

- 当前北京时间：2027-01-01 10:03:12
- 当前执行阶段：Dev-300 C1 checkpoint筛选（正在评测/等待GPU）
- 总体完成进度：1674/4298（38.95%；Dev-300 1674/1800 + Val-Seen 0/2498）

二、GPU资源

GPU0：
当前任务：K12E_DDPGA_dev300_ep5500 [本实验]
- 利用率：91%
- 显存使用/总显存：22596/32607 MiB（剩余 10011 MiB）

GPU1：
当前任务：K12E_DDPGA_dev300_ep5000 [本实验]
- 利用率：54%
- 显存使用/总显存：17464/32607 MiB（剩余 15143 MiB）

GPU2：
当前任务：K12E_DDPGA_dev300_ep6000 [本实验]
- 利用率：89%
- 显存使用/总显存：22482/32607 MiB（剩余 10125 MiB）

三、Dev-300进度

- Ep3500：300/300（completed；已完成）
- Ep4000：300/300（completed；已完成）
- Ep4500：300/300（completed；已完成）
- Ep5000：276/300（running GPU1；速率 19.49 tasks/min）
- Ep5500：252/300（running GPU0；速率 18.52 tasks/min）
- Ep6000：246/300（running GPU2；速率 19.03 tasks/min）
- 合计完成数量/1800：1674/1800（93.00%）
- 当前测试速度：active 3 workers 合计 57.04 tasks/min
- 预计Dev-300完成时间：2.2 分钟（按当前并行总速率 57.04 tasks/min）

四、C1筛选结果

- Ep3500：Reward 0.799499，SR 54.67%，Latency 66.37 ms，SLE 0.4650
- Ep4000：Reward 0.804037，SR 50.00%，Latency 63.84 ms，SLE 0.4282
- Ep4500：Reward 0.793728，SR 54.00%，Latency 71.14 ms，SLE 0.4536
- Ep5000：评测中 276/300（暂定值，不作为C1锁定）：Reward 0.8054，SR 52.54%，Latency 65.56 ms，SLE 0.4479
- Ep5500：评测中 252/300（暂定值，不作为C1锁定）：Reward 0.7982，SR 52.78%，Latency 68.19 ms，SLE 0.4468
- Ep6000：评测中 246/300（暂定值，不作为C1锁定）：Reward 0.8018，SR 50.41%，Latency 64.97 ms，SLE 0.4304
- 状态：六个候选点尚未全部完成，按规则暂不锁定最终 checkpoint。

五、Val-Seen进度

- 当前完成任务数/2498：0/2498（尚未启动）
- 当前测试速度：暂无
- 当前阶段统计结果：暂无
- 预计Val-Seen完成时间：尚未启动（等待C1完成后自动启动）

六、整体状态

- 当前异常情况：无
- 自动检查及修正情况：RECOVERY_LOG事件条目=0；watchdog最近心跳=2027-01-01 09:58:13；ops心跳stage=dev300
- GitHub阶段性推送状态：{"last_stage": "Stage0_ddpg_a_eval_audit_smoke_scheduler", "last_commit": "9d8045c7cee966d6275e63cb127d2db9eaba77ff", "remote_verified": true, "time": "2027-01-01 09:34:50"}
- 下一阶段计划：继续Dev-300 C1六个checkpoint评测（完成一个自动启动下一个，空闲显存满足安全阈值即启动）
- 预计全部完成时间：Dev-300 ETA：2.2 分钟（按当前并行总速率 57.04 tasks/min）；随后Val-Seen单进程2498任务及分析（待实测速度动态更新）

================================================================================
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

================================================================================
【K12-Joint-E-DDPG-A-Eval进度汇报】

时间：2027-01-01 10:33:13（北京时间）

一、当前阶段

- 当前北京时间：2027-01-01 10:33:13
- 当前执行阶段：Val-Seen 完整闭环测试（单进程 2498 任务）
- 总体完成进度：2099/4298（48.84%；Dev-300 1800/1800 + Val-Seen 299/2498）

二、GPU资源

GPU0：
当前任务：K12E_DDPGA_val_seen_ep5000 [本实验]
- 利用率：89%
- 显存使用/总显存：22239/32607 MiB（剩余 10368 MiB）

GPU1：
当前任务：其他任务（非本实验）
- 利用率：81%
- 显存使用/总显存：13871/32607 MiB（剩余 18736 MiB）

GPU2：
当前任务：其他任务（非本实验）
- 利用率：90%
- 显存使用/总显存：14592/32607 MiB（剩余 18015 MiB）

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

- 选中checkpoint：Ep5000；任务进度：299/2498（running）
- 当前速度：26.00 tasks/min
- 当前统计结果：暂定（299/2498）：Reward 0.8061，SR 60.87%，单步时延 68.95 ms，SLE 0.5143（未完成前不是正式结果）
- 预计 Val-Seen 完成时间：84.6 分钟（速率 26.00 tasks/min）

六、整体状态

- 当前异常情况：{"episode": 3500, "errors": ["candidate resource check 16"]}, {"episode": 4000, "errors": ["candidate resource check 30"]}, {"episode": 4500, "errors": ["candidate resource check 30"]}, {"episode": 5000, "errors": ["candidate resource check 30"]}, {"episode": 5500, "errors": ["candidate resource check 30"]}]}
；ALERT C1 selection failed rc=2: {"ready": false, "completed": 1, "missing": [{"episode": 3500, "errors": ["candidate resource check 16"]}, {"episode": 4000, "errors": ["candidate resource check 30"]}, {"episode": 4500, "errors": ["candidate resource check 30"]}, {"episode": 5000, "errors": ["candidate resource check 30"]}, {"episode": 5500, "errors": ["candidate resource check 30"]}]}

- 自动检查及修正情况：RECOVERY_LOG事件条目=1；watchdog最近心跳=2027-01-01 10:28:14；ops心跳stage=val_seen
- GitHub阶段性推送状态：{"last_stage": "Stage1_ddpg_a_dev300_c1", "last_commit": "236a1f43ec1cd0131d718572b9c077b52c12db53", "remote_verified": true, "time": "2027-01-01 10:29:21"}
- 下一阶段计划：Val-Seen完成后自动聚合、七算法对比、图表、报告与分阶段GitHub推送
- 预计全部完成时间：Val-Seen ETA：84.6 分钟（速率 26.00 tasks/min）；之后分析与推送约数十分钟

================================================================================
【K12-Joint-E-DDPG-A-Eval进度汇报】

时间：2027-01-01 10:51:48（北京时间）

一、当前阶段

- 当前北京时间：2027-01-01 10:51:48
- 当前执行阶段：Val-Seen 完整闭环测试（单进程 2498 任务）
- 总体完成进度：2635/4298（61.31%；Dev-300 1800/1800 + Val-Seen 835/2498）

二、GPU资源

GPU0：
当前任务：K12E_DDPGA_val_seen_ep5000 [本实验]
- 利用率：89%
- 显存使用/总显存：22359/32607 MiB（剩余 10248 MiB）

GPU1：
当前任务：其他任务（非本实验）
- 利用率：88%
- 显存使用/总显存：21819/32607 MiB（剩余 10788 MiB）

GPU2：
当前任务：其他任务（非本实验）
- 利用率：91%
- 显存使用/总显存：22596/32607 MiB（剩余 10011 MiB）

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

- 选中checkpoint：Ep5000；任务进度：835/2498（running）
- 当前速度：27.80 tasks/min
- 当前统计结果：暂定（835/2498）：Reward 0.8111，SR 63.23%，单步时延 68.07 ms，SLE 0.5355（未完成前不是正式结果）
- 预计 Val-Seen 完成时间：59.8 分钟（速率 27.80 tasks/min）

六、整体状态

- 当前异常情况：无
- 自动检查及修正情况：RECOVERY_LOG事件条目=1；watchdog最近心跳=2027-01-01 10:48:15；ops心跳stage=val_seen
- GitHub阶段性推送状态：{"last_stage": "Stage1_ddpg_a_dev300_c1", "last_commit": "236a1f43ec1cd0131d718572b9c077b52c12db53", "remote_verified": true, "time": "2027-01-01 10:29:21"}
- 下一阶段计划：Val-Seen完成后自动聚合、七算法对比、图表、报告与分阶段GitHub推送
- 预计全部完成时间：Val-Seen ETA：59.8 分钟（速率 27.80 tasks/min）；之后分析与推送约数十分钟

================================================================================
【K12-Joint-E-DDPG-A-Eval进度汇报】

时间：2027-01-01 10:55:26（北京时间）

一、当前阶段

- 当前北京时间：2027-01-01 10:55:26
- 当前执行阶段：Val-Seen 完整闭环测试（单进程 2498 任务）
- 总体完成进度：2720/4298（63.29%；Dev-300 1800/1800 + Val-Seen 920/2498）

二、GPU资源

GPU0：
当前任务：K12E_DDPGA_val_seen_ep5000 [本实验]
- 利用率：88%
- 显存使用/总显存：22316/32607 MiB（剩余 10291 MiB）

GPU1：
当前任务：其他任务（非本实验）
- 利用率：89%
- 显存使用/总显存：21833/32607 MiB（剩余 10774 MiB）

GPU2：
当前任务：其他任务（非本实验）
- 利用率：89%
- 显存使用/总显存：22447/32607 MiB（剩余 10160 MiB）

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

- 选中checkpoint：Ep5000；任务进度：920/2498（running）
- 当前速度：27.36 tasks/min
- 当前统计结果：暂定（920/2498）：Reward 0.8109，SR 62.39%，单步时延 67.75 ms，SLE 0.5288（未完成前不是正式结果）
- 预计 Val-Seen 完成时间：57.7 分钟（速率 27.36 tasks/min）

六、整体状态

- 当前异常情况：无
- 自动检查及修正情况：RECOVERY_LOG事件条目=1；watchdog最近心跳=2027-01-01 10:53:15；ops心跳stage=val_seen
- GitHub阶段性推送状态：{"last_stage": "Stage1_ddpg_a_dev300_c1", "last_commit": "236a1f43ec1cd0131d718572b9c077b52c12db53", "remote_verified": true, "time": "2027-01-01 10:29:21"}
- 下一阶段计划：Val-Seen完成后自动聚合、七算法对比、图表、报告与分阶段GitHub推送
- 预计全部完成时间：Val-Seen ETA：57.7 分钟（速率 27.36 tasks/min）；之后分析与推送约数十分钟

================================================================================
【K12-Joint-E-DDPG-A-Eval进度汇报】

时间：2027-01-01 11:21:48（北京时间）

一、当前阶段

- 当前北京时间：2027-01-01 11:21:48
- 当前执行阶段：Val-Seen 完整闭环测试（单进程 2498 任务）
- 总体完成进度：3152/4298（73.34%；Dev-300 1800/1800 + Val-Seen 1352/2498）

二、GPU资源

GPU0：
当前任务：K12E_DDPGA_val_seen_ep5000 [本实验]
- 利用率：88%
- 显存使用/总显存：22344/32607 MiB（剩余 10263 MiB）

GPU1：
当前任务：其他任务（非本实验）
- 利用率：90%
- 显存使用/总显存：22038/32607 MiB（剩余 10569 MiB）

GPU2：
当前任务：其他任务（非本实验）
- 利用率：89%
- 显存使用/总显存：22395/32607 MiB（剩余 10212 MiB）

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

- 选中checkpoint：Ep5000；任务进度：1352/2498（running）
- 当前速度：22.49 tasks/min
- 当前统计结果：暂定（1352/2498）：Reward 0.8040，SR 56.43%，单步时延 68.10 ms，SLE 0.4779（未完成前不是正式结果）
- 预计 Val-Seen 完成时间：50.9 分钟（速率 22.49 tasks/min）

六、整体状态

- 当前异常情况：无
- 自动检查及修正情况：RECOVERY_LOG事件条目=1；watchdog最近心跳=2027-01-01 11:18:16；ops心跳stage=val_seen
- GitHub阶段性推送状态：{"last_stage": "Stage1_ddpg_a_dev300_c1", "last_commit": "236a1f43ec1cd0131d718572b9c077b52c12db53", "remote_verified": true, "time": "2027-01-01 10:29:21"}
- 下一阶段计划：Val-Seen完成后自动聚合、七算法对比、图表、报告与分阶段GitHub推送
- 预计全部完成时间：Val-Seen ETA：50.9 分钟（速率 22.49 tasks/min）；之后分析与推送约数十分钟

================================================================================
【K12-Joint-E-DDPG-A-Eval进度汇报】

时间：2027-01-01 11:25:31（北京时间）

一、当前阶段

- 当前北京时间：2027-01-01 11:25:31
- 当前执行阶段：Val-Seen 完整闭环测试（单进程 2498 任务）
- 总体完成进度：3209/4298（74.66%；Dev-300 1800/1800 + Val-Seen 1409/2498）

二、GPU资源

GPU0：
当前任务：K12E_DDPGA_val_seen_ep5000 [本实验]
- 利用率：88%
- 显存使用/总显存：22349/32607 MiB（剩余 10258 MiB）

GPU1：
当前任务：其他任务（非本实验）
- 利用率：90%
- 显存使用/总显存：22029/32607 MiB（剩余 10578 MiB）

GPU2：
当前任务：其他任务（非本实验）
- 利用率：90%
- 显存使用/总显存：22393/32607 MiB（剩余 10214 MiB）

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

- 选中checkpoint：Ep5000；任务进度：1409/2498（running）
- 当前速度：22.11 tasks/min
- 当前统计结果：暂定（1409/2498）：Reward 0.8036，SR 55.86%，单步时延 68.04 ms，SLE 0.4730（未完成前不是正式结果）
- 预计 Val-Seen 完成时间：49.2 分钟（速率 22.11 tasks/min）

六、整体状态

- 当前异常情况：无
- 自动检查及修正情况：RECOVERY_LOG事件条目=1；watchdog最近心跳=2027-01-01 11:23:16；ops心跳stage=val_seen
- GitHub阶段性推送状态：{"last_stage": "Stage1_ddpg_a_dev300_c1", "last_commit": "236a1f43ec1cd0131d718572b9c077b52c12db53", "remote_verified": true, "time": "2027-01-01 10:29:21"}
- 下一阶段计划：Val-Seen完成后自动聚合、七算法对比、图表、报告与分阶段GitHub推送
- 预计全部完成时间：Val-Seen ETA：49.2 分钟（速率 22.11 tasks/min）；之后分析与推送约数十分钟

================================================================================
【K12-Joint-E-DDPG-A-Eval进度汇报】

时间：2027-01-01 11:51:48（北京时间）

一、当前阶段

- 当前北京时间：2027-01-01 11:51:48
- 当前执行阶段：Val-Seen 完整闭环测试（单进程 2498 任务）
- 总体完成进度：3617/4298（84.16%；Dev-300 1800/1800 + Val-Seen 1817/2498）

二、GPU资源

GPU0：
当前任务：K12E_DDPGA_val_seen_ep5000 [本实验]
- 利用率：88%
- 显存使用/总显存：22308/32607 MiB（剩余 10299 MiB）

GPU1：
当前任务：其他任务（非本实验）
- 利用率：91%
- 显存使用/总显存：22192/32607 MiB（剩余 10415 MiB）

GPU2：
当前任务：其他任务（非本实验）
- 利用率：88%
- 显存使用/总显存：22429/32607 MiB（剩余 10178 MiB）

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

- 选中checkpoint：Ep5000；任务进度：1817/2498（running）
- 当前速度：20.17 tasks/min
- 当前统计结果：暂定（1817/2498）：Reward 0.8011，SR 53.88%，单步时延 67.98 ms，SLE 0.4564（未完成前不是正式结果）
- 预计 Val-Seen 完成时间：33.8 分钟（速率 20.17 tasks/min）

六、整体状态

- 当前异常情况：无
- 自动检查及修正情况：RECOVERY_LOG事件条目=1；watchdog最近心跳=2027-01-01 11:48:17；ops心跳stage=val_seen
- GitHub阶段性推送状态：{"last_stage": "Stage1_ddpg_a_dev300_c1", "last_commit": "236a1f43ec1cd0131d718572b9c077b52c12db53", "remote_verified": true, "time": "2027-01-01 10:29:21"}
- 下一阶段计划：Val-Seen完成后自动聚合、七算法对比、图表、报告与分阶段GitHub推送
- 预计全部完成时间：Val-Seen ETA：33.8 分钟（速率 20.17 tasks/min）；之后分析与推送约数十分钟

================================================================================
【K12-Joint-E-DDPG-A-Eval进度汇报】

时间：2027-01-01 11:55:34（北京时间）

一、当前阶段

- 当前北京时间：2027-01-01 11:55:34
- 当前执行阶段：Val-Seen 完整闭环测试（单进程 2498 任务）
- 总体完成进度：3664/4298（85.25%；Dev-300 1800/1800 + Val-Seen 1864/2498）

二、GPU资源

GPU0：
当前任务：K12E_DDPGA_val_seen_ep5000 [本实验]
- 利用率：86%
- 显存使用/总显存：22415/32607 MiB（剩余 10192 MiB）

GPU1：
当前任务：其他任务（非本实验）
- 利用率：74%
- 显存使用/总显存：22156/32607 MiB（剩余 10451 MiB）

GPU2：
当前任务：其他任务（非本实验）
- 利用率：88%
- 显存使用/总显存：22424/32607 MiB（剩余 10183 MiB）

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

- 选中checkpoint：Ep5000；任务进度：1864/2498（running）
- 当前速度：19.86 tasks/min
- 当前统计结果：暂定（1864/2498）：Reward 0.8007，SR 53.54%，单步时延 68.01 ms，SLE 0.4535（未完成前不是正式结果）
- 预计 Val-Seen 完成时间：31.9 分钟（速率 19.86 tasks/min）

六、整体状态

- 当前异常情况：无
- 自动检查及修正情况：RECOVERY_LOG事件条目=1；watchdog最近心跳=2027-01-01 11:53:17；ops心跳stage=val_seen
- GitHub阶段性推送状态：{"last_stage": "Stage1_ddpg_a_dev300_c1", "last_commit": "236a1f43ec1cd0131d718572b9c077b52c12db53", "remote_verified": true, "time": "2027-01-01 10:29:21"}
- 下一阶段计划：Val-Seen完成后自动聚合、七算法对比、图表、报告与分阶段GitHub推送
- 预计全部完成时间：Val-Seen ETA：31.9 分钟（速率 19.86 tasks/min）；之后分析与推送约数十分钟

================================================================================
【K12-Joint-E-DDPG-A-Eval进度汇报】

时间：2027-01-01 12:21:49（北京时间）

一、当前阶段

- 当前北京时间：2027-01-01 12:21:49
- 当前执行阶段：Val-Seen 完整闭环测试（单进程 2498 任务）
- 总体完成进度：4021/4298（93.56%；Dev-300 1800/1800 + Val-Seen 2221/2498）

二、GPU资源

GPU0：
当前任务：K12E_DDPGA_val_seen_ep5000 [本实验]
- 利用率：90%
- 显存使用/总显存：22482/32607 MiB（剩余 10125 MiB）

GPU1：
当前任务：其他任务（非本实验）
- 利用率：91%
- 显存使用/总显存：22073/32607 MiB（剩余 10534 MiB）

GPU2：
当前任务：其他任务（非本实验）
- 利用率：90%
- 显存使用/总显存：22554/32607 MiB（剩余 10053 MiB）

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

- 选中checkpoint：Ep5000；任务进度：2221/2498（running）
- 当前速度：18.49 tasks/min
- 当前统计结果：暂定（2221/2498）：Reward 0.8000，SR 52.90%，单步时延 67.90 ms，SLE 0.4482（未完成前不是正式结果）
- 预计 Val-Seen 完成时间：15.0 分钟（速率 18.49 tasks/min）

六、整体状态

- 当前异常情况：无
- 自动检查及修正情况：RECOVERY_LOG事件条目=1；watchdog最近心跳=2027-01-01 12:18:18；ops心跳stage=val_seen
- GitHub阶段性推送状态：{"last_stage": "Stage1_ddpg_a_dev300_c1", "last_commit": "236a1f43ec1cd0131d718572b9c077b52c12db53", "remote_verified": true, "time": "2027-01-01 10:29:21"}
- 下一阶段计划：Val-Seen完成后自动聚合、七算法对比、图表、报告与分阶段GitHub推送
- 预计全部完成时间：Val-Seen ETA：15.0 分钟（速率 18.49 tasks/min）；之后分析与推送约数十分钟

================================================================================
【K12-Joint-E-DDPG-A-Eval进度汇报】

时间：2027-01-01 12:25:39（北京时间）

一、当前阶段

- 当前北京时间：2027-01-01 12:25:39
- 当前执行阶段：Val-Seen 完整闭环测试（单进程 2498 任务）
- 总体完成进度：4072/4298（94.74%；Dev-300 1800/1800 + Val-Seen 2272/2498）

二、GPU资源

GPU0：
当前任务：K12E_DDPGA_val_seen_ep5000 [本实验]
- 利用率：90%
- 显存使用/总显存：22490/32607 MiB（剩余 10117 MiB）

GPU1：
当前任务：其他任务（非本实验）
- 利用率：90%
- 显存使用/总显存：22077/32607 MiB（剩余 10530 MiB）

GPU2：
当前任务：其他任务（非本实验）
- 利用率：90%
- 显存使用/总显存：22551/32607 MiB（剩余 10056 MiB）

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

- 选中checkpoint：Ep5000；任务进度：2272/2498（running）
- 当前速度：18.33 tasks/min
- 当前统计结果：暂定（2272/2498）：Reward 0.7999，SR 52.73%，单步时延 67.85 ms，SLE 0.4468（未完成前不是正式结果）
- 预计 Val-Seen 完成时间：12.3 分钟（速率 18.33 tasks/min）

六、整体状态

- 当前异常情况：无
- 自动检查及修正情况：RECOVERY_LOG事件条目=1；watchdog最近心跳=2027-01-01 12:23:18；ops心跳stage=val_seen
- GitHub阶段性推送状态：{"last_stage": "Stage1_ddpg_a_dev300_c1", "last_commit": "236a1f43ec1cd0131d718572b9c077b52c12db53", "remote_verified": true, "time": "2027-01-01 10:29:21"}
- 下一阶段计划：Val-Seen完成后自动聚合、七算法对比、图表、报告与分阶段GitHub推送
- 预计全部完成时间：Val-Seen ETA：12.3 分钟（速率 18.33 tasks/min）；之后分析与推送约数十分钟

================================================================================
【K12-Joint-E-DDPG-A-Eval进度汇报】

时间：2027-01-01 12:51:49（北京时间）

一、当前阶段

- 当前北京时间：2027-01-01 12:51:49
- 当前执行阶段：Val-Seen 完成，正在分析聚合
- 总体完成进度：4298/4298（100.00%；Dev-300 1800/1800 + Val-Seen 2498/2498）

二、GPU资源

GPU0：
当前任务：其他任务（非本实验）
- 利用率：88%
- 显存使用/总显存：22272/32607 MiB（剩余 10335 MiB）

GPU1：
当前任务：其他任务（非本实验）
- 利用率：89%
- 显存使用/总显存：21974/32607 MiB（剩余 10633 MiB）

GPU2：
当前任务：其他任务（非本实验）
- 利用率：91%
- 显存使用/总显存：22712/32607 MiB（剩余 9895 MiB）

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

- 选中checkpoint：Ep5000；任务进度：2498/2498（completed）
- 当前速度：暂无（未运行/启动中）
- 当前统计结果：Reward 0.798542，SR 51.5612%，单步时延 67.8561 ms，累积时延 3260.7562 ms，SLE 0.436891
- 预计 Val-Seen 完成时间：已完成

六、整体状态

- 当前异常情况：ALERT Val-Seen analysis failed rc=2: {
 "ok": false,
 "algorithm": "ddpg_a",
 "error": "KeyError: 'steps_resource_outputs_vary'",
 "elapsed": 36.494136095047
}
；ALERT Val-Seen analysis failed rc=2: {
 "ok": false,
 "algorithm": "ddpg_a",
 "error": "KeyError: 'steps_resource_outputs_vary'",
 "elapsed": 36.1866569519043
}
；ALERT Val-Seen analysis failed rc=2: {
 "ok": false,
 "algorithm": "ddpg_a",
 "error": "KeyError: 'steps_resource_outputs_vary'",
 "elapsed": 34.373801469802856
}

- 自动检查及修正情况：RECOVERY_LOG事件条目=1；watchdog最近心跳=2027-01-01 12:48:19；ops心跳stage=val_analysis
- GitHub阶段性推送状态：{"last_stage": "Stage1_ddpg_a_dev300_c1", "last_commit": "236a1f43ec1cd0131d718572b9c077b52c12db53", "remote_verified": true, "time": "2027-01-01 10:29:21"}
- 下一阶段计划：Val-Seen完成后自动聚合、七算法对比、图表、报告与分阶段GitHub推送
- 预计全部完成时间：Val-Seen ETA：已完成；之后分析与推送约数十分钟

================================================================================
【K12-Joint-E-DDPG-A-Eval进度汇报】

时间：2027-01-01 12:55:44（北京时间）

一、当前阶段

- 当前北京时间：2027-01-01 12:55:44
- 当前执行阶段：Val-Seen 完成，正在分析聚合
- 总体完成进度：4298/4298（100.00%；Dev-300 1800/1800 + Val-Seen 2498/2498）

二、GPU资源

GPU0：
当前任务：其他任务（非本实验）
- 利用率：87%
- 显存使用/总显存：22272/32607 MiB（剩余 10335 MiB）

GPU1：
当前任务：其他任务（非本实验）
- 利用率：86%
- 显存使用/总显存：21963/32607 MiB（剩余 10644 MiB）

GPU2：
当前任务：其他任务（非本实验）
- 利用率：89%
- 显存使用/总显存：22651/32607 MiB（剩余 9956 MiB）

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

- 选中checkpoint：Ep5000；任务进度：2498/2498（completed）
- 当前速度：暂无（未运行/启动中）
- 当前统计结果：Reward 0.798542，SR 51.5612%，单步时延 67.8561 ms，累积时延 3260.7562 ms，SLE 0.436891
- 预计 Val-Seen 完成时间：已完成

六、整体状态

- 当前异常情况：ALERT Val-Seen analysis failed rc=2: {
 "ok": false,
 "algorithm": "ddpg_a",
 "error": "KeyError: 'steps_resource_outputs_vary'",
 "elapsed": 34.59259653091431
}
；ALERT Val-Seen analysis failed rc=2: {
 "ok": false,
 "algorithm": "ddpg_a",
 "error": "KeyError: 'steps_resource_outputs_vary'",
 "elapsed": 38.020559787750244
}
；ALERT Val-Seen analysis failed rc=2: {
 "ok": false,
 "algorithm": "ddpg_a",
 "error": "KeyError: 'steps_resource_outputs_vary'",
 "elapsed": 36.76739978790283
}

- 自动检查及修正情况：RECOVERY_LOG事件条目=1；watchdog最近心跳=2027-01-01 12:53:19；ops心跳stage=val_analysis
- GitHub阶段性推送状态：{"last_stage": "Stage1_ddpg_a_dev300_c1", "last_commit": "236a1f43ec1cd0131d718572b9c077b52c12db53", "remote_verified": true, "time": "2027-01-01 10:29:21"}
- 下一阶段计划：Val-Seen完成后自动聚合、七算法对比、图表、报告与分阶段GitHub推送
- 预计全部完成时间：Val-Seen ETA：已完成；之后分析与推送约数十分钟

================================================================================
【K12-Joint-E-DDPG-A-Eval进度汇报】

时间：2027-01-01 12:56:05（北京时间）

一、当前阶段

- 当前北京时间：2027-01-01 12:56:05
- 当前执行阶段：Val-Seen 完成，正在分析聚合
- 总体完成进度：4298/4298（100.00%；Dev-300 1800/1800 + Val-Seen 2498/2498）

二、GPU资源

GPU0：
当前任务：其他任务（非本实验）
- 利用率：89%
- 显存使用/总显存：22275/32607 MiB（剩余 10332 MiB）

GPU1：
当前任务：其他任务（非本实验）
- 利用率：91%
- 显存使用/总显存：21895/32607 MiB（剩余 10712 MiB）

GPU2：
当前任务：其他任务（非本实验）
- 利用率：86%
- 显存使用/总显存：22721/32607 MiB（剩余 9886 MiB）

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

- 选中checkpoint：Ep5000；任务进度：2498/2498（completed）
- 当前速度：暂无（未运行/启动中）
- 当前统计结果：Reward 0.798542，SR 51.5612%，单步时延 67.8561 ms，累积时延 3260.7562 ms，SLE 0.436891
- 预计 Val-Seen 完成时间：已完成

六、整体状态

- 当前异常情况：ALERT Val-Seen analysis failed rc=2: {
 "ok": false,
 "algorithm": "ddpg_a",
 "error": "KeyError: 'steps_resource_outputs_vary'",
 "elapsed": 34.59259653091431
}
；ALERT Val-Seen analysis failed rc=2: {
 "ok": false,
 "algorithm": "ddpg_a",
 "error": "KeyError: 'steps_resource_outputs_vary'",
 "elapsed": 38.020559787750244
}
；ALERT Val-Seen analysis failed rc=2: {
 "ok": false,
 "algorithm": "ddpg_a",
 "error": "KeyError: 'steps_resource_outputs_vary'",
 "elapsed": 36.76739978790283
}

- 自动检查及修正情况：RECOVERY_LOG事件条目=2；watchdog最近心跳=2027-01-01 12:53:19；ops心跳stage=val_analysis
- GitHub阶段性推送状态：{"last_stage": "Stage1_ddpg_a_dev300_c1", "last_commit": "236a1f43ec1cd0131d718572b9c077b52c12db53", "remote_verified": true, "time": "2027-01-01 10:29:21"}
- 下一阶段计划：Val-Seen完成后自动聚合、七算法对比、图表、报告与分阶段GitHub推送
- 预计全部完成时间：Val-Seen ETA：已完成；之后分析与推送约数十分钟

================================================================================
