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
