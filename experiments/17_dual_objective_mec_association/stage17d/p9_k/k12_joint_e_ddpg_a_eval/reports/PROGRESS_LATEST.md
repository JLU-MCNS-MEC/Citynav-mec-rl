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
