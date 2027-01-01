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
