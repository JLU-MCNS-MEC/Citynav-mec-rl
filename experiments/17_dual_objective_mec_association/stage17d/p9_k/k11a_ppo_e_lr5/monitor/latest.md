【K11-A-PPO-E-LR5 实验进展】
北京时间：2026-12-27 21:01:15；累计运行时间：0小时8分26秒；触发：initial_launch

一、三组训练进度
PPO-E（K11-A-PPO-E）：
- 状态：waiting_gpu（等待安全GPU显存；原因：insufficient safe GPU memory for smoke）
- 实际学习率：None（linear_decay_3e-4_to_1e-4_over_4000_then_1e-4）；实际结构：[256,256]；实际Batch沿用PPO mini-batch=128（无batch变量修改）
- Reward M100：None; M200：None（窗口样本数 0/0）
- SR M100：None%；成功单步时延M100：None ms
- 当前训练速度：None ep/min（近期均值 None s/ep）
- PPO-E 掩码触发：最近episode触发率 None（仅可行步）/ None（全部步）；近100ep均值 None；同专家最低时延命中率 None；非最低比例 None；平均遗憾 None ms；可行动作均值 None→None
- 预计完成时间：等待资源/待实测
PPO-LR5-Decay（K11-A-PPO-LR5-Decay）：
- 状态：waiting_gpu（等待安全GPU显存；原因：insufficient safe GPU memory for smoke）
- 实际学习率：None（linear_decay_5e-4_to_1e-4_over_4000_then_1e-4）；实际结构：[256,256]；实际Batch沿用PPO mini-batch=128（无batch变量修改）
- Reward M100：None; M200：None（窗口样本数 0/0）
- SR M100：None%；成功单步时延M100：None ms
- 当前训练速度：None ep/min（近期均值 None s/ep）
- 预计完成时间：等待资源/待实测
PPO-LR5-Fixed（K11-A-PPO-LR5-Fixed）：
- 状态：waiting_gpu（等待安全GPU显存；原因：insufficient safe GPU memory for smoke）
- 实际学习率：None（fixed_5e-4）；实际结构：[256,256]；实际Batch沿用PPO mini-batch=128（无batch变量修改）
- Reward M100：None; M200：None（窗口样本数 0/0）
- SR M100：None%；成功单步时延M100：None ms
- 当前训练速度：None ep/min（近期均值 None s/ep）
- 预计完成时间：等待资源/待实测

二、GPU资源
快照时间：2026-12-27 21:01:15
GPU0：利用率 91.0%；显存 24413.0/32607.0 MiB（free 7699.0 MiB）；本实验：无本实验任务；其他进程3个(显存24388MiB)
GPU1：利用率 65.0%；显存 16283.0/32607.0 MiB（free 15829.0 MiB）；本实验：无本实验任务；其他进程2个(显存16268MiB)
GPU2：利用率 87.0%；显存 25414.0/32607.0 MiB（free 6698.0 MiB）；本实验：无本实验任务；其他进程4个(显存25221MiB)

三、此前实验资源占用及运行状态（只读观察，不受本次影响）
- K11-A-Baseline-Final：{"status": "dev300_running", "counts": {"queued": 27, "running": 4, "done": 13, "failed": 0}, "dev300_done": 13, "dev300_total": 44, "val_seen_done": 0, "val_seen_total": 4, "last_ops_log_time": null}
- K11-A-DDQN-DDPG-B64-LR5e5：{"DDQN-B64-LR5e5": {"rows": 1399, "done": false}, "DDPG-B64-LR5e5": {"rows": 1346, "done": false}}

四、本次准备状态/阶段/下一阶段计划
- 三组实验设计/代码/单元测试已完成（11/11 pass）；配置一致性审计通过；PPO-E 10维动作空间不变；PPO-E 已按要求始终执行闭环，两组LR5在训练完成后按预设条件自动判定是否进入C1/Val-Seen。
- 已启动：无（当前GPU安全余量不足，调度器每~45s检查并自动启动）；等待资源：['PPO-E', 'PPO-LR5-Decay', 'PPO-LR5-Fixed']
- 已完成阶段：[]；GitHub最后推送：None commit=None remote_verified=None
- 下一阶段：获得足够安全GPU显存后按优先级 PPO-E → PPO-LR5-Decay → PPO-LR5-Fixed 先做短程smoke（临时状态清除）再正式训练；训练完成→LR5决策/Dev-300 C1→Val-Seen闭环→统计绘图报告→GitHub推送→关闭本实验自身服务。

五、闭环/评估进度
- Dev-300 C1：{'queued': 0, 'running': 0, 'done': 0, 'failed': 0, 'blocked_error': 0, 'checkpoint_missing': 0}；Val-Seen：{'queued': 0, 'running': 0, 'done': 0, 'failed': 0, 'blocked_error': 0}
- 暂无已完成评估任务（训练阶段）

六、整体预计完成时间
- 三组训练预计全部完成：部分组尚未获得GPU资源；按历史两层PPO约3.5–5.0小时/组（6000 ep，共享GPU时更慢），需首组启动后按实测速度更新
- 绘图及结果统计预计完成：训练完成/Val-Seen结束后约20–40分钟（按实测更新）
- Val-Seen 闭环预计完成：待C1/Val-Seen启动后按实测速度更新（不虚构）
- GitHub 最终推送预计完成：最终统计完成后约5–15分钟（远程校验通过后）
- ETA 均按真实吞吐量与历史实测动态估算，不虚构；资源等待期间为区间估计。

七、异常情况
- 无异常（训练/评估/调度/汇报心跳正常；未触碰其他用户与既有实验）
