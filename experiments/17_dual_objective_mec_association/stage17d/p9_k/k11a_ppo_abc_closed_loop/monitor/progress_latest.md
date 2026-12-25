# 【K11-A-PPO-ABC-ClosedLoop 进展】

北京时间：2026-12-25 23:54:01
累计运行时间：4.03 h（241.6 min）

**一、K11-A-PPO-A**
- 当前执行阶段：done
- Dev-300 已完成 checkpoint：11 / 11；当前无运行中 checkpoint
- 已完成候选最佳平均奖励：0.689196；最佳 Episode：6000
- C1 是否正式完成：True；选中 Episode=6000，Dev-300 avg reward=0.689196，SR=50.67%
- Val-Seen 完成任务数：2498 / 2498；done=True；audit_pass=True
- 当前阶段预计剩余时间：N/A
- 预计完成时间：N/A

**二、K11-A-PPO-B**
- 当前执行阶段：val_seen_running
- Dev-300 已完成 checkpoint：11 / 11；当前无运行中 checkpoint
- 已完成候选最佳平均奖励：0.732240；最佳 Episode：1000
- C1 是否正式完成：True；选中 Episode=1000，Dev-300 avg reward=0.732240，SR=47.67%
- Val-Seen 完成任务数：2335 / 2498；done=False；audit_pass=None
- 当前阶段预计剩余时间：N/A
- 预计完成时间：N/A

**三、K11-A-PPO-C**
- 当前执行阶段：done
- Dev-300 已完成 checkpoint：11 / 11；当前无运行中 checkpoint
- 已完成候选最佳平均奖励：0.664375；最佳 Episode：6000
- C1 是否正式完成：True；选中 Episode=6000，Dev-300 avg reward=0.664375，SR=49.33%
- Val-Seen 完成任务数：2498 / 2498；done=True；audit_pass=True
- 当前阶段预计剩余时间：N/A
- 预计完成时间：N/A

**四、Val-Seen 阶段性指标**（凡未最终完成均标注临时）
- K11-A-PPO-A [最终]：n=2498；Average Reward=0.692311；SR=48.80%；成功平均单步时延=113.476 ms；成功平均累积时延=5312.57 ms；SLE=0.363396
- K11-A-PPO-B [临时统计（分母=2335）]：n=2335；Average Reward=0.733278；SR=48.27%；成功平均单步时延=96.385 ms；成功平均累积时延=4232.27 ms；SLE=0.377983
- K11-A-PPO-C [最终]：n=2498；Average Reward=0.666692；SR=48.72%；成功平均单步时延=124.156 ms；成功平均累积时延=5862.59 ms；SLE=0.351093

**五、GPU 使用情况**
- GPU0 NVIDIA GeForce RTX 5090：util=90%；mem=29579/32607 MiB；free=2533 MiB；本次实验=0 MiB PID=[]；其他用户=29461 MiB；可启动等待任务资源=False
- GPU1 NVIDIA GeForce RTX 5090：util=96%；mem=30140/32607 MiB；free=1971 MiB；本次实验=8116 MiB PID=[858441]；其他用户=21920 MiB；可启动等待任务资源=False
- GPU2 NVIDIA GeForce RTX 5090：util=69%；mem=19450/32607 MiB；free=12662 MiB；本次实验=0 MiB PID=[]；其他用户=19140 MiB；可启动等待任务资源=True
- K11-A-PPO-A 当前处理速度：N/A
- K11-A-PPO-B 当前处理速度：Val-Seen 运行中（详见 state/日志）
- K11-A-PPO-C 当前处理速度：N/A
- 资源竞争/等待任务：无等待任务（三算法均并行执行）

**六、总体进度**
- Dev-300 完成任务数：9900 / 9900（估算含当前候选已完成任务）
- Val-Seen 完成任务数：7331 / 7494
- 完整实验预计完成时间：按各 GPU 流水线实际速度动态估计（下方）；尚未完成，收尾含分析/绘图/报告/推送约 0.3–0.5 h。
- 异常：无正式训练/评测失败阻塞
- 自动恢复：见 ops/watchdog/RECOVERY_LOG.md；未触碰其他实验或其他用户进程。
- 最新 GitHub 推送：3C / d1782007ec68c94c459c9e6132fb5caa6009f6ad / remote_verified=True

**各 GPU 流水线 ETA**：
- K11-A-PPO-A：全部完成
- K11-A-PPO-B：Dev-300/C1 已完成; Val-Seen 运行中/排空
- K11-A-PPO-C：全部完成

注：以上均为真实进程/日志/GPU 扫描与当前已完成任务临时统计；未完成任务不冒充分母2498的最终结果。
