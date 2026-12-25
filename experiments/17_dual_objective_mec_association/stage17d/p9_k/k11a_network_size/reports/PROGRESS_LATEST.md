# 【K11-A-NetSize 实验进展】

北京时间：2026-12-25 20:33:13
累计运行时间：0.01 h（0.3 min）

## 一、128-128网络

**K11-A-NetSize-128-128-DDQN**
- 当前状态：waiting_gpu
- 当前 Episode / 4000：0 / 4000
- 完成百分比：0.00%
- Reward M100：N/A
- SR M100：N/A%
- 成功任务平均单步时延 M100：N/A ms
- 当前学习率：N/A；epsilon：N/A
- 训练速度：尚未启动；按原始 K11-A 同算法历史估算 2.0000 s/ep
- 预计剩余时间：排队中/N/A
- 预计完成时间：待调度后按实测速度更新

**K11-A-NetSize-128-128-DDPG**
- 当前状态：waiting_gpu
- 当前 Episode / 4000：0 / 4000
- 完成百分比：0.00%
- Reward M100：N/A
- SR M100：N/A%
- 成功任务平均单步时延 M100：N/A ms
- 当前学习率：N/A；epsilon：N/A
- 训练速度：尚未启动；按原始 K11-A 同算法历史估算 2.0000 s/ep
- 预计剩余时间：排队中/N/A
- 预计完成时间：待调度后按实测速度更新

**K11-A-NetSize-128-128-TD3**
- 当前状态：running
- 当前 Episode / 4000：0 / 4000
- 完成百分比：0.00%
- Reward M100：N/A
- SR M100：N/A%
- 成功任务平均单步时延 M100：N/A ms
- 当前学习率：N/A；epsilon：N/A
- 训练速度：N/A ep/min（实测）
- 预计剩余时间：N/A（数据不足）
- 预计完成时间：N/A

**K11-A-NetSize-128-128-SAC**
- 当前状态：waiting_gpu
- 当前 Episode / 4000：0 / 4000
- 完成百分比：0.00%
- Reward M100：N/A
- SR M100：N/A%
- 成功任务平均单步时延 M100：N/A ms
- 当前学习率：N/A
- 实时温度系数 alpha：N/A
- 训练速度：尚未启动；按原始 K11-A 同算法历史估算 2.0000 s/ep
- 预计剩余时间：排队中/N/A
- 预计完成时间：待调度后按实测速度更新

## 二、256-128网络

**K11-A-NetSize-256-128-DDQN**
- 当前状态：waiting_gpu
- 当前 Episode / 4000：0 / 4000
- 完成百分比：0.00%
- Reward M100：N/A
- SR M100：N/A%
- 成功任务平均单步时延 M100：N/A ms
- 当前学习率：N/A；epsilon：N/A
- 训练速度：尚未启动；按原始 K11-A 同算法历史估算 2.0000 s/ep
- 预计剩余时间：排队中/N/A
- 预计完成时间：待调度后按实测速度更新

**K11-A-NetSize-256-128-DDPG**
- 当前状态：waiting_gpu
- 当前 Episode / 4000：0 / 4000
- 完成百分比：0.00%
- Reward M100：N/A
- SR M100：N/A%
- 成功任务平均单步时延 M100：N/A ms
- 当前学习率：N/A；epsilon：N/A
- 训练速度：尚未启动；按原始 K11-A 同算法历史估算 2.0000 s/ep
- 预计剩余时间：排队中/N/A
- 预计完成时间：待调度后按实测速度更新

**K11-A-NetSize-256-128-TD3**
- 当前状态：waiting_gpu
- 当前 Episode / 4000：0 / 4000
- 完成百分比：0.00%
- Reward M100：N/A
- SR M100：N/A%
- 成功任务平均单步时延 M100：N/A ms
- 当前学习率：N/A；epsilon：N/A
- 训练速度：尚未启动；按原始 K11-A 同算法历史估算 2.0000 s/ep
- 预计剩余时间：排队中/N/A
- 预计完成时间：待调度后按实测速度更新

**K11-A-NetSize-256-128-SAC**
- 当前状态：waiting_gpu
- 当前 Episode / 4000：0 / 4000
- 完成百分比：0.00%
- Reward M100：N/A
- SR M100：N/A%
- 成功任务平均单步时延 M100：N/A ms
- 当前学习率：N/A
- 实时温度系数 alpha：N/A
- 训练速度：尚未启动；按原始 K11-A 同算法历史估算 2.0000 s/ep
- 预计剩余时间：排队中/N/A
- 预计完成时间：待调度后按实测速度更新

## 三、GPU 使用情况

- GPU0 NVIDIA GeForce RTX 5090：util=80%；显存 31179/32607 MiB（free 933 MiB）；本次任务：无；PPO 闭环占用：PID 595485 python；其他用户：22951 MiB；是否允许继续调度（单次资源条件）：否
- GPU1 NVIDIA GeForce RTX 5090：util=99%；显存 25711/32607 MiB（free 6401 MiB）；本次任务：K11-A-NetSize-128-128-TD3(PID 681424)；PPO 闭环占用：PID 595489 python；其他用户：9718 MiB；是否允许继续调度（单次资源条件）：否
- GPU2 NVIDIA GeForce RTX 5090：util=58%；显存 18579/32607 MiB（free 13533 MiB）；本次任务：无；PPO 闭环占用：PID 595491 python；其他用户：10264 MiB；是否允许继续调度（单次资源条件）：是
- PPO 闭环评测状态：active=True，运行中评测进程数=3，pipeline={"A": "dev300_running", "B": "dev300_running", "C": "dev300_running"}，是否等待GPU=False
- 优先级说明：PPO 闭环评测优先；本次仅在有可用安全显存且保留 PPO 后续 Val-Seen 调度余量时启动/接续训练；不终止/不干扰任何 PPO 或其他用户进程。

## 四、调度队列

- 当前训练中的任务：N3
- 等待资源的任务：N1, N2, N4, N5, N6, N7, N8
- 已完成的任务：无
- 异常恢复的任务：无
- 下一组准备启动的任务：N4, N1, N2

## 五、整体进度

- 已完成正式 Episode：0 / 32000（0.00%）
- 已完成算法数量：0 / 8
- 当前总体完成百分比（按 Episode）：0.00%
- 预计全部训练完成时间：N/A（按当前实测速度+排队历史同算法估算，动态更新）
- 预计绘图、分析及 GitHub 推送完成时间：N/A（训练完成后约 0.4–0.6 h；动态更新）
- 是否影响现有 PPO 闭环测试：当前 PPO 评测进程存活且未被修改；无等待GPU阻塞；持续监控
- 最新 GitHub 推送进度：last=None commit=None remote_verified=None stages=[]

注：已完成任务 M100 为最后 100 条真实学习 Episode 窗口（未额外平滑）；运行中训练速度/ETA 由实际已完成 Episode 与启动时间动态计算；尚未启动任务按原始 K11-A 同算法历史速度估算并明确标注为估算；不简单累加所有任务时间，整体 ETA 考虑当前并发槽位。
