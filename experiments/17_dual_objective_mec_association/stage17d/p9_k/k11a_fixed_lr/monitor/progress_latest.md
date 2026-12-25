# 【K11-A-FixedLR 实验进展】

北京时间：2026-12-25 18:55:08
累计运行时间：3.40 h（203.9 min）
范围：仅训练与分析；不执行 Dev-300 C1、Val-Seen/Val-Unseen/Test 闭环测试。

**K11-A-FixedLR-DDPG**
- 当前状态：running（pid=64784，GPU=0）
- 当前 Episode：4913 / 5000（98.26%）
- 当前 Reward M100：0.67953；SR M100：50.00%；成功任务平均单步时延 M100：120.883 ms
- 实际 Actor/Critic 学习率：0.0001 / 0.0001（近100条异常Episode数=0）
- epsilon：0.0500
- 训练速度：23.97 Episode/min
- 预计剩余时间：0.06 h（约 18:58）
- 预计完成时间：0.06 h（约 18:58）

**K11-A-FixedLR-TD3**
- 当前状态：done（pid=None，GPU=0）
- 当前 Episode：5000 / 5000（100.00%）
- 当前 Reward M100：0.67229；SR M100：31.00%；成功任务平均单步时延 M100：115.013 ms
- 实际 Actor/Critic 学习率：0.0001 / 0.0001（近100条异常Episode数=0）
- epsilon：0.0500
- 训练速度：28.22 Episode/min
- 预计剩余时间：已完成
- 预计完成时间：已完成

**K11-A-FixedLR-SAC**
- 当前状态：running（pid=93155，GPU=2）
- 当前 Episode：4742 / 5000（94.84%）
- 当前 Reward M100：0.68636；SR M100：43.00%；成功任务平均单步时延 M100：108.776 ms
- 实际 Actor/Critic 学习率：0.0001 / 0.0001；Alpha LR：0.0003（近100条异常Episode数=0）
- 当前温度系数 alpha：0.001000；entropy=0.7047；target_entropy=1.1496；target_entropy_coef=0.5
- 训练速度：24.87 Episode/min
- 预计剩余时间：0.17 h（约 19:05）
- 预计完成时间：0.17 h（约 19:05）

**GPU 使用情况**
- GPU0 NVIDIA GeForce RTX 5090：util=26% mem=8793/32607 MiB free=23319 MiB；本次实验=8212 MiB PID=[64784]；已有PPO=0 MiB PID=[]；其他用户=557 MiB；具备启动等待任务资源(>= 10000MiB)=True
- GPU1 NVIDIA GeForce RTX 5090：util=32% mem=9894/32607 MiB free=22218 MiB；本次实验=0 MiB PID=[]；已有PPO=0 MiB PID=[]；其他用户=9878 MiB；具备启动等待任务资源(>= 10000MiB)=True
- GPU2 NVIDIA GeForce RTX 5090：util=68% mem=18663/32607 MiB free=13448 MiB；本次实验=8216 MiB PID=[93155]；已有PPO=0 MiB PID=[]；其他用户=10264 MiB；具备启动等待任务资源(>= 10000MiB)=True

**实验调度情况**
- 正在训练：['ddpg', 'sac']
- 等待资源：无
- 已完成：['td3']
- 异常：无
- 自动恢复：见 ops/watchdog 日志及 RECOVERY_LOG.md；未干预 PPO 或其他用户进程。

**预计全部完成时间**
- 已运行任务按实际速度动态估计；尚未启动任务按现有平均速度估算，等待 GPU 释放存在不确定性。
- 各算法：ddpg: 0.06 h（约 18:58）；sac: 0.17 h（约 19:05）
- 当前观测平均速度 25.69 Episode/min；等待中算法数=0，若资源释放后将并行推进。

注：以上均为真实进程/日志/GPU 扫描值；未启动任务不编造训练速度与 ETA。
