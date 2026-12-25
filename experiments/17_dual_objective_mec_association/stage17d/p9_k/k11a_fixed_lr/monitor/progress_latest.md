# 【K11-A-FixedLR 实验进展】

北京时间：2026-12-25 18:33:16
累计运行时间：3.03 h（182.0 min）
范围：仅训练与分析；不执行 Dev-300 C1、Val-Seen/Val-Unseen/Test 闭环测试。

**K11-A-FixedLR-DDPG**
- 当前状态：running（pid=64784，GPU=0）
- 当前 Episode：4256 / 5000（85.12%）
- 当前 Reward M100：0.64230；SR M100：42.00%；成功任务平均单步时延 M100：138.825 ms
- 实际 Actor/Critic 学习率：0.0001 / 0.0001（近100条异常Episode数=0）
- epsilon：0.0500
- 训练速度：23.25 Episode/min
- 预计剩余时间：0.53 h（约 19:05）
- 预计完成时间：0.53 h（约 19:05）

**K11-A-FixedLR-TD3**
- 当前状态：running（pid=86459，GPU=0）
- 当前 Episode：4794 / 5000（95.88%）
- 当前 Reward M100：0.67493；SR M100：42.00%；成功任务平均单步时延 M100：119.088 ms
- 实际 Actor/Critic 学习率：0.0001 / 0.0001（近100条异常Episode数=0）
- epsilon：0.0500
- 训练速度：27.90 Episode/min
- 预计剩余时间：0.12 h（约 18:40）
- 预计完成时间：0.12 h（约 18:40）

**K11-A-FixedLR-SAC**
- 当前状态：running（pid=93155，GPU=2）
- 当前 Episode：4259 / 5000（85.18%）
- 当前 Reward M100：0.69540；SR M100：45.00%；成功任务平均单步时延 M100：110.522 ms
- 实际 Actor/Critic 学习率：0.0001 / 0.0001；Alpha LR：0.0003（近100条异常Episode数=0）
- 当前温度系数 alpha：0.001000；entropy=0.6906；target_entropy=1.1496；target_entropy_coef=0.5
- 训练速度：25.23 Episode/min
- 预计剩余时间：0.49 h（约 19:02）
- 预计完成时间：0.49 h（约 19:02）

**GPU 使用情况**
- GPU0 NVIDIA GeForce RTX 5090：util=64% mem=17012/32607 MiB free=15100 MiB；本次实验=16426 MiB PID=[64784, 86459]；已有PPO=0 MiB PID=[]；其他用户=557 MiB；具备启动等待任务资源(>= 10000MiB)=True
- GPU1 NVIDIA GeForce RTX 5090：util=62% mem=9894/32607 MiB free=22218 MiB；本次实验=0 MiB PID=[]；已有PPO=0 MiB PID=[]；其他用户=9878 MiB；具备启动等待任务资源(>= 10000MiB)=True
- GPU2 NVIDIA GeForce RTX 5090：util=100% mem=18663/32607 MiB free=13448 MiB；本次实验=8216 MiB PID=[93155]；已有PPO=0 MiB PID=[]；其他用户=10264 MiB；具备启动等待任务资源(>= 10000MiB)=True

**实验调度情况**
- 正在训练：['ddpg', 'td3', 'sac']
- 等待资源：无
- 已完成：无
- 异常：无
- 自动恢复：见 ops/watchdog 日志及 RECOVERY_LOG.md；未干预 PPO 或其他用户进程。

**预计全部完成时间**
- 已运行任务按实际速度动态估计；尚未启动任务按现有平均速度估算，等待 GPU 释放存在不确定性。
- 各算法：ddpg: 0.53 h（约 19:05）；td3: 0.12 h（约 18:40）；sac: 0.49 h（约 19:02）
- 当前观测平均速度 25.46 Episode/min；等待中算法数=0，若资源释放后将并行推进。

注：以上均为真实进程/日志/GPU 扫描值；未启动任务不编造训练速度与 ETA。
