# 【K11-A-FixedLR 实验进展】

北京时间：2026-12-25 15:31:49
累计运行时间：0.01 h（0.6 min）
范围：仅训练与分析；不执行 Dev-300 C1、Val-Seen/Val-Unseen/Test 闭环测试。

**K11-A-FixedLR-DDPG**
- 当前状态：running（pid=64784，GPU=0）
- 当前 Episode：37 / 5000（0.74%）
- 当前 Reward M100：0.53599；SR M100：40.54%；成功任务平均单步时延 M100：184.054 ms
- 实际 Actor/Critic 学习率：0.0001 / 0.0001（近100条异常Episode数=0）
- epsilon：0.9914
- 训练速度：22.64 Episode/min
- 预计剩余时间：3.65 h（约 19:11）
- 预计完成时间：3.65 h（约 19:11）

**K11-A-FixedLR-TD3**
- 当前状态：waiting_gpu（pid=None，GPU=None）
- 当前 Episode：0 / 5000（0.00%）
- 当前 Reward M100：N/A；SR M100：N/A；成功任务平均单步时延 M100：N/A ms
- 实际 Actor/Critic 学习率：None / None（近100条异常Episode数=0）
- epsilon：N/A
- 训练速度：N/A（尚未开始/尚未产生日志）
- 预计剩余时间：N/A（等待资源/尚无速度）
- 预计完成时间：N/A（排队等待资源）

**K11-A-FixedLR-SAC**
- 当前状态：waiting_gpu（pid=None，GPU=None）
- 当前 Episode：0 / 5000（0.00%）
- 当前 Reward M100：N/A；SR M100：N/A；成功任务平均单步时延 M100：N/A ms
- 实际 Actor/Critic 学习率：None / None；Alpha LR：None（近100条异常Episode数=0）
- 当前温度系数 alpha：N/A；entropy=N/A；target_entropy=N/A；target_entropy_coef=0.5
- 训练速度：N/A（尚未开始/尚未产生日志）
- 预计剩余时间：N/A（等待资源/尚无速度）
- 预计完成时间：N/A（排队等待资源）

**GPU 使用情况**
- GPU0 NVIDIA GeForce RTX 5090：util=24% mem=28476/32607 MiB free=3636 MiB；本次实验=8212 MiB PID=[64784]；已有PPO=0 MiB PID=[]；其他用户=20235 MiB；具备启动等待任务资源(>= 10000MiB)=False
- GPU1 NVIDIA GeForce RTX 5090：util=95% mem=30208/32607 MiB free=1904 MiB；本次实验=0 MiB PID=[]；已有PPO=16300 MiB PID=[3867046, 4023451]；其他用户=14095 MiB；具备启动等待任务资源(>= 10000MiB)=False
- GPU2 NVIDIA GeForce RTX 5090：util=47% mem=24876/32607 MiB free=7236 MiB；本次实验=0 MiB PID=[]；已有PPO=8148 MiB PID=[3867048]；其他用户=16034 MiB；具备启动等待任务资源(>= 10000MiB)=False

**实验调度情况**
- 正在训练：['ddpg']
- 等待资源：['td3', 'sac']
- 已完成：无
- 异常：无
- 自动恢复：见 ops/watchdog 日志及 RECOVERY_LOG.md；未干预 PPO 或其他用户进程。

**预计全部完成时间**
- 已运行任务按实际速度动态估计；尚未启动任务按现有平均速度估算，等待 GPU 释放存在不确定性。
- 各算法：ddpg: 3.65 h（约 19:11）；td3: 待启动/等待资源（尚无可靠ETA）；sac: 待启动/等待资源（尚无可靠ETA）
- 当前观测平均速度 22.64 Episode/min；等待中算法数=2，若资源释放后将并行推进。

注：以上均为真实进程/日志/GPU 扫描值；未启动任务不编造训练速度与 ETA。
