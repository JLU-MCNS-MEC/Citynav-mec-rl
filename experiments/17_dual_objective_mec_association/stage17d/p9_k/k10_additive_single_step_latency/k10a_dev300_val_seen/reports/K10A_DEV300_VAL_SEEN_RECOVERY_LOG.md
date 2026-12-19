# K10-A Dev-300 / Val-Seen 异常与恢复日志

- 2026-12-19 16:25（北京时间）：完成45个K10-A候选checkpoint完整性校验（45/45存在且元数据有效，K10-A、alpha=0.1/beta=0.9/lambda_hist=0/d_ref=400ms/gamma=1、159维状态、predictor SHA一致）；Dev-300 300条唯一任务（SHA256 a1477d25...）与Val-Seen 2498条唯一任务（manifest SHA256 2da37816...）核查完成，Dev-300与Val-Seen任务ID重合0、与DRL train1000重合0；记录历史既有Val-Seen与train1000 ID重合113条、Dev-300与Val-Unseen重合14条（历史审计既有，不修改划分）。奖励一致性测试15/15 PASS；短时smoke（5种DRL与3种固定策略）全部审计通过，固定策略首任务轨迹与历史K7-D-SR逐字段完全一致（Min-Latency/Weighted05-SR失败d_sum_ms=1118.8511661214397ms、T=12；Max-Quality-SR成功d_sum_ms=3398.288249072786ms、T=15）。三固定策略历史复用审计全部通过并以K10-A原始奖励完成离线重算。单worker显存实测峰值约13532 MiB，三卡当前空闲约20-26GB，采用每卡1个 worker 的安全动态调度（仅在空闲满足阈值时允许第二进程，禁止抢占其他用户GPU）。
- 2026-12-19 16:40:24：评测任务 dev300:dqn:ep1500 进程退出未完成（rc=None，第 2 次尝试，CUDA OOM=False，原因：rows 34 != 300）；保留 journal 并从最后完整任务边界自动恢复，不跳过任务、不改奖励与任务数量。
- 2026-12-19 16:40:24：评测任务 dev300:dqn:ep2000 进程退出未完成（rc=None，第 2 次尝试，CUDA OOM=False，原因：rows 28 != 300）；保留 journal 并从最后完整任务边界自动恢复，不跳过任务、不改奖励与任务数量。
- 2026-12-19 16:40:24：评测任务 dev300:dqn:ep2500 进程退出未完成（rc=None，第 2 次尝试，CUDA OOM=False，原因：rows 35 != 300）；保留 journal 并从最后完整任务边界自动恢复，不跳过任务、不改奖励与任务数量。
- 2026-12-19 16:40:38：初始动态调度在 GPU1 空闲 32GB 时自动并行启动 DQN ep1500/ep2500，并在 GPU2 启动 DQN ep2000，偏离指令要求的最初 GPU0=DQN、GPU1=PPO、GPU2=DDPG 优先启动顺序。已修正调度优先级并仅对本实验自身 3 个多余 DQN 评测进程发送 TERM 停在本任务最后已 fsync 的完整任务边界（journal/state 完好，后续自动从断点续评，不丢数据、不改奖励）；保留 GPU0 DQN ep1000，GPU1/GPU2 释放后立即优先启动 PPO ep1000 与 DDPG ep1000，之后按队列续完其余候选。
- 2026-12-19 18:27:06：DQN 9/9 候选 checkpoint 完成并通过审计，按唯一标准 Dev-300 K10-A 平均奖励最大值锁定 Episode 4000（平均奖励 0.700594661745，SHA256 87a4c8379b186a419101b54ca93a87b612eb27ee7dd38a4bf8934dc56c2f1ad9），并自动加入 Val-Seen 队列。
- 2026-12-19 18:28:31：SAC 9/9 候选 checkpoint 完成并通过审计，按唯一标准 Dev-300 K10-A 平均奖励最大值锁定 Episode 5000（平均奖励 0.711985816579，SHA256 36acde0c5d5c47bc16210ef99f7957ef94da1911cf60025e857545241bc9d94f），并自动加入 Val-Seen 队列。
- 2026-12-19 18:30:14：DDPG 9/9 候选 checkpoint 完成并通过审计，按唯一标准 Dev-300 K10-A 平均奖励最大值锁定 Episode 1500（平均奖励 0.703897334355，SHA256 1e9bc9a3b8ffc5af9fd660d3b069223d305383645e807fcb633a8fa82d7794ef），并自动加入 Val-Seen 队列。
- 2026-12-19 18:31:13：PPO 9/9 候选 checkpoint 完成并通过审计，按唯一标准 Dev-300 K10-A 平均奖励最大值锁定 Episode 5000（平均奖励 0.661975312868，SHA256 81d40075ec7e71bf5bd02ca1ce5abc822cd7337096b384d129c65e46bc8e2ae0），并自动加入 Val-Seen 队列。
- 2026-12-19 18:34:17：TD3 9/9 候选 checkpoint 完成并通过审计，按唯一标准 Dev-300 K10-A 平均奖励最大值锁定 Episode 3000（平均奖励 0.685837259441，SHA256 b03f0f87e2bb645ea8d747f9da517f5ef24ffb664e07ce69e43504ea84eba0c7），并自动加入 Val-Seen 队列。
- 2026-12-19 20:15:06：用户追加授权：对 Dev-300 选中 Episode 不是 5000 的算法（DQN 选中 ep4000、DDPG 选中 ep1500、TD3 选中 ep3000）补充 Episode 5000 checkpoint 的 Val-Seen 完整连续非分片闭环对照评测（各 2498 条，共 7494 条，独立输出至 val_seen_ep5000/，不覆盖/不替换正式 Dev-300 选中 checkpoint 结果；SAC/PPO 已选中 ep5000 无需重复）。调度器已加入三个补充 job 并全部启动（GPU0 DQN ep5000、GPU1 DDPG ep5000 与正在运行的 PPO 正式评测并行、GPU2 TD3 ep5000 与正在运行的 TD3 正式评测并行）。期间修正调度器启动时对既有 Val-Seen job 的规格重建顺序问题，仅重启调度器自身，未中断任何运行中评测进程；补充评测完成前最终阶段不会触发。
- 2026-12-19 21:42:01：finalize.py 返回 rc=1，最终标记存在=False；保留全部数据并等待下一次自动修复/重试。
- 2026-12-19 21:42:38：finalize.py 返回 rc=1，最终标记存在=False；保留全部数据并等待下一次自动修复/重试。
- 2026-12-19 21:43:15：finalize.py 返回 rc=1，最终标记存在=False；保留全部数据并等待下一次自动修复/重试。
- 2026-12-19 21:44:20：finalize.py 返回 rc=1，最终标记存在=False；保留全部数据并等待下一次自动修复/重试。
- 2026-12-19 21:45:22：finalize.py 返回 rc=1，最终标记存在=False；保留全部数据并等待下一次自动修复/重试。
- 2026-12-19 21:48:17：finalize.py 返回 rc=1，最终标记存在=False；保留全部数据并等待下一次自动修复/重试。
- 2026-12-19 21:50:03：finalize.py 返回 rc=1，最终标记存在=False；保留全部数据并等待下一次自动修复/重试。
