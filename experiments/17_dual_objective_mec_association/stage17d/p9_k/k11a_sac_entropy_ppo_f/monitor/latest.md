【K11-A-SAC-Entropy-PPO-F 实验进展】
北京时间：2026-12-28 13:33:06；触发：autopilot_done_S2

一、GPU资源（快照 2026-12-28 13:33:04）
- GPU0：利用率 92.0%；显存 24571.0/32607.0 MiB（free 7541.0 MiB）；本实验: [(1524249, 'python', 8182.0)]；其他用户进程2个(8063MiB，未触碰)
- GPU1：利用率 58.0%；显存 18840.0/32607.0 MiB（free 13272.0 MiB）；本实验: [(1521408, 'python', 8180.0)]；其他用户进程1个(2424MiB，未触碰)
- GPU2：利用率 90.0%；显存 21916.0/32607.0 MiB（free 10196.0 MiB）；本实验: [(1381674, 'python', 8194.0)]；其他用户进程3个(13529MiB，未触碰)

二、新增三组训练进度
- S1（SAC-Entropy03 / eta=0.3）：Episode 4000/4000（100.00%）；状态=done；pid=None；GPU=1；Reward M100=0.6789645574454272；M200=0.678913464139145；SR M100=41.0%；成功单步时延 M100=112.32336595508738 ms；SLE_train M100=0.30638169490643186；sac_eta=0.3；alpha=0.000749346159864217；target_entropy=0.6895409226417542；policy_entropy_mean_updates=0.6982861581970664；temp_loss_mean=-0.06021336816689547；alpha_bound_hit_ratio=0.0；LR=0.0001；Batch=128；速度=19.867720759544977 ep/min；ETA=已完成
- S2（SAC-Entropy07 / eta=0.7）：Episode 4000/4000（100.00%）；状态=done；pid=None；GPU=0；Reward M100=0.6735933142968713；M200=0.6801661273115559；SR M100=42.0%；成功单步时延 M100=114.1137637289758 ms；SLE_train M100=0.31216249327611784；sac_eta=0.7；alpha=0.0009999999310821295；target_entropy=1.6100810766220093；policy_entropy_mean_updates=1.2897792493595797；temp_loss_mean=2.215141675051521；alpha_bound_hit_ratio=1.0；LR=0.0001；Batch=128；速度=18.17307669393851 ep/min；ETA=已完成
- PF（PPO-F / dual-value + asym clip）：Episode 3179/6000（52.98%）；状态=running；pid=1381674；GPU=2；Reward M100=0.6022445663854187；M200=0.6197736838095426；SR M100=44.0%；成功单步时延 M100=154.0634058482434 ms；SLE_train M100=0.28747722821023897；asym_clip_trigger=0.0716552734375；typeI=0.13525390625；typeII=0.09619140625；grad_diff=0.08606788083852734；LR=0.0001821205301325331；rollout=368；速度=25.49745408683501 ep/min；ETA=2026-12-28 16:01:07

三、此前 D1–D4 任务进度（只读观察，未修改）
- D1：status=done；gpu=2；rows=6000/6000
- D2：status=done；gpu=2；rows=6000/6000
- D3：status=running；gpu=1；rows=5714/6000
- D4：status=running；gpu=0；rows=5973/6000

四、TD3 重新筛选与 Val-Seen 完整闭环进度
- 12项一致性核查：all_pass=True；选点=3500（C1_LATE_3500_6000，排除<=3000）；checkpoint=/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-TD3/stage_3500.pt
- 新 Val-Seen（2498条，独立于旧Ep1000）：132/2498 (5.28%)；状态=running；GPU=1；临时AvgReward=0.6037108136845994；SR=47.72727272727273%；成功单步时延=149.29429017044382 ms；SLE=None

五、SAC checkpoint 诊断（Dev-300）进度
- S1 ep3000: 23/300；status=running；AvgReward=0.6759007098312458；SR=47.82608695652174%；L=110.80064083355555；SLE=None
- S1 ep3500: 0/300；status=pending；AvgReward=None；SR=None%；L=None；SLE=None
- S1 ep4000: 0/300；status=pending；AvgReward=None；SR=None%；L=None；SLE=None
- S2 ep3000: 0/300；status=pending；AvgReward=None；SR=None%；L=None；SLE=None
- S2 ep3500: 0/300；status=pending；AvgReward=None；SR=None%；L=None；SLE=None
- S2 ep4000: 0/300；status=pending；AvgReward=None；SR=None%；L=None；SLE=None

六、PPO-F C1/Val-Seen 进度
- **已按用户2026-12-28指令取消/不执行**：PPO-F 仅训练6000轮，不执行Dev-300 C1筛选、不执行Val-Seen/Val-Unseen/Test闭环测试；当前无C1/Val-Seen结果。

七、GitHub 推送状态
- 本实验最后成功推送：stage=task_S1_training_done；commit=0bc91e4671d8f178059a5aab98a281ba6958f1f0；remote_verified=True

八、自动化/异常
- ops: status=running pid=1521399 updated=2026-12-28 13:32:39；watchdog: 2026-12-28 13:32:58 failed=0；autopilot: 2026-12-28 13:31:01 init status=running errors=2
- 运行中 jobs: [('PF', 'running', 2, 1381674), ('TD3VAL', 'running', 1, 1521408), ('SACDEV_S1_3000', 'running', 0, 1524249)]
- 作业错误: {'TD3VAL': 'exit before done complete=False'}
