【K11-A-SAC-Entropy-PPO-F 实验进展】
北京时间：2026-12-28 14:16:23；触发：autopilot_stage_PF_4000

一、GPU资源（快照 2026-12-28 14:16:21）
- GPU0：利用率 88.0%；显存 21933.0/32607.0 MiB（free 10179.0 MiB）；本实验: [(1564374, 'python', 8182.0)]；其他用户进程3个(13630MiB，未触碰)
- GPU1：利用率 90.0%；显存 22305.0/32607.0 MiB（free 9807.0 MiB）；本实验: [(1521408, 'python', 8180.0)]；其他用户进程3个(13931MiB，未触碰)
- GPU2：利用率 90.0%；显存 22075.0/32607.0 MiB（free 10036.0 MiB）；本实验: [(1381674, 'python', 8194.0)]；其他用户进程3个(13688MiB，未触碰)

二、新增三组训练进度
- S1（SAC-Entropy03 / eta=0.3）：Episode 4000/4000（100.00%）；状态=done；pid=None；GPU=1；Reward M100=0.6789645574454272；M200=0.678913464139145；SR M100=41.0%；成功单步时延 M100=112.32336595508738 ms；SLE_train M100=0.30638169490643186；sac_eta=0.3；alpha=0.000749346159864217；target_entropy=0.6895409226417542；policy_entropy_mean_updates=0.6982861581970664；temp_loss_mean=-0.06021336816689547；alpha_bound_hit_ratio=0.0；LR=0.0001；Batch=128；速度=19.867720759544977 ep/min；ETA=已完成
- S2（SAC-Entropy07 / eta=0.7）：Episode 4000/4000（100.00%）；状态=done；pid=None；GPU=0；Reward M100=0.6735933142968713；M200=0.6801661273115559；SR M100=42.0%；成功单步时延 M100=114.1137637289758 ms；SLE_train M100=0.31216249327611784；sac_eta=0.7；alpha=0.0009999999310821295；target_entropy=1.6100810766220093；policy_entropy_mean_updates=1.2897792493595797；temp_loss_mean=2.215141675051521；alpha_bound_hit_ratio=1.0；LR=0.0001；Batch=128；速度=18.17307669393851 ep/min；ETA=已完成
- PF（PPO-F / dual-value + asym clip）：Episode 4037/6000（67.28%）；状态=running；pid=1381674；GPU=2；Reward M100=0.6375808679688049；M200=0.6366773114747982；SR M100=43.0%；成功单步时延 M100=132.0981025752743 ms；SLE_train M100=0.3021950857584221；asym_clip_trigger=0.031494140625；typeI=0.27880859375；typeII=0.03857421875；grad_diff=0.11565416768780779；LR=9.999999999999999e-05；rollout=1908；速度=30.313703127924818 ep/min；ETA=2026-12-28 15:50:36

三、此前 D1–D4 任务进度（只读观察，未修改）
- D1：status=done；gpu=2；rows=6000/6000
- D2：status=done；gpu=2；rows=6000/6000
- D3：status=done；gpu=1；rows=6000/6000
- D4：status=done；gpu=0；rows=6000/6000

四、TD3 重新筛选与 Val-Seen 完整闭环进度
- 12项一致性核查：all_pass=True；选点=3500（C1_LATE_3500_6000，排除<=3000）；checkpoint=/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-TD3/stage_3500.pt
- 新 Val-Seen（2498条，独立于旧Ep1000）：1458/2498 (58.37%)；状态=running；GPU=1；临时AvgReward=0.6163513889501859；SR=46.021947873799725%；成功单步时延=143.12712552758725 ms；SLE=None

五、SAC checkpoint 诊断（Dev-300）进度
- S1 ep3000: 300/300；status=done；AvgReward=0.6978094915903952；SR=40.0%；L=104.11994032544197；SLE=0.30629205370710233
- S1 ep3500: 300/300；status=done；AvgReward=0.6908309507828374；SR=40.666666666666664%；L=109.0484330652809；SLE=0.3068873504119346
- S1 ep4000: 300/300；status=done；AvgReward=0.6917733673563733；SR=40.666666666666664%；L=107.77294200196519；SLE=0.3080544247348686
- S2 ep3000: 264/300；status=running；AvgReward=0.7088420021089228；SR=44.696969696969695%；L=98.68522834734506；SLE=None
- S2 ep3500: 0/300；status=pending；AvgReward=None；SR=None%；L=None；SLE=None
- S2 ep4000: 0/300；status=pending；AvgReward=None；SR=None%；L=None；SLE=None

六、PPO-F C1/Val-Seen 进度
- **已按用户2026-12-28指令取消/不执行**：PPO-F 仅训练6000轮，不执行Dev-300 C1筛选、不执行Val-Seen/Val-Unseen/Test闭环测试；当前无C1/Val-Seen结果。

七、GitHub 推送状态
- 本实验最后成功推送：stage=task_S2_training_done；commit=78dbecf65a299e32490a7d103d7668147c4144d7；remote_verified=True

八、自动化/异常
- ops: status=running pid=1521399 updated=2026-12-28 14:15:38；watchdog: 2026-12-28 14:13:00 failed=0；autopilot: 2026-12-28 14:14:18 init status=running errors=2
- 运行中 jobs: [('PF', 'running', 2, 1381674), ('TD3VAL', 'running', 1, 1521408), ('SACDEV_S2_3000', 'running', 0, 1564374)]
- 作业错误: {'TD3VAL': 'exit before done complete=False'}
