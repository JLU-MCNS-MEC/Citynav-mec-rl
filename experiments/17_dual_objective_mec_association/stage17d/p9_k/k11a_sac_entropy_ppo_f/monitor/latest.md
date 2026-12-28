【K11-A-SAC-Entropy-PPO-F 实验进展】
北京时间：2026-12-28 13:24:27；触发：autopilot_stage_PF_3000

一、GPU资源（快照 2026-12-28 13:24:25）
- GPU0：利用率 92.0%；显存 24620.0/32607.0 MiB（free 7491.0 MiB）；本实验: [(1362261, 'python', 8220.0)]；其他用户进程2个(8076MiB，未触碰)
- GPU1：利用率 90.0%；显存 21991.0/32607.0 MiB（free 10121.0 MiB）；本实验: 无；其他用户进程3个(13586MiB，未触碰)
- GPU2：利用率 15.0%；显存 10637.0/32607.0 MiB（free 21475.0 MiB）；本实验: [(1381674, 'python', 8194.0)]；其他用户进程1个(2424MiB，未触碰)

二、新增三组训练进度
- S1（SAC-Entropy03 / eta=0.3）：Episode 4000/4000（100.00%）；状态=done；pid=None；GPU=1；Reward M100=0.6789645574454272；M200=0.678913464139145；SR M100=41.0%；成功单步时延 M100=112.32336595508738 ms；SLE_train M100=0.30638169490643186；sac_eta=0.3；alpha=0.000749346159864217；target_entropy=0.6895409226417542；policy_entropy_mean_updates=0.6982861581970664；temp_loss_mean=-0.06021336816689547；alpha_bound_hit_ratio=0.0；LR=0.0001；Batch=128；速度=19.867720759544977 ep/min；ETA=已完成
- S2（SAC-Entropy07 / eta=0.7）：Episode 3828/4000（95.70%）；状态=running；pid=1362261；GPU=0；Reward M100=0.6871585662741735；M200=0.6845044672151062；SR M100=46.0%；成功单步时延 M100=109.30037647270123 ms；SLE_train M100=0.3468741103507542；sac_eta=0.7；alpha=0.0009999999310821295；target_entropy=1.6095049381256104；policy_entropy_mean_updates=1.2898590664068859；temp_loss_mean=2.208366483449936；alpha_bound_hit_ratio=1.0；LR=0.0001；Batch=128；last_SR=True；last_L=97.92346776521836；速度=30.270640617166457 ep/min；ETA=2026-12-28 13:30:41
- PF（PPO-F / dual-value + asym clip）：Episode 3007/6000（50.12%）；状态=running；pid=1381674；GPU=2；Reward M100=0.6068711525779368；M200=0.6039138237680366；SR M100=47.0%；成功单步时延 M100=148.20406220962235 ms；SLE_train M100=0.31327420421332436；asym_clip_trigger=0.0406494140625；typeI=0.162109375；typeII=0.10302734375；grad_diff=0.09190011865575798；LR=0.00019932483120780193；rollout=556；last_SR=True；last_L=150.6677278897919；速度=23.111712750056824 ep/min；ETA=2026-12-28 16:06:17

三、此前 D1–D4 任务进度（只读观察，未修改）
- D1：status=done；gpu=2；rows=6000/6000
- D2：status=done；gpu=2；rows=6000/6000
- D3：status=running；gpu=1；rows=5536/6000
- D4：status=running；gpu=0；rows=5767/6000

四、TD3 重新筛选与 Val-Seen 完整闭环进度
- 12项一致性核查：all_pass=True；选点=3500（C1_LATE_3500_6000，排除<=3000）；checkpoint=/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-TD3/stage_3500.pt
- 新 Val-Seen（2498条，独立于旧Ep1000）：0/2498 (0.00%)；状态=running；GPU=2；临时AvgReward=None；SR=None%；成功单步时延=None ms；SLE=None

五、SAC checkpoint 诊断（Dev-300）进度
- S1 ep3000: 0/300；status=pending；AvgReward=None；SR=None%；L=None；SLE=None
- S1 ep3500: 0/300；status=pending；AvgReward=None；SR=None%；L=None；SLE=None
- S1 ep4000: 0/300；status=pending；AvgReward=None；SR=None%；L=None；SLE=None
- S2 ep3000: 0/300；status=pending；AvgReward=None；SR=None%；L=None；SLE=None
- S2 ep3500: 0/300；status=pending；AvgReward=None；SR=None%；L=None；SLE=None
- S2 ep4000: 0/300；status=pending；AvgReward=None；SR=None%；L=None；SLE=None

六、PPO-F C1/Val-Seen 进度
- **已按用户2026-12-28指令取消/不执行**：PPO-F 仅训练6000轮，不执行Dev-300 C1筛选、不执行Val-Seen/Val-Unseen/Test闭环测试；当前无C1/Val-Seen结果。

七、GitHub 推送状态
- 本实验最后成功推送：stage=stage_S2_ep3000；commit=2584f89d58a94348278688e8a8343ae965cf7b0c；remote_verified=True

八、自动化/异常
- ops: status=running pid=1465252 updated=2026-12-28 13:24:17；watchdog: 2026-12-28 13:22:58 failed=1；autopilot: 2026-12-28 13:22:23 init status=running errors=0
- 运行中 jobs: [('S2', 'running', 0, 1362261), ('PF', 'running', 2, 1381674), ('TD3VAL', 'running', 2, 1514996)]
- 作业错误: {'TD3VAL': 'exit before done complete=False'}
