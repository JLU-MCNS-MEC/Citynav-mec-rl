【K11-A-SAC-Entropy-PPO-F 实验进展】
北京时间：2026-12-28 11:51:04；触发：autopilot_stage_PF_1000

一、GPU资源（快照 2026-12-28 11:51:03）
- GPU0：利用率 91.0%；显存 24425.0/32607.0 MiB（free 7687.0 MiB）；本实验: [(1362261, 'python', 8220.0)]；其他用户进程2个(7880MiB，未触碰)
- GPU1：利用率 94.0%；显存 24631.0/32607.0 MiB（free 7481.0 MiB）；本实验: [(1357690, 'python', 8220.0)]；其他用户进程2个(8088MiB，未触碰)
- GPU2：利用率 92.0%；显存 22091.0/32607.0 MiB（free 10021.0 MiB）；本实验: [(1381674, 'python', 8194.0)]；其他用户进程3个(13682MiB，未触碰)

二、新增三组训练进度
- S1（SAC-Entropy03 / eta=0.3）：Episode 1833/4000（45.82%）；状态=running；pid=1357690；GPU=1；Reward M100=0.6529190301022766；M200=0.6630079321001492；SR M100=31.0%；成功单步时延 M100=122.49854280970814 ms；SLE_train M100=0.22455726639022858；sac_eta=0.3；alpha=0.0009999999310821295；target_entropy=0.6905286312103271；policy_entropy_mean_updates=0.5330069192818233；temp_loss_mean=1.0850755657468523；alpha_bound_hit_ratio=1.0；LR=0.0001；Batch=128；速度=22.669401498752844 ep/min；ETA=2026-12-28 13:27:55
- S2（SAC-Entropy07 / eta=0.7）：Episode 1676/4000（41.90%）；状态=running；pid=1362261；GPU=0；Reward M100=0.6322711170137624；M200=0.5714334313524971；SR M100=38.0%；成功单步时延 M100=129.178942843666 ms；SLE_train M100=0.26955200386866557；sac_eta=0.7；alpha=0.0009999999310821295；target_entropy=1.6095048189163208；policy_entropy_mean_updates=0.9599359300401475；temp_loss_mean=4.483967463175456；alpha_bound_hit_ratio=1.0；LR=0.0001；Batch=128；速度=30.352586241520036 ep/min；ETA=2026-12-28 13:26:37
- PF（PPO-F / dual-value + asym clip）：Episode 1045/6000（17.42%）；状态=running；pid=1381674；GPU=2；Reward M100=0.5789219101727366；M200=0.5781660454483573；SR M100=47.0%；成功单步时延 M100=160.2330481462288 ms；SLE_train M100=0.30055355158536307；asym_clip_trigger=0.078369140625；typeI=0.189453125；typeII=0.03466796875；grad_diff=0.04568389001360629；LR=0.00039557389347336835；rollout=335；速度=16.697878811805506 ep/min；ETA=2026-12-28 15:22:26

三、此前 D1–D4 任务进度（只读观察，未修改）
- D1：status=done；gpu=2；rows=6000/6000
- D2：status=done；gpu=2；rows=6000/6000
- D3：status=running；gpu=1；rows=3463/6000
- D4：status=running；gpu=0；rows=3435/6000

四、TD3 重新筛选与 Val-Seen 完整闭环进度
- 12项一致性核查：all_pass=True；选点=3500（C1_LATE_3500_6000，排除<=3000）；checkpoint=/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-TD3/stage_3500.pt
- 新 Val-Seen（2498条，独立于旧Ep1000）：0/2498 (0.00%)；状态=pending；GPU=None；临时AvgReward=None；SR=None%；成功单步时延=None ms；SLE=None

五、SAC checkpoint 诊断（Dev-300）进度
- S1 ep3000: 0/300；status=pending；AvgReward=None；SR=None%；L=None；SLE=None
- S1 ep3500: 0/300；status=pending；AvgReward=None；SR=None%；L=None；SLE=None
- S1 ep4000: 0/300；status=pending；AvgReward=None；SR=None%；L=None；SLE=None
- S2 ep3000: 0/300；status=pending；AvgReward=None；SR=None%；L=None；SLE=None
- S2 ep3500: 0/300；status=pending；AvgReward=None；SR=None%；L=None；SLE=None
- S2 ep4000: 0/300；status=pending；AvgReward=None；SR=None%；L=None；SLE=None

六、PPO-F C1/Val-Seen 进度
- PF ep3500 Dev300: 0/300；status=pending；AvgReward=None；SR=None%；L=None；SLE=None
- PF ep4000 Dev300: 0/300；status=pending；AvgReward=None；SR=None%；L=None；SLE=None
- PF ep4500 Dev300: 0/300；status=pending；AvgReward=None；SR=None%；L=None；SLE=None
- PF ep5000 Dev300: 0/300；status=pending；AvgReward=None；SR=None%；L=None；SLE=None
- PF ep5500 Dev300: 0/300；status=pending；AvgReward=None；SR=None%；L=None；SLE=None
- PF ep6000 Dev300: 0/300；status=pending；AvgReward=None；SR=None%；L=None；SLE=None
- 尚未开始（等待 PPO-F 6000轮训练完成）

七、GitHub 推送状态
- 本实验最后成功推送：stage=stage_S2_ep1000；commit=7ebd42003e5e2469bc050c1cf5b82fa4d9e385e8；remote_verified=True

八、自动化/异常
- ops: status=running pid=1381666 updated=2026-12-28 11:50:44；watchdog: 2026-12-28 11:47:54 failed=0；autopilot: 2026-12-28 11:49:02 init status=running errors=0
- 运行中 jobs: [('S1', 'running', 1, 1357690), ('S2', 'running', 0, 1362261), ('PF', 'running', 2, 1381674)]
- 无作业级错误记录
