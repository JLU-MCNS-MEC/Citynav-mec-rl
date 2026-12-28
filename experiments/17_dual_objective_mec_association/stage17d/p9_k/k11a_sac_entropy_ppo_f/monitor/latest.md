【K11-A-SAC-Entropy-PPO-F 实验进展】
北京时间：2026-12-28 12:30:13；触发：scope_change_ppof_training_only

一、GPU资源（快照 2026-12-28 12:30:11）
- GPU0：利用率 90.0%；显存 24631.0/32607.0 MiB（free 7481.0 MiB）；本实验: [(1362261, 'python', 8220.0)]；其他用户进程2个(8085MiB，未触碰)
- GPU1：利用率 89.0%；显存 24646.0/32607.0 MiB（free 7466.0 MiB）；本实验: [(1357690, 'python', 8220.0)]；其他用户进程2个(8103MiB，未触碰)
- GPU2：利用率 89.0%；显存 21965.0/32607.0 MiB（free 10147.0 MiB）；本实验: [(1381674, 'python', 8194.0)]；其他用户进程3个(13577MiB，未触碰)

二、新增三组训练进度
- S1（SAC-Entropy03 / eta=0.3）：Episode 2774/4000（69.35%）；状态=running；pid=1357690；GPU=1；Reward M100=0.6632598019610285；M200=0.6717979688454201；SR M100=33.0%；成功单步时延 M100=120.85069049755421 ms；SLE_train M100=0.24026836230556597；sac_eta=0.3；alpha=0.000837986241094768；target_entropy=0.6897878646850586；policy_entropy_mean_updates=0.6780516249792916；temp_loss_mean=0.08514536810772759；alpha_bound_hit_ratio=0.0；LR=0.0001；Batch=128；速度=41.146310278637976 ep/min；ETA=2026-12-28 13:21:20
- S2（SAC-Entropy07 / eta=0.7）：Episode 2583/4000（64.58%）；状态=running；pid=1362261；GPU=0；Reward M100=0.6756156533192622；M200=0.6768830655038701；SR M100=44.0%；成功单步时延 M100=115.5687710103883 ms；SLE_train M100=0.32558691669971557；sac_eta=0.7；alpha=0.0009999999310821295；target_entropy=1.6095049381256104；policy_entropy_mean_updates=1.0964704938232899；temp_loss_mean=3.547647088766098；alpha_bound_hit_ratio=1.0；LR=0.0001；Batch=128；速度=20.89860823895566 ep/min；ETA=2026-12-28 13:31:12
- PF（PPO-F / dual-value + asym clip）：Episode 1908/6000（31.80%）；状态=running；pid=1381674；GPU=2；Reward M100=0.6096930439698319；M200=0.5994208274043892；SR M100=53.0%；成功单步时延 M100=148.30997543726957 ms；SLE_train M100=0.35314035429105606；asym_clip_trigger=0.0484619140625；typeI=0.12060546875；typeII=0.052734375；grad_diff=0.05626867518367362；LR=0.00030925231307826957；rollout=656；last_SR=True；last_L=148.09794875751797；速度=29.410637829408223 ep/min；ETA=2026-12-28 15:32:58

三、此前 D1–D4 任务进度（只读观察，未修改）
- D1：status=done；gpu=2；rows=6000/6000
- D2：status=done；gpu=2；rows=6000/6000
- D3：status=running；gpu=1；rows=4323/6000
- D4：status=running；gpu=0；rows=4399/6000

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
- **已按用户2026-12-28指令取消/不执行**：PPO-F 仅训练6000轮，不执行Dev-300 C1筛选、不执行Val-Seen/Val-Unseen/Test闭环测试；当前无C1/Val-Seen结果。

七、GitHub 推送状态
- 本实验最后成功推送：stage=stage_S2_ep2000；commit=fe34e61753492998da7a9d99585be441373e1359；remote_verified=True

八、自动化/异常
- ops: status=running pid=1465252 updated=2026-12-28 12:30:01；watchdog: 2026-12-28 12:27:56 failed=0；autopilot: 2026-12-28 12:28:29 init status=running errors=0
- 运行中 jobs: [('S1', 'running', 1, 1357690), ('S2', 'running', 0, 1362261), ('PF', 'running', 2, 1381674)]
- 无作业级错误记录
