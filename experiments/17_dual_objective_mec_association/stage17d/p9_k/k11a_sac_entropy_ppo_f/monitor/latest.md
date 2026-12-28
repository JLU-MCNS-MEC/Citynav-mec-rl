【K11-A-SAC-Entropy-PPO-F 实验进展】
北京时间：2026-12-28 12:36:38；触发：autopilot_stage_PF_2000

一、GPU资源（快照 2026-12-28 12:36:36）
- GPU0：利用率 92.0%；显存 24451.0/32607.0 MiB（free 7660.0 MiB）；本实验: [(1362261, 'python', 8220.0)]；其他用户进程2个(7906MiB，未触碰)
- GPU1：利用率 91.0%；显存 24631.0/32607.0 MiB（free 7481.0 MiB）；本实验: [(1357690, 'python', 8220.0)]；其他用户进程2个(8052MiB，未触碰)
- GPU2：利用率 89.0%；显存 21725.0/32607.0 MiB（free 10387.0 MiB）；本实验: [(1381674, 'python', 8194.0)]；其他用户进程3个(13338MiB，未触碰)

二、新增三组训练进度
- S1（SAC-Entropy03 / eta=0.3）：Episode 2920/4000（73.00%）；状态=running；pid=1357690；GPU=1；Reward M100=0.6843225988773117；M200=0.6732849039976878；SR M100=42.0%；成功单步时延 M100=112.631889640981 ms；SLE_train M100=0.31356286428927294；sac_eta=0.3；alpha=0.0008254784625023603；target_entropy=0.6900347471237183；policy_entropy_mean_updates=0.6891177750769115；temp_loss_mean=0.0063466876745224；alpha_bound_hit_ratio=0.0；LR=0.0001；Batch=128；速度=14.230492042240304 ep/min；ETA=2026-12-28 13:20:04
- S2（SAC-Entropy07 / eta=0.7）：Episode 2739/4000（68.47%）；状态=running；pid=1362261；GPU=0；Reward M100=0.680705877853367；M200=0.6744051545727081；SR M100=42.0%；成功单步时延 M100=115.01043905510154 ms；SLE_train M100=0.311315135092929；sac_eta=0.7；alpha=0.0009999999310821295；target_entropy=1.6106572151184082；policy_entropy_mean_updates=1.0002724120491429；temp_loss_mean=4.211780334773817；alpha_bound_hit_ratio=1.0；LR=0.0001；Batch=128；速度=18.404156972775098 ep/min；ETA=2026-12-28 13:25:35
- PF（PPO-F / dual-value + asym clip）：Episode 2036/6000（33.93%）；状态=running；pid=1381674；GPU=2；Reward M100=0.6087186288196005；M200=0.6096397051901167；SR M100=50.0%；成功单步时延 M100=148.77668212230293 ms；SLE_train M100=0.3326262326124092；asym_clip_trigger=0.08447265625；typeI=0.10400390625；typeII=0.1005859375；grad_diff=0.07289640527960728；LR=0.0002964491122780695；rollout=1381；速度=14.756577221809513 ep/min；ETA=2026-12-28 15:56:43

三、此前 D1–D4 任务进度（只读观察，未修改）
- D1：status=done；gpu=2；rows=6000/6000
- D2：status=done；gpu=2；rows=6000/6000
- D3：status=running；gpu=1；rows=4469/6000
- D4：status=running；gpu=0；rows=4567/6000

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
- ops: status=running pid=1465252 updated=2026-12-28 12:36:03；watchdog: 2026-12-28 12:32:56 failed=0；autopilot: 2026-12-28 12:34:34 init status=running errors=0
- 运行中 jobs: [('S1', 'running', 1, 1357690), ('S2', 'running', 0, 1362261), ('PF', 'running', 2, 1381674)]
- 无作业级错误记录
