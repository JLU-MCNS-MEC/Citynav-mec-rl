【K11-A-SAC-Entropy-PPO-F 实验进展】
北京时间：2026-12-28 11:59:29；触发：autopilot_stage_S1_2000

一、GPU资源（快照 2026-12-28 11:59:28）
- GPU0：利用率 78.0%；显存 24620.0/32607.0 MiB（free 7492.0 MiB）；本实验: [(1362261, 'python', 8220.0)]；其他用户进程2个(8075MiB，未触碰)
- GPU1：利用率 96.0%；显存 24664.0/32607.0 MiB（free 7448.0 MiB）；本实验: [(1357690, 'python', 8220.0)]；其他用户进程2个(8120MiB，未触碰)
- GPU2：利用率 94.0%；显存 21871.0/32607.0 MiB（free 10241.0 MiB）；本实验: [(1381674, 'python', 8194.0)]；其他用户进程3个(13483MiB，未触碰)

二、新增三组训练进度
- S1（SAC-Entropy03 / eta=0.3）：Episode 2030/4000（50.75%）；状态=running；pid=1357690；GPU=1；Reward M100=0.6601725498104581；M200=0.6610454020035871；SR M100=38.0%；成功单步时延 M100=118.82099126710224 ms；SLE_train M100=0.2784080524666276；sac_eta=0.3；alpha=0.0009999999310821295；target_entropy=0.6902817487716675；policy_entropy_mean_updates=0.6623977190918393；temp_loss_mean=0.18901458382606506；alpha_bound_hit_ratio=1.0；LR=0.0001；Batch=128；速度=16.54180624693857 ep/min；ETA=2026-12-28 13:21:04
- S2（SAC-Entropy07 / eta=0.7）：Episode 1864/4000（46.60%）；状态=running；pid=1362261；GPU=0；Reward M100=0.6497224748059196；M200=0.6462072138753869；SR M100=28.999999999999996%；成功单步时延 M100=118.61028227663061 ms；SLE_train M100=0.2126067908144985；sac_eta=0.7；alpha=0.0009999999310821295；target_entropy=1.6112334728240967；policy_entropy_mean_updates=0.8381159435147825；temp_loss_mean=5.328911905703337；alpha_bound_hit_ratio=1.0；LR=0.0001；Batch=128；速度=13.977852785509056 ep/min；ETA=2026-12-28 13:35:34
- PF（PPO-F / dual-value + asym clip）：Episode 1221/6000（20.35%）；状态=running；pid=1381674；GPU=2；Reward M100=0.5811977975400293；M200=0.5778811346033913；SR M100=53.0%；成功单步时延 M100=163.35854741373464 ms；SLE_train M100=0.33519493220912144；asym_clip_trigger=0.0718994140625；typeI=0.068359375；typeII=0.0576171875；grad_diff=0.0795142256716872；LR=0.0003779694923730933；rollout=1916；last_SR=True；last_L=212.67883620266082；速度=37.10243386355715 ep/min；ETA=2026-12-28 15:51:37

三、此前 D1–D4 任务进度（只读观察，未修改）
- D1：status=done；gpu=2；rows=6000/6000
- D2：status=done；gpu=2；rows=6000/6000
- D3：status=running；gpu=1；rows=3637/6000
- D4：status=running；gpu=0；rows=3629/6000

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
- 本实验最后成功推送：stage=stage_PF_ep1000；commit=e81439884efa24a0c9ed26dea6e8294561e98bf1；remote_verified=True

八、自动化/异常
- ops: status=running pid=1381666 updated=2026-12-28 11:59:02；watchdog: 2026-12-28 11:57:54 failed=0；autopilot: 2026-12-28 11:57:26 init status=running errors=0
- 运行中 jobs: [('S1', 'running', 1, 1357690), ('S2', 'running', 0, 1362261), ('PF', 'running', 2, 1381674)]
- 无作业级错误记录
