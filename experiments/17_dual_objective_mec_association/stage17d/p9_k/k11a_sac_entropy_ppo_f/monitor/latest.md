【K11-A-SAC-Entropy-PPO-F 实验进展】
北京时间：2026-12-28 11:20:28；触发：autopilot_stage_S2_1000

一、GPU资源（快照 2026-12-28 11:20:27）
- GPU0：利用率 96.0%；显存 24512.0/32607.0 MiB（free 7600.0 MiB）；本实验: [(1362261, 'python', 8220.0)]；其他用户进程2个(7966MiB，未触碰)
- GPU1：利用率 91.0%；显存 24568.0/32607.0 MiB（free 7543.0 MiB）；本实验: [(1357690, 'python', 8220.0)]；其他用户进程2个(8025MiB，未触碰)
- GPU2：利用率 90.0%；显存 22003.0/32607.0 MiB（free 10109.0 MiB）；本实验: [(1381674, 'python', 8194.0)]；其他用户进程3个(13689MiB，未触碰)

二、新增三组训练进度
- S1（SAC-Entropy03 / eta=0.3）：Episode 1097/4000（27.43%）；状态=running；pid=1357690；GPU=1；Reward M100=0.6161658748364653；M200=0.6015085149696481；SR M100=38.0%；成功单步时延 M100=138.9750500783756 ms；SLE_train M100=0.26117633218298886；sac_eta=0.3；alpha=0.0009999999310821295；target_entropy=0.6902817487716675；policy_entropy_mean_updates=0.48534393310546875；temp_loss_mean=1.4153188228607179；alpha_bound_hit_ratio=1.0；LR=0.0001；Batch=128；last_SR=True；last_L=195.89453737204778；速度=33.68363794400147 ep/min；ETA=2026-12-28 13:06:54
- S2（SAC-Entropy07 / eta=0.7）：Episode 1012/4000（25.30%）；状态=running；pid=1362261；GPU=0；Reward M100=0.5711070634726693；M200=0.5684987825273474；SR M100=43.0%；成功单步时延 M100=163.52425883310636 ms；SLE_train M100=0.2717902795789696；sac_eta=0.7；alpha=0.0009999999310821295；target_entropy=1.6106572151184082；policy_entropy_mean_updates=0.9815024932225546；temp_loss_mean=4.3473734855651855；alpha_bound_hit_ratio=1.0；LR=0.0001；Batch=128；last_SR=True；last_L=212.16040792605975；速度=111.48096269618722 ep/min；ETA=2026-12-28 13:33:01
- PF（PPO-F / dual-value + asym clip）：Episode 397/6000（6.62%）；状态=running；pid=1381674；GPU=2；Reward M100=0.5565604729250533；M200=0.553667557078782；SR M100=50.0%；成功单步时延 M100=169.69572158899345 ms；SLE_train M100=0.3090923132123824；asym_clip_trigger=0.0767822265625；typeI=0.06640625；typeII=0.11181640625；grad_diff=0.03555794180920202；LR=0.0004603900975243811；rollout=1266；last_SR=True；last_L=222.1340147897713；速度=47.28454669856069 ep/min；ETA=2026-12-28 14:40:57

三、此前 D1–D4 任务进度（只读观察，未修改）
- D1：status=done；gpu=2；rows=6000/6000
- D2：status=done；gpu=2；rows=6000/6000
- D3：status=running；gpu=1；rows=2794/6000
- D4：status=running；gpu=0；rows=2730/6000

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
- 本实验最后成功推送：stage=stage_S1_ep1000；commit=be6fd92a3aef69a68b52c19f41f528cedd7d9075；remote_verified=True

八、自动化/异常
- ops: status=running pid=1381666 updated=2026-12-28 11:19:47；watchdog: 2026-12-28 11:17:53 failed=0；autopilot: 2026-12-28 11:18:26 init status=running errors=0
- 运行中 jobs: [('S1', 'running', 1, 1357690), ('S2', 'running', 0, 1362261), ('PF', 'running', 2, 1381674)]
- 无作业级错误记录
