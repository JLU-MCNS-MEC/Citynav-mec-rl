【K11-A-SAC-Entropy-PPO-F 实验进展】
北京时间：2026-12-28 12:41:03；触发：autopilot_stage_S1_3000

一、GPU资源（快照 2026-12-28 12:41:01）
- GPU0：利用率 75.0%；显存 24457.0/32607.0 MiB（free 7655.0 MiB）；本实验: [(1362261, 'python', 8220.0)]；其他用户进程2个(7912MiB，未触碰)
- GPU1：利用率 79.0%；显存 24497.0/32607.0 MiB（free 7615.0 MiB）；本实验: [(1357690, 'python', 8220.0)]；其他用户进程2个(7953MiB，未触碰)
- GPU2：利用率 78.0%；显存 21393.0/32607.0 MiB（free 10719.0 MiB）；本实验: [(1381674, 'python', 8194.0)]；其他用户进程3个(13005MiB，未触碰)

二、新增三组训练进度
- S1（SAC-Entropy03 / eta=0.3）：Episode 3014/4000（75.35%）；状态=running；pid=1357690；GPU=1；Reward M100=0.6759050004684468；M200=0.6784841874130741；SR M100=37.0%；成功单步时延 M100=111.71822656768573 ms；SLE_train M100=0.2769945763824016；sac_eta=0.3；alpha=0.0007989404839463532；target_entropy=0.6897878646850586；policy_entropy_mean_updates=0.7222439613607194；temp_loss_mean=-0.22882933624916607；alpha_bound_hit_ratio=0.0；LR=0.0001；Batch=128；速度=14.565295299160734 ep/min；ETA=2026-12-28 13:26:57
- S2（SAC-Entropy07 / eta=0.7）：Episode 2842/4000（71.05%）；状态=running；pid=1362261；GPU=0；Reward M100=0.6791066675861434；M200=0.6797106538875447；SR M100=39.0%；成功单步时延 M100=113.61390914689287 ms；SLE_train M100=0.2903037947236015；sac_eta=0.7；alpha=0.0009999999310821295；target_entropy=1.6106572151184082；policy_entropy_mean_updates=1.0651186779141426；temp_loss_mean=3.765959292650223；alpha_bound_hit_ratio=1.0；LR=0.0001；Batch=128；速度=39.010291776267294 ep/min；ETA=2026-12-28 13:29:34
- PF（PPO-F / dual-value + asym clip）：Episode 2118/6000（35.30%）；状态=running；pid=1381674；GPU=2；Reward M100=0.6129279461365941；M200=0.6117872219129956；SR M100=44.0%；成功单步时延 M100=143.2992402132326 ms；SLE_train M100=0.2981337521888997；asym_clip_trigger=0.091552734375；typeI=0.14306640625；typeII=0.0498046875；grad_diff=0.09300355634695734；LR=0.00028824706176544133；rollout=1303；last_SR=True；last_L=142.5254897804837；速度=143.13557022854872 ep/min；ETA=2026-12-28 16:03:17

三、此前 D1–D4 任务进度（只读观察，未修改）
- D1：status=done；gpu=2；rows=6000/6000
- D2：status=done；gpu=2；rows=6000/6000
- D3：status=running；gpu=1；rows=4577/6000
- D4：status=running；gpu=0；rows=4673/6000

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
- 本实验最后成功推送：stage=stage_PF_ep2000；commit=f72b3b0912fe226dc1313c2d604232adcb24547b；remote_verified=True

八、自动化/异常
- ops: status=running pid=1465252 updated=2026-12-28 12:40:34；watchdog: 2026-12-28 12:37:56 failed=0；autopilot: 2026-12-28 12:38:58 init status=running errors=0
- 运行中 jobs: [('S1', 'running', 1, 1357690), ('S2', 'running', 0, 1362261), ('PF', 'running', 2, 1381674)]
- 无作业级错误记录
