【K11-A-SAC-Entropy-PPO-F 实验进展】
北京时间：2026-12-28 12:05:52；触发：autopilot_stage_S2_2000

一、GPU资源（快照 2026-12-28 12:05:51）
- GPU0：利用率 92.0%；显存 24629.0/32607.0 MiB（free 7483.0 MiB）；本实验: [(1362261, 'python', 8220.0)]；其他用户进程2个(8084MiB，未触碰)
- GPU1：利用率 93.0%；显存 24639.0/32607.0 MiB（free 7473.0 MiB）；本实验: [(1357690, 'python', 8220.0)]；其他用户进程2个(8096MiB，未触碰)
- GPU2：利用率 90.0%；显存 22053.0/32607.0 MiB（free 10059.0 MiB）；本实验: [(1381674, 'python', 8194.0)]；其他用户进程3个(13665MiB，未触碰)

二、新增三组训练进度
- S1（SAC-Entropy03 / eta=0.3）：Episode 2168/4000（54.20%）；状态=running；pid=1357690；GPU=1；Reward M100=0.663146778265566；M200=0.6594537253963034；SR M100=33.0%；成功单步时延 M100=109.28336704968551 ms；SLE_train M100=0.2488570999656085；sac_eta=0.3；alpha=0.0009868911001831293；target_entropy=0.690034806728363；policy_entropy_mean_updates=0.7059477791190147；temp_loss_mean=-0.11151860712561756；alpha_bound_hit_ratio=0.0；LR=0.0001；Batch=128；速度=18.83837257959354 ep/min；ETA=2026-12-28 13:26:50
- S2（SAC-Entropy07 / eta=0.7）：Episode 2013/4000（50.32%）；状态=running；pid=1362261；GPU=0；Reward M100=0.6631726337833811；M200=0.6602647490104195；SR M100=49.0%；成功单步时延 M100=123.328955969379 ms；SLE_train M100=0.35402982604375965；sac_eta=0.7；alpha=0.0009999999310821295；target_entropy=1.6095049381256104；policy_entropy_mean_updates=0.899075987664136；temp_loss_mean=4.906383254311302；alpha_bound_hit_ratio=1.0；LR=0.0001；Batch=128；速度=14.116954111500483 ep/min；ETA=2026-12-28 13:32:53
- PF（PPO-F / dual-value + asym clip）：Episode 1352/6000（22.53%）；状态=running；pid=1381674；GPU=2；Reward M100=0.5913167914610703；M200=0.5849779104863273；SR M100=53.0%；成功单步时延 M100=162.77525970925643 ms；SLE_train M100=0.3358905027967117；asym_clip_trigger=0.087158203125；typeI=0.16455078125；typeII=0.10693359375；grad_diff=0.09123503869341221；LR=0.00036486621655413854；rollout=864；last_SR=True；last_L=163.4191870126652；速度=11.738084496888542 ep/min；ETA=2026-12-28 15:47:04

三、此前 D1–D4 任务进度（只读观察，未修改）
- D1：status=done；gpu=2；rows=6000/6000
- D2：status=done；gpu=2；rows=6000/6000
- D3：status=running；gpu=1；rows=3776/6000
- D4：status=running；gpu=0；rows=3787/6000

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
- 本实验最后成功推送：stage=stage_S1_ep2000；commit=25ce93c3d61f5d6541a55ba223a4aa955a127926；remote_verified=True

八、自动化/异常
- ops: status=running pid=1381666 updated=2026-12-28 12:05:50；watchdog: 2026-12-28 12:02:55 failed=0；autopilot: 2026-12-28 12:03:50 init status=running errors=0
- 运行中 jobs: [('S1', 'running', 1, 1357690), ('S2', 'running', 0, 1362261), ('PF', 'running', 2, 1381674)]
- 无作业级错误记录
