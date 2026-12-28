【K11-A-SAC-Entropy-PPO-F 实验进展】
北京时间：2026-12-28 15:48:44；触发：autopilot_done_PF

一、GPU资源（快照 2026-12-28 15:48:42）
- GPU0：利用率 92.0%；显存 24573.0/32607.0 MiB（free 7539.0 MiB）；本实验: 无；其他用户进程2个(8026MiB，未触碰)
- GPU1：利用率 92.0%；显存 24510.0/32607.0 MiB（free 7601.0 MiB）；本实验: 无；其他用户进程2个(7961MiB，未触碰)
- GPU2：利用率 87.0%；显存 13711.0/32607.0 MiB（free 18401.0 MiB）；本实验: 无；其他用户进程3个(13523MiB，未触碰)

二、新增三组训练进度
- S1（SAC-Entropy03 / eta=0.3）：Episode 4000/4000（100.00%）；状态=done；pid=None；GPU=1；Reward M100=0.6789645574454272；M200=0.678913464139145；SR M100=41.0%；成功单步时延 M100=112.32336595508738 ms；SLE_train M100=0.30638169490643186；sac_eta=0.3；alpha=0.000749346159864217；target_entropy=0.6895409226417542；policy_entropy_mean_updates=0.6982861581970664；temp_loss_mean=-0.06021336816689547；alpha_bound_hit_ratio=0.0；LR=0.0001；Batch=128；速度=19.867720759544977 ep/min；ETA=已完成
- S2（SAC-Entropy07 / eta=0.7）：Episode 4000/4000（100.00%）；状态=done；pid=None；GPU=0；Reward M100=0.6735933142968713；M200=0.6801661273115559；SR M100=42.0%；成功单步时延 M100=114.1137637289758 ms；SLE_train M100=0.31216249327611784；sac_eta=0.7；alpha=0.0009999999310821295；target_entropy=1.6100810766220093；policy_entropy_mean_updates=1.2897792493595797；temp_loss_mean=2.215141675051521；alpha_bound_hit_ratio=1.0；LR=0.0001；Batch=128；速度=18.17307669393851 ep/min；ETA=已完成
- PF（PPO-F / dual-value + asym clip）：Episode 6000/6000（100.00%）；状态=done；pid=None；GPU=2；Reward M100=0.6577865364556559；M200=0.6505828769061301；SR M100=45.0%；成功单步时延 M100=126.29032864314728 ms；SLE_train M100=0.3221310422488134；asym_clip_trigger=0.04150390625；typeI=0.11279296875；typeII=0.1044921875；grad_diff=0.1171505816600984；LR=9.999999999999999e-05；rollout=1893；速度=76.54637938203408 ep/min；ETA=已完成

三、TD3 重新筛选与 Val-Seen 完整闭环进度
- 12项一致性核查：all_pass=True；选点=3500（C1_LATE_3500_6000，排除<=3000）；checkpoint=/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-TD3/stage_3500.pt
- 新 Val-Seen（2498条，独立于旧Ep1000）：2498/2498 (100.00%)；状态=done；GPU=1；临时AvgReward=0.6081866908251219；SR=41.79343474779824%；成功单步时延=144.9440854627018 ms；SLE=0.28163584597602626

四、SAC checkpoint 诊断（Dev-300）进度
- S1 ep3000: 300/300；status=done；AvgReward=0.6978094915903952；SR=40.0%；L=104.11994032544197；SLE=0.30629205370710233
- S1 ep3500: 300/300；status=done；AvgReward=0.6908309507828374；SR=40.666666666666664%；L=109.0484330652809；SLE=0.3068873504119346
- S1 ep4000: 300/300；status=done；AvgReward=0.6917733673563733；SR=40.666666666666664%；L=107.77294200196519；SLE=0.3080544247348686
- S2 ep3000: 300/300；status=done；AvgReward=0.7085249123830046；SR=43.333333333333336%；L=98.78798557278337；SLE=0.33701504739986937
- S2 ep3500: 300/300；status=done；AvgReward=0.7114115392894653；SR=44.666666666666664%；L=98.78924768981557；SLE=0.3473834727384021
- S2 ep4000: 300/300；status=done；AvgReward=0.7100214624842976；SR=44.333333333333336%；L=100.12394247474306；SLE=0.343459700714777

五、PPO-F C1/Val-Seen 进度
- **已按用户2026-12-28指令取消/不执行**：PPO-F 仅训练6000轮，不执行Dev-300 C1筛选、不执行Val-Seen/Val-Unseen/Test闭环测试；当前无C1/Val-Seen结果。

六、GitHub 推送状态
- 本实验最后成功推送：stage=stage_PF_ep5000；commit=658d5b1abc5fe88549112501be7b8ae04f44331e；remote_verified=True

七、自动化/异常
- ops: status=all_done pid=1521399 updated=2026-12-28 15:48:23；watchdog: 2026-12-28 15:48:03 failed=0；autopilot: 2026-12-28 15:46:38 init status=running errors=2
- 运行中 jobs: []
- 作业错误: {'TD3VAL': 'exit before done complete=False'}
