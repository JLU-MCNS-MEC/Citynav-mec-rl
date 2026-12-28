【K11-A-SAC-Entropy-PPO-F 实验进展】
北京时间：2026-12-28 11:18:07；触发：autopilot_stage_S1_1000

一、GPU资源（快照 2026-12-28 11:18:06）
- GPU0：利用率 88.0%；显存 24509.0/32607.0 MiB（free 7603.0 MiB）；本实验: [(1362261, 'python', 8220.0)]；其他用户进程2个(7963MiB，未触碰)
- GPU1：利用率 91.0%；显存 24558.0/32607.0 MiB（free 7554.0 MiB）；本实验: [(1357690, 'python', 8220.0)]；其他用户进程2个(8009MiB，未触碰)
- GPU2：利用率 18.0%；显存 11230.0/32607.0 MiB（free 20882.0 MiB）；本实验: [(1381674, 'python', 8194.0)]；其他用户进程2个(2922MiB，未触碰)

二、新增三组训练进度
- S1（SAC-Entropy03 / eta=0.3）：Episode 1042/4000（26.05%）；状态=running；pid=1357690；GPU=1；Reward M100=0.6133990069726061；M200=0.5927560404002382；SR M100=34.0%；成功单步时延 M100=134.62871475752146 ms；SLE_train M100=0.23700903321049607；sac_eta=0.3；alpha=0.0009751051547937095；target_entropy=0.6902817487716675；policy_entropy_mean_updates=0.3538493663072586；temp_loss_mean=2.3322909673055015；alpha_bound_hit_ratio=0.0；LR=0.0001；Batch=128；last_SR=True；last_L=92.31081512020394；速度=48.31373777701497 ep/min；ETA=2026-12-28 12:46:31
- S2（SAC-Entropy07 / eta=0.7）：Episode 953/4000（23.82%）；状态=running；pid=1362261；GPU=0；Reward M100=0.5704748594173514；M200=0.5475679244416547；SR M100=54.0%；成功单步时延 M100=164.3511766915132 ms；SLE_train M100=0.3403133203198115；sac_eta=0.7；alpha=0.0009572389535605907；target_entropy=1.6106572151184082；policy_entropy_mean_updates=1.5122909545898438；temp_loss_mean=0.6837903261184692；alpha_bound_hit_ratio=0.0；LR=0.0001；Batch=128；last_SR=True；last_L=164.2561032336863；速度=400.2122096906548 ep/min；ETA=2026-12-28 13:36:39
- PF（PPO-F / dual-value + asym clip）：Episode 337/6000（5.62%）；状态=running；pid=1381674；GPU=2；Reward M100=0.5521760916425992；M200=0.5490142004215739；SR M100=48.0%；成功单步时延 M100=171.82562400941814 ms；SLE_train M100=0.29442832606982833；asym_clip_trigger=0.0367431640625；typeI=0.1162109375；typeII=0.05419921875；grad_diff=0.041164524933265056；LR=0.00046639159789947486；rollout=140；last_SR=True；last_L=184.98924458285282；速度=51.736649852720355 ep/min；ETA=2026-12-28 14:47:58

三、此前 D1–D4 任务进度（只读观察，未修改）
- D1：status=done；gpu=2；rows=6000/6000
- D2：status=done；gpu=2；rows=6000/6000
- D3：status=running；gpu=1；rows=2739/6000
- D4：status=running；gpu=0；rows=2679/6000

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
- 本实验最后成功推送：stage=init；commit=5ec4fd1010489b3aeacf3b99a5c74f85e90f41c3；remote_verified=True

八、自动化/异常
- ops: status=running pid=1381666 updated=2026-12-28 11:17:31；watchdog: 2026-12-28 11:17:53 failed=0；autopilot: 2026-12-28 11:16:05 init status=running errors=0
- 运行中 jobs: [('S1', 'running', 1, 1357690), ('S2', 'running', 0, 1362261), ('PF', 'running', 2, 1381674)]
- 无作业级错误记录
