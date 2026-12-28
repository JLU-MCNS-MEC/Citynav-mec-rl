【K11-A-SAC-Entropy-PPO-F 实验进展】
北京时间：2026-12-28 12:49:31；触发：autopilot_stage_S2_3000

一、GPU资源（快照 2026-12-28 12:49:29）
- GPU0：利用率 92.0%；显存 24632.0/32607.0 MiB（free 7480.0 MiB）；本实验: [(1362261, 'python', 8220.0)]；其他用户进程2个(8086MiB，未触碰)
- GPU1：利用率 92.0%；显存 24508.0/32607.0 MiB（free 7604.0 MiB）；本实验: [(1357690, 'python', 8220.0)]；其他用户进程2个(7965MiB，未触碰)
- GPU2：利用率 89.0%；显存 22072.0/32607.0 MiB（free 10040.0 MiB）；本实验: [(1381674, 'python', 8194.0)]；其他用户进程3个(13685MiB，未触碰)

二、新增三组训练进度
- S1（SAC-Entropy03 / eta=0.3）：Episode 3223/4000（80.58%）；状态=running；pid=1357690；GPU=1；Reward M100=0.6769347065023753；M200=0.6815645439582516；SR M100=35.0%；成功单步时延 M100=113.80672936705882 ms；SLE_train M100=0.26037720062344116；sac_eta=0.3；alpha=0.0007863189675845206；target_entropy=0.6900347471237183；policy_entropy_mean_updates=0.6904997500506315；temp_loss_mean=-0.000835976478728381；alpha_bound_hit_ratio=0.0；LR=0.0001；Batch=128；速度=13.228469931145348 ep/min；ETA=2026-12-28 13:22:45
- S2（SAC-Entropy07 / eta=0.7）：Episode 3043/4000（76.08%）；状态=running；pid=1362261；GPU=0；Reward M100=0.6833261994083073；M200=0.6824211830896352；SR M100=45.0%；成功单步时延 M100=114.53450173114503 ms；SLE_train M100=0.3340338169972157；sac_eta=0.7；alpha=0.0009999999310821295；target_entropy=1.6095049381256104；policy_entropy_mean_updates=1.0882849132313448；temp_loss_mean=3.6049082279205322；alpha_bound_hit_ratio=1.0；LR=0.0001；Batch=128；last_SR=True；last_L=113.91628884226176；速度=20.149284777855907 ep/min；ETA=2026-12-28 13:30:22
- PF（PPO-F / dual-value + asym clip）：Episode 2307/6000（38.45%）；状态=running；pid=1381674；GPU=2；Reward M100=0.6253859795557183；M200=0.6150340983324731；SR M100=54.0%；成功单步时延 M100=142.98573071875086 ms；SLE_train M100=0.36627233717671775；asym_clip_trigger=0.065673828125；typeI=0.115234375；typeII=0.087890625；grad_diff=0.07287641323637217；LR=0.00026934233558389596；rollout=971；速度=17.405875613447975 ep/min；ETA=2026-12-28 15:16:07

三、此前 D1–D4 任务进度（只读观察，未修改）
- D1：status=done；gpu=2；rows=6000/6000
- D2：status=done；gpu=2；rows=6000/6000
- D3：status=running；gpu=1；rows=4770/6000
- D4：status=running；gpu=0；rows=4894/6000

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
- 本实验最后成功推送：stage=stage_S1_ep3000；commit=cf0ac78cc5dce6133172a3be2b9316c779437e87；remote_verified=True

八、自动化/异常
- ops: status=running pid=1465252 updated=2026-12-28 12:48:52；watchdog: 2026-12-28 12:47:56 failed=0；autopilot: 2026-12-28 12:47:27 init status=running errors=0
- 运行中 jobs: [('S1', 'running', 1, 1357690), ('S2', 'running', 0, 1362261), ('PF', 'running', 2, 1381674)]
- 无作业级错误记录
