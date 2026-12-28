【K11-A-SAC-Entropy-PPO-F 实验进展】
北京时间：2026-12-28 12:30:30；触发：autopilot_loop

一、GPU资源（快照 2026-12-28 12:30:29）
- GPU0：利用率 92.0%；显存 24631.0/32607.0 MiB（free 7481.0 MiB）；本实验: [(1362261, 'python', 8220.0)]；其他用户进程2个(8085MiB，未触碰)
- GPU1：利用率 91.0%；显存 24573.0/32607.0 MiB（free 7539.0 MiB）；本实验: [(1357690, 'python', 8220.0)]；其他用户进程2个(8030MiB，未触碰)
- GPU2：利用率 90.0%；显存 22095.0/32607.0 MiB（free 10017.0 MiB）；本实验: [(1381674, 'python', 8194.0)]；其他用户进程3个(13707MiB，未触碰)

二、新增三组训练进度
- S1（SAC-Entropy03 / eta=0.3）：Episode 2780/4000（69.50%）；状态=running；pid=1357690；GPU=1；Reward M100=0.6612363685401279；M200=0.6732238947092504；SR M100=32.0%；成功单步时延 M100=121.4934843394513 ms；SLE_train M100=0.23252469127559508；sac_eta=0.3；alpha=0.000842186389490962；target_entropy=0.6902817487716675；policy_entropy_mean_updates=0.6491971639069644；temp_loss_mean=0.2889118924398314；alpha_bound_hit_ratio=0.0；LR=0.0001；Batch=128；速度=14.008573645472618 ep/min；ETA=2026-12-28 13:22:06
- S2（SAC-Entropy07 / eta=0.7）：Episode 2590/4000（64.75%）；状态=running；pid=1362261；GPU=0；Reward M100=0.6721596264815639；M200=0.6752884681283927；SR M100=40.0%；成功单步时延 M100=113.56097205623155 ms；SLE_train M100=0.29779512514939166；sac_eta=0.7；alpha=0.0009999999310821295；target_entropy=1.6112334728240967；policy_entropy_mean_updates=1.154746025800705；temp_loss_mean=3.146338105201721；alpha_bound_hit_ratio=1.0；LR=0.0001；Batch=128；速度=79.82718685706564 ep/min；ETA=2026-12-28 13:31:25
- PF（PPO-F / dual-value + asym clip）：Episode 1914/6000（31.90%）；状态=running；pid=1381674；GPU=2；Reward M100=0.6107711079639137；M200=0.5991800238758949；SR M100=54.0%；成功单步时延 M100=149.0995724748144 ms；SLE_train M100=0.3588440194431005；asym_clip_trigger=0.0484619140625；typeI=0.12060546875；typeII=0.052734375；grad_diff=0.05626867518367362；LR=0.0003086521630407602；rollout=1087；last_SR=True；last_L=144.61845471567543；速度=52.8896339921781 ep/min；ETA=2026-12-28 15:34:18

三、此前 D1–D4 任务进度（只读观察，未修改）
- D1：status=done；gpu=2；rows=6000/6000
- D2：status=done；gpu=2；rows=6000/6000
- D3：status=running；gpu=1；rows=4331/6000
- D4：status=running；gpu=0；rows=4403/6000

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
