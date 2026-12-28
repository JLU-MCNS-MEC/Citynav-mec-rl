【K11-A-SAC-Entropy-PPO-F 实验进展】
北京时间：2026-12-28 10:38:02；触发：stage1_init

一、GPU资源（快照 2026-12-28 10:38:02）
- GPU0：利用率 95.0%；显存 21785.0/32607.0 MiB（free 10327.0 MiB）；本实验: 无；其他用户进程3个(13378MiB，未触碰)
- GPU1：利用率 91.0%；显存 21873.0/32607.0 MiB（free 10239.0 MiB）；本实验: 无；其他用户进程3个(13468MiB，未触碰)
- GPU2：利用率 90.0%；显存 22160.0/32607.0 MiB（free 9952.0 MiB）；本实验: 无；其他用户进程3个(13753MiB，未触碰)

二、新增三组训练进度
- S1（SAC-Entropy03 / eta=0.3）：Episode 0/4000（0.00%）；状态=pending；pid=None；GPU=None；速度=None ep/min；ETA=待启动
- S2（SAC-Entropy07 / eta=0.7）：Episode 0/4000（0.00%）；状态=pending；pid=None；GPU=None；速度=None ep/min；ETA=待启动
- PF（PPO-F / dual-value + asym clip）：Episode 0/6000（0.00%）；状态=pending；pid=None；GPU=None；速度=None ep/min；ETA=待启动

三、此前 D1–D4 任务进度（只读观察，未修改）
- D1：status=done；gpu=2；rows=6000/6000
- D2：status=running；gpu=2；rows=5847/6000
- D3：status=running；gpu=1；rows=1832/6000
- D4：status=running；gpu=0；rows=1791/6000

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
- 本实验最后成功推送：stage=task_D1_final；commit=1aa4d97a7744eca3298eaebded7a2b1443e144eb；remote_verified=True

八、自动化/异常
- ops: status=running pid=1356880 updated=2026-12-28 10:37:47；watchdog: 2026-12-28 10:37:50 failed=1；autopilot: None None status=None errors=0
- 运行中 jobs: []
- 无作业级错误记录
