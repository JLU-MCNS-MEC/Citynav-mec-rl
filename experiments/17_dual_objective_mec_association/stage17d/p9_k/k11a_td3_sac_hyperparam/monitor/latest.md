【K11-A-TD3-SAC-Hyperparam 实验进展】
北京时间：2026-12-28 19:24:29；触发：autopilot_loop

一、GPU 资源（快照 2026-12-28 19:24:29）
- GPU0：利用率 89.0%；显存 13910.0/32607.0 MiB（free 18202.0 MiB，温度43.0°C）；本实验: 无；其他用户进程3个(13722MiB，未触碰)
- GPU1：利用率 86.0%；显存 13680.0/32607.0 MiB（free 18432.0 MiB，温度43.0°C）；本实验: 无；其他用户进程3个(13492MiB，未触碰)
- GPU2：利用率 86.0%；显存 13597.0/32607.0 MiB（free 18515.0 MiB，温度43.0°C）；本实验: 无；其他用户进程3个(13409MiB，未触碰)

二、四组新增训练进度
T1（K11-A-TD3-T1-LR5e5-B128 / TD3）：Episode 5000/5000（100.00%）；状态=done；pid=None；GPU=0
- 实际LR=5e-05（actor=5e-05, critic=5e-05）；实际Batch=128
- Reward M100=0.5945；M200=0.6043；SR M100=36%；成功单步时延 M100=149.961 ms；SLE_train M100=0.2385；最大节点选择比例 M100=0.9535；归一化动作熵 M100=0.095
- 当前速度=20.9 ep/min；ETA=已完成
- TD3诊断(last)：Q均值=0.6819185882806778；Q1=0.690329161286354；Q2=0.6888833969831467；TargetQ=0.6898635536432266；critic_loss=0.0009204970716382377；actor_loss=-0.6869368374347686；确定性max_prob均值=1.0；exploration_noise=0.05
T2（K11-A-TD3-T2-LR1e4-B64 / TD3）：Episode 5000/5000（100.00%）；状态=done；pid=None；GPU=1
- 实际LR=0.0001（actor=0.0001, critic=0.0001）；实际Batch=64
- Reward M100=0.5945；M200=0.6043；SR M100=36%；成功单步时延 M100=149.961 ms；SLE_train M100=0.2385；最大节点选择比例 M100=0.9535；归一化动作熵 M100=0.095
- 当前速度=22.09 ep/min；ETA=已完成
- TD3诊断(last)：Q均值=0.6660501599311829；Q1=0.6729991763830185；Q2=0.6763862371444702；TargetQ=0.6797101974487305；critic_loss=0.0009000980790005997；actor_loss=-0.6717569231987；确定性max_prob均值=1.0；exploration_noise=0.05
S3（K11-A-SAC-S3-Eta03-AlphaMax003 / SAC）：Episode 4000/4000（100.00%）；状态=done；pid=None；GPU=0
- 实际LR=0.0001（actor=0.0001, critic=0.0001）；实际Batch=128
- Reward M100=0.6679；M200=0.6762；SR M100=38%；成功单步时延 M100=114.544 ms；SLE_train M100=0.2821；最大节点选择比例 M100=0.6093；归一化动作熵 M100=0.4297
- SAC温度/熵：当前alpha=0.0006559313624165952；alpha_max=0.003；实际策略熵(last row)=0.7190179725488027；目标熵(last)=0.6897878646850586；alpha上限触碰比例(last)=0.0；alpha_min=1e-05；alpha_lr=0.0001
- 当前速度=34.88 ep/min；ETA=已完成
S4（K11-A-SAC-S4-Eta03-AlphaMax010 / SAC）：Episode 4000/4000（100.00%）；状态=done；pid=None；GPU=1
- 实际LR=0.0001（actor=0.0001, critic=0.0001）；实际Batch=128
- Reward M100=0.6679；M200=0.6762；SR M100=38%；成功单步时延 M100=114.544 ms；SLE_train M100=0.2821；最大节点选择比例 M100=0.6093；归一化动作熵 M100=0.4297
- SAC温度/熵：当前alpha=0.0006559313624165952；alpha_max=0.01；实际策略熵(last row)=0.7190179725488027；目标熵(last)=0.6897878646850586；alpha上限触碰比例(last)=0.0；alpha_min=1e-05；alpha_lr=0.0001
- 当前速度=27.65 ep/min；ETA=已完成

三、异常 / 稳定性
- 无训练异常（未发现Traceback/CUDA OOM/NaN）；策略集中等学习现象作为真实结果记录，不触发自动调参或重训。
- ops: status=all_done pid=1641783 updated=2026-12-28 19:24:29；watchdog: 2026-12-28 19:22:39 n_failed=0；autopilot: phase=init status=running updated=2026-12-28 19:24:29 errors=0
- 运行中任务：[]

四、阶段与GitHub推送
- 最新成功推送：stage=stage5b_final_verification_record commit=a795feb0d6ea70131834a34e76d1de21527401bc remote_verified=True time=2026-12-28 19:14:21
- 已完成阶段/推送键：{"stage_S3_ep1000": "done", "stage_S4_ep1000": "done", "stage_T1_ep1000": "done", "stage_T2_ep1000": "done", "stage_S3_ep2000": "done", "stage_S4_ep2000": "done", "stage_T1_ep2000": "done", "stage_T2_ep2000": "done", "stage_S4_ep3000": "done", "stage_S3_ep3000": "done", "stage_T2_ep3000": "done", "stage_T1_ep3000": "done", "stage_S3_ep4000": "done", "task_S3_final": "done", "stage_S4_ep4000": "done", "task_S4_final": "done", "stage_T1_ep4000": "done", "stage_T2_ep4000": "done", "stage_T1_ep5000": "done", "task_T1_final": "done", "stage_T2_ep5000": "done", "task_T2_final": "done", "stage5_final_delivery": "done", "stage5b_final_verification_record": "done"}

五、预计完成时间
- T1 K11-A-TD3-T1-LR5e5-B128：5000/5000；速度=20.9 ep/min；ETA=已完成
- T2 K11-A-TD3-T2-LR1e4-B64：5000/5000；速度=22.09 ep/min；ETA=已完成
- S3 K11-A-SAC-S3-Eta03-AlphaMax003：4000/4000；速度=34.88 ep/min；ETA=已完成
- S4 K11-A-SAC-S4-Eta03-AlphaMax010：4000/4000；速度=27.65 ep/min；ETA=已完成
- 四组训练全部完成预计：全部训练已完成
- 说明：M100自第100轮起、M150自第150轮、M200自第200轮使用严格完整窗口；所有奖励为原始episode reward的窗口均值，未用末轮/历史最大/多个重叠平滑均值的均值替代；SLE_train为训练代理指标，不是闭环SLE。
