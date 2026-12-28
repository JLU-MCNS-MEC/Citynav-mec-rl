【K11-A-TD3-SAC-Hyperparam 实验进展】
北京时间：2026-12-28 15:12:33；触发：startup

一、GPU 资源（快照 2026-12-28 15:12:33）
- GPU0：利用率 92.0%；显存 24512.0/32607.0 MiB（free 7600.0 MiB，温度45.0°C）；本实验: [(1639702, 8182.0), (1639700, 8182.0)]；其他用户进程2个(8037MiB，未触碰)
- GPU1：利用率 92.0%；显存 30138.0/32607.0 MiB（free 1974.0 MiB，温度46.0°C）；本实验: [(1639703, 8182.0), (1639701, 8182.0)]；其他用户进程3个(13575MiB，未触碰)
- GPU2：利用率 90.0%；显存 21825.0/32607.0 MiB（free 10287.0 MiB，温度47.0°C）；本实验: 无；其他用户进程3个(13437MiB，未触碰)

二、四组新增训练进度
T1（K11-A-TD3-T1-LR5e5-B128 / TD3）：Episode 22/5000（0.44%）；状态=running；pid=1639700；GPU=0
- 实际LR=5e-05（actor=5e-05, critic=5e-05）；实际Batch=128
- 窗口未满（<100轮），M100/M200 统计待满窗口后按严格定义给出；当前已记录22条原始训练记录。
- 当前速度=19.01 ep/min；ETA=2026-12-28 19:34:27
- TD3诊断(last)：Q均值=None；Q1=None；Q2=None；TargetQ=None；critic_loss=None；actor_loss=None；确定性max_prob均值=0.10996507694746585；exploration_noise=0.9950112528132034
T2（K11-A-TD3-T2-LR1e4-B64 / TD3）：Episode 19/5000（0.38%）；状态=running；pid=1639701；GPU=1
- 实际LR=0.0001（actor=0.0001, critic=0.0001）；实际Batch=64
- 窗口未满（<100轮），M100/M200 统计待满窗口后按严格定义给出；当前已记录19条原始训练记录。
- 当前速度=17.98 ep/min；ETA=2026-12-28 19:49:33
- TD3诊断(last)：Q均值=None；Q1=None；Q2=None；TargetQ=None；critic_loss=None；actor_loss=None；确定性max_prob均值=0.10765323325477798；exploration_noise=0.9957239309827457
S3（K11-A-SAC-S3-Eta03-AlphaMax003 / SAC）：Episode 24/4000（0.60%）；状态=running；pid=1639702；GPU=0
- 实际LR=0.0001（actor=0.0001, critic=0.0001）；实际Batch=128
- 窗口未满（<100轮），M100/M200 统计待满窗口后按严格定义给出；当前已记录24条原始训练记录。
- SAC温度/熵：当前alpha=0.0003000001306645572；alpha_max=0.003；实际策略熵(last row)=None；目标熵(last)=None；alpha上限触碰比例(last)=None；alpha_min=1e-05；alpha_lr=0.0001
- 当前速度=20.66 ep/min；ETA=2026-12-28 18:24:59
S4（K11-A-SAC-S4-Eta03-AlphaMax010 / SAC）：Episode 22/4000（0.55%）；状态=running；pid=1639703；GPU=1
- 实际LR=0.0001（actor=0.0001, critic=0.0001）；实际Batch=128
- 窗口未满（<100轮），M100/M200 统计待满窗口后按严格定义给出；当前已记录22条原始训练记录。
- SAC温度/熵：当前alpha=0.0003000001306645572；alpha_max=0.01；实际策略熵(last row)=None；目标熵(last)=None；alpha上限触碰比例(last)=None；alpha_min=1e-05；alpha_lr=0.0001
- 当前速度=18.48 ep/min；ETA=2026-12-28 18:47:45

三、异常 / 稳定性
- 无训练异常（未发现Traceback/CUDA OOM/NaN）；策略集中等学习现象作为真实结果记录，不触发自动调参或重训。
- ops: status=running pid=1641783 updated=2026-12-28 15:12:02；watchdog: 2026-12-28 15:12:27 n_failed=1；autopilot: phase=init status=running updated=2026-12-28 15:12:11 errors=0
- 运行中任务：[('T1', 1639700, 0, 14), ('T2', 1639701, 1, 12), ('S3', 1639702, 0, 14), ('S4', 1639703, 1, 11)]

四、阶段与GitHub推送
- 尚无阶段推送（将在1000轮里程碑或最终完成时自动推送）。

五、预计完成时间
- T1 K11-A-TD3-T1-LR5e5-B128：22/5000；速度=19.01 ep/min；ETA=2026-12-28 19:34:27
- T2 K11-A-TD3-T2-LR1e4-B64：19/5000；速度=17.98 ep/min；ETA=2026-12-28 19:49:33
- S3 K11-A-SAC-S3-Eta03-AlphaMax003：24/4000；速度=20.66 ep/min；ETA=2026-12-28 18:24:59
- S4 K11-A-SAC-S4-Eta03-AlphaMax010：22/4000；速度=18.48 ep/min；ETA=2026-12-28 18:47:45
- 四组训练全部完成预计：2026-12-28 19:59:33
- 说明：M100自第100轮起、M150自第150轮、M200自第200轮使用严格完整窗口；所有奖励为原始episode reward的窗口均值，未用末轮/历史最大/多个重叠平滑均值的均值替代；SLE_train为训练代理指标，不是闭环SLE。
