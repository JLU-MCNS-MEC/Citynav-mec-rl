【K11-A-Task-Scale-1500x4-And-C1-6000 + Batch128消融 实验进展】
北京时间：2026-12-29 19:30:01；触发：cron_30min

一、GPU 资源（实时快照）
- GPU0：利用率 67.0%；显存 16375.0/32607.0 MiB（free 15737.0 MiB，温度45.0°C）；本实验: b128cl:dev300:ddqn_b128:ep5500(pid3370460), b128cl:dev300:dqn_b128:ep3500(pid3370462)；其他用户进程未触碰
- GPU1：利用率 91.0%；显存 24369.0/32607.0 MiB（free 7743.0 MiB，温度47.0°C）；本实验: b128cl:dev300:ddqn_b128:ep6000(pid3370461), b128cl:dev300:dqn_b128:ep4000(pid3370463)；其他用户进程未触碰
- GPU2：利用率 87.0%；显存 24943.0/32607.0 MiB（free 7169.0 MiB，温度44.0°C）；本实验: 无；其他用户进程未触碰

二、路线A（1000×6 六算法统一C1[3500..6000]+Val-Seen 2498）
- 固定策略复用审计: PASS
- PPO：checkpoint 完整性 6/6；Dev-300 完成候选 6/6；选中 checkpoint=Ep5500；Val-Seen 状态=complete；选中ep=5500
  - C1选中指标：Dev AvgReward=0.700112 SR=50.67% L=110.123 ms SLE(aux)=0.3811
  - Val-Seen最终：AvgReward=0.6985 SR=54.12% L=112.804 ms C=5710.219 ms SLE=0.4039 来源=reused_k11a_ppo_e_lr5_val_seen_verified
- SAC：checkpoint 完整性 6/6；Dev-300 完成候选 6/6；选中 checkpoint=Ep4000；Val-Seen 状态=complete；选中ep=4000
  - C1选中指标：Dev AvgReward=0.698224 SR=40.33% L=102.212 ms SLE(aux)=0.3106
  - Val-Seen最终：AvgReward=0.6973 SR=43.67% L=106.912 ms C=4305.602 ms SLE=0.3317 来源=reused_k11a_baseline_completion_val_seen_verified
- TD3：checkpoint 完整性 6/6；Dev-300 完成候选 6/6；选中 checkpoint=Ep3500；Val-Seen 状态=complete；选中ep=3500
  - C1选中指标：Dev AvgReward=0.622921 SR=46.33% L=139.358 ms SLE(aux)=0.3181
  - Val-Seen最终：AvgReward=0.6082 SR=41.79% L=144.944 ms C=6103.170 ms SLE=0.2816 来源=reused_k11a_td3_c1_late_val_seen_verified
- DDQN：checkpoint 完整性 6/6；Dev-300 完成候选 6/6；选中 checkpoint=Ep4500；Val-Seen 状态=complete；选中ep=4500
  - C1选中指标：Dev AvgReward=0.669964 SR=49.33% L=117.216 ms SLE(aux)=0.3632
  - Val-Seen最终：AvgReward=0.6555 SR=50.08% L=125.305 ms C=6241.617 ms SLE=0.3596 来源=reused_k11a_baseline_completion_val_seen_verified
- DDPG：checkpoint 完整性 6/6；Dev-300 完成候选 6/6；选中 checkpoint=Ep6000；Val-Seen 状态=complete；选中ep=6000
  - C1选中指标：Dev AvgReward=0.689896 SR=46.67% L=113.093 ms SLE(aux)=0.3479
  - Val-Seen最终：AvgReward=0.6869 SR=45.08% L=116.096 ms C=4864.568 ms SLE=0.3330 来源=new_route_a_val_seen_20261229
- DQN：checkpoint 完整性 6/6；Dev-300 完成候选 6/6；选中 checkpoint=Ep6000；Val-Seen 状态=complete；选中ep=6000
  - C1选中指标：Dev AvgReward=0.641867 SR=52.33% L=130.167 ms SLE(aux)=0.3701
  - Val-Seen最终：AvgReward=0.6340 SR=54.80% L=138.041 ms C=7113.325 ms SLE=0.3778 来源=new_route_a_val_seen_20261229
- 路线A总体进度：13/13 主要里程碑；需新测C1候选/Val-Seen见各算法状态与活动任务

三、路线C Batch128 单变量消融（重点，三组各 fresh0→6000，共18000 episode，无闭环）
- 路线C总体训练进度：18000/18000 episodes（100.00%），已完成 3/3
| 算法/实验名 | Episode/6000 | M100 Reward | M100 SR | M100 成功单步时延(ms) | 实际Batch | 实际LR | 速度(ep/min) | 状态 | ETA |
|---|---:|---:|---:|---:|---:|---|---:|---|---|
| DDQN-D3-B128 / K11-A-DDQN-D3-B128 | 6000/6000 | 0.6402 | 55.00% | 138.816 | 128 | 0.001000 | 32.27 | DONE | 已完成 |
| DQN-B128 / K11-A-DQN-B128 | 6000/6000 | 0.6455 | 60.00% | 140.808 | 128 | 0.001000 | 19.00 | DONE | 已完成 |
| DDPG-D2-B128 / K11-A-DDPG-D2-B128 | 6000/6000 | 0.6688 | 53.00% | 123.652 | 128 | 0.000050 | 23.44 | DONE | 已完成 |

三B、路线D 补充闭环测评：DDQN-D3-B128 / Standard-DQN-B128（统一Dev-300 C1 + 完整Val-Seen 2498）
- DDQN-D3-B128：Dev-300 已完成候选 4/6；当前最优 Ep4000（AvgReward=0.652821）；C1选中=待6候选完成；Val-Seen状态=waiting_c1 完成 0/2498；Val ETA=—min
  - Ep3500: COMPLETED AvgReward=0.586742
  - Ep4000: COMPLETED AvgReward=0.652821
  - Ep4500: COMPLETED AvgReward=0.615771
  - Ep5000: COMPLETED AvgReward=0.631648
  - Ep5500: RUNNING 157/300 pid=3370460 GPU0 速度18.6任务/min ETA=7.7min
  - Ep6000: RUNNING 165/300 pid=3370461 GPU1 速度19.5任务/min ETA=6.9min
- Standard-DQN-B128：Dev-300 已完成候选 0/6；当前最优 EpNone（AvgReward=—）；C1选中=待6候选完成；Val-Seen状态=waiting_c1 完成 0/2498；Val ETA=—min
  - Ep3500: RUNNING 154/300 pid=3370462 GPU0 速度18.2任务/min ETA=8.0min
  - Ep4000: RUNNING 164/300 pid=3370463 GPU1 速度19.4任务/min ETA=7.0min
  - Ep4500: PENDING
  - Ep5000: PENDING
  - Ep5500: PENDING
  - Ep6000: PENDING
- 新增闭环整体：剩余Dev-300任务约1760，剩余Val-Seen任务约4996，总计剩余约6756；ETA=356.8min（无运行worker时待资源释放后动态估算）；不暂停1500×4，空闲资源自动启动。

四、路线B 1500×4（1500独立任务×4轮=6000 episode，六算法共36000 episode；第二优先级）
- 路线B总体训练进度：36000/36000 episodes（100.00%），已完成算法 6/6
| 算法 | Episode/6000 | 完成% | Reward M100 | SR M100 | 成功单步时延M100(ms) | 训练速度(ep/min) | 状态 | ETA |
|---|---:|---:|---:|---:|---:|---:|---|---|
| PPO | 6000/6000 | 100.00% | 0.6776 | 60.00% | 121.693 | 31.37 | DONE | 已完成 |
| SAC | 6000/6000 | 100.00% | 0.6868 | 45.00% | 114.062 | 17.02 | DONE | 已完成 |
| TD3 | 6000/6000 | 100.00% | 0.5994 | 36.00% | 141.629 | 23.44 | DONE | 已完成 |
| DDQN | 6000/6000 | 100.00% | 0.6151 | 56.00% | 144.105 | 19.79 | DONE | 已完成 |
| DDPG | 6000/6000 | 100.00% | 0.6979 | 53.00% | 111.335 | 15.90 | DONE | 已完成 |
| DQN | 6000/6000 | 100.00% | 0.6303 | 56.00% | 141.353 | 18.02 | DONE | 已完成 |

五、当前活动任务 / 等待任务
- GPU0: b128cl:dev300:ddqn_b128:ep5500 pid=3370460 kind=dev300 attempts=1 ep=None
- GPU1: b128cl:dev300:ddqn_b128:ep6000 pid=3370461 kind=dev300 attempts=1 ep=None
- GPU0: b128cl:dev300:dqn_b128:ep3500 pid=3370462 kind=dev300 attempts=1 ep=None
- GPU1: b128cl:dev300:dqn_b128:ep4000 pid=3370463 kind=dev300 attempts=1 ep=None
- 等待队列: b128cl:dev300:dqn_b128:ep4500(PENDING), b128cl:dev300:dqn_b128:ep5000(PENDING), b128cl:dev300:dqn_b128:ep5500(PENDING), b128cl:dev300:dqn_b128:ep6000(PENDING)

六、异常 / 恢复 / GitHub同步
- ops pid=3268760 updated=2026-12-29 19:29:15；watchdog state=2026-12-29 19:27:01 n_failed=3
- 优先级策略：{"tier1": ["routeA_evals", "routeC_batch128"], "tier2": ["routeB_1500x4"], "no_new_routeB_before_all_b128_started": true, "paused_status": "PAUSED_FOR_PRIORITY"}
- GitHub最近推送：stage=stage4_route_b_ep4500 commit=793342c3ef58d15b9cff8985815b7a48cd9d1298 remote_verified=True time=2026-12-29 16:49:33
- 未触碰其他用户/其他实验；本报告数值由原始日志实时重算；训练M100/M200为严格完整滚动窗口；PAUSED_FOR_PRIORITY不计为训练异常。

七、预计完成时间（分项）
- 路线C Batch128三组：全部完成
- 路线B 1500×4：当前运行0组、已安全暂停0组、待启动/等待资源0组；暂停组需待路线A/C释放约束容量后自动恢复，预计完成时间随资源释放动态更新
- 路线A：全部C1/Val-Seen里程碑已完成
- 新增B128闭环ETA：剩余约6756任务；ETA=356.8min（按运行中worker速度/资源释放动态更新）。
- 全部实验整体ETA：路线A与Batch128主线已完成；新增B128闭环、1500×4及总最终报告/验收/推送/清理全部完成前不会停止；当前活跃GPU任务4/6。
