【K12-Joint-A 进展汇报】北京时间：2026-12-30 17:00:32；触发：autopilot_loop；当前阶段：formal_training_complete

一、总体进度：24000/24000 episodes（100.00%）；活跃worker=0/6；待资源算法：无；全部训练ETA≈动态/待资源启动后估算（运行中按最近真实吞吐；待资源任务按同族算法实测吞吐+最快worker释放槽位假设保守估计，启动后改用实测）；含后续分析/绘图/审计/GitHub推送整体ETA≈动态。

二、六算法进度（M100/M200为严格最近100/200 episode窗口）

| 算法 | Episode/4000 | 状态 | 最近30min速度(ep/min) | M100 Reward | M200 Reward | M100 SR | M100 成功单步时延(ms) | M100 SLE_train | 平均功率(W) | 平均带宽(MHz) | PowerSat95 | BandwidthSat95 | JointSat95 | 最大节点占比 | 动作熵 | 饱和趋势 | 坍塌风险 | 算法ETA |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---:|
| PPO-Joint-A | 4000/4000 | COMPLETED | 0.00(snapshot_30.8min) | 0.7392 | 0.7374 | 53.00% | 90.84 | 0.4217 | 0.1627 | 8.956 | 24.29% | 23.34% | 7.10% | 0.566 | 0.531 | stable | no | done |
| SAC-Joint-A | 4000/4000 | COMPLETED | 10.86(snapshot_30.8min) | 0.6553 | 0.6621 | 53.00% | 120.08 | 0.3868 | 0.1227 | 7.707 | 11.42% | 26.68% | 4.06% | 0.528 | 0.506 | stable | no | done |
| DDQN-Joint-A | 4000/4000 | COMPLETED | 0.00(snapshot_30.8min) | 0.5627 | 0.5551 | 49.00% | 169.21 | 0.3034 | 0.1188 | 5.835 | 15.41% | 17.28% | 1.31% | 0.655 | 0.399 | decreasing | no | done |
| DDPG-Joint-A | 4000/4000 | COMPLETED | 0.00(snapshot_30.8min) | 0.7663 | 0.7656 | 53.00% | 80.31 | 0.4342 | 0.1684 | 9.520 | 66.82% | 84.85% | 60.58% | 0.709 | 0.318 | stable | no | done |
| DQN-Joint-A | 4000/4000 | COMPLETED | 0.00(snapshot_30.8min) | 0.4503 | 0.4629 | 50.00% | 215.18 | 0.2579 | 0.1217 | 4.610 | 22.48% | 4.96% | 0.80% | 0.569 | 0.484 | stable | no | done |
| TD3-Joint-A | 4000/4000 | COMPLETED | 0.00(snapshot_30.8min) | 0.7572 | 0.7602 | 38.00% | 75.08 | 0.3158 | 0.1732 | 9.672 | 72.78% | 91.42% | 70.87% | 0.760 | 0.280 | stable | YES | done |

各算法M200完整指标（奖励/SR/成功单步时延/SLE/平均功率/平均带宽/PowerSat95/BandwidthSat95/JointSat95/最大节点占比/动作熵）：

- PPO-Joint-A: Reward=0.7374, SR=53.00%, L=94.79ms, SLE=0.4170, MeanP=0.1625W, MeanB=8.965MHz, PowerSat95=23.78%, BandwidthSat95=25.55%, JointSat95=7.06%, MaxNodeShare=0.550, ActionEntropy=0.549（M200 n=200）
- SAC-Joint-A: Reward=0.6621, SR=54.50%, L=125.30ms, SLE=0.3913, MeanP=0.1250W, MeanB=7.680MHz, PowerSat95=12.57%, BandwidthSat95=27.36%, JointSat95=4.25%, MaxNodeShare=0.549, ActionEntropy=0.479（M200 n=200）
- DDQN-Joint-A: Reward=0.5551, SR=46.00%, L=167.77ms, SLE=0.2864, MeanP=0.1139W, MeanB=5.635MHz, PowerSat95=13.47%, BandwidthSat95=13.28%, JointSat95=3.91%, MaxNodeShare=0.647, ActionEntropy=0.413（M200 n=200）
- DDPG-Joint-A: Reward=0.7656, SR=53.00%, L=83.68ms, SLE=0.4302, MeanP=0.1676W, MeanB=9.488MHz, PowerSat95=66.66%, BandwidthSat95=84.17%, JointSat95=60.37%, MaxNodeShare=0.679, ActionEntropy=0.352（M200 n=200）
- DQN-Joint-A: Reward=0.4629, SR=50.00%, L=210.62ms, SLE=0.2631, MeanP=0.1205W, MeanB=4.581MHz, PowerSat95=22.51%, BandwidthSat95=5.51%, JointSat95=1.24%, MaxNodeShare=0.566, ActionEntropy=0.488（M200 n=200）
- TD3-Joint-A: Reward=0.7602, SR=41.50%, L=79.56ms, SLE=0.3407, MeanP=0.1737W, MeanB=9.663MHz, PowerSat95=73.29%, BandwidthSat95=91.45%, JointSat95=72.00%, MaxNodeShare=0.746, ActionEntropy=0.297（M200 n=200）

三、资源与GPU实时状态

- GPU0: util=86.0% mem_used=25122.0/32607.0MiB free=6989.0MiB temp=42.0°C power=215.67W；本实验进程: 无；其他用户进程数=5（未触碰）
- GPU1: util=88.0% mem_used=25315.0/32607.0MiB free=6797.0MiB temp=46.0°C power=191.59W；本实验进程: 无；其他用户进程数=5（未触碰）
- GPU2: util=88.0% mem_used=25514.0/32607.0MiB free=6598.0MiB temp=46.0°C power=196.88W；本实验进程: 无；其他用户进程数=5（未触碰）

四、饱和/退化趋势判断

- PPO-Joint-A: 资源上限饱和趋势：stable（M100 PowerSat95=24.3%, BandwidthSat95=23.3%, JointSat95=7.1%）；需结合projection_flag/可行下界压缩率区分被动约束与主动选择; 动作集中：M200 max_node_share=0.5498326194241218, entropy=0.5493390297178296, collapse_flag=False
- SAC-Joint-A: 资源上限饱和趋势：stable（M100 PowerSat95=11.4%, BandwidthSat95=26.7%, JointSat95=4.1%）；需结合projection_flag/可行下界压缩率区分被动约束与主动选择; 动作集中：M200 max_node_share=0.5485265964064515, entropy=0.47906365484621466, collapse_flag=False
- DDQN-Joint-A: 资源上限饱和趋势：decreasing（M100 PowerSat95=15.4%, BandwidthSat95=17.3%, JointSat95=1.3%）；需结合projection_flag/可行下界压缩率区分被动约束与主动选择; 动作集中：M200 max_node_share=0.6465281222280646, entropy=0.41252628670897634, collapse_flag=False
- DDPG-Joint-A: 资源上限饱和趋势：stable（M100 PowerSat95=66.8%, BandwidthSat95=84.9%, JointSat95=60.6%）；需结合projection_flag/可行下界压缩率区分被动约束与主动选择; 动作集中：M200 max_node_share=0.6789088173702469, entropy=0.35160538593755597, collapse_flag=False
- DQN-Joint-A: 资源上限饱和趋势：stable（M100 PowerSat95=22.5%, BandwidthSat95=5.0%, JointSat95=0.8%）；需结合projection_flag/可行下界压缩率区分被动约束与主动选择; 动作集中：M200 max_node_share=0.5664469097779683, entropy=0.48797997783625363, collapse_flag=False
- TD3-Joint-A: 资源上限饱和趋势：stable（M100 PowerSat95=72.8%, BandwidthSat95=91.4%, JointSat95=70.9%）；需结合projection_flag/可行下界压缩率区分被动约束与主动选择; 动作集中：M200 max_node_share=0.746225892460405, entropy=0.2966017056025087, collapse_flag=True

五、阶段与ETA

- 当前阶段：formal_training_complete；总进度 24000/24000（100.00%，目标每算法4000）。
- 预计训练完成：待全部/更多worker获得资源并产生稳定吞吐后估算。
- 整体ETA（含Stage4诊断、Figures1-10、最终报告/验收、GitHub推送远端验证）：动态。
- 资源等待说明：调度器每10秒重查GPU空闲显存/槽位；仅在本实验槽位<2/GPU且空闲显存达安全阈值时启动；不抢占/不触碰其他用户。

六、异常、恢复、watchdog、ops、GitHub

- ops: pid=195526, updated=2026-12-30 17:00:28; watchdog: time=2026-12-30 16:59:32, n_failed=0, anomalies=[], repairs=[]
- 最新GitHub推送: {'stage': 'Stage3_stage_ep3000', 'commit': '374a14f9fc1089035d89f1847e881f95fb3413c4', 'remote_verified': True, 'time': '2026-12-30 15:41:16'}
- 当前无新增算法/OOM/NaN异常报告。
- 最近恢复记录：
  - - 2026-12-30 16:24:29: 目标停止恢复：td3 在 Ep4000 最后检查点持久化后被 stop-watcher 发送SIGTERM；随后调度器以--resume尝试收尾时遇到工程性错误（torch RNG列表反序列化TypeError及部分GPU显存竞争OOM），未触及已保存Ep4000模型/回放/历史（history始终4000条，steps末条ep4000）；已修复j_train的RNG恢复/零循环rng_state初始化；td3 由轻量收尾脚本校验 last.pt episode=4000、stage_4000（缺失/中断时由同状态last.pt原子修复）、裁剪>4000尾记录并更新effective_config目标4000后写DONE；无训练结果/超参/奖励/种子变更，无数据混合。
  - - 2026-12-30 16:54:25: 按用户13:23指令将训练目标由6000调整为4000；sac 到达 Ep4000 且 last.pt(stage持久化) 已验证 episode=4000（历史当时末条 ep=4000），仅向本实验进程 pid=111301 发送 SIGTERM；独立调度器随后以 --resume last.pt --episodes 4000 严格裁剪>4000尾并写DONE；不改超参/奖励/种子/任务顺序。
  - - 2026-12-30 16:58:11: 目标停止恢复：sac 在 Ep4000 最后检查点持久化后被 stop-watcher 发送SIGTERM；随后调度器以--resume尝试收尾时遇到工程性错误（torch RNG列表反序列化TypeError及部分GPU显存竞争OOM），未触及已保存Ep4000模型/回放/历史（history始终4000条，steps末条ep4000）；已修复j_train的RNG恢复/零循环rng_state初始化；sac 由轻量收尾脚本校验 last.pt episode=4000、stage_4000（缺失/中断时由同状态last.pt原子修复）、裁剪>4000尾记录并更新effective_config目标4000后写DONE；无训练结果/超参/奖励/种子变更，无数据混合。
