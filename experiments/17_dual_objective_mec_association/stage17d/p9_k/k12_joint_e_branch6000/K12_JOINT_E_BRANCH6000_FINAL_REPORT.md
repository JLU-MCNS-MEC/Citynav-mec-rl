# K12-Joint-E-Branch-6000 最终实验报告

- 生成时间：2027-01-01 04:16:52（北京时间）
- 运行状态：DDQN-Branch续训、DQN-Branch新训练、Dev-300 C1、Val-Seen、六算法对比、11组图及报告全部完成；进度：新增训练8000/8000、Dev-300 3600/3600、Val-Seen 2×2498；当前阶段：最终报告已生成；ETA：最终GitHub推送/远端验证后结束。
- 实验目录：`/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_branch6000`；分支：`exp/citynav-mec-fixed50m-topdown`。

## 结论摘要（先结论后展开）

- **问题1**：结论：4000→6000续训对训练奖励与时延有中等正收益，但未产生优于原始Ep4000的C1部署checkpoint。5501–6000 相比 3501–4000：Reward +0.030021，SR -2.8000pp，成功单步时延 -11.2058 ms，SLE_train -0.008146；4501–5000窗口表现最好（Reward峰值0.735832），5501–6000较其回落；Dev-300 C1最终仍选中原始Ep4000（Ep4500/5000/5500/6000的Dev-300平均奖励均低于Ep4000），Val-Seen部署即原始Ep4000策略，故续训收益有限。 相对DDQN-Original last500：ΔReward +0.166834，ΔSR -1.8000pp，Δ单步时延 -73.0280 ms，ΔSLE_train +0.072208。
- **问题2**：DDQN-Branch后期稳定性：last500−prev500 Reward -0.012308，M200最后1000轮斜率 -0.00001745/ep，M200最大回撤 0.045524，best500−last500 0.017557，硬坍塌判定=False。结论：训练未发生硬坍塌/发散，但后期呈平台并温和回落，C1仍选Ep4000说明后期未带来更优策略；详见12窗口表。
- **问题3**：DQN-Branch vs DQN-Original last500：DQN-Branch Reward=0.705082、SR=53.8000%、单步时延=107.0109 ms；DQN-Original Reward=0.458966、SR=45.6000%、时延=213.8397 ms；ΔReward=+0.246116，ΔSR=+8.2000pp，Δ时延=-106.8288 ms。Q稳定性：DQN last500 q_std=0.066986、td_abs_mean=0.011756、td_p95=0.033151、loss_q=0.00014892。结论：Action Branching下的DQN-Branch相对DQN-Original大幅提升并消除其低性能退化（Reward、SR、时延、SLE_train全面改善），Q/TD/loss保持低位且无NaN/Inf/Q发散；与DDQN-Branch最后500轮相比，DQN-Branch SR高3.2pp，但Reward低0.013192、单步时延高5.581ms、SLE_train低0.017941，Q/TD稳定性略逊。
- **问题4**：Double DQN vs DQN Q稳定性（最后500轮）：DDQN q_std=0.057475、q_abs_max=1.246011、td_abs=0.008906、td_p95=0.026561、loss_q=0.00009024、online-target动作一致率=0.3436、online_target_mae_feasible=0.003538；DQN q_std=0.066986、q_abs_max=1.261957、td_abs=0.011756、td_p95=0.033151、loss_q=0.00014892。结论：Double DQN在Q/TD稳定性指标上更优（TD P95、TD abs、loss_q、q_std、q_abs_max均更低），但Val-Seen上DQN-Branch SR更高、Reward/SLE更低，说明Q/TD更稳不等价于闭环综合最优。
- **问题5**：结论：Action Branching带来显著改善，DQN线幅度更大。DDQN-Branch vs DDQN-Original ΔReward +0.166834、ΔSR -1.8000pp、Δ单步时延 -73.0280 ms、ΔSLE_train +0.072208；DQN-Branch vs DQN-Original ΔReward +0.246116、ΔSR +8.2000pp、Δ时延 -106.8288 ms、ΔSLE_train +0.171863。
- **问题6**：结论：MEC关联分散合理（DDQN/DQN last500 node_entropy_norm 0.5301/0.5435，max_node_share 0.5207/0.5115，无被忽略节点），但功率与带宽明显偏向高档位（DDQN top2功率档位合计约66.1%、top2带宽档位合计约64.6%；DQN约58.8%/59.4%），JointSat95较高（DQN 12.83%、DDQN 16.72%），与降时延优先一致但资源效率有改进空间，未发生单档位>95%的分支坍塌。明细：DDQN last500 power_slot_share=[0.14563345633456334, 0.1929752630859642, 0.32723793904605714, 0.33415334153341536]，bandwidth_slot_share=[0.027169605029383627, 0.07503075030750307, 0.0920049200492005, 0.15932759327593277, 0.26010660106601063, 0.38636053027196937]，MEC max_node_share=0.5207，node_entropy_norm=0.5301，ignored_nodes=[]；DQN last500 power_slot_share=[0.18649255827014882, 0.22510530749789384, 0.27208649255827017, 0.31631564167368714]，bandwidth_slot_share=[0.037545633249087336, 0.093681550126369, 0.15669755686604886, 0.11822521763549565, 0.22839090143218196, 0.3654591406908172]，MEC max_node_share=0.5115，node_entropy_norm=0.5435，ignored_nodes=[]。
- **问题7**：DDQN-Branch C1最佳checkpoint：Ep4000（Dev-300 Avg Reward=0.74364212，SR=53.6667%，单步时延=88.7743 ms，SLE=0.42947167）；DQN-Branch C1最佳checkpoint：Ep5500（Dev-300 Avg Reward=0.73554051，SR=56.3333%，单步时延=93.1747 ms，SLE=0.44523435）。
- **问题8**：Val-Seen：DDQN-Branch Reward=0.7325142559，SR=51.441153%，单步时延=93.445395 ms，累积时延=4633.032894 ms，SLE=0.4062554056；DQN-Branch Reward=0.7144708980，SR=53.122498%，单步时延=99.351799 ms，累积时延=5198.222702 ms，SLE=0.4124741260。
- **问题9**：训练奖励排名：DDPG-2×256 (0.790536) > TD3-2×256 (0.783970) > SAC-Hybrid (0.755168) > PPO-2×256 (0.753205) > DDQN-Branch (0.718274) > DQN-Branch (0.705082)；闭环奖励排名：DDPG-2×256 (0.810532) > TD3-2×256 (0.798665) > SAC-Hybrid (0.785205) > PPO-2×256 (0.768383) > DDQN-Branch (0.732514) > DQN-Branch (0.714471)；两者排序一致。
- **问题10**：六算法中 Val Avg Reward 排名：DDPG-2×256 (0.810532) > TD3-2×256 (0.798665) > SAC-Hybrid (0.785205) > PPO-2×256 (0.768383) > DDQN-Branch (0.732514) > DQN-Branch (0.714471)；Val SLE 排名：DDPG-2×256 (0.459607) > PPO-2×256 (0.436827) > DQN-Branch (0.412474) > DDQN-Branch (0.406255) > SAC-Hybrid (0.385115) > TD3-2×256 (0.361040)。DDPG Val Reward排名=1，SLE排名=1，结论：DDPG在Val平均奖励与SLE上均为严格第1（两项均领先第2名），是六算法中综合性能最佳；但DDPG资源代价最高（Mean P 0.199512W、Mean B 10.000000MHz、JointSat95 99.35%、平均任务总能耗20524J）。
- **问题11**：结论：两者仅适合作为离散Action Branching与Q稳定性对照的次级/专项基线，数据不支持作为主性能基线。DDQN-Branch Val Reward排名=5/6、SLE排名=4/6，Val Reward=0.732514、SR=51.44%、单步时延93.45ms、SLE=0.406255；DQN-Branch Reward排名=6/6、SLE排名=3/6，Val Reward=0.714471、SR=53.12%、单步时延99.35ms、SLE=0.412474。两者Reward排末两位；DQN-Branch SR更高且资源更省（Mean P 0.138328W、Mean B 7.527648MHz、JointSat95 11.09%），DDQN-Branch奖励更高/时延更低（Mean P 0.167727W、B 7.747508MHz、JointSat95 19.23%）。若论文主表为综合性能，可将其作为离散资源档位/分支Q学习对照基线单独列出，不与DDPG等连续控制算法混用同一基线口径。
- **问题12**：结论：以Val Reward与SLE为主要目标，当前更适合作为改进基础的是DDPG-2×256（Val Reward/SLE均排名第1：0.810532/0.459607），其同时拥有最高训练last500奖励但资源饱和度近满载（JointSat95 99.35%），因此最值得改进的方向是保持其奖励/SLE优势的同时降低功率、带宽饱和度与能耗。若研究主线限定为离散Action Branching，则DDQN-Branch在离散线Val Reward(0.732514)与单步时延(93.45ms)更优，DQN-Branch在SR(53.12%)与SLE(0.412474)略高，可按目标二选一；整体改进起点仍为DDPG。
- **问题13**：结论：现有结果中离散分支算法Val Reward（DDQN 0.732514、DQN 0.714471）低于PPO/DDPG/TD3连续控制对照（0.768383/0.810532/0.798665），SLE（0.406255/0.412474）低于DDPG(0.459607)与PPO(0.436827)但DDQN/DQN高于TD3(0.361040)。这些差异不能直接归因为资源离散化：两者的算法族、目标机制（Q学习 vs 策略梯度）、探索、replay等均不同，且本次未新增固定资源、连续化或改档位对照实验；离散化仅是相关观察，不是已识别的因果效应。

### 核心结果一句话

DDQN-Branch Ep4000→6000 续训（前缀ep1-4000逐行未变）；DQN-Branch fresh Ep0→6000；C1选中 DDQN Ep4000、DQN Ep5500；Val-Seen DDQN Reward=0.732514/SR=51.44%/L=93.45ms/SLE=0.406255，DQN Reward=0.714471/SR=53.12%/L=99.35ms/SLE=0.412474；六算法可用=['PPO-2×256', 'DDPG-2×256', 'TD3-2×256', 'SAC-Hybrid', 'DDQN-Branch', 'DQN-Branch']，缺失=[]。

---

## 1. 本次实验目标与配置

- 路线A DDQN-Branch：从原K12-Joint-E DDQN-Branch Ep4000完整checkpoint续训至Ep6000（新增Ep4001–6000共2000轮），保留true Double DQN目标。
- 路线B DQN-Branch：相同Action Branching网络/超参数/状态空间/联合动作空间/mask/奖励/环境/replay/epsilon/LR/优化器/种子，从Ep0全新训练6000轮；唯一算法机制差异为标准DQN target-network max over feasible next actions。
- 共同配置：state_dim=159；BranchQNet 159→256→256 ReLU；21 heads(V1+MEC10+Power4+BW6)→240联合Q，action_id=24m+6p+b；P slots [0.05,0.10,0.15,0.20]W；B slots [2,4,5,6,8,10]MHz；K10-A奖励(0.1/0.9,d_ref400ms,gamma1)；seed42；batch128；replay50000；warmup2000；update_every4；n_step5；target_sync_steps200；grad_clip1.0；epsilon1.0→0.05 over4000；LR1e-4→3e-5 over4000；save_every100；checkpoint候选3500/4000/4500/5000/5500/6000。

## 2. 现有实现核查（Stage0）

- 预训练验证：12/12 PASS，all_passed=True；覆盖online/target不同argmax样本下DDQN/DQN目标差异、240动作编解码双射、资源档位/MEC映射、无效MEC mask、终止不bootstrap、无可行动作无NaN/Inf、网络结构与参数量一致(True)、同种子初始化一致、训练与确定性评测动作映射一致。
- 架构与动作映射：`audit/ddqn_branch_architecture.md`、`audit/action_mapping_audit.json`、`audit/action_mapping_240.csv`、`audit/network_parameter_count.csv`（单个BranchQNet参数量112149）。
- 超参数比较：`audit/hyperparameter_comparison.csv`；DDQN与DQN除目标值计算机制及身份/续训元数据外所有超参数完全一致。

## 3. DDQN-Branch完整断点恢复审计

- 源checkpoint `/data/citynav_mec/runs/p9_k/k12_joint_e/runs/K12-Joint-E-DDQN-Branch/stage_4000.pt`，SHA256 `31d63460d862aa13aba32d6c7939206e460fd933cd9f34dca4ce5a1a8b935060`，大小 208828291 bytes。
- 完整状态：policy keys=['q', 'qt']，optimizer keys=['opt']，counters={'critic_updates': 68701, 'actor_updates': 0, 'target_updates': 343}，replay size/ptr=50000/26806，nstep n=5，hist_sr len=100，RNG keys=['cuda', 'numpy', 'python', 'rng', 'torch']，epsilon=0.050000000000000044，lr={'lr_actor': 2.9999999999999997e-05, 'lr_critic': 2.9999999999999997e-05, 'lr_alpha': None, 'learning_rate': 2.9999999999999997e-05}。
- stage_4000.pt vs last.pt 全状态差异=[]；严格CPU加载={'policy_keys': ['q', 'qt'], 'optimizer_state_len': 12, 'replay_size': 50000, 'replay_ptr': 26806, 'replay_rng_present': True, 'nstep_buf_len': 0, 'q_vs_target_max_abs_diff': 0.0016490072011947632, 'critic_updates_loaded': 68701, 'target_updates_loaded': 343, 'lr_after_load': {'lr_actor': 2.9999999999999997e-05, 'lr_critic': 2.9999999999999997e-05, 'lr_alpha': None, 'learning_rate': 2.9999999999999997e-05}, 'epsilon_loaded': 0.050000000000000044, 'epsilon_scheduled_ep4001': 0.05, 'lr_scheduled_ep4001': 2.9999999999999997e-05, 'hist_sr_loaded_len': 100, 'continuity_ok': True}。
- Ep1–4000历史逐行未变且与映射一致；last500参考复算: {"n": 500, "reward_mean": 0.6882533926439623, "sr": 0.534, "success_single_step_latency_ms": 112.63543187531434, "success_cumulative_latency_ms": 5290.84381990251, "sle_train": 0.39866852860180985, "mean_power_w": 0.1356147895133252, "mean_bandwidth_mhz": 7.425294589807874}；配置差异仅终止/身份元数据：`only termination/start/checkpoint-list/identity metadata changed; all algorithm hyperparameters identical`。

## 4. DDQN-Branch续训4001–6000执行过程

- 从Ep4000完整状态恢复，首个新训练Episode=4001，不重复4000；复制Ep1–4000前缀逐字节一致；加载q/qt/opt/counters/replay(50000,ptr26806)/nstep/hist_sr/RNG；epsilon=0.05与LR=3e-5在4000→4001连续；保存stage4500/5000/5500/6000+last.pt，保留原始stage3500/4000。
- 运行日志与checkpoint: `training/checkpoint_manifest.json`、`training/prefix_history_verify_ddqn_branch.json`、服务器运行目录。

## 5. DDQN-Branch续训前后效果对比

| 区间 | Avg Reward | SR% | 成功单步L(ms) | 成功累积L(ms) | SLE_train | Mean P(W) | Mean B(MHz) | JointSat95 | Epsilon均值 | TD abs均值 | Q std |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3501-4000 | 0.68825339 | 53.4000 | 112.6354 | 5290.84 | 0.39866853 | 0.135615 | 7.4253 | 10.29% | 0.109271 | 0.010220 | 0.065846 |
| 4501-5000 | 0.73583163 | 55.6000 | 94.7946 | 4665.55 | 0.43741192 | 0.146748 | 7.9629 | 19.41% | 0.050000 | 0.009391 | 0.059372 |
| 5501-6000 | 0.71827418 | 50.6000 | 101.4296 | 4889.79 | 0.39052237 | 0.143492 | 7.8708 | 16.72% | 0.050000 | 0.008906 | 0.057475 |

- 3501–4000 → 4501–5000 Δ: {"avg_reward": 0.04757823408493489, "sr_pct": 2.200000000000003, "success_single_step_latency_ms": -17.84080071689972, "sle_train": 0.038743387819013486, "td_error_abs_mean": -0.0008282009577378624, "q_std": -0.006473938763141632}
- 3501–4000 → 5501–6000 Δ: {"avg_reward": 0.030020788328618875, "sr_pct": -2.8000000000000043, "success_single_step_latency_ms": -11.205807354220383, "sle_train": -0.00814615611907532, "td_error_abs_mean": -0.0013132009506225586, "q_std": -0.008371107131242755}

## 6. DQN-Branch全新训练过程与改进效果

- Ep1–6000 fresh seed42，随机初始化BranchQNet，无任何DDQN权重加载；标准DQN target max更新；12窗口及checkpoint保存完整。
- 与DQN-Original last500对比：

| 指标 | DQN-Branch 5501-6000 | DQN-Original last500 | Δ(Branch−Original) |
|---|---:|---:|---:|
| Avg Reward | 0.70508231 | 0.45896612 | +0.246116 |
| SR% | 53.8000 | 45.6000 | +8.2000pp |
| 成功单步L(ms) | 107.0109 | 213.8397 | -106.8288 |
| SLE_train | 0.40846332 | 0.23660051 | +0.171863 |

## 7. 两种算法最后500轮训练指标与基线对比

| 算法 | Reward | SR% | 成功单步L(ms) | SLE_train | Mean P(W) | Mean B(MHz) | JointSat95 | Q mean | Q std | TD abs | TD P95 | loss_q | online-target一致率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DDQN-Branch | 0.71827418 | 50.6000 | 101.4296 | 0.39052237 | 0.143492 | 7.8708 | 16.72% | 0.949039 | 0.057475 | 0.008906 | 0.026561 | 0.00009024 | 0.3436 |
| DQN-Branch | 0.70508231 | 53.8000 | 107.0109 | 0.40846332 | 0.137486 | 7.6904 | 12.83% | 0.986685 | 0.066986 | 0.011756 | 0.033151 | 0.00014892 | 0.3838 |

- 基线 last500：DDQN-Original Reward=0.551440、SR=52.4000%、单步时延=174.4576 ms；DQN-Original Reward=0.458966、SR=45.6000%、单步时延=213.8397 ms。

## 8. 训练专项诊断（Q值/TD/Q loss/Epsilon/联合动作覆盖/MEC/功率带宽分支）

- DDQN-Branch last500：q_mean=0.949039，q_std=0.057475，q_abs_max=1.246011，q_action_range=0.028434，TD abs=0.008906，TD P95=0.026561，loss_q=0.00009024，grad_q=0.012829，epsilon=0.050000，online-target动作一致率=0.3436，online-target选取MAE=0.003319，联合动作覆盖=0.073283，可行动作覆盖=0.074300。
- DQN-Branch last500：q_mean=0.986685，q_std=0.066986，q_abs_max=1.261957，q_action_range=0.040328，TD abs=0.011756，TD P95=0.033151，loss_q=0.00014892，grad_q=0.023710，epsilon=0.050000，联合动作覆盖=0.074925，可行动作覆盖=0.075935。
- 分支分布(last500)：DDQN power_slot_share=[0.14563345633456334, 0.1929752630859642, 0.32723793904605714, 0.33415334153341536]，bandwidth_slot_share=[0.027169605029383627, 0.07503075030750307, 0.0920049200492005, 0.15932759327593277, 0.26010660106601063, 0.38636053027196937]，max_node_share=0.5207，node_entropy_norm=0.5301，ignored_nodes=[]；DQN power_slot_share=[0.18649255827014882, 0.22510530749789384, 0.27208649255827017, 0.31631564167368714]，bandwidth_slot_share=[0.037545633249087336, 0.093681550126369, 0.15669755686604886, 0.11822521763549565, 0.22839090143218196, 0.3654591406908172]，max_node_share=0.5115，node_entropy_norm=0.5435，ignored_nodes=[]。
- 分支坍塌判定：DDQN power_single_slot>95%=False，bandwidth_single_slot>95%=False；DQN power=False，bandwidth=False。
- 相关性(last1000)：DDQN {"corr_reward_sr": 0.719803246452957, "corr_reward_latency": -1.0, "corr_sr_latency": null}；DQN {"corr_reward_sr": 0.7010938774511457, "corr_reward_latency": -0.9999999999999992, "corr_sr_latency": null}。历史未保存的逐Episode MEC推理/UAV编码时延字段未虚构。

## 9. Dev-300 C1 12个候选checkpoint筛选结果

| 算法 | Ep | Avg Reward | SR% | 单步L(ms) | 累积L(ms) | SLE | Mean P(W) | Mean B(MHz) | JointSat95 | 平均总能耗(J) | 最大总能耗(J) | TX能耗(J) | 约束违反 | Selected |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| DDQN-Branch | 4000 | 0.74364212 | 53.6667 | 88.7743 | 3992.26 | 0.42947167 | 0.167606 | 7.9302 | 21.41% | 17871.51 | 56397.34 | 0.9215 | 0 | True |
| DDQN-Branch | 4500 | 0.73693998 | 52.6667 | 93.2120 | 4335.95 | 0.41621040 | 0.141757 | 8.3416 | 24.86% | 18272.06 | 56236.88 | 0.8314 | 0 | False |
| DDQN-Branch | 5000 | 0.73684954 | 53.3333 | 93.2488 | 4342.98 | 0.42143481 | 0.136835 | 7.8091 | 14.62% | 18477.26 | 56698.84 | 0.7709 | 0 | False |
| DDQN-Branch | 5500 | 0.73569524 | 52.3333 | 95.4097 | 4114.95 | 0.41098838 | 0.143068 | 8.0565 | 14.03% | 17999.86 | 55934.95 | 0.7923 | 0 | False |
| DDQN-Branch | 3500 | 0.71949385 | 55.0000 | 101.2827 | 4529.59 | 0.42466260 | 0.156518 | 7.2541 | 6.63% | 17807.47 | 57299.43 | 1.0275 | 0 | False |
| DDQN-Branch | 6000 | 0.71219653 | 53.3333 | 105.7777 | 4642.82 | 0.40640004 | 0.143873 | 6.8870 | 7.68% | 17936.36 | 56755.25 | 0.9131 | 0 | False |
| DQN-Branch | 5500 | 0.73554051 | 56.3333 | 93.1747 | 4480.27 | 0.44523435 | 0.146302 | 7.7174 | 13.52% | 17721.26 | 58222.00 | 0.8640 | 0 | True |
| DQN-Branch | 5000 | 0.72703492 | 54.0000 | 97.8248 | 4806.51 | 0.42114283 | 0.137700 | 8.0010 | 12.83% | 16799.19 | 56674.22 | 0.8079 | 0 | False |
| DQN-Branch | 6000 | 0.72122557 | 54.3333 | 101.0145 | 4928.81 | 0.41984305 | 0.148361 | 7.5598 | 11.32% | 18246.27 | 57254.11 | 0.9599 | 0 | False |
| DQN-Branch | 4500 | 0.70604888 | 53.6667 | 105.4358 | 5018.04 | 0.40935292 | 0.153164 | 7.2998 | 14.56% | 16800.38 | 57729.04 | 1.0174 | 0 | False |
| DQN-Branch | 4000 | 0.68621140 | 57.0000 | 118.1001 | 5484.17 | 0.41853665 | 0.143052 | 7.0222 | 11.00% | 17721.20 | 57180.79 | 0.9787 | 0 | False |
| DQN-Branch | 3500 | 0.61271491 | 51.3333 | 147.6935 | 6777.46 | 0.34274731 | 0.129185 | 5.7216 | 2.33% | 17187.54 | 60455.45 | 1.1249 | 0 | False |

- 审计：`dev300/checkpoint_audit.json` all_12_ok=True；C1规则严格为max Dev-300 mean K10-A reward，平局依次SR高→单步时延低→Ep小；未用SLE/Val-Seen选点。
- **DDQN-Branch选中 Ep4000**（SHA256 `31d63460d862aa13aba32d6c7939206e460fd933cd9f34dca4ce5a1a8b935060`）；**DQN-Branch选中 Ep5500**（SHA256 `672fdf9d0bf534409d24108fe009ad5758318308ed8959d573f053e6246b23ba`）。

## 10. Val-Seen 完整2498任务测试结果

| 算法 | Ckpt Ep | Avg Reward | SR% (成功/失败) | 成功单步L(ms) | 成功累积L(ms) | SLE | 独立SLE | SLE公式误差 |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| DDQN-Branch | 4000 | 0.7325142559 | 51.441153% (1285/1213) | 93.445395 | 4633.032894 | 0.4062554056 | 0.4062554056 | 0.000000000000 |
| DQN-Branch | 5500 | 0.7144708980 | 53.122498% (1327/1171) | 99.351799 | 5198.222702 | 0.4124741260 | 0.4124741260 | 0.000000000000 |

### DDQN-Branch Val-Seen详细指标

- 导航步数均值=73.4824；MEC有效服务次数总=183559，均值=73.4824，零服务任务=0；终止原因={"success": 1285, "premature_stop": 175, "out_of_bounds": 855, "step_cap": 183}
- 时延分解(任务等权all)：通信上行=83.852122 ms，MEC推理=5.780328 ms，UAV编码=7.664743 ms，服务总=97.300843 ms。
- 资源(任务等权)：Mean P=0.167727 W，Mean B=7.747508 MHz，JointSat95=19.23%，JointExactMax=19.23%，平均上行速率=66127060.198 bps，平均上行时延=83.852122 ms。
- 步级精确(服务步183559)：P P10/P50/P90/P95=0.0500/0.2000/0.2000/0.2000 W；B P10/P50/P90/P95=5.0000/8.0000/10.0000/10.0000 MHz；JointSat95=16.81%。
- 能耗(任务等权all)：平均总=20056.9436 J，最大总=57428.7526 J，成功均值=12630.5001 J，失败均值=27924.1982 J，TX=1.046557 J，编码=8.4484 J，悬停=1274.1338 J，运动=18773.3108 J，最低剩余=302571.25 J，最大电池使用=15.9524%。
- 约束计数：{"power_oob_steps_step_level": 0, "bandwidth_oob_steps_step_level": 0, "power_bandwidth_oob_steps_task_sum": 0, "invalid_mec_action_count": 0, "projection_flag_steps": 0, "resource_constraint_active_steps": 40722, "candidate_energy_infeasible_events": 0, "candidate_deadline_infeasible_events": 0, "energy_budget_violation_count": 0, "energy_budget_violation_tasks": 0, "energy_related_failure_tasks": 0, "deadline_violation_count": 0, "no_feasible_mec_count_task_sum": 0, "step_deadline_invalid": 0, "step_energy_invalid": 0, "step_coverage_invalid": 0, "step_level_projection": 0, "step_level_resource_constraint_active": 40722}

### DQN-Branch Val-Seen详细指标

- 导航步数均值=76.1277；MEC有效服务次数总=190167，均值=76.1277，零服务任务=0；终止原因={"success": 1327, "premature_stop": 208, "out_of_bounds": 702, "step_cap": 261}
- 时延分解(任务等权all)：通信上行=90.821564 ms，MEC推理=7.577421 ms，UAV编码=7.664743 ms，服务总=106.067378 ms。
- 资源(任务等权)：Mean P=0.138328 W，Mean B=7.527648 MHz，JointSat95=11.09%，JointExactMax=11.09%，平均上行速率=62553695.205 bps，平均上行时延=90.821564 ms。
- 步级精确(服务步190167)：P P10/P50/P90/P95=0.0500/0.1500/0.2000/0.2000 W；B P10/P50/P90/P95=4.0000/8.0000/10.0000/10.0000 MHz；JointSat95=7.53%。
- 能耗(任务等权all)：平均总=20936.6192 J，最大总=59238.4305 J，成功均值=13047.7044 J，失败均值=29876.4910 J，TX=1.019970 J，编码=8.7525 J，悬停=1486.6658 J，运动=19440.1767 J，最低剩余=300761.57 J，最大电池使用=16.4551%。
- 约束计数：{"power_oob_steps_step_level": 0, "bandwidth_oob_steps_step_level": 0, "power_bandwidth_oob_steps_task_sum": 0, "invalid_mec_action_count": 0, "projection_flag_steps": 0, "resource_constraint_active_steps": 46415, "candidate_energy_infeasible_events": 0, "candidate_deadline_infeasible_events": 0, "energy_budget_violation_count": 0, "energy_budget_violation_tasks": 0, "energy_related_failure_tasks": 0, "deadline_violation_count": 0, "no_feasible_mec_count_task_sum": 0, "step_deadline_invalid": 0, "step_energy_invalid": 0, "step_coverage_invalid": 0, "step_level_projection": 0, "step_level_resource_constraint_active": 46415}

## 11. 六算法统一对比（原始记录全精度重算）

- 可用算法：['ppo', 'ddpg', 'td3', 'sac_hybrid', 'ddqn_branch', 'dqn_branch']；缺失：[]；Val-Seen manifest SHA256=`2da3781677e1376c7ff37ee029956c3a8d54aa0a85f81feca5858fe611123446`；任务ID一致核验=True（缺失算法不伪造）。

| 算法 | Ckpt Ep | Val Reward | Val SR% | 单步L(ms) | 累积L(ms) | SLE | Mean P(W) | Mean B(MHz) | JointSat95 | 平均总能耗(J) | TX能耗(J) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO-2×256 | 6000 | 0.7683827998 | 53.522818 | 81.710507 | 3988.402674 | 0.4368272082 | 0.182926 | 9.112499 | 7.32% | 19646.2067 | 0.98691496 |
| DDPG-2×256 | 5000 | 0.8105321431 | 53.642914 | 63.648918 | 3233.138918 | 0.4596070904 | 0.199512 | 10.000000 | 99.35% | 20524.2112 | 0.81445017 |
| TD3-2×256 | 5500 | 0.7986653461 | 42.033627 | 62.697571 | 2400.976712 | 0.3610396270 | 0.180061 | 9.999853 | 79.02% | 15365.8057 | 0.53626277 |
| SAC-Hybrid | 3500 | 0.7852050146 | 45.596477 | 69.060073 | 3113.284606 | 0.3851146110 | 0.152986 | 8.545063 | 0.53% | 17313.3384 | 0.59340590 |
| DDQN-Branch | 4000 | 0.7325142559 | 51.441153 | 93.445395 | 4633.032894 | 0.4062554056 | 0.167727 | 7.747508 | 19.23% | 20056.9436 | 1.04655743 |
| DQN-Branch | 5500 | 0.7144708980 | 53.122498 | 99.351799 | 5198.222702 | 0.4124741260 | 0.138328 | 7.527648 | 11.09% | 20936.6192 | 1.01997011 |

### 六算法独立排名

| 指标 | 排名 |
|---|---|
| 最后500轮训练奖励 | DDPG-2×256 (0.790536) > TD3-2×256 (0.783970) > SAC-Hybrid (0.755168) > PPO-2×256 (0.753205) > DDQN-Branch (0.718274) > DQN-Branch (0.705082) |
| 最后500轮训练SR | DQN-Branch (53.800000) > DDPG-2×256 (51.800000) > SAC-Hybrid (51.800000) > DDQN-Branch (50.600000) > PPO-2×256 (50.200000) > TD3-2×256 (40.000000) |
| 最后500轮训练单步时延 | TD3-2×256 (67.272039) > DDPG-2×256 (70.794845) > SAC-Hybrid (83.471167) > PPO-2×256 (86.137803) > DDQN-Branch (101.429625) > DQN-Branch (107.010891) |
| Dev-300 C1平均奖励 | DDPG-2×256 (0.813591) > TD3-2×256 (0.799746) > SAC-Hybrid (0.784182) > PPO-2×256 (0.769348) > DDQN-Branch (0.743642) > DQN-Branch (0.735541) |
| Val-Seen平均奖励 | DDPG-2×256 (0.810532) > TD3-2×256 (0.798665) > SAC-Hybrid (0.785205) > PPO-2×256 (0.768383) > DDQN-Branch (0.732514) > DQN-Branch (0.714471) |
| Val-Seen SR | DDPG-2×256 (0.536429) > PPO-2×256 (0.535228) > DQN-Branch (0.531225) > DDQN-Branch (0.514412) > SAC-Hybrid (0.455965) > TD3-2×256 (0.420336) |
| Val成功单步时延 | TD3-2×256 (62.697571) > DDPG-2×256 (63.648918) > SAC-Hybrid (69.060073) > PPO-2×256 (81.710507) > DDQN-Branch (93.445395) > DQN-Branch (99.351799) |
| Val成功累积时延 | TD3-2×256 (2400.976712) > SAC-Hybrid (3113.284606) > DDPG-2×256 (3233.138918) > PPO-2×256 (3988.402674) > DDQN-Branch (4633.032894) > DQN-Branch (5198.222702) |
| Val-Seen SLE | DDPG-2×256 (0.459607) > PPO-2×256 (0.436827) > DQN-Branch (0.412474) > DDQN-Branch (0.406255) > SAC-Hybrid (0.385115) > TD3-2×256 (0.361040) |
| 平均功率 | DQN-Branch (0.138328) > SAC-Hybrid (0.152986) > DDQN-Branch (0.167727) > TD3-2×256 (0.180061) > PPO-2×256 (0.182926) > DDPG-2×256 (0.199512) |
| 平均带宽 | DQN-Branch (7.527648) > DDQN-Branch (7.747508) > SAC-Hybrid (8.545063) > PPO-2×256 (9.112499) > TD3-2×256 (9.999853) > DDPG-2×256 (10.000000) |
| JointSat95 | SAC-Hybrid (0.005329) > PPO-2×256 (0.073178) > DQN-Branch (0.110948) > DDQN-Branch (0.192334) > TD3-2×256 (0.790172) > DDPG-2×256 (0.993548) |
| 平均任务总能耗 | TD3-2×256 (15365.805697) > SAC-Hybrid (17313.338427) > PPO-2×256 (19646.206652) > DDQN-Branch (20056.943582) > DDPG-2×256 (20524.211204) > DQN-Branch (20936.619203) |
| 平均通信发射能耗 | TD3-2×256 (0.536263) > SAC-Hybrid (0.593406) > DDPG-2×256 (0.814450) > PPO-2×256 (0.986915) > DQN-Branch (1.019970) > DDQN-Branch (1.046557) |

### DDQN-Branch vs DQN-Branch 逐任务配对Bootstrap

- Bootstrap seed=20261231，重复=10000；声明：single training seed task-level CI cannot replace multi-seed training experiments

| 指标 | N | DDQN均值 | DQN均值 | 差值(DDQN−DQN) | 95% CI | P(diff>0) |
|---|---:|---:|---:|---:|---|---:|
| common_success_single_step_latency_ms_ddqn_minus_dqn | 1042 | 92.168180 | 97.656140 | -5.487960 | [-7.260719, -3.689055] | 0.0000 |
| common_success_cumulative_latency_ms_ddqn_minus_dqn | 1042 | 4218.334282 | 4601.390671 | -383.056389 | [-507.439736, -260.431263] | 0.0000 |
| per_task_reward_ddqn_minus_dqn | 2498 | 0.732514 | 0.714471 | +0.018043 | [+0.014647, +0.021405] | 1.0000 |
| per_task_success_indicator_ddqn_minus_dqn | 2498 | 0.514412 | 0.531225 | -0.016813 | [-0.034428, +0.001201] | 0.0314 |
| per_task_sle_ddqn_minus_dqn | 2498 | 0.406255 | 0.412474 | -0.006219 | [-0.020022, +0.007769] | 0.1849 |

## 12. 通信资源与UAV能耗及约束满足情况

| 算法 | 能量预算违反事件 | 能量不足导致失败任务 | 时延约束违反 | 功率/带宽越界 | 非法MEC动作 | 候选能量不可行事件 | 投影步数 | 约束激活步数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO-2×256 | 0 | 0 | 0 | 0 | 0 | 0 | 48370 | 48370 |
| DDPG-2×256 | 0 | 0 | 0 | 0 | 0 | 0 | 20 | 16628 |
| TD3-2×256 | 0 | 0 | 0 | 0 | 0 | 0 | 260 | 12126 |
| SAC-Hybrid | 0 | 0 | 0 | 0 | 0 | 0 | 13627 | 13627 |
| DDQN-Branch | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 40722 |
| DQN-Branch | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 46415 |

- 资源与能耗统计严格复用K12-Joint-D模型/单位/初始电池360000J；同时保存任务等权官方统计与服务步加权补充及步级精确分布（见各 `data/*_resource_stats.csv`、`*_energy_stats.csv` 与 `val_seen_*_metrics.json`）。

## 13. 图表清单（Figure 1–11，PNG 300dpi + PDF + 源CSV + 脚本）

| 图 | 文件 | 源CSV |
|---|---|---|
| Figure 1 | `plots/figures/fig1_ddqn_branch_continuation.png` / `plots/figures/fig1_ddqn_branch_continuation.pdf` | `plots/source/fig1_ddqn_branch_continuation_source.csv` |
| Figure 2 | `plots/figures/fig2_dqn_branch_improvement.png` / `plots/figures/fig2_dqn_branch_improvement.pdf` | `plots/source/fig2_dqn_branch_improvement_source.csv` |
| Figure 3 | `plots/figures/fig3_ddqn_vs_dqn_three_metrics.png` / `plots/figures/fig3_ddqn_vs_dqn_three_metrics.pdf` | `plots/source/fig3_ddqn_vs_dqn_three_metrics_source.csv` |
| Figure 4 | `plots/figures/fig4_six_algo_reward.png` / `plots/figures/fig4_six_algo_reward.pdf` | `plots/source/fig4_six_algo_reward_source.csv` |
| Figure 4 zoom | `plots/figures/fig4_six_algo_reward_zoom.png` / `plots/figures/fig4_six_algo_reward_zoom.pdf` | `plots/source/fig4_six_algo_reward_source.csv` |
| Figure 5 | `plots/figures/fig5_six_algo_m100_m200_three_metrics.png` / `plots/figures/fig5_six_algo_m100_m200_three_metrics.pdf` | `plots/source/fig5_six_algo_m100_m200_three_metrics_source.csv` |
| Figure 6 | `plots/figures/fig6_dqn_series_diagnostics.png` / `plots/figures/fig6_dqn_series_diagnostics.pdf` | `plots/source/fig6_dqn_series_diagnostics_source.csv` |
| Figure 7 | `plots/figures/fig7_c1_checkpoint_screening.png` / `plots/figures/fig7_c1_checkpoint_screening.pdf` | `plots/source/fig7_c1_checkpoint_screening_source.csv` |
| Figure 8 | `plots/figures/fig8_six_algo_val_seen_bars.png` / `plots/figures/fig8_six_algo_val_seen_bars.pdf` | `plots/source/fig8_six_algo_val_seen_bars_source.csv` |
| Figure 9 | `plots/figures/fig9_six_algo_joint_eval.png` / `plots/figures/fig9_six_algo_joint_eval.pdf` | `plots/source/fig9_six_algo_joint_eval_source.csv` |
| Figure 10 | `plots/figures/fig10_six_algo_resource_energy.png` / `plots/figures/fig10_six_algo_resource_energy.pdf` | `plots/source/fig10_six_algo_resource_energy_source.csv` |
| Figure 11 | `plots/figures/fig11_six_algo_double_objective_scatter.png` / `plots/figures/fig11_six_algo_double_objective_scatter.pdf` | `plots/source/fig11_six_algo_double_objective_scatter_source.csv` |

- 绘图代码：`scripts/s_plots.py`（副本 `plots/source/s_plots.py`）；颜色：PPO深蓝、DDPG红、TD3橙、SAC-Hybrid绿、DDQN-Branch紫、DQN-Branch金黄；实线、无拟合/插值/平滑。

## 14. 服务器checkpoint与文件记录

| 算法 | Ep | 路径 | 大小(bytes) | SHA256 | 可恢复状态完整 |
|---|---:|---|---:|---|---|
| DDQN-Branch | 3500 | `/data/citynav_mec/runs/p9_k/k12_joint_e/runs/K12-Joint-E-DDQN-Branch/stage_3500.pt` | 208867459 | `5a63bf717bdcfb55a89fb14597cf471fce3c24fc77de0ddc89f8d34c8f8f49c9` | True |
| DDQN-Branch | 4000 | `/data/citynav_mec/runs/p9_k/k12_joint_e/runs/K12-Joint-E-DDQN-Branch/stage_4000.pt` | 208828291 | `31d63460d862aa13aba32d6c7939206e460fd933cd9f34dca4ce5a1a8b935060` | True |
| DDQN-Branch | 4500 | `/data/citynav_mec/runs/p9_k/k12_joint_e_branch6000/runs/K12-Joint-E-DDQN-Branch-6000/stage_4500.pt` | 208806659 | `b3b5f76cf2a72e03a0b2b9285155bb666b73d5921fafa794817600011374de5b` | True |
| DDQN-Branch | 5000 | `/data/citynav_mec/runs/p9_k/k12_joint_e_branch6000/runs/K12-Joint-E-DDQN-Branch-6000/stage_5000.pt` | 208823235 | `2a4cfb806087b1d786dbd1e15202ff8a3de8034ca818da986b75c98779dff5e6` | True |
| DDQN-Branch | 5500 | `/data/citynav_mec/runs/p9_k/k12_joint_e_branch6000/runs/K12-Joint-E-DDQN-Branch-6000/stage_5500.pt` | 209011267 | `03f1ce02d6115ce6a700cb116c7069e7c3b158c4db4187ff7f2d882b109b7ad6` | True |
| DDQN-Branch | 6000 | `/data/citynav_mec/runs/p9_k/k12_joint_e_branch6000/runs/K12-Joint-E-DDQN-Branch-6000/stage_6000.pt` | 208937603 | `41a5558a9cb409fda23ab54d42cd54fba8974d962874f40ac8ae36971ce690f8` | True |
| DDQN-Branch | last.pt | `/data/citynav_mec/runs/p9_k/k12_joint_e_branch6000/runs/K12-Joint-E-DDQN-Branch-6000/last.pt` | 208937207 | `98079cb5366b7ff76458848cb9a3d62939a74296959f46631d5c41b6ff0c8e25` | — |
| DDQN-Branch | DONE | `/data/citynav_mec/runs/p9_k/k12_joint_e_branch6000/runs/K12-Joint-E-DDQN-Branch-6000/DONE` | 200 | `a0648c580c8bd19003ce251ce2339355d1b51ee7e672d566883c25e964b7145b` | — |
| DDQN-Branch | effective_config.json | `/data/citynav_mec/runs/p9_k/k12_joint_e_branch6000/runs/K12-Joint-E-DDQN-Branch-6000/effective_config.json` | 10317 | `47dcc6df38c98dcb0d880820070f252835657e4b1367914fa7d8a55c4666bf6e` | — |
| DDQN-Branch | resume_origin.json | `/data/citynav_mec/runs/p9_k/k12_joint_e_branch6000/runs/K12-Joint-E-DDQN-Branch-6000/resume_origin.json` | 1633 | `816553ee54799a7e5b317c8e9b6023c8695ae6f35964ae83b55ac7d2f01eb09d` | — |
| DDQN-Branch | resume_load_report.json | `/data/citynav_mec/runs/p9_k/k12_joint_e_branch6000/runs/K12-Joint-E-DDQN-Branch-6000/resume_load_report.json` | 1469 | `c33f3d72f9a54278f428835d547ae94035bb97c329f19b293867f4d7e372fcae` | — |
| DQN-Branch | 3500 | `/data/citynav_mec/runs/p9_k/k12_joint_e_branch6000/runs/K12-Joint-E-DQN-Branch-6000/stage_3500.pt` | 208995011 | `9040a003f0d12d1e78914b40bbfaf83e614fa268ed75b0126e324a6a3d0ed33b` | True |
| DQN-Branch | 4000 | `/data/citynav_mec/runs/p9_k/k12_joint_e_branch6000/runs/K12-Joint-E-DQN-Branch-6000/stage_4000.pt` | 209002563 | `16cc7b9810fe553ddbf153a17e762aeb8826142ce2b2ebfc11d9d3557c03a90e` | True |
| DQN-Branch | 4500 | `/data/citynav_mec/runs/p9_k/k12_joint_e_branch6000/runs/K12-Joint-E-DQN-Branch-6000/stage_4500.pt` | 208951491 | `58ac566c546d0c82b4d1a6817ab63a6432bfb2ceb9f177839773838fe8fdc5f6` | True |
| DQN-Branch | 5000 | `/data/citynav_mec/runs/p9_k/k12_joint_e_branch6000/runs/K12-Joint-E-DQN-Branch-6000/stage_5000.pt` | 208849603 | `d0244bfed9ea01cab9cc94752e5f65cc1c7d2779173f8c5d88e35f73a7888281` | True |
| DQN-Branch | 5500 | `/data/citynav_mec/runs/p9_k/k12_joint_e_branch6000/runs/K12-Joint-E-DQN-Branch-6000/stage_5500.pt` | 208938627 | `672fdf9d0bf534409d24108fe009ad5758318308ed8959d573f053e6246b23ba` | True |
| DQN-Branch | 6000 | `/data/citynav_mec/runs/p9_k/k12_joint_e_branch6000/runs/K12-Joint-E-DQN-Branch-6000/stage_6000.pt` | 208862531 | `115288265a9cff6f4840b084e4176cf75be8bdd22df1815ac8cec2bd0ced2df4` | True |
| DQN-Branch | last.pt | `/data/citynav_mec/runs/p9_k/k12_joint_e_branch6000/runs/K12-Joint-E-DQN-Branch-6000/last.pt` | 208862135 | `caf65f164ed8e1950160e86baa92fab7ace8fc2828f81e21454adab06b2347f7` | — |
| DQN-Branch | DONE | `/data/citynav_mec/runs/p9_k/k12_joint_e_branch6000/runs/K12-Joint-E-DQN-Branch-6000/DONE` | 197 | `d3612673a04a8c06a87250083a614b5e9d2f729fffe69e4a7c0a58478b85970a` | — |
| DQN-Branch | effective_config.json | `/data/citynav_mec/runs/p9_k/k12_joint_e_branch6000/runs/K12-Joint-E-DQN-Branch-6000/effective_config.json` | 7603 | `a29c514d49946a35ba7ed2311576205a8ee2458e0adf4b997811bc9e8d17380e` | — |
| DQN-Branch | fresh_origin.json | `/data/citynav_mec/runs/p9_k/k12_joint_e_branch6000/runs/K12-Joint-E-DQN-Branch-6000/fresh_origin.json` | 723 | `b8a850714e267a0ed67a9765d0fc32b9869afebbbeb08fb91ac02d8965aee75b` | — |

- 大型checkpoint/Replay Buffer仅保留服务器（上表路径/大小/SHA256）；GitHub提交轻量CSV/GZ/图/报告/脚本/审计。
- 关键仓库文件：`training/per_episode_*.csv.gz`、`training/rolling_m100/150/200_*.csv.gz`、`training/window_metrics.csv`、`training/checkpoint_manifest.json`、`dev300/all_12_checkpoint_metrics.csv`、`dev300/c1_selected_*.json`、`val_seen/{ddqn_branch,dqn_branch}/`、`data/six_algo_*`、`data/val_seen_*`、`plots/figures/*`、`reports/*`、`K12_JOINT_E_BRANCH6000_FINAL_REPORT.md`、`REPRODUCE.md`、`RECOVERY_LOG.md`。

## 15. 异常与恢复记录

- 详见 `RECOVERY_LOG.md`、`ops/ops_state.json`、`ops/watchdog_state.json`；所有自动恢复仅使用最新有效checkpoint或journal，未更改既定算法超参数/奖励/网络，未影响其他实验。

## 16. 实验限制与后续研究建议

- 单训练种子(seed42)：任务级配对Bootstrap CI只反映固定策略在2498任务上的抽样不确定性，不能替代多seed训练实验。
- 本次不重训/重测既有PPO/DDPG/TD3/SAC-Hybrid；不新增其他算法；不做固定资源/反事实/Val-Unseen/Test。
- 离散资源档位性能差异不能直接归因为离散化；需控制算法结构与训练机制后另设实验验证（本次未做）。
- 建议：多seed验证、对DDPG或其他领先算法开展稳定性/资源效率改进；将DDQN/DQN-Branch作为离散资源档位对照基线与Q稳定性诊断参考。

---

## 重点问题逐项回答

### 问题1

结论：4000→6000续训对训练奖励与时延有中等正收益，但未产生优于原始Ep4000的C1部署checkpoint。5501–6000 相比 3501–4000：Reward +0.030021，SR -2.8000pp，成功单步时延 -11.2058 ms，SLE_train -0.008146；4501–5000窗口表现最好（Reward峰值0.735832），5501–6000较其回落；Dev-300 C1最终仍选中原始Ep4000（Ep4500/5000/5500/6000的Dev-300平均奖励均低于Ep4000），Val-Seen部署即原始Ep4000策略，故续训收益有限。 相对DDQN-Original last500：ΔReward +0.166834，ΔSR -1.8000pp，Δ单步时延 -73.0280 ms，ΔSLE_train +0.072208。

### 问题2

DDQN-Branch后期稳定性：last500−prev500 Reward -0.012308，M200最后1000轮斜率 -0.00001745/ep，M200最大回撤 0.045524，best500−last500 0.017557，硬坍塌判定=False。结论：训练未发生硬坍塌/发散，但后期呈平台并温和回落，C1仍选Ep4000说明后期未带来更优策略；详见12窗口表。

### 问题3

DQN-Branch vs DQN-Original last500：DQN-Branch Reward=0.705082、SR=53.8000%、单步时延=107.0109 ms；DQN-Original Reward=0.458966、SR=45.6000%、时延=213.8397 ms；ΔReward=+0.246116，ΔSR=+8.2000pp，Δ时延=-106.8288 ms。Q稳定性：DQN last500 q_std=0.066986、td_abs_mean=0.011756、td_p95=0.033151、loss_q=0.00014892。结论：Action Branching下的DQN-Branch相对DQN-Original大幅提升并消除其低性能退化（Reward、SR、时延、SLE_train全面改善），Q/TD/loss保持低位且无NaN/Inf/Q发散；与DDQN-Branch最后500轮相比，DQN-Branch SR高3.2pp，但Reward低0.013192、单步时延高5.581ms、SLE_train低0.017941，Q/TD稳定性略逊。

### 问题4

Double DQN vs DQN Q稳定性（最后500轮）：DDQN q_std=0.057475、q_abs_max=1.246011、td_abs=0.008906、td_p95=0.026561、loss_q=0.00009024、online-target动作一致率=0.3436、online_target_mae_feasible=0.003538；DQN q_std=0.066986、q_abs_max=1.261957、td_abs=0.011756、td_p95=0.033151、loss_q=0.00014892。结论：Double DQN在Q/TD稳定性指标上更优（TD P95、TD abs、loss_q、q_std、q_abs_max均更低），但Val-Seen上DQN-Branch SR更高、Reward/SLE更低，说明Q/TD更稳不等价于闭环综合最优。

### 问题5

结论：Action Branching带来显著改善，DQN线幅度更大。DDQN-Branch vs DDQN-Original ΔReward +0.166834、ΔSR -1.8000pp、Δ单步时延 -73.0280 ms、ΔSLE_train +0.072208；DQN-Branch vs DQN-Original ΔReward +0.246116、ΔSR +8.2000pp、Δ时延 -106.8288 ms、ΔSLE_train +0.171863。

### 问题6

结论：MEC关联分散合理（DDQN/DQN last500 node_entropy_norm 0.5301/0.5435，max_node_share 0.5207/0.5115，无被忽略节点），但功率与带宽明显偏向高档位（DDQN top2功率档位合计约66.1%、top2带宽档位合计约64.6%；DQN约58.8%/59.4%），JointSat95较高（DQN 12.83%、DDQN 16.72%），与降时延优先一致但资源效率有改进空间，未发生单档位>95%的分支坍塌。明细：DDQN last500 power_slot_share=[0.14563345633456334, 0.1929752630859642, 0.32723793904605714, 0.33415334153341536]，bandwidth_slot_share=[0.027169605029383627, 0.07503075030750307, 0.0920049200492005, 0.15932759327593277, 0.26010660106601063, 0.38636053027196937]，MEC max_node_share=0.5207，node_entropy_norm=0.5301，ignored_nodes=[]；DQN last500 power_slot_share=[0.18649255827014882, 0.22510530749789384, 0.27208649255827017, 0.31631564167368714]，bandwidth_slot_share=[0.037545633249087336, 0.093681550126369, 0.15669755686604886, 0.11822521763549565, 0.22839090143218196, 0.3654591406908172]，MEC max_node_share=0.5115，node_entropy_norm=0.5435，ignored_nodes=[]。

### 问题7

DDQN-Branch C1最佳checkpoint：Ep4000（Dev-300 Avg Reward=0.74364212，SR=53.6667%，单步时延=88.7743 ms，SLE=0.42947167）；DQN-Branch C1最佳checkpoint：Ep5500（Dev-300 Avg Reward=0.73554051，SR=56.3333%，单步时延=93.1747 ms，SLE=0.44523435）。

### 问题8

Val-Seen：DDQN-Branch Reward=0.7325142559，SR=51.441153%，单步时延=93.445395 ms，累积时延=4633.032894 ms，SLE=0.4062554056；DQN-Branch Reward=0.7144708980，SR=53.122498%，单步时延=99.351799 ms，累积时延=5198.222702 ms，SLE=0.4124741260。

### 问题9

训练奖励排名：DDPG-2×256 (0.790536) > TD3-2×256 (0.783970) > SAC-Hybrid (0.755168) > PPO-2×256 (0.753205) > DDQN-Branch (0.718274) > DQN-Branch (0.705082)；闭环奖励排名：DDPG-2×256 (0.810532) > TD3-2×256 (0.798665) > SAC-Hybrid (0.785205) > PPO-2×256 (0.768383) > DDQN-Branch (0.732514) > DQN-Branch (0.714471)；两者排序一致。

### 问题10

六算法中 Val Avg Reward 排名：DDPG-2×256 (0.810532) > TD3-2×256 (0.798665) > SAC-Hybrid (0.785205) > PPO-2×256 (0.768383) > DDQN-Branch (0.732514) > DQN-Branch (0.714471)；Val SLE 排名：DDPG-2×256 (0.459607) > PPO-2×256 (0.436827) > DQN-Branch (0.412474) > DDQN-Branch (0.406255) > SAC-Hybrid (0.385115) > TD3-2×256 (0.361040)。DDPG Val Reward排名=1，SLE排名=1，结论：DDPG在Val平均奖励与SLE上均为严格第1（两项均领先第2名），是六算法中综合性能最佳；但DDPG资源代价最高（Mean P 0.199512W、Mean B 10.000000MHz、JointSat95 99.35%、平均任务总能耗20524J）。

### 问题11

结论：两者仅适合作为离散Action Branching与Q稳定性对照的次级/专项基线，数据不支持作为主性能基线。DDQN-Branch Val Reward排名=5/6、SLE排名=4/6，Val Reward=0.732514、SR=51.44%、单步时延93.45ms、SLE=0.406255；DQN-Branch Reward排名=6/6、SLE排名=3/6，Val Reward=0.714471、SR=53.12%、单步时延99.35ms、SLE=0.412474。两者Reward排末两位；DQN-Branch SR更高且资源更省（Mean P 0.138328W、Mean B 7.527648MHz、JointSat95 11.09%），DDQN-Branch奖励更高/时延更低（Mean P 0.167727W、B 7.747508MHz、JointSat95 19.23%）。若论文主表为综合性能，可将其作为离散资源档位/分支Q学习对照基线单独列出，不与DDPG等连续控制算法混用同一基线口径。

### 问题12

结论：以Val Reward与SLE为主要目标，当前更适合作为改进基础的是DDPG-2×256（Val Reward/SLE均排名第1：0.810532/0.459607），其同时拥有最高训练last500奖励但资源饱和度近满载（JointSat95 99.35%），因此最值得改进的方向是保持其奖励/SLE优势的同时降低功率、带宽饱和度与能耗。若研究主线限定为离散Action Branching，则DDQN-Branch在离散线Val Reward(0.732514)与单步时延(93.45ms)更优，DQN-Branch在SR(53.12%)与SLE(0.412474)略高，可按目标二选一；整体改进起点仍为DDPG。

### 问题13

结论：现有结果中离散分支算法Val Reward（DDQN 0.732514、DQN 0.714471）低于PPO/DDPG/TD3连续控制对照（0.768383/0.810532/0.798665），SLE（0.406255/0.412474）低于DDPG(0.459607)与PPO(0.436827)但DDQN/DQN高于TD3(0.361040)。这些差异不能直接归因为资源离散化：两者的算法族、目标机制（Q学习 vs 策略梯度）、探索、replay等均不同，且本次未新增固定资源、连续化或改档位对照实验；离散化仅是相关观察，不是已识别的因果效应。

## 最终验收与远端验证

- 19项最终验收清单、13项最终报告与GitHub远端commit/文件校验结果在Stage4推送与远端验证后写入 `final_status/acceptance_checklist.json`、`final_status/FINAL_REPORT_13_ITEMS.md`、`final_status/GITHUB_VERIFY.json`；本报告所列指标均由原始记录全精度独立复算。
