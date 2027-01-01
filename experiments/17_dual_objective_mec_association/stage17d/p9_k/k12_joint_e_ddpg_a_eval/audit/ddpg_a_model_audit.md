# K12-Joint-E-DDPG-A 评测前模型与配置审计

- 生成时间：2027-01-01 09:30:42（北京时间）
- 审计结论：加载对象确认为 **K12-Joint-E-DDPG-A**（MEC-conditioned 30-output Actor），非原始 DDPG、非 DDPG-B、非三层256旧模型；全部 6 个候选 checkpoint 严格加载通过。

## 1. 训练来源与检查点
- 训练目录：`/data/citynav_mec/runs/p9_k/k12_joint_e/runs/K12-Joint-E-DDPG-A`；任务名 `K12-Joint-E-DDPG-A`；algorithm=`ddpg_a`；variant=`ddpg_a`；base_algorithm=`ddpg`；seed=42；episodes 0→6000（fresh Ep0→6000）。
- 有效配置源文件：`/data/citynav_mec/runs/p9_k/k12_joint_e/runs/K12-Joint-E-DDPG-A/effective_config.json`，SHA256 `c1b5ee70a48f3f30606a85a196f82b6030aa7fae598233920792ea5f638a1850`；审计副本：`audit/ddpg_a_effective_config.json`。
- 训练记录：6000 条；最后500轮重算 Reward=0.781090、SR=46.40%、单步时延=72.510 ms、SLE_train=0.3883、Mean P=0.1814 W、Mean B=9.46 MHz、JointSat95=66.19%；与题目参考值一致（全部检查=True，仅用于加载校验，不作正式结果硬编码）。
- 4501–5000 重算 Reward=0.790662、SR=53.60%、单步时延=70.980 ms，匹配参考。

## 2. 网络结构与参数量
- 状态维度 159；Actor=`JointActorConditional`：共享 trunk `159→256→256` ReLU，三个输出头：MEC logits 10 + Power raw_u 10 + Bandwidth raw_u 10 = **30 outputs**；Power/Bandwidth 头 `tanh` 后得到每节点 raw_u∈[-1,1]。
- Critic=`JointCritic`：输入 state159 + 12-d action（10 MEC one-hot + 2 normalized global action），输出单标量 Q；Q(s,m,P_m,B_m) 对每个候选节点分别评估。
- 参数：Actor 114,462；Critic 110,081；checkpoint 同时包含 pi/pit/q/qt 四套权重（严格加载全部通过）。

## 3. DDPG-A 特有：候选MEC条件资源分配机制
- 与原始 DDPG 的核心差异：原始 DDPG Actor 输出 10 MEC logits + **2 个全局资源**（同一组 P/B 用于任意被选 MEC）；DDPG-A Actor 为每个候选 MEC 独立输出一组 P_m/B_m（10+10），且每个节点使用**自身的可行下界** P_lo,m、B_lo,m 做条件仿射映射：
  `u_P,m = tanh(z_P,m)`，`P_m = P_lo,m + 0.5*(u_P,m+1)*(P_MAX - P_lo,m)`；
  `u_B,m = tanh(z_B,m)`，`B_m = B_lo,m + 0.5*(u_B,m+1)*(B_MAX - B_lo,m)`。
- 确定性部署规则（与训练 `execute_action_continuous(explore=False)` 完全一致）：
  1) `p = masked_softmax(logits, node_mask)`；仅在可行候选 MEC 集合内选择 `m* = argmax_m p_m`；
  2) 只取被选中节点的 `u_P = raw_u_p_nodes[m*]`、`u_B = raw_u_b_nodes[m*]`；
  3) 使用该节点自己的 `P_lo[m*], B_lo[m*]` 调用 `env.phys.continuous_to_physical` 得到最终执行的 P、B；
  4) 不对所有节点取平均，不用最大功率节点/最大带宽节点独立拼装，不引入启发式规则；
  5) 评测禁用探索噪声（explore=False，deploy_epsilon=0）、禁用梯度与 Replay 更新、不使用 Target actor。
- 与训练源码逐案一致性：读取 `k12_joint_e/scripts/e_train.py` 实际 `execute_action_continuous(ddpg_a, explore=False)`，64 组合成状态/掩码/条件下界全部一致（all_matched=True，误差={'P': 0.0, 'B': 0.0, 'u_p': 0.0, 'u_b': 0.0, 'logits': 0.0, 'nodeP': 0.0, 'nodeB': 0.0}）。

## 4. 环境、动作空间、Mask 与奖励
- 环境配置：`/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_g_positive_linear_reward/configs/env500.json`；norm=`/data/citynav_mec/features/normalization_statistics_stage14_retrain.json`；pool_version=`stage14r`；训练冻结 predictor SHA={'J1A_M': 'a924ca3710c7f8fa8ddfd2b09e17ac73c3927ffa6f96b157b14155371dd8cffe', 'J1BC_M': '2da1286a09a91d38ff1813bcbc4dfa7f8fa9a604321575553f1aa387d8670bf6'}；state_dim=159；N_MEC=10；评测 run_meta 记录实际预测器 SHA 并校验一致。
- 资源物理范围：P∈[0.05,0.20] W；B∈[2,10] MHz；每个节点可行域为由截止时延/覆盖/能耗约束决定的矩形 [P_lo,m,P_MAX]×[B_lo,m,B_MAX]；`node_mask` 表示该节点存在可行资源。
- 奖励函数：K10-A，`alpha=0.1`（成功）、`beta=0.9`（时延）、`d_ref_ms=400`、`gamma=1.0`、`lambda_hist=0`；与 K12-Joint-D 完全一致；C1 为 Dev-300 300 任务 actual_episode_reward 的全精度均值，不使用 SLE/SR 门槛/Val-Seen。

## 5. 与原始 DDPG 配置对比
- 共享超参数完全一致：`True`；环境/动作空间/奖励常量一致：`True`。
- 仅结构差异：DDPG-A 使用 30-output 条件资源 Actor（每候选 MEC 独立 P/B + 自身下界），Critic 仍为单 JointCritic；原始 DDPG 使用 12-output Actor（全局 P/B）。
- 非误载证明：task_name=K12-Joint-E-DDPG-A，algorithm=ddpg_a，run_dir 唯一；不含 DDPG-B 的 DualCritic/variant；hidden_dims=[256,256]（非三层256）。

## 6. 检查点清单（6 个 C1 候选 + last.pt 仅记录）
| Ep | 路径 | 大小(bytes) | SHA256 | SHA匹配配置 | 严格加载 |
|---:|---|---:|---|---|---|
| 3500 | `/data/citynav_mec/runs/p9_k/k12_joint_e/runs/K12-Joint-E-DDPG-A/stage_3500.pt` | 107763983 | `8c8d2ea4a6b0af3e1e0ffb7e0eb425461542b6d23655bef6ba079ebe237c30f2` | True | True |
| 4000 | `/data/citynav_mec/runs/p9_k/k12_joint_e/runs/K12-Joint-E-DDPG-A/stage_4000.pt` | 107771343 | `d225d402326df230c55f24f5486da44323d2d26ef4c8c4e22a57238d60acff96` | True | True |
| 4500 | `/data/citynav_mec/runs/p9_k/k12_joint_e/runs/K12-Joint-E-DDPG-A/stage_4500.pt` | 107695695 | `686fa8a56907dc9aaf583c490dd10e939fc9bf21f489d7fc0f9d03bf9be0df64` | True | True |
| 5000 | `/data/citynav_mec/runs/p9_k/k12_joint_e/runs/K12-Joint-E-DDPG-A/stage_5000.pt` | 107712719 | `61e27ea9c817713fff0f8289113f9b71aa1239ddf910e78d0d52c41bb0126535` | True | True |
| 5500 | `/data/citynav_mec/runs/p9_k/k12_joint_e/runs/K12-Joint-E-DDPG-A/stage_5500.pt` | 107779279 | `7a1342ffc8ad85e706152a61fb641dd550c79649409fb022209280edce4a8a00` | True | True |
| 6000 | `/data/citynav_mec/runs/p9_k/k12_joint_e/runs/K12-Joint-E-DDPG-A/stage_6000.pt` | 107708111 | `1a41f3aae34fce6a1b9f26bc93da1893a1383146ce7035c22fd7a40b3cebf352` | True | True |

## 7. 确定性动作与资源索引测试摘要
- 确定性动作测试：30 项，PASS=30，全部通过=True；重复推理逐位一致；非法/无可行MEC返回 None；掩码外概率为0；无 NaN/Inf。
- 资源索引测试：18 项，PASS=18，全部通过=True；不同候选 MEC 不同功率/带宽样本中，执行资源精确来自被选中 MEC 自身输出；不被最大功率/最大带宽节点独立拼装，也不对所有候选平均。

- 详细文件：`audit/ddpg_a_effective_config.json`、`audit/checkpoint_inventory.csv`、`audit/checkpoint_manifest_ddpg_a.json`、`audit/config_comparison_with_original_ddpg.json`、`audit/ddpg_a_action_mapping_audit.json`、`audit/ddpg_a_deterministic_action_test.json`、`audit/ddpg_a_resource_index_test.json`、`audit/ddpg_a_smoke_test.md`。
