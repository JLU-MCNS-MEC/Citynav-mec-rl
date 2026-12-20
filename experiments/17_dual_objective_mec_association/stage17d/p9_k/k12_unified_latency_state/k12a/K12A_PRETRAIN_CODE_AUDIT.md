# K12-A 预训练代码、模型、数据与奖励审计报告

**生成时间**：2026-12-20 15:43:38（CST）；**基线 commit**：`889679e2cf2bdf91fb56b06eab7d2bcb0aa3adcc`；**结论**：PASS。

## 1. 实际 import 模块路径与 SHA256

| 模块 | 实际路径 | SHA256(前16位) |
|---|---|---|
| k12a_common | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_unified_latency_state/k12a/scripts/k12a_common.py | 6ade1a09f92a1499… |
| k11_common | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/scripts/k11_common.py | bad5e587f7a00b39… |
| k_common | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/scripts/k_common.py | 6d51c2b112647a30… |
| j0_common | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_j/scripts/j0_common.py | ac5208c4fe9423b0… |
| train17c | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17c/train17c.py | b4172d5ea74f66e9… |
| nets17 | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17c/nets17.py | a49aca1ecd262ecd… |
| updates_p9 | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9/scripts/updates_p9.py | abd6df77351997dd… |
| train_p7 | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p7/train_p7.py | 786cc18647e23f35… |
| train_p6 | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p6/train_p6.py | bf4e9a78f708475c… |
| train16 | /home/zhangty/workspaces/Citynav-mec-rl/experiments/16_cumulative_e2e_association/p3/train16.py | e4e9baf7f995cd63… |
| env16 | /home/zhangty/workspaces/Citynav-mec-rl/experiments/16_cumulative_e2e_association/p1/env16.py | ee8399a3c12d37a3… |
| protocol | /home/zhangty/workspaces/Citynav-mec-rl/experiments/12_hetero_mec_association/scripts/protocol.py | 8adfecfc832322db… |
| state17 | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/src/state17.py | e81d22226d8722c0… |
| env17 | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/src/env17.py | b72c39d66e0f01f4… |
| latency17 | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/src/latency17.py | a09ae2f6b1bf2353… |
| comm17 | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/src/comm17.py | 2942c7c52c86a479… |
| energy17 | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/src/energy17.py | d89698ffc906ed1f… |
| compute17 | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/src/compute17.py | d4c90524766760cf… |
| multimodal17 | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/src/multimodal17.py | ff9899aea091bab4… |
| config17 | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/src/config17.py | 3a741a511f34f781… |
| pool17 | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/src/pool17.py | 15e2c14cb3d56efe… |
| k10_common | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/scripts/k10_common.py | 9405e4104af9b674… |
| k10_ext_common | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/scripts/k10_ext_common.py | ca164261a9ea6b6e… |
| train_predictor | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_j/scripts/train_predictor.py | 26b9f7f941d2f8df… |

## 2. 历史 K11-A C1 Checkpoint 未被覆盖核查

| 算法 | 路径 | 期望SHA | 实际SHA | 一致 | Episode |
|---|---|---|---|---|---|
| dqn | /data/citynav_mec/runs/p9_k/k11/K11-A/D_dqn/stage_5000.pt | 420a8e5df0360bb2… | 420a8e5df0360bb2… | True | 5000 |
| ddpg | /data/citynav_mec/runs/p9_k/k11/K11-A/D_ddpg/stage_5000.pt | 9db4920142ba140e… | 9db4920142ba140e… | True | 5000 |
| ppo | /data/citynav_mec/runs/p9_k/k11/K11-A/D_ppo/stage_5000.pt | e06f4e95fcf23004… | e06f4e95fcf23004… | True | 5000 |
| sac | /data/citynav_mec/runs/p9_k/k11a_ext/K11-A/D_sac/stage_5000.pt | 2fcb30eeeaae8aab… | 2fcb30eeeaae8aab… | True | 5000 |
| td3 | /data/citynav_mec/runs/p9_k/k11a_ext/K11-A/D_td3/stage_4000.pt | 65026c43eeb344fd… | 65026c43eeb344fd… | True | 4000 |

## 3. 冻结专家池与预测器

| 专家 | Checkpoint | SHA一致 | GFLOPs | Macro-F1 |
|---|---|---|---|---|
| small | /data/citynav_mec/runs/stage14/small_r3/checkpoints/Small-R3/best.pt | True | 0.004473344 | 0.6132454103678778 |
| medium | /data/citynav_mec/runs/stage14/medium/checkpoints/Medium/best.pt | True | 14.978528 | 0.5994739901581578 |
| ts | /data/citynav_mec/runs/stage14/ts_ext/ts/seed42/checkpoints/best.pt | True | 39.671126 | 0.6459113914100157 |
| tm | /data/citynav_mec/runs/stage14/tm_r3/tm/seed42/checkpoints/best.pt | True | 100.025418 | 0.6421292805855306 |
| large | /data/citynav_mec/runs/stage14/large_r4/large/seed42/checkpoints/best.pt | True | 199.723981 | 0.6394591636780703 |

- 冻结预测器 J1A_M SHA256 = `a924ca3710c7f8fa8ddfd2b09e17ac73c3927ffa6f96b157b14155371dd8cffe`；J1BC_M SHA256 = `2da1286a09a91d38ff1813bcbc4dfa7f8fa9a604321575553f1aa387d8670bf6`。
- 专家闭环 SR 质量先验冻结值：small=0.463333, medium=0.316667, ts=0.603333, tm=0.500000, large=0.553333。

## 4. 数据与配置

- Dev-300：300 条，manifest SHA256 `a1477d253c240bdcc283331ba735cc93f4b701e5c07f38afb23c71d428c1e239`；Val-Seen：2498 条，manifest SHA256 `2da3781677e1376c7ff37ee029956c3a8d54aa0a85f81feca5858fe611123446`。
- 历史数据集（Val-Seen 2498）存在已知的训练任务重合；本实验沿用历史 K11-A 同一任务集合保持可比性，结果不描述为完全独立泛化验证。
- 训练任务文件 `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_g_positive_linear_reward/configs/train1000_tasks.json`（1000 任务，round_size=1000，4 rounds），orders SHA256 `83701280e8fec0a0a27a331a8e2790b000f49ddfb5119e8f372ed899fca1a41d`。
- Stage17 环境配置：{"uav_height_m": 50.0, "mec_antenna_height_m": 10.0, "coverage_m": 500.0, "bandwidth_hz": 5000000.0, "mec_tflops": 10.0, "d_max_ms": 400.0, "include_downlink": false, "initial_energy_j": 360000.0, "task_energy_budget_j": 360000.0, "enforce_coverage": true, "enforce_deadline": true, "enforce_energy": true}。
- K10-A 奖励：alpha=0.1, beta=0.9, lambda_hist=0, d_ref=400ms, gamma=1.0，直接调用 `K10Reward("K10-A")` 与 `ref_k10a`，未修改。

## 5. 五种算法超参数与历史 K11-A 同算法逐项一致性

| 算法 | 一致 | 差异 |
|---|---|---|
| dqn | True | {} |
| ddpg | True | {} |
| td3 | True | {} |
| sac | True | {} |
| ppo | True | {} |

- 网络输入维度 159、隐藏层 256（同历史）、随机初始化、seed=42、训练任务与采样顺序、checkpoint 频率（100/500/1000）均保持一致。
- 已检查历史 PPO Ep5000：`stage_5000.pt`=`last.pt`=`checkpoints/milestone_5000.pt`（SHA一致），对应最终残差 PPO 更新后的有效状态；K12-A 训练器保持相同残差更新和原子保存逻辑。

## 6. 历史资料核对

- 已读取 K11/K11-A/K11-A Extension/K11-E 报告及运行代码：State17 的 base74 旧时延来自 `env17.metrics()`/`train16.state_features()`（Stage12 `protocol.comm_latency_ms`），候选时延与奖励来自 `env17.candidate_table()`/`latency17.service_latency_ms()` 与 `K2Env` extra_uav 开销；K12-A 只修正前者并保留后者与预测器输入分支。
- 训练/评估环境参数以 `env500.json` 正式配置为准：UAV 50m、MEC 天线 10m、覆盖 500m、带宽 5MHz、MEC 算力 10TFLOPS、最大服务时延 400ms、include_downlink=false；禁止旧 Stage12 80/10m 与旧载荷作为 K12-A DRL 输入。

完整机器可读结果见 `data/k12a_pretrain_audit.json`。

