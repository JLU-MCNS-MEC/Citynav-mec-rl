# K11-E 代码与模型审计报告

**实验**：Stage17D-P9-K11-E — DRL Decision Behavior and State Representation Diagnostics  
**生成时间**：2026-12-20 14:48:22；**Git 分支**：`exp/citynav-mec-fixed50m-topdown`；**两卡模式**：仅使用 GPU0 与 GPU2，GPU1 空闲留给其他用户。  
**审计脚本**：`scripts/k11e_audit.py`；机器可读结果：`data/k11e_code_audit.json`；逐项状态：`K11E_ALGORITHM_AUDIT.csv`。

## 1. 实际 import 路径与 SHA256（按真实运行时模块解析）

| 模块 | 实际路径 | SHA256(前16位) |
|---|---|---|
| k11_common | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/scripts/k11_common.py | bad5e587f7a00b39… |
| train_p9k11 | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/scripts/train_p9k11.py | 38d146bc6744df1e… |
| k11_eval_worker | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/scripts/k11_eval_worker.py | 971a8c14d01b2e66… |
| ext_common | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11a_extension/scripts/ext_common.py | ffcac8bb4e299154… |
| ext_train | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11a_extension/scripts/ext_train.py | 1d284779f1cc9fc0… |
| ext_eval_worker | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11a_extension/scripts/ext_eval_worker.py | 803e9b697fdb7367… |
| k10_common | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/scripts/k10_common.py | 9405e4104af9b674… |
| k10_ext_common | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/scripts/k10_ext_common.py | ca164261a9ea6b6e… |
| k_common | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/scripts/k_common.py | 6d51c2b112647a30… |
| j0_common | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_j/scripts/j0_common.py | ac5208c4fe9423b0… |
| updates_p9 | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9/scripts/updates_p9.py | abd6df77351997dd… |
| train_p7 | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p7/train_p7.py | 786cc18647e23f35… |
| train17c | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17c/train17c.py | b4172d5ea74f66e9… |
| nets17 | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17c/nets17.py | a49aca1ecd262ecd… |
| state17 | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/src/state17.py | e81d22226d8722c0… |
| env17 | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/src/env17.py | b72c39d66e0f01f4… |
| env16 | /home/zhangty/workspaces/Citynav-mec-rl/experiments/16_cumulative_e2e_association/p1/env16.py | ee8399a3c12d37a3… |
| train16 | /home/zhangty/workspaces/Citynav-mec-rl/experiments/16_cumulative_e2e_association/p3/train16.py | e4e9baf7f995cd63… |
| latency17 | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/src/latency17.py | a09ae2f6b1bf2353… |
| energy17 | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/src/energy17.py | d89698ffc906ed1f… |
| comm17 | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/src/comm17.py | 2942c7c52c86a479… |
| protocol | /home/zhangty/workspaces/Citynav-mec-rl/experiments/12_hetero_mec_association/scripts/protocol.py | 8adfecfc832322db… |
| pool17 | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/src/pool17.py | 15e2c14cb3d56efe… |
| k11e_common | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11e_decision_diagnostics/scripts/k11e_common.py | 048be44014033be1… |
| k11e_worker | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11e_decision_diagnostics/scripts/k11e_worker.py | 64fcfa797a6aaffa… |
| script:k11e_common.py | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11e_decision_diagnostics/scripts/k11e_common.py | 048be44014033be1… |
| script:k11e_worker.py | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11e_decision_diagnostics/scripts/k11e_worker.py | 64fcfa797a6aaffa… |
| script:k11e_ops.py | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11e_decision_diagnostics/scripts/k11e_ops.py | 0106cc18c988ef00… |
| script:k11e_analyze_baseline.py | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11e_decision_diagnostics/scripts/k11e_analyze_baseline.py | a002545fd4ef6ec1… |
| script:k11e_sensitivity.py | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11e_decision_diagnostics/scripts/k11e_sensitivity.py | 4a1f04d89a3d4162… |
| script:k11e_seml_analysis.py | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11e_decision_diagnostics/scripts/k11e_seml_analysis.py | e6de512b2c5fee96… |
| script:k11e_audit.py | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11e_decision_diagnostics/scripts/k11e_audit.py | 4209295b74169278… |

完整 SHA256 见 `data/k11e_code_audit.json`。所有文件均从实际运行环境 `sys.path` 解析，而非按同名文件猜测。

## 2. 五个 K11-A C1 Checkpoint 核查

| 算法 | Checkpoint 路径 | SHA256 | Episode | State dim | Input→Output | 结果 |
|---|---|---|---|---|---|---|
| DQN | /data/citynav_mec/runs/p9_k/k11/K11-A/D_dqn/stage_5000.pt | 420a8e5df0360bb2… | 5000 | 159 | 159→10 | PASS |
| DDPG | /data/citynav_mec/runs/p9_k/k11/K11-A/D_ddpg/stage_5000.pt | 9db4920142ba140e… | 5000 | 159 | 159→10 | PASS |
| TD3 | /data/citynav_mec/runs/p9_k/k11a_ext/K11-A/D_td3/stage_4000.pt | 65026c43eeb344fd… | 4000 | 159 | 159→10 | PASS |
| SAC | /data/citynav_mec/runs/p9_k/k11a_ext/K11-A/D_sac/stage_5000.pt | 2fcb30eeeaae8aab… | 5000 | 159 | 159→10 | PASS |
| PPO | /data/citynav_mec/runs/p9_k/k11/K11-A/D_ppo/stage_5000.pt | e06f4e95fcf23004… | 5000 | 159 | 159→10 | PASS |

- 所有 checkpoint 均为 K11-A（k11=True, k11_variant=K11-A, k10=False），state_mode=pred，predictor_sha 与冻结 J1A_M/J1BC_M 一致；配置 hidden=256, seed=42；forward 输出维度均为 10。
- 记录文件：`data/k11e_code_audit.json` 包含 policy_state_shapes、optimizer 等完整元数据。

## 3. 环境、专家池与部署核查

- 部署顺序：DEPLOY=`['small', 'medium', 'ts', 'tm', 'large', 'small', 'medium', 'ts', 'tm', 'large']`；所有地图顺序一致=True；同专家对核查=True：G1-G6=small、G2-G7=medium、G3-G8=ts、G4-G9=tm、G5-G10=large。
- 环境通过 `env.nodes[node]['model_type']` 与 `env.decide(node, percept)` 调用 `self.models[model_type]`；同一专家类型在所有节点共享同一冻结模型对象与同一 checkpoint，无按节点独立的隐藏状态或随机性；节点切换仅改变候选时延/能耗/覆盖/时延/能量可行性及 `env.model_selection[node]` 计数。
| 专家 | Checkpoint | SHA256 | Macro-F1 |
|---|---|---|---|
| small | /data/citynav_mec/runs/stage14/small_r3/checkpoints/Small-R3/best.pt | 7c683276568610e8… | 0.6132454103678778 |
| medium | /data/citynav_mec/runs/stage14/medium/checkpoints/Medium/best.pt | ed025abc40ebc56f… | 0.5994739901581578 |
| ts | /data/citynav_mec/runs/stage14/ts_ext/ts/seed42/checkpoints/best.pt | 92f7e9caf135ee8c… | 0.6459113914100157 |
| tm | /data/citynav_mec/runs/stage14/tm_r3/tm/seed42/checkpoints/best.pt | 2adda2fd88f3eb4c… | 0.6421292805855306 |
| large | /data/citynav_mec/runs/stage14/large_r4/large/seed42/checkpoints/best.pt | 3296183d2426ba16… | 0.6394591636780703 |
- 冻结预测器 J1A_M/J1BC_M 与 K11-A 历史一致（SHA256 已校验）。状态 159 维布局按 K11-A：base154 + q_SR[154:159]；base154 = Stage17 127 + cumulative latency/10000 + reward.sr_base + J1A_M 20 + J1BC_M 5。

## 4. 审计结论摘要与限制

- 实现审计共 36 项：{'PASS': 31, 'DESIGN LIMITATION': 4, 'NEEDS FURTHER VERIFICATION': 1}。**无 CONFIRMED BUG**（未发现动作索引错位、可行性掩码错位、checkpoint 参数加载错误或奖励实现错误）。
- 重要设计限制（非代码错误）：(i) base 4-73 使用 legacy Stage16 通信/E2E 时延，而同状态 77:87、环境执行与奖励使用 Stage17 实际服务时延，二者严重不一致；(ii) 五维专家闭环 SR 为全任务常数，无逐 MEC 显式绑定；(iii) DDPG/TD3 为离散 logits 改造，训练探索与目标策略使用 epsilon/随机采样 softmax 而评估用确定性 argmax。
- 详细 DRL 机制审计见 `K11E_DRL_IMPLEMENTATION_AUDIT.md`。

