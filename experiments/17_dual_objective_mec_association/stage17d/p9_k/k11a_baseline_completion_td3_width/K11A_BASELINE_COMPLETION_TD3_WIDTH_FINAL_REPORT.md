# K11-A-Baseline-Completion-TD3-Width 最终报告

- 实验：`K11-A-Baseline-Completion-TD3-Width`
- 生成时间：2026-12-29 03:05:09（post-push 远端验证更新）
- 分支：`exp/citynav-mec-fixed50m-topdown`；项目根：`/home/zhangty/workspaces/Citynav-mec-rl`
- 本实验目录：`/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_baseline_completion_td3_width`
- 服务器训练根：`/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width`；日志根：`/data/citynav_mec/logs/p9_k/k11a_baseline_completion_td3_width`
- 结论先行；所有指标均来自各阶段独立重算/审计，非手工填报。

## 第1部分 结论摘要

1. **五条正式 DRL Baseline 已完成统一配置/筛选/闭环对比。** Dev-300 C1 候选严格限制为 `[3500,4000,4500,5000]`，选中 checkpoint 分别为：**PPO Ep4000**（Dev Reward=0.694894）；**DDQN Ep4500**（Dev Reward=0.669964）；**DDPG Ep4500**（Dev Reward=0.664863）；**DQN Ep4000**（Dev Reward=0.627212）；**SAC Ep4000**（Dev Reward=0.698224）。Dev-300 选定 Reward 最高为 **SAC**（0.698224）。
2. **Val-Seen 2498 个唯一任务完整闭环（无分片、确定性）全部 8 策略完成。** 五 DRL 中 Val-Seen AvgReward 最高 **SAC**（0.6973），SR 最高 **PPO**（52.20%），SLE 最高 **PPO**（0.3883）。8 策略中 AvgReward 最高 **Min-Latency**（0.7450），SR 最高 **Max-Quality-SR**（58.33%），SLE 最高 **RAGA-SR**（0.3899）。
3. **Standard DQN 已补齐且与 DDQN-D3 严格单变量对齐。** 仅 TD target 改为 `y_DQN = r + γ(1-done) max_{a'∈feasible} Q_target(s',a')`（DDQN 为 online-argmax/target-eval）；未引入 Dueling/PER/NoisyNet/N-step 变更，9/9 目标单元测试通过。Standard DQN 的 C1 选中 Ep4000（Dev Reward=0.627212）；DDQN 选中 Ep4500（0.669964），本轮未重训 DDQN。
4. **TD3 网络宽度扩展未能消除策略集中/坍塌。** T3 实际 Linear 隐含层 `[128,128,128]`、T4 `[128,256,128]`；两者训练曲线/指标几乎完全一致（M100 Reward 0.5945，SR 36.00%，max_node_share M100=0.9535，熵=0.095）；25/25 个 T0–T4 Ep3000–5000 checkpoint 的固定离线 probe 全部 `max_node_share=1.0`、`entropy=0.0`、单一动作 `node5`，collapse risk 全为 True。按指令 T3/T4 不做闭环测试，未自动延长至 6000。
5. **SAC-S3 严格续训 4000→6000 状态连续。** 原 S3 stage_4000 与 last SHA 一致（`d69959e53ec0459ccc5417e828461649e2ee258d590d43179cc90be3ecff43d1`），前缀 Ep1–4000 字节级 SHA 完全一致（`fc24f8c2ffecf530bf1247a6ee32f46ca32c7b298d48bcf0a9b632f89edbb6ec`），alpha/优化器/回放/探索/RNG/配置全部保持、无重置；新 4500–6000 checkpoint 与 1–6000 连续 history 完整。SAC C1 选中 Ep4000（历史 S3 Ep4000，Dev 0.698224）。
6. **验收状态：** pre-push 强制检查全部通过=True；GitHub 最终远端验证=True；最终报告、图表、源 CSV、脚本、checkpoint SHA 清单、验收/审计与 completion manifest 均在 `final_status/`、`plots/`、`data/`、`audit/`、`dev300/`、`val_seen/`。

## 第2部分 实验范围、固定协议与补充指令执行

- 环境/状态/动作/奖励协议沿用 K11-A：159 维状态、10 个 MEC 节点动作（专家映射 DEPLOY `["small","medium","ts","tm","large"]×2`）、冻结 stage14r 专家与预测器、K10-A reward `R_i=0.1*S_i+0.9*(1-L_i/400)` 与 `k11_common.make_k11_reward`/`k10_common.K10Reward` 未改；seed=42，warmup=2000，replay=50000，update_every=4，target_sync=200，tau=0.005，γ=1.0，Adam+梯度裁剪1。
- 补充指令（2026-12-28 20:40）已全流程生效：C1 候选严格仅 `[3500,4000,4500,5000]`；排除 ≤3000、5500、6000；禁止最终 checkpoint 替换与 Val-Seen 反选；同 Dev-300 C1 规则（最大化未四舍五入 Dev-300 AvgReward；平局依次更高 SR→更低成功时延→更低 episode）；旧 PPO Ep5500 Val-Seen 仅历史记录、排除正式对比。
- 本轮新增四组训练：SAC-S3 严格续训 4000→6000；Standard DQN 0→6000；TD3-T3/T4 0→5000。既有 DDQN-D3/DDPG-D2 不重训，PPO-LR5-Decay 历史结果经验证复用。未执行 Val-Unseen/Test，未进行任务分片，未使用其他 SAC/PPO 配置替代。
- 补充绘图规范：训练 reward 曲线 x=0–5000、y=0.5–0.8、M100/M150/M200 原始严格滚动窗口（无二次平滑）、1×3 布局、固定算法配色、实线 2.0–2.5 线宽、300dpi PNG+PDF+源 CSV+脚本；本报告同时提供完整范围与 auto 版本说明；训练最终 Reward 统计使用原始 `episode_reward` episodes 4501..5000 精确均值。

## 第3部分 四组训练完成情况与训练指标

| 训练组 | 任务名/配置 | Episode | 完成比例 | 网络结构 | LR / Batch | 训练Reward原始均值(EP4501–5000) | M100 Reward | M200 Reward | SR M100 | 成功单步时延 M100 (ms) | SLE_train M100 | 最大节点比例 M100 | 归一化动作熵 M100 | 状态 |
|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| SAC-S3续训 | `K11-A-SAC-S3-Eta03-AlphaMax003-6000` | 6000/6000 | 100.00% | `[256, 256, 256]` | 1e-4 actor/critic/alpha / 128 | 0.678540 (500/500) | 0.6739 | 0.6689 | 45.00% | 117.311 | 0.3312 | 0.5837 | 0.4469 | DONE (checkpoint/history/mm/sha齐全) |
| Standard DQN | `K11-A-DQN-B64-LR1e3-6000` | 6000/6000 | 100.00% | `[256, 256, 256]` | 0.001 fixed / 64 | 0.622989 (500/500) | 0.6229 | 0.6148 | 54.00% | 143.653 | 0.3655 | 0.5452 | 0.4959 | DONE (checkpoint/history/mm/sha齐全) |
| TD3-T3 | `K11-A-TD3-T3-128-128-128` | 5000/5000 | 100.00% | `[128, 128, 128]` | 1e-4 / 128 | 0.607011 (500/500) | 0.5945 | 0.6043 | 36.00% | 149.961 | 0.2385 | 0.9535 | 0.0950 | DONE (checkpoint/history/mm/sha齐全) |
| TD3-T4 | `K11-A-TD3-T4-128-256-128` | 5000/5000 | 100.00% | `[128, 256, 128]` | 1e-4 / 128 | 0.607011 (500/500) | 0.5945 | 0.6043 | 36.00% | 149.961 | 0.2385 | 0.9535 | 0.0950 | DONE (checkpoint/history/mm/sha齐全) |

五条正式 DRL Baseline 的训练指标与结果来源汇总（完整机器可读表：`data/final_summary_table.csv`；训练 Reward 定义严格为 EP4501–5000 原始 reward 均值）：

| 算法 | 网络结构 | 学习率 | Batch | 训练Reward(EP4501–5000) | C1选中Checkpoint | Dev-300 C1 Reward | Val-Seen AvgReward | Val-Seen SR% | Val-Seen L_success(ms) | Val-Seen SLE | 结果来源 |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| PPO | 256-256 (2 hidden layers) | 5e-4→1e-4 linear decay over 4000, then 1e-4 fixed | rollout 2048 / minibatch 128 / 4 epochs | 0.671627 | Ep4000 (stage_4000.pt) | 0.694894 | 0.6952 | 52.20 | 113.863 | 0.3883 | historical PPO-LR5-Decay reused; Dev-300 reused/re-ranked; Val-Seen Ep4000 newly evaluated |
| DDQN | 256-256-256 | 1e-3 fixed | 64 | 0.649252 | Ep4500 (stage_4500.pt) | 0.669964 | 0.6555 | 50.08 | 125.305 | 0.3596 | historical DDQN-D3 reused training/Dev-300 candidates; Val-Seen Ep4500 newly evaluated |
| DQN | 256-256-256 | 1e-3 fixed | 64 | 0.622989 | Ep4000 (stage_4000.pt) | 0.627212 | 0.6078 | 51.52 | 148.424 | 0.3432 | new Standard-DQN training 0→6000; new Dev-300 & Val-Seen Ep4000 |
| DDPG | 256-256-256 | 5e-5 fixed | 64 | 0.647510 | Ep4500 (stage_4500.pt) | 0.664863 | 0.6534 | 40.47 | 125.613 | 0.2903 | historical DDPG-D2 reused training/Dev-300 candidates; Val-Seen Ep4500 newly evaluated |
| SAC | 256-256-256 | 1e-4 actor/critic/alpha | 128 | 0.678540 | Ep4000 (stage_4000.pt) | 0.698224 | 0.6973 | 43.67 | 106.912 | 0.3317 | SAC-S3 strict resume 4000→6000 (new ckpts 4500–6000); Ep3500/4000 historical S3 ckpts; new Dev-300; Val-Seen Ep4000 newly evaluated |
| Min-Latency | fixed heuristic policy (historical) | — | — | — | fixed policy (no DRL checkpoint) | — | 0.7450 | 48.24 | 91.031 | 0.3836 | historical fixed-strategy journal reused & audited |
| Max-Quality-SR | fixed heuristic policy (historical) | — | — | — | fixed policy (no DRL checkpoint) | — | 0.5672 | 58.33 | 171.990 | 0.3576 | historical fixed-strategy journal reused & audited |
| RAGA-SR | fixed heuristic policy (historical) | — | — | — | fixed policy (no DRL checkpoint) | — | 0.7449 | 49.04 | 91.068 | 0.3899 | historical fixed-strategy journal reused & audited |

- SAC 额外状态：最终 alpha=0.000769（上限 0.003，未触碰上限）；策略熵 last=0.7336，目标熵=0.6900；自动温度未崩溃。
- TD3 动作集中检查：T3/T4 均触发风险（max_node_share≥0.8 或归一化动作熵≤0.3）；详细诊断见 Figure 7 与 `audit/td3_offline_probe.csv`。
- 训练曲线：Figure 1 五 DRL 2×3 对比（x 0–5000，reward y 0.5–0.8）；Figure 2 补充指令 1×3 M100/M150/M200 reward convergence（x 0–5000，y 0.5–0.8，原始严格滚动窗口，无二次平滑）；实测五 DRL 的 M100/M150/M200 全部数据点范围为 0.511–0.695，均位于 0.5–0.8 内、无显示截断点；同时另存 full/auto 变体与源 CSV；Figure 8 为 SAC 1–6000 全程，x=4000 处竖线标记严格续训点。所有图源 CSV 与脚本在 `plots/source/`。

## 第4部分 SAC-S3 严格续训审计（4000→6000）

- 源：原 S3 `K11-A-SAC-S3-Eta03-AlphaMax003`，checkpoint `/data/citynav_mec/runs/p9_k/k11a_td3_sac_hyperparam/runs/K11-A-SAC-S3-Eta03-AlphaMax003/stage_4000.pt` SHA-256 `d69959e53ec0459ccc5417e828461649e2ee258d590d43179cc90be3ecff43d1`；原 last.pt SHA `d69959e53ec0459ccc5417e828461649e2ee258d590d43179cc90be3ecff43d1`，两者一致，原 S3 未修改。
- 新运行：`/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/runs/K11-A-SAC-S3-Eta03-AlphaMax003-6000`；history 行数 6000，Ep 1–6000 连续=True，恰达 6000=True。
- 连续性：Ep1–4000 前缀原/新字节 SHA 均 `fc24f8c2ffecf530bf1247a6ee32f46ca32c7b298d48bcf0a9b632f89edbb6ec`，完全一致=True；恢复状态核验包括 actor/critics/targets、优化器 opt_q/opt_pi/opt_alpha、alpha/log_alpha 及 alpha optimizer、replay buffer size/ptr、episode/global_step/updates、任务采样 perm/ptr、Python/Numpy/Torch/CUDA RNG；无 alpha 重置、无 warmup、无 replay/optimizer 重置、无奖励改动。
- 新增 checkpoint：4500/5000/5500/6000（SAC-S3 续训），SHA 见 `final_status/checkpoint_manifest.json`；完整审计 `SAC_S3_RESUME_AUDIT.md`、`SAC_S3_RESUME_CONTINUITY.json`。
- 加载验证文件：`/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/runs/K11-A-SAC-S3-Eta03-AlphaMax003-6000/resume_load_verification.json`；策略参数/回放/优化器/alpha/RNG 恢复项均一致；最终 6000/6000 正常 DONE 且 last.pt 与 history 末行一致。

## 第5部分 Standard DQN vs DDQN-D3：实现、单元测试与对比

- 实现差异：`scripts/bc_updates_dqn.py` 中 `standard_dqn_target`：`q2_all = Q_target(s2)`，仅在 feasible mask 内取 `max`；`live=(not done)&(any feasible)`；`y = r + γ * live * max Q_target(s2,a' feasible)`。DDQN-D3 使用 online argmax + target eval（`updates_p9.dqn_target`）。两者共享 replay sample 规则、SmoothL1 loss、Adam、梯度裁剪 1.0、target_sync=200、n-step=5、warmup=2000、epsilon 线性 1→0.05 over 4000 后 0.05；Standard DQN 无 Dueling/PER/NoisyNet/N-step 修改。
- 目标单元测试：`DQN_DDQN_TARGET_UNIT_TEST.json` 共 9 项全部通过（all_pass=True）：`T1_construct_online_target_argmax_differ`、`T2_standard_dqn_target_uses_target_max`、`T3_ddqn_target_uses_online_argmax_target_eval`、`T4_standard_and_ddqn_use_different_targets`、`T5_infeasible_actions_masked`、`T6_terminal_no_bootstrap`、`T6b_target_network_gradient_isolation`、`T7_network_structure_and_planned_params_equal`、`T8_historical_DDQN_D3_true_double_dqn`。
- 配置差异审计：`DQN_DDQN_CONFIG_DIFF.csv` 共 28 行差异均记录为仅 target 规则与标识字段；训练 0→6000 完成。训练对比：DDQN M100 Reward 0.6302、SR 50.00%、L 143.509 ms；DQN M100 Reward 0.6229、SR 54.00%、L 143.653 ms。
- Dev-300 C1：DDQN 选中 Ep4500 Dev Reward 0.669964 / SR 49.33% / L 117.216 ms；DQN 选中 Ep4000 Dev 0.627212 / SR 50.00% / L 141.170 ms。
- Val-Seen：DDQN AvgReward 0.6555 / SR 50.08% / L 125.305 ms / SLE 0.3596；DQN AvgReward 0.6078 / SR 51.52% / L 148.424 ms / SLE 0.3432。对比：DQN 的 Val-Seen AvgReward 低于 DDQN，SR 高于 DDQN，L 高于 DDQN，SLE 低于 DDQN。DQN 的 C1 Ep4000 为 4 候选最高 Dev reward，符合统一规则；两者差异与 target 规则及 value 估计诊断一并见 Figure 3/4。
- 价值诊断 Figure 4：Q均值、Q最大值、TD Error、Critic Loss 使用训练 history 可得字段；DQN history 的 `q_value_max` 未记录，Figure 4 中 DQN Qmax 留空并在源 CSV 明确 blank，未伪造。

## 第6部分 TD3-T3/T4 网络宽度实验与动作集中/坍塌诊断

- TD3-T3 `K11-A-TD3-T3-128-128-128`：实际 Linear 层审计文件 `/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/runs/K11-A-TD3-T3-128-128-128/network_shape_audit.json`，configured=[128, 128, 128]，actor_pi=[128, 128, 128]，critic=[128, 128, 128]，online_and_target_shapes_match=True，all_linear_dimensions_match_configured_width=True；actor/critic/target 所有隐含层均已改为指定宽度，其他 T0 参数不变（batch128/LR1e-4/seed42/warmup2000/replay50000/target_sync200/tau0.005/γ1.0）。
- TD3-T4 `K11-A-TD3-T4-128-256-128`：实际 Linear 层审计文件 `/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/runs/K11-A-TD3-T4-128-256-128/network_shape_audit.json`，configured=[128, 256, 128]，actor_pi=[128, 256, 128]，critic=[128, 256, 128]，online_and_target_shapes_match=True，all_linear_dimensions_match_configured_width=True；actor/critic/target 所有隐含层均已改为指定宽度，其他 T0 参数不变（batch128/LR1e-4/seed42/warmup2000/replay50000/target_sync200/tau0.005/γ1.0）。
- 训练结果：T3 与 T4 的原始 Reward EP4501–5000 均值分别为 0.607011 / 0.607011；T3 M100/M200 Reward=0.5945/0.6043，T4 M100/M200=0.5945/0.6043；SR M100=36.00%/36.00%；成功单步时延 M100=149.961/149.961 ms；SLE_train M100=0.2385/0.2385；max_node_share M100=0.9535/0.9535；动作熵 M100=0.0950/0.0950。T3/T4 训练轨迹与最终指标一致，同种子同协议下宽度变化未改变坍塌轨道。
- 固定离线 probe：`scripts/bc_td3_probe.py`，固定状态集 `torch.manual_seed(20261228); torch.randn(500,159)`，无环境 rollout，确定性 argmax；T0–T4 × Ep3000/3500/4000/4500/5000 共 25/25 checkpoint 可用，全部 `max_node_share=1.0`、`normalized_action_entropy=0.0`、`unique_actions=1`、`top1_node=node5`、`collapse_risk_flag=True`；相邻 checkpoint 动作一致率 1.0、相对 T0 一致率 1.0。
- 结论：网络深度/宽度调整（T3/T4）与不同学习率/批大小（T1/T2）均未改变确定性单节点集中；问题更可能是 TD3 在此离散 MEC 选择+高维状态+稀疏/延迟奖励设定下的优化/探索结构性问题，而非单层宽度。按用户指令：T3/T4 不进行闭环 C1/Val-Seen，不自动延长至 6000；离线 probe 只作为坍塌诊断证据，不当作闭环性能。
- 相关图：Figure 5 TD3 宽度/历史超参 2×3 训练对比；Figure 6 TD3 历史超参 reward M100/M200 1×2（保留真实重叠）；Figure 7 MEC 节点热图、专家选择占比、maxshare/熵 vs episode、离线 probe action share 热图。

## 第7部分 Dev-300 C1 候选筛选（4 候选 × 5 算法）

统一规则：固定 Dev-300 300 任务（manifest SHA `a1477d253c240bdcc283331ba735cc93f4b701e5c07f38afb23c71d428c1e239`，ids SHA `177618dc50923d2fce93b6e693d8fdc6eb2addff706d22c040194d6f82b9983a`），最大化未四舍五入 Dev-300 AvgReward；平局：更高 SR→更低成功单步时延→更低 episode；不使用 SLE/SR-only/Val-Seen 选择。候选严格 `[3500,4000,4500,5000]`。

### PPO — 选中 Ep4000（all_audit_pass=True）

来源：`K11-A-PPO-E-LR5` / `K11-A-PPO-LR5-Decay`；checkpoint `/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/runs/K11-A-PPO-LR5-Decay/stage_4000.pt`；SHA-256 `dfcef92b15e8b8353dd4d16c2440bad7c5b52d753b093e9f808a37f8a0f711c6`。

| 排名 | Ep | Dev AvgReward(未舍入) | SR% | L_success(ms) | C_success(ms) | SLE(辅助) | max_node_share | norm_entropy | 选中 | checkpoint SHA-256 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 2 | 3500 | 0.6901285839 | 49.33 | 113.713 | 4982.771 | 0.3671 | 0.3158 | 0.7685 |  | `1ae2b06075761764d8cc106f90241b3c36f2c01c78af1904b85bead0c2a5b456` |
| 1 | 4000 | 0.6948938816 | 48.33 | 110.713 | 4393.568 | 0.3629 | 0.2766 | 0.8861 | YES | `dfcef92b15e8b8353dd4d16c2440bad7c5b52d753b093e9f808a37f8a0f711c6` |
| 3 | 4500 | 0.6896479609 | 48.33 | 114.463 | 4710.370 | 0.3589 | 0.2513 | 0.7699 |  | `881243bd99be9e79d73febbc898a5f8a3cbc7ed8564f93ecf17ac525ac932454` |
| 4 | 5000 | 0.6860454013 | 47.00 | 115.221 | 5106.724 | 0.3482 | 0.3035 | 0.7205 |  | `c1058feaf75469bc1bbf8ad161cce60bc897710798c9975ec7ab1a3b904f2438` |

### DDQN — 选中 Ep4500（all_audit_pass=True）

来源：`K11-A-DDQN-DDPG-B64-LR-Compare-6000` / `K11-A-DDQN-B64-LR1e3-6000`；checkpoint `/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDQN-B64-LR1e3-6000/stage_4500.pt`；SHA-256 `e608d0e2b2cb88bb49eae723d3c74b17a81f604c83dd6ad1b3480037bb4da447`。

| 排名 | Ep | Dev AvgReward(未舍入) | SR% | L_success(ms) | C_success(ms) | SLE(辅助) | max_node_share | norm_entropy | 选中 | checkpoint SHA-256 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 3 | 3500 | 0.6525277107 | 49.33 | 130.339 | 5816.309 | 0.3487 | 0.3052 | 0.7847 |  | `39c865537d669f918cec1484442a5956b0eade6475c37812da24a99a992dc734` |
| 4 | 4000 | 0.6279863571 | 53.67 | 140.107 | 6608.885 | 0.3675 | 0.5710 | 0.5594 |  | `17d34ffa04fce2657d380add5f55e642ef65874cbe55fe3b1fa6160a8ed2178f` |
| 1 | 4500 | 0.6699643177 | 49.33 | 117.216 | 4929.866 | 0.3632 | 0.2444 | 0.8038 | YES | `e608d0e2b2cb88bb49eae723d3c74b17a81f604c83dd6ad1b3480037bb4da447` |
| 2 | 5000 | 0.6576831750 | 45.67 | 121.515 | 4913.399 | 0.3318 | 0.2587 | 0.8077 |  | `6fc4b6bdcf66383e24bfc3ba4edaa513f48c2522ce678bf2ebc20a2964f70e32` |

### DDPG — 选中 Ep4500（all_audit_pass=True）

来源：`K11-A-DDQN-DDPG-B64-LR-Compare-6000` / `K11-A-DDPG-B64-LR5e5-6000`；checkpoint `/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDPG-B64-LR5e5-6000/stage_4500.pt`；SHA-256 `3b94174a5ec4ecc992157f1844db2c722f17b567edd0b3d13ea8879e2a7dd950`。

| 排名 | Ep | Dev AvgReward(未舍入) | SR% | L_success(ms) | C_success(ms) | SLE(辅助) | max_node_share | norm_entropy | 选中 | checkpoint SHA-256 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 4 | 3500 | 0.6323727970 | 40.33 | 134.618 | 4974.049 | 0.2812 | 0.3212 | 0.5947 |  | `4fcaf76d7e3ff41b1cac00322bbc69f0d164e2d9c82b6c497ccb5bd1b4210daf` |
| 3 | 4000 | 0.6476881361 | 36.67 | 124.840 | 4283.011 | 0.2637 | 0.4878 | 0.5155 |  | `3b36cb845f8cdbef7bbc37727f36f09a151439c225d915a378d6832da7f9dfd6` |
| 1 | 4500 | 0.6648627145 | 40.00 | 117.797 | 4020.067 | 0.2940 | 0.3647 | 0.5511 | YES | `3b94174a5ec4ecc992157f1844db2c722f17b567edd0b3d13ea8879e2a7dd950` |
| 2 | 5000 | 0.6641349101 | 42.33 | 123.597 | 4402.142 | 0.3056 | 0.2836 | 0.6779 |  | `0cb36561c07f1c970bab2894b3479eb22c0cf4243db9402eda72d5188dc8e182` |

### DQN — 选中 Ep4000（all_audit_pass=True）

来源：`K11-A-Baseline-Completion-TD3-Width` / `K11-A-DQN-B64-LR1e3-6000`；checkpoint `/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/runs/K11-A-DQN-B64-LR1e3-6000/stage_4000.pt`；SHA-256 `19c72b91b22f2c95f6c5163634e620bf19e64b6846c90d0d36f8e9ca88ba794e`。

| 排名 | Ep | Dev AvgReward(未舍入) | SR% | L_success(ms) | C_success(ms) | SLE(辅助) | max_node_share | norm_entropy | 选中 | checkpoint SHA-256 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 3 | 3500 | 0.6152442128 | 45.67 | 141.770 | 5838.795 | 0.3110 | 0.4730 | 0.5298 |  | `1f4ff5222ff07da43b3126951ee7de8a55a82c6a209de60a446b24096bab4d69` |
| 1 | 4000 | 0.6272124264 | 50.00 | 141.170 | 6544.959 | 0.3412 | 0.5007 | 0.6986 | YES | `19c72b91b22f2c95f6c5163634e620bf19e64b6846c90d0d36f8e9ca88ba794e` |
| 4 | 4500 | 0.6089199287 | 49.33 | 144.178 | 6504.401 | 0.3333 | 0.5293 | 0.6506 |  | `6a723ae65fbb185611856395d320b0fa9d7f638f9136a9e1244c6067b67578ce` |
| 2 | 5000 | 0.6202848737 | 49.67 | 141.077 | 6245.328 | 0.3390 | 0.5088 | 0.6856 |  | `18f1c1ae4c60865e644c123e4ae9b32dfaacf18a5df7fc775ba40c0f114e7c60` |

### SAC — 选中 Ep4000（all_audit_pass=True）

来源：`K11-A-Baseline-Completion-TD3-Width` / `K11-A-SAC-S3-Eta03-AlphaMax003-6000`；checkpoint `/data/citynav_mec/runs/p9_k/k11a_td3_sac_hyperparam/runs/K11-A-SAC-S3-Eta03-AlphaMax003/stage_4000.pt`；SHA-256 `d69959e53ec0459ccc5417e828461649e2ee258d590d43179cc90be3ecff43d1`。

| 排名 | Ep | Dev AvgReward(未舍入) | SR% | L_success(ms) | C_success(ms) | SLE(辅助) | max_node_share | norm_entropy | 选中 | checkpoint SHA-256 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 2 | 3500 | 0.6947849626 | 41.67 | 105.415 | 3905.183 | 0.3178 | 0.2461 | 0.8162 |  | `ae3e05dfe03c5a96790cf8d1984dc789f28d3a173c245b0fbc4535611bece6f5` |
| 1 | 4000 | 0.6982236842 | 40.33 | 102.212 | 3705.398 | 0.3106 | 0.2192 | 0.8486 | YES | `d69959e53ec0459ccc5417e828461649e2ee258d590d43179cc90be3ecff43d1` |
| 4 | 4500 | 0.6919292925 | 40.67 | 107.711 | 3998.047 | 0.3081 | 0.2209 | 0.8611 |  | `69b323672396d2c87a20dcac4b7048a3619ee884e80beb043de8652ca6a48f27` |
| 3 | 5000 | 0.6933877666 | 42.00 | 107.770 | 4061.803 | 0.3182 | 0.2877 | 0.8116 |  | `6f7065d4acaa8f756ab68591ec55310cf724c1e0714e564ecec57d0e63b0cb82` |

- PPO 特别说明：历史 PPO-LR5-Decay 仅重排 [3500,4000,4500,5000] 四个候选（复用已审计的 Dev-300 结果），选中 Ep4000；旧 Ep5500 的 Dev/Val-Seen 均仅作历史记录并排除。
- 所有 20 个候选 checkpoint 均存在且 SHA 与选择记录一致；无 ≤3000、5500、6000 候选；无最终 checkpoint 替换；无 Val-Seen 反选；选中 checkpoint 已在服务器 `selected_checkpoints/{algo}/{LABEL}-C1.pt` 留存同 SHA 副本。

## 第8部分 Val-Seen 完整闭环测试（2498 唯一任务 × 8 策略）

确定性评估、无分片；每算法 2498/2498 任务；K11-A 固定任务顺序/manifests；reward 使用 K10-A 未改。指标：AvgReward；SR；成功单任务平均单步时延 L；成功任务累计 e2e 时延 C；SLE=SR×(1-0.9×L/400)（同时保留 per-task SLE 与其校验）。

| 策略 | 选中 Ep / 固定策略 | Val-Seen AvgReward | SR% | L_success(ms) | C_success(ms) | SLE | 任务数/唯一 | 结果来源 | checkpoint/SHA |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| PPO | Ep4000 | 0.6952 | 52.20 | 113.863 | 5508.325 | 0.3883 | 2498/2498 | historical_reused | `/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/runs/K11-A-PPO-LR5-Decay/stage_4000.pt` / `dfcef92b15e8b8353dd4d16c2440bad7c5b52d753b093e9f808a37f8a0f711c6` |
| DDQN | Ep4500 | 0.6555 | 50.08 | 125.305 | 6241.617 | 0.3596 | 2498/2498 | newly_evaluated | `/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDQN-B64-LR1e3-6000/stage_4500.pt` / `e608d0e2b2cb88bb49eae723d3c74b17a81f604c83dd6ad1b3480037bb4da447` |
| DQN | Ep4000 | 0.6078 | 51.52 | 148.424 | 7656.413 | 0.3432 | 2498/2498 | newly_evaluated | `/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/runs/K11-A-DQN-B64-LR1e3-6000/stage_4000.pt` / `19c72b91b22f2c95f6c5163634e620bf19e64b6846c90d0d36f8e9ca88ba794e` |
| DDPG | Ep4500 | 0.6534 | 40.47 | 125.613 | 4538.791 | 0.2903 | 2498/2498 | newly_evaluated | `/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDPG-B64-LR5e5-6000/stage_4500.pt` / `3b94174a5ec4ecc992157f1844db2c722f17b567edd0b3d13ea8879e2a7dd950` |
| SAC | Ep4000 | 0.6973 | 43.67 | 106.912 | 4305.602 | 0.3317 | 2498/2498 | newly_evaluated | `/data/citynav_mec/runs/p9_k/k11a_td3_sac_hyperparam/runs/K11-A-SAC-S3-Eta03-AlphaMax003/stage_4000.pt` / `d69959e53ec0459ccc5417e828461649e2ee258d590d43179cc90be3ecff43d1` |
| Min-Latency | 固定启发式策略（历史） | 0.7450 | 48.24 | 91.031 | 4265.802 | 0.3836 | 2498/2498 | historical_fixed_policy_reused_audited | journal `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_6000_closed_loop_evaluation/fixed_policies/min_latency/journal.jsonl` SHA `4e8bcc04ada87162f4bd467cebdcc779a2f18ae5f7436118bb63cdd6acc8702e` |
| Max-Quality-SR | 固定启发式策略（历史） | 0.5672 | 58.33 | 171.990 | 8887.207 | 0.3576 | 2498/2498 | historical_fixed_policy_reused_audited | journal `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_6000_closed_loop_evaluation/fixed_policies/max_quality_sr/journal.jsonl` SHA `c66e5accbcaa6532a65b6530c6256abbdbb47f1eda0422d9bf8767176d06c7c3` |
| RAGA-SR | 固定启发式策略（历史） | 0.7449 | 49.04 | 91.068 | 4256.592 | 0.3899 | 2498/2498 | historical_fixed_policy_reused_audited | journal `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_6000_closed_loop_evaluation/fixed_policies/raga_sr/journal.jsonl` SHA `71c3c168e850e4a9506e8581e2db04183afaae06457e512c00bd4148c9e942e1` |

排序要点：
- AvgReward：Min-Latency 0.7450 > RAGA-SR 0.7449 > SAC 0.6973 > PPO 0.6952 > DDQN 0.6555 > DDPG 0.6534 > DQN 0.6078 > Max-Quality-SR 0.5672
- SR%：Max-Quality-SR 58.33 > PPO 52.20 > DQN 51.52 > DDQN 50.08 > RAGA-SR 49.04 > Min-Latency 48.24 > SAC 43.67 > DDPG 40.47
- SLE：RAGA-SR 0.3899 > PPO 0.3883 > Min-Latency 0.3836 > DDQN 0.3596 > Max-Quality-SR 0.3576 > DQN 0.3432 > SAC 0.3317 > DDPG 0.2903
- L_success(ms)（越低越好）：Min-Latency 91.0314 > RAGA-SR 91.0677 > SAC 106.9123 > PPO 113.8634 > DDQN 125.3051 > DDPG 125.6133 > DQN 148.4241 > Max-Quality-SR 171.9898
- 复用说明：固定策略 Min-Latency/Max-Quality-SR/RAGA-SR 历史 journal 已独立重算审计后复用（audit_pass=true；2498 唯一任务；task order 与 manifest 一致；reward 公式误差<1e-12）；PPO/DDQN/DDPG 训练历史与 Dev-300 复用，但 Val-Seen 均按新 C1 结果完整评估 2498（PPO 由旧 Ep5500 改 Ep4000 新跑；DDQN Ep4500 新评估；DDPG Ep4500 新评估）；DQN/SAC 新运行/新评估。
- result_source 字段说明：PPO 行的 `historical_reused` 仅指训练/checkpoint 复用历史 PPO-LR5-Decay；因旧 Val-Seen 为 Ep5500 已排除，本实验已对新选 Ep4000 重新完整评估 2498 任务并留存 journal/complete。DDQN/DDPG 的 `newly_evaluated` 指历史 checkpoint 在新 Val-Seen 上评估；DQN/SAC 为本次新训练/选定 checkpoint 评估；固定策略三行才表示历史闭环 journal 直接复用。
- 图：Figure 9 2×2 bars（AvgReward/SLE/SR/L_success，数值标签、全8策略固定灰蓝配色、4/2/2/2 位小数、零基线）；Figure 10 AvgReward/SLE 8策略排序条形；Figure 11 SR vs L 帕累托散点（非支配严格计算）。

## 第9部分 策略行为、动作分布与失败分析

| 策略 | 选中Ep | max_node_share(聚合) | norm_entropy(聚合) | HHI | 最常选MEC节点 | 高集中任务占比 | mec_counts | expert_counts | 失败原因分布 |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| PPO | 4000 | 0.2952 | 0.8868 | 0.1544 | 8 | 0.3555 | `{"0": 15420, "1": 19507, "2": 15925, "3": 0, "4": 8082, "5": 22511, "6": 12310, "7": 20947, "8": 53323, "9": 12598}` | `{"small": 37931, "medium": 31817, "ts": 36872, "tm": 53323, "large": 20680}` | success:1304(52.20%); out_of_bounds:856(34.27%); step_cap:177(7.09%); premature_stop:161(6.45%) |
| DDQN | 4500 | 0.2764 | 0.7493 | 0.2220 | 3 | 0.2826 | `{"0": 2213, "1": 4670, "2": 9000, "3": 50764, "4": 2101, "5": 48210, "6": 5904, "7": 1737, "8": 48164, "9": 10910}` | `{"small": 50423, "medium": 10574, "ts": 10737, "tm": 98928, "large": 13011}` | success:1251(50.08%); out_of_bounds:869(34.79%); step_cap:202(8.09%); premature_stop:175(7.01%); collision:1(0.04%) |
| DQN | 4000 | 0.5148 | 0.6634 | 0.3175 | 9 | 0.3399 | `{"0": 30676, "1": 4452, "2": 2418, "3": 2, "4": 26456, "5": 5239, "6": 4285, "7": 5437, "8": 14878, "9": 99550}` | `{"small": 35915, "medium": 8737, "ts": 7855, "tm": 14880, "large": 126006}` | success:1287(51.52%); out_of_bounds:691(27.66%); step_cap:292(11.69%); premature_stop:228(9.13%) |
| DDPG | 4500 | 0.3639 | 0.5439 | 0.3045 | 5 | 0.6301 | `{"0": 9418, "1": 5, "2": 0, "3": 35217, "4": 0, "5": 53572, "6": 48990, "7": 0, "8": 0, "9": 0}` | `{"small": 62990, "medium": 48995, "ts": 0, "tm": 35217, "large": 0}` | out_of_bounds:1342(53.72%); success:1011(40.47%); premature_stop:115(4.60%); step_cap:30(1.20%) |
| SAC | 4000 | 0.2623 | 0.8302 | 0.1696 | 8 | 0.3799 | `{"0": 9351, "1": 9466, "2": 9255, "3": 8878, "4": 13133, "5": 0, "6": 29266, "7": 26740, "8": 37728, "9": 0}` | `{"small": 9351, "medium": 38732, "ts": 35995, "tm": 46606, "large": 13133}` | out_of_bounds:1272(50.92%); success:1091(43.67%); premature_stop:117(4.68%); step_cap:18(0.72%) |
| Min-Latency | — | — | — | — | — | — | `{"0": 0, "1": 0, "2": 0, "3": 0, "4": 0, "5": 0, "6": 0, "7": 0, "8": 0, "9": 0}` | `{"small": 33715, "medium": 26624, "ts": 34471, "tm": 43653, "large": 35499}` |  |
| Max-Quality-SR | — | — | — | — | — | — | `{"0": 0, "1": 0, "2": 0, "3": 0, "4": 0, "5": 0, "6": 0, "7": 0, "8": 0, "9": 0}` | `{"small": 0, "medium": 0, "ts": 192467, "tm": 0, "large": 0}` |  |
| RAGA-SR | — | — | — | — | — | — | `{"0": 0, "1": 0, "2": 0, "3": 0, "4": 0, "5": 0, "6": 0, "7": 0, "8": 0, "9": 0}` | `{"small": 33977, "medium": 19462, "ts": 42371, "tm": 41276, "large": 39399}` |  |

- 失败结构：所有 DRL 与固定策略 zero-service 数为 0（奖励协议零服务失败记 0 延迟 null 未发生或已正确排除）；失败主要为 out_of_bounds、step_cap、premature_stop；Max-Quality-SR 靠集中在 `ts` 专家/更高导航步数换取最高 SR 58.33% 但单步时延 171.99 ms、SLE 仅 0.3576；RAGA-SR 与 Min-Latency 借助低时延（91.03/91.07 ms）取得高 AvgReward/SLE；SAC 在 DRL 中 AvgReward 最优且动作分布最分散（entropy 高、max_node_share 低），PPO 紧随且 SLE 高，DQN 高 SR 但长时延、DDQN/DDPG 更偏保守集中。
- TD3 T3/T4 及 T0–T2 的确定性单节点集中（node5）与低熵问题详见第6部分、Figure 7 和 `audit/td3_offline_probe.csv`；这不是普通探索噪声可解释的暂时波动，而是跨 checkpoint 稳定出现的策略坍塌。

## 第10部分 产物清单、可复现性、限制与 GitHub 远端验证

### 10.1 主要产物（均位于本实验独立目录，未覆盖历史实验）
- 最终报告: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_baseline_completion_td3_width/K11A_BASELINE_COMPLETION_TD3_WIDTH_FINAL_REPORT.md`
- 验收清单: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_baseline_completion_td3_width/final_status/acceptance_checklist.json / /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_baseline_completion_td3_width/final_status/ACCEPTANCE_CHECKLIST.md`
- 最终审计: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_baseline_completion_td3_width/final_status/final_audit.json / /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_baseline_completion_td3_width/final_status/FINAL_AUDIT.md`
- 检查点SHA清单: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_baseline_completion_td3_width/final_status/checkpoint_manifest.json / /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_baseline_completion_td3_width/final_status/checkpoint_manifest.csv`
- 完成清单: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_baseline_completion_td3_width/final_status/completion_manifest.json`
- 状态文档: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_baseline_completion_td3_width/final_status/EXPERIMENT_STATE.md / /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_baseline_completion_td3_width/EXPERIMENT_STATE.md`
- 汇总表: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_baseline_completion_td3_width/data/final_summary_table.csv`
- 训练数据: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_baseline_completion_td3_width/training/{sac_s3_resume,dqn,td3_t3,td3_t4}/ (raw/slim/window/metrics/checkpoint_manifest/history.gz/plots)`
- Dev-300: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_baseline_completion_td3_width/dev300/{algo}_dev300_all_candidates.csv, selection JSON/CSV/报告, 每候选完整 journal/complete 导出`
- Val-Seen: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_baseline_completion_td3_width/val_seen/{ppo,ddqn,ddpg,dqn,sac}/ + val_seen_all_strategies_metrics.csv + fixed_strategies_metrics.csv`
- 图与源数据: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_baseline_completion_td3_width/plots/*.png/*.pdf + plots/source/ + plots/plots_manifest.json`
- 审计文档: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_baseline_completion_td3_width/audit + SAC_S3_RESUME_AUDIT.md + DQN_DDQN_IMPLEMENTATION_AUDIT.md + DQN_DDQN_TARGET_UNIT_TEST.json + DQN_DDQN_CONFIG_DIFF.csv`
- 离线probe: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_baseline_completion_td3_width/data/td3_offline_probe.json + /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_baseline_completion_td3_width/data/td3_offline_probe_summary.json + /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_baseline_completion_td3_width/audit/td3_offline_probe.csv`
- 固定策略复用审计: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_baseline_completion_td3_width/audit/FIXED_STRATEGIES_REUSE_AUDIT.json`

### 10.2 可复现性与重新生成
- 绘图：`cd /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_baseline_completion_td3_width && /home/zhangty/envs/citynav-mec/bin/python -I scripts/bc_plots.py --all`（或由 `bc_pipeline.py` Stage5 自动执行；plots/source 保存同脚本副本与每图源 CSV）。
- 最终报告/验收/审计/清单：`/home/zhangty/envs/citynav-mec/bin/python -I scripts/bc_final_report.py`；远端推送后：`--post-push`。
- 离线probe：`/home/zhangty/envs/citynav-mec/bin/python -I scripts/bc_td3_probe.py`；SAC续训审计：`scripts/bc_sac_resume_audit.py`；固定策略审计：`scripts/bc_verify_fixed.py`；PPO C1重排审计：`scripts/bc_verify_ppo.py`。
- 所有 checkpoint 与历史对照 SHA 见 `final_status/checkpoint_manifest.json` / `.csv`；大型 checkpoint 保留在服务器原目录，未复制进 Git。

### 10.3 限制与说明
- TD3-T3/T4 未做闭环 C1/Val-Seen（按用户指令），其结论仅来自训练指标 + 实际 Linear 结构审计 + 固定离线 probe；不能从离线 probe 直接推断闭环性能。
- 固定策略为历史策略闭环 journal 审计复用，不重新训练；其内部机理未在本轮重新调参；旧 PPO Ep5500 的 Val-Seen 历史结果已排除。
- 仅完成 Dev-300 C1 与 Val-Seen 2498；未执行 Val-Unseen/Test；训练 Reward M100/M200 为严格完整窗口原始均值无二次平滑，y轴 0.5–0.8 显示若截断已在 Figure 2 变体与源 CSV 标注；训练 SLE_train 是训练代理指标，不是闭环 SLE。
- 所有历史实验、其他用户进程与全局 GPU 配置均未修改；本实验仅使用自有目录、自有服务和自有 checkpoint。

### 10.4 GitHub 远端验证
- 最终交付推送：stage=`stage5_final_delivery`，commit=`7698b11bf694590603bec2c5b58132802554f350`，all_done=True，remote_verified=True，时间=2026-12-29 03:04:46。
- 远端验证记录：`GITHUB_VERIFY.json` stage5 commit=`7698b11bf694590603bec2c5b58132802554f350` remote_verified=True；stage5b_commit=`None`；authoritative 文件 `final_status/GITHUB_VERIFY.json`、`final_status/FINAL_PUSHED.json`、`FINAL_PUSHED.json` 已选择性推送并由 GitHub API/远端 tree 校验。

---

### Post-push 远端验证记录（2026-12-29 03:05:09）

<!-- GITHUB_POST_PUSH -->

- FINAL_PUSHED: `{"time": "2026-12-29 03:04:46", "stage": "stage5_final_delivery", "all_done": true, "commit": "7698b11bf694590603bec2c5b58132802554f350", "remote_verified": true}`
- GITHUB_VERIFY: `{"time": "2026-12-29 03:04:46", "stage": "stage5_final_delivery", "commit": "7698b11bf694590603bec2c5b58132802554f350", "remote_verified": true}`

- 结论：Stage5 最终交付提交已由 GitHub API/远端 SHA 与 tree 校验；本 Stage5b 更新验收清单、最终审计与报告，再推送验证记录由远端复核。

