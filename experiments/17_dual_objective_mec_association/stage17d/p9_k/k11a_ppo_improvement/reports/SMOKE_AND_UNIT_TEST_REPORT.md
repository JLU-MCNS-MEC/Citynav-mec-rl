# K11-A PPO 改进实验单元测试与 Smoke Test 报告

- 生成时间：2026-12-25（CST）
- 正式训练前所有单元测试与真实环境 smoke test 均在独立临时目录完成；未将 smoke 更新结果用于正式训练初始化。

## 1. 单元测试

命令：`/home/zhangty/envs/citynav-mec/bin/python -m pytest -q tests/test_improvement.py`
结果：**7 passed**（完整输出见 `reports/UNIT_TEST_OUTPUT.txt`）。

| 测试 | 核查内容 | 结果 |
|---|---|---|
| test_physical_pairs_and_loss_direction | 仅同专家、可行、`d_i<d_j-tol` 且 `E_i<=E_j+tol` 构成优势对；权重为正；辅助损失梯度降低时提高支配节点相对 logits | PASS |
| test_prior_B_zero_residual_init_and_deterministic_policy | B 残差末层全零；共享 backbone/critic 随机非零；初始确定性 argmax 复现 RAGA-SR；融合概率=先验概率 | PASS |
| test_reward_decomposition_identity_and_buffer | C `r=0.1*r_S+0.9*r_L` 分解恒等与 buffer 审计（误差 1.11e-16） | PASS |
| test_ppo_update_variants_cpu | A/B/C 端到端 PPO update：A 物理损失/辅助与策略梯度范数；B 融合策略 LOGP/prior/fused entropy/KL；C 奖励/GAE/return 线性恒等误差≤1e-15、双 Critic loss | PASS |
| test_all_variants_policy_probabilities_and_feasibility | A/B/C 可行动作概率和=1、不可行动作概率=0、无 NaN/溢出、采样与确定性动作均可行 | PASS |
| test_empty_mask_returns_none | 空可行 MEC 掩码返回 None（环境按原规则终止） | PASS |
| test_checkpoint_dual_critic_keys_and_restore | A/B 参数量 109,579；C 参数量 109,836（新增 257 参数）；C state dict 含 v_s/v_l；保存加载一致 | PASS |

## 2. 真实环境 Smoke Test（服务器独立目录）

所有 smoke 使用独立目录 `/data/citynav_mec/runs/p9_k/k11a_ppo_improvement/smoke/`，每个进程重新设置 seed=42，正式训练另用全新空目录。

### 2.1 训练 Smoke（各 2 Episode，GPU1/2）

| 组 | Episode | reward | steps | reward identity max error | 额外核查 |
|---|---|---|---|---|---|
| A | 1,2 | 0.520643, 0.461747 | 160, 90 | 1.11e-16 | 最终 residual PPO update 成功：physical_ranking_loss=0.150184、weighted=0.015018、aux grad norm=0.01908、policy grad norm=0.35499、valid_pair_count≈4.96；梯度非零 |
| B | 1,2 | 0.625759, 0.666118 | 160, 64 | 2.22e-16 | ep1 residual_logit_norm=0、centered_residual_logit_norm=0、kl_fused_prior=0、prior entropy=fused entropy=1.79280；确定性融合 argmax 与 RAGA-SR 一致率=1.0；采样动作一致率 0.375（先验随机采样）；PPO update 成功（loss_pi=-0.0911, loss_v=0.0556, grad=0.6222, approx_kl=0.000589） |
| C | 1,2 | 0.520643, 0.461747 | 160, 90 | 1.11e-16 | reward_decomposition_error=0、gae_identity_error=8.88e-16、return_identity_error=8.88e-16；final update loss_vs=0.000382、loss_vl=0.05293、loss_v=0.02666；C 初始 Actor 与 A 在相同 seed 下产生完全相同动作/回报（共享 body/pi 初始化顺序一致，额外 Critic 头不影响 Actor RNG） |

### 2.2 评估 Smoke（Dev-300 前 2 任务，独立 out 目录）

- **C**：`DONE_EVAL K11-A-PPO-C dev300 n=2`，audit PASS；n=2、avg_reward=0.639634、SR=0.5、L_succ=123.99ms、SWE/SLE=0.36051、LCSR@120=0；extra diagnostics 正常记录 decision steps=219、同专家最低命中率=0.65297、regret=18.576ms、支配违反率=0.34703、支配概率质量=0.50298、policy entropy=2.29205、`success_value_mae=0.09180`、`latency_value_mae=0.31997`（小样本且 checkpoint 未训练，仅验证字段与数值管线）。
- **B**：`DONE_EVAL K11-A-PPO-B dev300 n=2`，audit PASS；n=2、avg_reward=0.742499、SR=0.5、L_succ=93.007ms、SWE/SLE=0.39537、LCSR@120=0.5；prior_action_agreement_rate=0.99013、prior_expert_agreement_rate=0.99013、prior_correction_rate=0.00987、prior entropy=1.74639 vs fused entropy=1.74682、kl_fused_prior=0.000617、residual_logit_norm=0.12018；说明评估阶段确实使用与训练一致的完整融合策略，并正确记录先验一致率/修正率。
- 评估 worker 对每个任务强制检查：K10-A reward 恒等（≤1e-8）、step-sum 恒等、`T=n_service_events`、终止事件=1、零服务=0 奖励、history SR before/after 连续一致、任务顺序/identity/checkpoint SHA；journal fsync 与断点续跑审计通过。

## 3. 结论

- A/B/C 的数学定义、梯度方向、先验融合、双目标分解/GAE 线性恒等、可行性掩码、检查点结构与真实环境闭环均通过测试；可进入正式三组 0→6000 Episode 训练。
