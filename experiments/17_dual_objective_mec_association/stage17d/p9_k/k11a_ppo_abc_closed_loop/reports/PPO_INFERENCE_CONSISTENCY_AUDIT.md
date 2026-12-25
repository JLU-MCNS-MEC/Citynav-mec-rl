# PPO 闭环推理一致性审计

- 生成时间：2026-12-25 19:48:29
- 目标：验证训练实际使用的 forward 与闭环评估 worker 的 deterministic forward 在相同状态/候选时延/prior/mask/checkpoint 下严格一致；PPO-B 必须复用完整 prior+residual 融合；PPO-C 必须 strict 加载双值头且动作仅由 Actor 决定；PPO-A 不得有物理规则硬覆盖。

## K11-A-PPO-A

- checkpoint: `/data/citynav_mec/runs/p9_k/k11a_ppo_improvement/runs/A/stage_6000.pt` SHA256 `c4f655c155e64079bb0812b36732c330defd1999b3066d0130b42f2c6dfa3b3b`
- strict load missing=[] unexpected=[]；params=109579；eval_mode=True；requires_grad_any=False
- 比较状态数=5；max abs prob diff (new eval vs old training path)=0.000e+00；vs explicit reference=0.000e+00；all_ok=True
- PPO-A 无物理硬覆盖测试：{'policy_action': 5, 'raw_actor_argmax': 5, 'equal': True}

## K11-A-PPO-B

- checkpoint: `/data/citynav_mec/runs/p9_k/k11a_ppo_improvement/runs/B/stage_6000.pt` SHA256 `cbd5f49ed60ad3127789984d466e7ce40d567331fdd86b5b71323fe1066e4b43`
- strict load missing=[] unexpected=[]；params=109579；eval_mode=True；requires_grad_any=False
- 比较状态数=5；max abs prob diff (new eval vs old training path)=0.000e+00；vs explicit reference=0.000e+00；all_ok=True
- PPO-B 零残差单元测试：{'fused_action': 6, 'prior_action': 6, 'raga_sr_reference_action': 6, 'prior_action_equals_raga': True, 'zero_residual_action_equals_prior': True, 'prior_logits_norm': 6.894897937774658}（验证零残差 fused policy 确定性动作复现 RAGA-SR argmax，first-feasible 平局规则）

## K11-A-PPO-C

- checkpoint: `/data/citynav_mec/runs/p9_k/k11a_ppo_improvement/runs/C/stage_6000.pt` SHA256 `b287861e60d88069a420177eb2a7ba771ed14abc57c0f991ae4e68e236d4c46b`
- strict load missing=[] unexpected=[]；params=109836；eval_mode=True；requires_grad_any=False
- 比较状态数=5；max abs prob diff (new eval vs old training path)=0.000e+00；vs explicit reference=0.000e+00；all_ok=True
- PPO-C 动作独立性测试：扰动 v_s/v_l 头权重后 deterministic action 与 probs 完全不变（动作仅由共享 body+Actor pi 决定）；双值头参与 strict 加载与前向验证。

## 统一推理规则

- 三组均使用 `model.eval()`、`torch.no_grad()`、关闭探索、确定性 masked argmax；加载后所有 Actor 参数 `requires_grad=False`；无梯度更新。
- 动作掩码、不可行动作处理、无可行节点处理均与原始 K11-A PPO 闭环评估一致；无 Val-Seen 标签或额外先验构造。
