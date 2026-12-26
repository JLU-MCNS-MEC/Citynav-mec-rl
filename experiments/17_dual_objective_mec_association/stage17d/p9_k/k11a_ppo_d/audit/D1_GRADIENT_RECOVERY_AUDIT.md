# D1 Gradient Recovery & Real Projection Update Audit
- Time: 2026-12-26 16:01:16
- Historical real residual buffer source (read-only): `/data/citynav_mec/runs/p9_k/k11/K11-A/D_ppo/stage_500.pt` rows=1004 chunks=19
- Method: M1 causal cross-fitted task-fold ridge success proxy (gd_core.SuccessValueProxy exact class) + exact residual allocation; same joint advantage denominator/clamp; same joint PPO-Clip branch for J_S/J_L.

## Projection disabled: original PPO update recovery
- Param max abs error vs original ppo_update_p9: 0.000e+00 (rel 0.000e+00)
- Optimizer state max abs error: 0.000e+00 (rel 0.000e+00)
- Max gradient identity ||g_policy-(0.1 g_S+0.9 g_L)||: 1.313e-06 (rel 3.901e-06)
- Scalar surrogate identity max error: 4.701e-07
- Identity max errors: reward=4.768e-08, value=5.364e-08, adv_raw=2.585e-07, adv_used=4.768e-06
- PASS: True

## Projection enabled: real gradient replacement applied to optimizer
- Single full-batch update triggered: 1 / 1 minibatches; applied: 1
- Triggered minibatch actual_backward_source: ['projected_policy_grad_plus_original_entropy_value']
- Max applied descent gradient reconstruction error: 0.000e+00
- Manual independent projection + clip_grad_norm + Adam reference: param max abs error 0.000e+00, opt state max abs error 0.000e+00
- Projection unit test: dot<0=True, |dot(g_L_proj,g_S)|=8.583e-06
- PASS: True
