# PPO-D Implementation & Config Consistency Audit
- Time: 2026-12-26 16:01:16
- Original PPO implementation read-only: `train_p9k11.py`, `updates_p9.py`, `nets17.py`, `train17c.py`, `train_p7.py`, `k10_common.py`, `k10_ext_common.py`; GD M1 implementation reused read-only from `gd_core.py` (`SuccessValueProxy`, `DiagPpoBuffer`).
- Historical reference files verified: original PPO 5000-row history=5000 rows; GD gradient updates=176, transitions=176; NetDepth histories rows={'ddqn': 5000, 'ddpg': 5000, 'td3': 5000, 'sac': 5000}
- Source SHAs: train_p9k11.py=38d146bc6744df1e7af9bf7dbec98a4546a7f611c325c26a938140a4bbc9e06f
  updates_p9.py=abd6df77351997dd86ae98718948d2c5758cb9b87fc589075ca3b5f1cf86ac9a, nets17.py=a49aca1ecd262ecdf8faa6e4398212820b769dfa701bd78b50f3303b073a99b9
  k10_common.py=9405e4104af9b674897b68f7f01b69cf4e918c596d084803527e21a601a3d796, k10_ext_common.py=ca164261a9ea6b6ec60492467acfba5b7db80f08d54981b28b8dd1b364f2e307
  gd_core.py=ff6f9833f378ed12aa7286c0af2c6d69e9e77cc7df25f6656dac323e0fca2ec9, gd_train.py=2faa0a2b11172318595839b212407226fc0588730d866b3afd0d6d9d1d3fcc81
- State 159, action 10, action mask via masked_softmax, reward K10-A unchanged verified row/episode identity in trainer; env/tasks/orders/predictor/expert pools loaded from same frozen K11-A sources.
- NetDepth-FixedLR: only hidden layers [256,256,256] + fixed LR 1e-4 differ from original PPO; no D1/D3 mechanism; no scheduler; trainer asserts all opt param_group lr==1e-4 every episode from 1..5000.
- D1: original 2-hidden net; original LR 3e-4->1e-4 over 4000 then 1e-4; reward/advantage M1; joint PPO-Clip branch; joint normalization/clamp; real projection replaces policy gradient component only when trigger; entropy/value gradients and global grad clip/Adam preserved; full diagnostics logged.
- D3: original 2-hidden net; original LR; M1 differential GAE actor advantage lambda_S=1.0/lambda_L=0.99; joint normalization; critic target original total GAE lambda=0.99; no D1 projection, no extra layers, no reward/env change; full diagnostics/transitions logged.
- No closed-loop evaluation, no Dev-300/C1/Val-Seen/Val-Unseen/Test, no non-PPO retraining, no original PPO retraining as 4th task, no PPO-E, no reward/state/action/expert/predictor changes.

## Checks

- PASS — netdepth_fixedlr_architecture: [256, 256, 256]
- PASS — netdepth_initial_lr_1e-4: [0.0001]
- PASS — d1_architecture: [256, 256]
- PASS — d1_initial_lr_3e-4: [0.0003]
- PASS — d3_architecture: [256, 256]
- PASS — d3_initial_lr_3e-4: [0.0003]
- PASS — state_dim_159: 159
- PASS — action_dim_10: 10
- PASS — episodes_5000_seed42: [5000, 42]
- PASS — ppo_hyperparams_original: {'gamma': 1.0, 'ppo_gae_lambda': 0.99, 'ppo_clip': 0.2, 'ppo_rollout': 2048, 'ppo_minibatch': 128, 'ppo_epochs': 4, 'ppo_entropy': 0.001, 'value_loss_coef': 0.5, 'ppo_target_kl': 0.02, 'grad_clip_norm': 1.0}
- PASS — lr_schedule_4000_final_1e-4: d1/d3 linear 3e-4 -> 1e-4 over episodes 1..4000, constant 1e-4 after; netdepth fixed 1e-4 all 5000
- PASS — d1_config: {'method': 'joint_branch_preserving_two_objective_gradient_asymmetric_projection', 'alpha': 0.1, 'beta': 0.9, 'protect': 'success', 'eps': 1e-12, 'zero_grad_threshold': 1e-08, 'zero_grad_thresholds': [1e-12, 1e-10, 1e-08, 1e-06], 'clip_branch': 'same joint branch surr1<=surr2 for sub-objectives J_S,J_L', 'normalization': 'same joint denominator and common clamp factor; never independent sub normalization'}
- PASS — d3_config: {'method': 'differential_dual_objective_gae_actor_advantage_only', 'alpha': 0.1, 'beta': 0.9, 'gamma': 1.0, 'lambda_S': 1.0, 'lambda_L': 0.99, 'critic_gae_lambda': 0.99, 'critic_target': 'unchanged original total reward GAE lambda=0.99 returns=adv_total_raw+VAL', 'value_proxy': 'M1 causal cross-fitted task-fold ridge success value proxy + exact residual allocation (gd_core.SuccessValueProxy reused)', 'restore_test_lambda': {'lambda_S': 0.99, 'lambda_L': 0.99}}
- PASS — scope_no_closed_loop_no_retrain_other: {'training_only': True, 'no_dev300': True, 'no_c1': True, 'no_val_seen': True, 'no_val_unseen': True, 'no_test': True, 'no_non_ppo_retraining': True, 'no_original_ppo_retraining': True, 'no_ppo_e': True, 'no_reward_change': True, 'no_state_change': True, 'no_action_space_change': True, 'no_expert_predictor_change': True, 'no_historical_overwrite': True, 'episodes_exact': 5000, 'formal_tasks_exact': 3, 'total_episodes': 15000}
- PASS — D1_projection_off_recovers_original_PPO_update: {'param_max_abs_err': 0.0, 'opt_state_max_abs_err': 0.0, 'grad_identity_max_rel_err': 3.90102904963545e-06}
- PASS — D1_real_projection_update_applied_and_verified: {'n_triggered': 1, 'n_applied': 1, 'manual_param_max_abs_err': 0.0, 'max_applied_recon_err': 0.0}
- PASS — D3_lambdaS099_lambdaL099_recovers_original_PPO_update_full: {'param_max_abs_err': 1.1175870895385742e-07, 'adv_used_max_err': 4.887580871582031e-06, 'policy_grad_cos': 1.0000004768371582}
- PASS — D3_lambdaS099_lambdaL099_recovers_original_PPO_update_truncated_prefix: {'param_max_abs_err': 7.450580596923828e-08, 'n_rows': 900}
- PASS — D3_differential_GAE_actual_effect_and_critic_target_unchanged: {'adv_D3_vs_total_raw_max_err': 0.06820936501026154, 'critic_returns_err': 0.0, 'long_bin_delta': 0.35183768828709916}
- PASS — checkpoint_save_load_roundtrip_all_variants: [{'variant': 'netdepth_fixedlr', 'param_max_abs_err': 0.0, 'optimizer_max_abs_err': 0.0, 'buffer_roundtrip': True, 'value_proxy_roundtrip': True, 'meta_roundtrip': True, 'has_rng': True, 'pass': True}, {'variant': 'd1', 'param_max_abs_err': 0.0, 'optimizer_max_abs_err': 0.0, 'buffer_roundtrip': True, 'value_proxy_roundtrip': True, 'meta_roundtrip': True, 'has_rng': True, 'pass': True}, {'variant': 'd3', 'param_max_abs_err': 0.0, 'optimizer_max_abs_err': 0.0, 'buffer_roundtrip': True, 'value_proxy_roundtrip': True, 'meta_roundtrip': True, 'has_rng': True, 'pass': True}]
