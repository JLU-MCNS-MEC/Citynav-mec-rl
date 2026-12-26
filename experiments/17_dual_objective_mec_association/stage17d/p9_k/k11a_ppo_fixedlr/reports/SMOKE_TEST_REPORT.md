# Smoke Test Report — K11-A-PPO-FixedLR
- Time: 2026-12-26 20:36:51
- All smoke tests used independent /tmp/fl_smoke_* dirs (not formal run dirs); no smoke weights/optimizer/rollout/RNG inherited by formal training.
- Preflight audit: all_pass=True (10 checks).
- Architecture/optimizer: ActorCritic17 hidden [256,256], 109579 params, no forbidden modules; FixedLR-2 optimizer LR=2e-4 all param_groups, FixedLR-3=3e-4; Adam betas=(0.9,0.999), eps=1e-8, weight_decay=0.
- Historical Original PPO 6000 audit: PASS=True; field diffs D_ppo5000 vs Extended first5000={}; GD5000 vs D_ppo={}; Extended contiguous1..7000=True; resume_source=original_episode_5000_last_pt ep 5000; LR deviation first6000=0.
- Update identity vs original ppo_update_p9 on real historical stage_500 residual buffer: lr=0.0002: param_err=0.000e+00, opt_err=0.000e+00, logits_err=0.000e+00, last metrics/adv/gradient/Adam all matched, pass=True; lr=0.0003: param_err=0.000e+00, opt_err=0.000e+00, logits_err=0.000e+00, last metrics/adv/gradient/Adam all matched, pass=True
- Checkpoint save/load roundtrip both variants: PASS (model params, optimizer state, ppo_buf, RNG, fixed LR meta).

## Actual trainer short GPU smoke (Episode0 random init, real env/reward/mask)
- **fixedlr_2**: episodes=3, updates=8, elapsed=19.1s, history_rows=3, contiguous=True, lr_set=[0.0002], fixed_lr=0.0002, hidden_dims=[256, 256], max_reward_identity_diff=2.776e-16, max_step_sum_identity_diff=5.551e-17, final_buffer_audit_pass=True
- **fixedlr_3**: episodes=3, updates=7, elapsed=19.2s, history_rows=3, contiguous=True, lr_set=[0.0003], fixed_lr=0.0003, hidden_dims=[256, 256], max_reward_identity_diff=1.110e-16, max_step_sum_identity_diff=1.110e-16, final_buffer_audit_pass=True
- D1/D3 not applicable. Both variants resumed from ep2 checkpoint to ep3 in smoke temp dirs: history episodes [1,2,3] contiguous, update logs continued, LR stayed fixed (2e-4/3e-4), no duplicate episodes.
- Required episode fields present (episode, global_step, task_id, task_order, success, episode_reward, success_reward_component, latency_reward_component, avg_single_step_latency_ms, cumulative_e2e_ms, valid_service_count, navigation_steps, failure_reason, termination_reason, no_feasible_mec_count, 10 MEC node counts, expert counts, learning_rate, elapsed_time, cumulative_elapsed_sec, gpu, seed).
- Required update fields present (policy_loss, value_loss, entropy, approx_kl, clip_fraction, gradient_norm_before_clip, gradient_norm_after_clip, gradient_clipping_triggered, learning_rate, explained_variance, actual_ppo_epochs, actual_minibatch_count, target_kl_early_stop, advantage_mean, advantage_std, return_mean, return_std).
