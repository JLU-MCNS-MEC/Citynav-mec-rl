# Smoke Test Report — K11-A-PPO-D
- Time: 2026-12-26 16:01:12
- All smoke tests used independent `/tmp/pd_smoke_*` directories; formal training later started fresh in separate server directories; no smoke weights/optimizer/RNG/rollout state inherited.
- Preflight audit result: all_pass=True (20 checks).

## Preflight identity/recovery/smoke checks
- D1 projection disabled vs original PPO on real historical stage_500 residual buffer: param max abs err=0.000e+00, optimizer state max abs err=0.000e+00, gradient identity max rel err=3.901e-06; PASS=True.
- D1 real projection update (single full-batch + clip + Adam): triggered/applied=1/1; applied descent grad recon err=0.000e+00; manual reference param err=0.000e+00; PASS=True.
- D3 lambda_S=lambda_L=0.99 full buffer recovery: param max abs err=1.118e-07, normalized adv err=4.888e-06, first-minibatch policy grad cos=1.000000477, single Adam step param err=7.451e-09; PASS=True.
- D3 lambda_S=lambda_L=0.99 truncated-prefix (900 rows, ends nonterminal bootstrap): param max abs err=7.451e-08; PASS=True.
- D3 formal lambda_S=1.0/lambda_L=0.99 effect: raw advantage max diff vs original=0.0682; critic returns original max diff=0.000e+00; long remaining 100+ bin delta=+0.3518; PASS=True.
- Network architecture checks: NetDepth ActorCriticPPONetDepth 175371 params hidden [256,256,256]; D1/D3 ActorCritic17 109579 params hidden [256,256]; no forbidden modules; state 159/action 10; optimizer initial LR 1e-4 NetDepth, 3e-4 D1/D3; LR schedule simulated all 5000 eps.
- Checkpoint save/load roundtrip all 3 variants: PASS; RNG state, ppo_buf, optimizer, value proxy (D1/D3) and metadata preserved.

## Actual trainer short smoke (GPU, real env/reward, temp dirs)
- **netdepth_fixedlr**: episodes=2, updates=3, elapsed=8.6s, history rows=2, contiguous=True, max_reward_identity_diff=4.441e-16, max_step_sum_identity_diff=1.110e-16, final_buffer_audit_pass=True, state_dim=159, hidden_dims=[256, 256, 256], lr_mode=fixed_1e-4_all_optimizers_all_episodes.
- **d1**: episodes=3, updates=8, elapsed=4.9s, history rows=3, contiguous=True, max_reward_identity_diff=3.886e-16, max_step_sum_identity_diff=0.000e+00, final_buffer_audit_pass=True, state_dim=159, hidden_dims=[256, 256], lr_mode=original_linear_decay_3e-4_to_1e-4_over_4000_then_1e-4.
- **d3**: episodes=3, updates=8, elapsed=5.3s, history rows=3, contiguous=True, max_reward_identity_diff=3.886e-16, max_step_sum_identity_diff=0.000e+00, final_buffer_audit_pass=True, state_dim=159, hidden_dims=[256, 256], lr_mode=original_linear_decay_3e-4_to_1e-4_over_4000_then_1e-4.
- D1 and D3 2-episode smoke were resumed from ep2 checkpoint to ep3 (temp dirs): history rows [1,2,3] contiguous, updates/logs continued without duplicate episodes; PASS.
- History required fields present (episode, global_step, task_id, task_order, success, episode_reward, reward success/latency components, avg single-step latency, cumulative latency, valid service count, navigation steps, failure/termination reason, no-feasible count, 10 MEC node selection counts, expert selection counts, LR, elapsed, GPU, seed).
- D1/D3 update JSON logs include required update-level/minibatch metrics and specialized diagnostic fields; D3 transition CSV.gz fields verified (score-based analysis later).
- Formal training not started from smoke; formal launch report separate.
