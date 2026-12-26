# PPO Implementation Audit — K11-A Original PPO

- Time: 2026-12-26 08:45:41
- Source read-only: `train_p9k11.py`, `updates_p9.py`, `nets17.py`, `train_p7.py`, `k10_common.py`, `k10_ext_common.py`; historical effective_config read for cross-check.

## Verified actual training logic (not only config inference)

- **variant**: `K11-A`
- **algorithm**: `Original PPO (unchanged)`
- **state_dim**: `159`
- **action_dim**: `10`
- **network**: `ActorCritic17(state_dim=159, hidden=256, n_act=10): body=Linear(159,256)+ReLU+Linear(256,256)+ReLU; pi=Linear(256,10); v=Linear(256,1)`
- **shared_body**: `True`
- **actor_head**: `pi Linear(256,10)`
- **critic_head**: `v Linear(256,1)`
- **optimizer**: `torch.optim.Adam(ac.parameters(), lr=cfg['lr_actor']) default betas=(0.9,0.999), eps=1e-8, weight_decay=0`
- **lr_schedule**: `per episode: lo=3e-4, hi=1e-4 for non-DQN; lr=lo+(hi-lo)*min((ep-1)/(schedule-1),1); schedule=4000`
- **rollout_buffer**: `K10PpoBuffer; update triggered inside transition callback when len(ppo_buf)>=ppo_rollout(2048); buffer cleared at end of update`
- **rollout_trigger**: `on_transition callback after buffer.add; may trigger mid-episode; incomplete tail chunk bootstrap uses ac(s2) current value`
- **reward**: `K10-A G_i=0.1*S_i+0.9*(1-L_i/400), L_i=D_i/T_i, T_i>0; zero-service T_i=0 failure G=0; step r_lat=-0.9*(c_t-c_{t-1}); terminal T>0: +0.9+0.1*S; gamma=1`
- **gae_lambda_used**: `0.99`
- **gae_lambda_config_field_unused**: `0.95`
- **gamma**: `1.0`
- **gae_chunks**: `break at terminal or truncated row; bootstrap only for last nonterminal row of each chunk using ac(s2) under no_grad; else stored next VAL`
- **advantage_normalization**: `(adv - mean(adv)) / (std(adv, unbiased=False) + 1e-8); then clamp(-10,10)`
- **ppo_epochs**: `4`
- **ppo_minibatch**: `128`
- **ppo_clip**: `0.2`
- **ppo_entropy**: `0.001`
- **ppo_target_kl**: `0.02`
- **target_kl_stop**: `after each epoch: if mean(minibatch approx_kl) > 1.5 * ppo_target_kl then stop remaining epochs`
- **policy_loss**: `loss_pi = -mean(min(ratio*adv, clip(ratio,1-clip,1+clip)*adv)) - entropy_coef * mean_entropy`
- **value_loss**: `loss_v = mse_loss(val, returns), returns=adv+VAL; total loss = loss_pi + 0.5*loss_v`
- **gradient_clip**: `base.grad_norm before clip; if nonfinite: opt.zero_grad(); continue; else torch.nn.utils.clip_grad_norm_(ac.parameters(),1.0); opt.step()`
- **minibatch_shuffle**: `per epoch: perm=torch.randperm(n, device=device); minibatches perm[i:i+mb]`
- **checkpoint_save**: `every save_every=100 episodes: last.pt + training_state; every 500: stage_500.pt + prev.pt; every1000: checkpoints/milestone_N.pt; episode4000 final residual buffer update + last/stage/milestone updates`
- **effective_config_original**: `{'gamma': 1.0, 'episodes': 5000, 'hidden': 256, 'lr_actor': 0.0003, 'ppo_epochs': 4, 'ppo_clip': 0.2, 'gae_lambda': 0.95, 'ppo_minibatch': 128, 'ppo_entropy': 0.001, 'ppo_target_kl': 0.02, 'ppo_gae_lambda': 0.99}`
- **effective_config_top**: `{'experiment': 'K11-A', 'variant': 'K11-A', 'algorithm': 'ppo', 'state_dim': 159, 'episodes': 5000, 'schedule': 4000, 'seed': 42, 'ppo_rollout': 2048, 'gamma': 1.0, 'alpha': 0.1, 'beta': 0.9, 'lambda_hist': 0.0, 'd_ref_ms': 400.0}`
- **source_ppo_update_has_clear**: `True`
- **source_ppo_update_sorted**: `True`
- **config_vs_actual_differences**: `["effective_config.config.gae_lambda=0.95 exists but PPO call uses cfg['ppo_gae_lambda']=0.99; actual GAE lambda =0.99", 'original effective_config.episodes=5000 (K11-A original extended run); this diagnostic reproduction strictly uses 4000 episodes with LR schedule period 4000', 'target KL stop threshold is 1.5*ppo_target_kl=0.03 (not 0.02); ppo_target_kl itself=0.02']`

## Key actual-code vs config findings

- effective_config.config.gae_lambda=0.95 exists but PPO call uses cfg['ppo_gae_lambda']=0.99; actual GAE lambda =0.99
- original effective_config.episodes=5000 (K11-A original extended run); this diagnostic reproduction strictly uses 4000 episodes with LR schedule period 4000
- target KL stop threshold is 1.5*ppo_target_kl=0.03 (not 0.02); ppo_target_kl itself=0.02

## Prior diagnostic distinction

- Prior K11-A-PPO-Diagnostic used 100 counterfactual states / 999 actions / 3 repeats = 2997 Monte-Carlo branches and frozen-policy dual-objective advantage surrogates; 98/100 states had near-zero success surrogate gradient, only 2 states had computable cosine (1 conflict, 1 aligned), aggregate cosine ~0.2348. That is NOT real training gradient.
- This experiment diagnoses actual rollout actions, actual old log-prob, actual GAE/advantage normalization/clamp, actual PPO-Clip branch, actual minibatches/epochs, actual Adam parameter updates, and shared Actor-Critic gradient interaction.
