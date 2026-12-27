# K11-A-DDQN-DDPG-B64-LR5e5 Config Consistency Audit

- Generated (Beijing): 2026-12-27 20:09:07
- Base: historical K11-A-NetDepth-FixedLR three-hidden-layer configuration E (DDQN/DDPG) from `effective_config.json`.
- Research variables changed (ONLY two): **Batch Size 128 → 64** and **fixed LR 1e-4 → 5e-5** (all optimizer param groups; DDQN Q; DDPG actor & critic).
- All other config/training hyperparameters identical: **True**
- Unchanged: hidden `[256,256,256]` ReLU; state 159; action 10; K10-A reward `G_i=0.1*S_i+0.9*(1-L_i/400)` (alpha 0.1, beta 0.9, d_ref 400ms, lambda_hist 0, gamma 1.0); warmup 2000; replay_cap 50000; update_every 4; tau 0.005; target_sync_steps 200; n-step 5; epsilon 1.0→0.05 over 4000 (then constant 0.05); Adam optimizer type; gradient clip 1.0; frozen stage14r experts/predictors; train task/order files; seed 42; 5000 episodes fresh Ep0.
- Historical config key `policy_delay=2` is retained for config parity only; DDPG/DDQN update paths do not use it (verified source: DDPG uses `base.update_offpolicy('ddpg')` with opt_q/opt_pi + soft update tau; no twin critic/policy delay; DDQN uses `dqn_update_p9` true Double DQN).

## Per-algorithm summary

| Algorithm | Batch hist→new | Actor LR hist→new | Critic LR hist→new | Q/DQN LR hist→new | Hidden | Warmup | Replay | UpdateEvery | TargetSync | Eps schedule | Episodes | Seed | Config audit |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| DDQN | 128→64 | 0.0001→5e-05 | 0.0001→5e-05 | 0.0001→5e-05 | [256, 256, 256] | 2000 | 50000 | 4 | 200 | None | 5000 | 42 | **True** |
| DDPG | 128→64 | 0.0001→5e-05 | 0.0001→5e-05 | 0.0001→5e-05 | [256, 256, 256] | 2000 | 50000 | 4 | 200 | None | 5000 | 42 | **True** |

## Exact changed config keys (research variables only)

| Algorithm | Key | Historical | New | Allowed research variable |
|---|---|---|---|---|
| ddqn | batch | `128` | `64` | True |
| ddqn | fixed_lr | `{"enabled": true, "actor_lr": 0.0001, "critic_lr": 0.0001, "ddqn_q_lr": 0.0001, "sac_alpha_optimizer_lr": null, "no_lr_scheduler": true, "note": "LR schedule disabled; epsilon decay remains over 4000 episodes"}` | `{"enabled": true, "actor_lr": 5e-05, "critic_lr": 5e-05, "ddqn_q_lr": 5e-05, "sac_alpha_optimizer_lr": null, "no_lr_scheduler": true, "note": "LR schedule disabled; epsilon decay remains over 4000 episodes"}` | True |
| ddqn | lr_actor | `0.0001` | `5e-05` | True |
| ddqn | lr_alpha | `0.0001` | `5e-05` | True |
| ddqn | lr_critic | `0.0001` | `5e-05` | True |
| ddqn | lr_dqn | `0.0001` | `5e-05` | True |
| ddqn | lr_final_actor_critic | `0.0001` | `5e-05` | True |
| ddqn | lr_init_actor_critic | `0.0001` | `5e-05` | True |
| ddqn | lr_schedule | `"disabled_fixed_1e-4_all_episodes"` | `"disabled_fixed_5e-5_all_episodes"` | True |
| ddpg | batch | `128` | `64` | True |
| ddpg | fixed_lr | `{"enabled": true, "actor_lr": 0.0001, "critic_lr": 0.0001, "ddqn_q_lr": 0.0001, "sac_alpha_optimizer_lr": null, "no_lr_scheduler": true, "note": "LR schedule disabled; epsilon decay remains over 4000 episodes"}` | `{"enabled": true, "actor_lr": 5e-05, "critic_lr": 5e-05, "ddqn_q_lr": 5e-05, "sac_alpha_optimizer_lr": null, "no_lr_scheduler": true, "note": "LR schedule disabled; epsilon decay remains over 4000 episodes"}` | True |
| ddpg | lr_actor | `0.0001` | `5e-05` | True |
| ddpg | lr_alpha | `0.0001` | `5e-05` | True |
| ddpg | lr_critic | `0.0001` | `5e-05` | True |
| ddpg | lr_dqn | `0.0001` | `5e-05` | True |
| ddpg | lr_final_actor_critic | `0.0001` | `5e-05` | True |
| ddpg | lr_init_actor_critic | `0.0001` | `5e-05` | True |
| ddpg | lr_schedule | `"disabled_fixed_1e-4_all_episodes"` | `"disabled_fixed_5e-5_all_episodes"` | True |

## Source-code implementation audit

- `dqn_target`: online q chooses masked argmax next action: **True**; target qt gathers selected action: **True**; `dqn_update_p9` calls `dqn_target`: **True**; true Double DQN pass: **True**.
- DDPG branch in `update_offpolicy`: uses opt_q/opt_pi: **True**; soft_update tau: **True**; no twin critic: **True**; no TD3 policy delay: **True**; masked_softmax/masked_expectation: **True**; pass: **True**.
- Sources are historical frozen modules imported read-only: `updates_p9.py`, `train17c.py`, `bb_nets.py` classes `QNetNetDepth`/`ActorCriticNetDepth` (hidden exactly [256,256,256], ReLU, no LN/BN/dropout/residual/dueling).

## Errors

- none (all checks passed).
