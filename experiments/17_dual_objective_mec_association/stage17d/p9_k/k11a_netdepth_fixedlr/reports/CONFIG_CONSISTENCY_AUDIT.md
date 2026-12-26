# K11-A-NetDepth-FixedLR Config Consistency Audit

- Time: 2026-12-26 09:47:26
- Purpose: verify only intended changes (3 hidden layers [256,256,256]; fixed optimizer LR 1e-4 including SAC alpha optimizer; training length 4000) versus original K11-A effective configs.
- Reward/state/environment, gamma, batch, replay, warmup, update_every, grad_clip, tau, seed, epsilon schedule, TD3 policy_delay, SAC alpha parameters remain original.
- Explicit difference: historical K11-A-FixedLR SAC used alpha optimizer LR=3e-4; this experiment uses 1e-4 for the alpha optimizer while keeping alpha auto-tuning (initial alpha 3e-4, min 1e-5, max 1e-3, target entropy coef 0.5).

| Algorithm | Key | Original K11-A | New NetDepth-FixedLR | Changed | Note |
|---|---|---|---|---|---|
| DDQN | state_dim | 159 | 159 | False | unchanged |
| DDQN | action_dim | 10 | 10 | False | unchanged |
| DDQN | hidden_layers | "2 x 256 (hidden=256)" | "[256, 256, 256] (3 hidden layers)" | True | structural change: third 256 hidden layer |
| DDQN | activation | "ReLU" | "ReLU" | False | unchanged |
| DDQN | optimizer | "Adam" | "Adam" | False | unchanged |
| DDQN | gamma | 1.0 | 1.0 | False |  |
| DDQN | batch | 128 | 128 | False |  |
| DDQN | replay_cap | 50000 | 50000 | False |  |
| DDQN | warmup | 2000 | 2000 | False |  |
| DDQN | update_every | 4 | 4 | False |  |
| DDQN | grad_clip | 1.0 | 1.0 | False |  |
| DDQN | tau | 0.005 | 0.005 | False |  |
| DDQN | seed | 42 | 42 | False |  |
| DDQN | episodes | 5000 | 4000 | True | formal run length 4000 this experiment (historical cut to first 4000); original config 5000 |
| DDQN | epsilon_init | 1.0 | 1.0 | False |  |
| DDQN | epsilon_final | 0.05 | 0.05 | False |  |
| DDQN | epsilon_decay_episodes | 4000 | 4000 | False | epsilon decay preserved unchanged; LR decay disabled independently |
| DDQN | target_sync_steps | 200 | 200 | False |  |
| DDQN | td3_policy_delay | 2 | 2 | False |  |
| DDQN | ddqn_n_step | 5 | 5 | False |  |
| DDQN | sac_alpha_init | 0.0003 | 0.0003 | False |  |
| DDQN | sac_alpha_min | 1e-05 | 1e-05 | False |  |
| DDQN | sac_alpha_max | 0.001 | 0.001 | False |  |
| DDQN | sac_eta | 0.5 | 0.5 | False |  |
| DDQN | sac_auto_alpha | true | true | False |  |
| DDQN | lr_dqn | "initial 1e-4 decaying to 3e-5 over 4000 ep" | 0.0001 | True | fixed 1e-4 all episodes; no decay |
| DDQN | lr_schedule | "linear decay (1e-4 -> 3e-5)" | "disabled_fixed_1e-4_all_episodes" | True |  |
| DDPG | state_dim | 159 | 159 | False | unchanged |
| DDPG | action_dim | 10 | 10 | False | unchanged |
| DDPG | hidden_layers | "2 x 256 (hidden=256)" | "[256, 256, 256] (3 hidden layers)" | True | structural change: third 256 hidden layer |
| DDPG | activation | "ReLU" | "ReLU" | False | unchanged |
| DDPG | optimizer | "Adam" | "Adam" | False | unchanged |
| DDPG | gamma | 1.0 | 1.0 | False |  |
| DDPG | batch | 128 | 128 | False |  |
| DDPG | replay_cap | 50000 | 50000 | False |  |
| DDPG | warmup | 2000 | 2000 | False |  |
| DDPG | update_every | 4 | 4 | False |  |
| DDPG | grad_clip | 1.0 | 1.0 | False |  |
| DDPG | tau | 0.005 | 0.005 | False |  |
| DDPG | seed | 42 | 42 | False |  |
| DDPG | episodes | 5000 | 4000 | True | formal run length 4000 this experiment (historical cut to first 4000); original config 5000 |
| DDPG | epsilon_init | 1.0 | 1.0 | False |  |
| DDPG | epsilon_final | 0.05 | 0.05 | False |  |
| DDPG | epsilon_decay_episodes | 4000 | 4000 | False | epsilon decay preserved unchanged; LR decay disabled independently |
| DDPG | target_sync_steps | 200 | 200 | False |  |
| DDPG | td3_policy_delay | 2 | 2 | False |  |
| DDPG | ddqn_n_step | 5 | 5 | False |  |
| DDPG | sac_alpha_init | 0.0003 | 0.0003 | False |  |
| DDPG | sac_alpha_min | 1e-05 | 1e-05 | False |  |
| DDPG | sac_alpha_max | 0.001 | 0.001 | False |  |
| DDPG | sac_eta | 0.5 | 0.5 | False |  |
| DDPG | sac_auto_alpha | true | true | False |  |
| DDPG | lr_actor | "initial 3e-4 decaying to 1e-4 over 4000 ep" | 0.0001 | True | fixed 1e-4 all episodes; no decay |
| DDPG | lr_critic | "initial 3e-4 decaying to 1e-4 over 4000 ep" | 0.0001 | True | fixed 1e-4 all episodes; no decay |
| DDPG | lr_schedule | "linear decay (3e-4 -> 1e-4)" | "disabled_fixed_1e-4_all_episodes" | True |  |
| TD3 | state_dim | 159 | 159 | False | unchanged |
| TD3 | action_dim | 10 | 10 | False | unchanged |
| TD3 | hidden_layers | "2 x 256 (hidden=256)" | "[256, 256, 256] (3 hidden layers)" | True | structural change: third 256 hidden layer |
| TD3 | activation | "ReLU" | "ReLU" | False | unchanged |
| TD3 | optimizer | "Adam" | "Adam" | False | unchanged |
| TD3 | gamma | 1.0 | 1.0 | False |  |
| TD3 | batch | 128 | 128 | False |  |
| TD3 | replay_cap | 50000 | 50000 | False |  |
| TD3 | warmup | 2000 | 2000 | False |  |
| TD3 | update_every | 4 | 4 | False |  |
| TD3 | grad_clip | 1.0 | 1.0 | False |  |
| TD3 | tau | 0.005 | 0.005 | False |  |
| TD3 | seed | 42 | 42 | False |  |
| TD3 | episodes | 5000 | 4000 | True | formal run length 4000 this experiment (historical cut to first 4000); original config 5000 |
| TD3 | epsilon_init | 1.0 | 1.0 | False |  |
| TD3 | epsilon_final | 0.05 | 0.05 | False |  |
| TD3 | epsilon_decay_episodes | 4000 | 4000 | False | epsilon decay preserved unchanged; LR decay disabled independently |
| TD3 | target_sync_steps | 200 | 200 | False |  |
| TD3 | td3_policy_delay | 2 | 2 | False |  |
| TD3 | ddqn_n_step | 5 | 5 | False |  |
| TD3 | sac_alpha_init | 0.0003 | 0.0003 | False |  |
| TD3 | sac_alpha_min | 1e-05 | 1e-05 | False |  |
| TD3 | sac_alpha_max | 0.001 | 0.001 | False |  |
| TD3 | sac_eta | 0.5 | 0.5 | False |  |
| TD3 | sac_auto_alpha | true | true | False |  |
| TD3 | lr_actor | "initial 3e-4 decaying to 1e-4 over 4000 ep" | 0.0001 | True | fixed 1e-4 all episodes; no decay |
| TD3 | lr_critic | "initial 3e-4 decaying to 1e-4 over 4000 ep" | 0.0001 | True | fixed 1e-4 all episodes; no decay |
| TD3 | lr_schedule | "linear decay (3e-4 -> 1e-4)" | "disabled_fixed_1e-4_all_episodes" | True |  |
| SAC | state_dim | 159 | 159 | False | unchanged |
| SAC | action_dim | 10 | 10 | False | unchanged |
| SAC | hidden_layers | "2 x 256 (hidden=256)" | "[256, 256, 256] (3 hidden layers)" | True | structural change: third 256 hidden layer |
| SAC | activation | "ReLU" | "ReLU" | False | unchanged |
| SAC | optimizer | "Adam" | "Adam" | False | unchanged |
| SAC | gamma | 1.0 | 1.0 | False |  |
| SAC | batch | 128 | 128 | False |  |
| SAC | replay_cap | 50000 | 50000 | False |  |
| SAC | warmup | 2000 | 2000 | False |  |
| SAC | update_every | 4 | 4 | False |  |
| SAC | grad_clip | 1.0 | 1.0 | False |  |
| SAC | tau | 0.005 | 0.005 | False |  |
| SAC | seed | 42 | 42 | False |  |
| SAC | episodes | 5000 | 4000 | True | formal run length 4000 this experiment (historical cut to first 4000); original config 5000 |
| SAC | epsilon_init | 1.0 | 1.0 | False |  |
| SAC | epsilon_final | 0.05 | 0.05 | False |  |
| SAC | epsilon_decay_episodes | 4000 | 4000 | False | epsilon decay preserved unchanged; LR decay disabled independently |
| SAC | target_sync_steps | 200 | 200 | False |  |
| SAC | td3_policy_delay | 2 | 2 | False |  |
| SAC | ddqn_n_step | 5 | 5 | False |  |
| SAC | sac_alpha_init | 0.0003 | 0.0003 | False |  |
| SAC | sac_alpha_min | 1e-05 | 1e-05 | False |  |
| SAC | sac_alpha_max | 0.001 | 0.001 | False |  |
| SAC | sac_eta | 0.5 | 0.5 | False |  |
| SAC | sac_auto_alpha | true | true | False |  |
| SAC | lr_actor | "initial 3e-4 decaying to 1e-4 over 4000 ep" | 0.0001 | True | fixed 1e-4 all episodes; no decay |
| SAC | lr_critic | "initial 3e-4 decaying to 1e-4 over 4000 ep" | 0.0001 | True | fixed 1e-4 all episodes; no decay |
| SAC | lr_schedule | "linear decay (3e-4 -> 1e-4)" | "disabled_fixed_1e-4_all_episodes" | True |  |
| SAC | sac_alpha_optimizer_lr | "3e-4 (not decayed in original K11-A/historical FixedLR)" | 0.0001 | True | this experiment fixes alpha optimizer LR=1e-4; alpha itself remains auto-tuned (init 3e-4, min1e-5, max1e-3, eta0.5, auto=True) |
