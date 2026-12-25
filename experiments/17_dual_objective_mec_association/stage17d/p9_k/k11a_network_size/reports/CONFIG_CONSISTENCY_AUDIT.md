# K11-A-NetSize — Configuration Consistency Audit

Generated at: 2026-12-25 20:25:14

## Audit result

- **All config consistency checks passed: YES** (432 comparison records, 0 mismatches).
- Historical effective_configs read-only: ddqn: `/data/citynav_mec/runs/p9_k/k11/K11-A/D_dqn/effective_config.json` (SHA256 db8b81dee9dc4c98…)；ddpg: `/data/citynav_mec/runs/p9_k/k11/K11-A/D_ddpg/effective_config.json` (SHA256 49b3692cb5b511dd…)；td3: `/data/citynav_mec/runs/p9_k/k11a_ext/K11-A/D_td3/effective_config.json` (SHA256 3acd511d39ad4e62…)；sac: `/data/citynav_mec/runs/p9_k/k11a_ext/K11-A/D_sac/effective_config.json` (SHA256 bf12583cc813e4d9…)
- Original implementation: original K11-A decayed learning rate (NOT FixedLR). Only two variables deliberately differ: `hidden_dims` ([256,256] → [128,128] or [256,128]) and training length exactly 4000 episodes (original schedule/LR/epsilon schedule remains 4000 episodes). No other hyperparameter/reward/state/env/seed/task-order change.
- **DDQN verification**: original historical algorithm key `dqn` actually implements Double DQN in `updates_p9.dqn_target`: `a_star = q(s').masked_fill(mask,-1e18).argmax(1); nxt = qt(s').gather(1,a_star)` — online network selects next action, target network evaluates its value. This experiment trains true Double DQN under key `ddqn`; no Standard DQN, Dueling DQN or Dueling DDQN.

## Key unchanged hyperparameters (verified in code/effective config)

| Item | Original K11-A | K11-A-NetSize | Changed |
|---|---|---|---|
| state_dim | 159 | 159 | False |
| action_dim | 10 | 10 | False |
| seed | 42 | 42 | False |
| episodes | 5000 | 4000 | True |
| lr_schedule_episodes | 4000 | 4000 | False |
| gamma | 1.0 | 1.0 | False |
| batch | 128 | 128 | False |
| replay_cap | 50000 | 50000 | False |
| warmup | 2000 | 2000 | False |
| update_every | 4 | 4 | False |
| grad_clip | 1.0 | 1.0 | False |
| tau | 0.005 | 0.005 | False |
| target_sync_steps | 200 | 200 | False |
| policy_delay | 2 | 2 | False |
| ddqn_n_step | 5 | 5 | False |
| ddpg_td3_sac_n_step | 1 | 1 | False |
| ddqn_lr | 1e-4 -> 3e-5 linear over 4000 eps | 1e-4 -> 3e-5 linear over 4000 eps | False |
| ddpg_td3_sac_actor_lr | 3e-4 -> 1e-4 linear over 4000 eps | 3e-4 -> 1e-4 linear over 4000 eps | False |
| ddpg_td3_sac_critic_lr | 3e-4 -> 1e-4 linear over 4000 eps | 3e-4 -> 1e-4 linear over 4000 eps | False |
| sac_alpha_optimizer_lr | 0.0003 | 0.0003 | False |
| epsilon_schedule | 1.0 -> 0.05 linear over 4000 eps (DDQN/DDPG/TD3) | 1.0 -> 0.05 linear over 4000 eps (DDQN/DDPG/TD3) | False |
| sac_alpha_init_min_max | 3e-4 / 1e-5 / 1e-3 | 3e-4 / 1e-5 / 1e-3 | False |
| sac_auto_alpha | True | True | False |
| sac_eta_target_entropy_coef | 0.5 | 0.5 | False |
| reward | K10-A G=0.1*S+0.9*(1-L/400), T=0 failure G=0 | same | False |
| state_history_sr | window 100, prior mean 0.5 weight 20 | same | False |
| expert_pool_predictors | stage14r frozen 5 experts + 2 predictors | same | False |
| task_order | train1000_tasks + round_orders seed42 deterministic | same | False |
| hidden_dims | [256,256] single hidden=256 reused twice | baseline [256,256]; new [128,128] and [256,128] | True |
| network_activation_heads_extras | ReLU; ActorCritic pi+v; QNet linear output | same; no LayerNorm/BatchNorm/Dropout/Attention/Residual/Dueling/extra encoder | False |
| algorithm_name_ddqn | historical algorithm key 'dqn' but actual Double DQN (online q argmax, target qt gather) | algorithm key ddqn, true Double DQN | False |
| closed_loop_verification | historical K11-A had dev300/val-seen | none: training/analysis only (Dev-300/C1/Val-Unseen/Test/fixed policies forbidden) | True |

Detailed config-key comparisons: `audit/config_consistency_audit.csv`; controlled variables table: `audit/controlled_variables.csv`.
