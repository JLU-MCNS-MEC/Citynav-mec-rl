# CONFIG_CONSISTENCY_AUDIT — K12-Joint-C

- Time: 2026-12-30 21:02:35 (Beijing)
- Result: only hidden_dims (and related tensor shapes/params) changed; all other hyperparameters, state/action/reward/env/task mapping equal historical = **True**

Historical source: K12-Joint-A config entries + K12-Joint-B actual effective_configs + actual history rows; new: K12-Joint-C `configs/config.json`.

## PPO-3x256

| Field | Historical K12-A value | K12-C value | Allowed active change? |
|---|---|---|---|
| checkpoints | `[500, 1000, 1500, 2000, 2500, 3000, 3500, 4000]` | `[500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000]` | bookkeeping/endpoint/checkpoint metadata only |
| end_episode | `None` | `6000` | bookkeeping/endpoint/checkpoint metadata only |
| episodes | `4000` | `6000` | bookkeeping/endpoint/checkpoint metadata only |
| hidden_dims | `[256, 256]` | `[256, 256, 256]` | YES (active hidden_dims) |
| historical_comparison | `None` | `{'k12a_task_name': 'K12-Joint-A-PPO-LR5-Decay', 'k12b_task_name': 'K12-Joint-B-PPO-Continue6000', 'historical_hidden_dims': [256, 256], 'new_hidden_dims': [256, 256, 256], 'only_active_change': 'hidden_dims'}` | bookkeeping/endpoint/checkpoint metadata only |
| id | `ppo_joint_a` | `ppo_c_3x256` | bookkeeping/endpoint/checkpoint metadata only |
| label | `PPO-Joint-A` | `PPO-3x256` | bookkeeping/endpoint/checkpoint metadata only |
| new_episodes_target | `None` | `6000` | bookkeeping/endpoint/checkpoint metadata only |
| origin | `None` | `fresh Episode 0 seed42 independent random initialization; no historical DRL weights/optimizer/replay loaded` | bookkeeping/endpoint/checkpoint metadata only |
| route | `None` | `C` | bookkeeping/endpoint/checkpoint metadata only |
| run_dir | `/data/citynav_mec/runs/p9_k/k12_joint_a/runs/K12-Joint-A-PPO-LR5-Decay` | `/data/citynav_mec/runs/p9_k/k12_joint_c/runs/K12-Joint-C-PPO-3x256` | bookkeeping/endpoint/checkpoint metadata only |
| task_name | `K12-Joint-A-PPO-LR5-Decay` | `K12-Joint-C-PPO-3x256` | bookkeeping/endpoint/checkpoint metadata only |

- All other config keys identical between historical K12-A and K12-C: **True**; hidden_dims expected match = True.
- Historical K12-B effective_config core retained: `{"hidden_dims": [256, 256], "state_dim": 159, "P_MIN_W": 0.05, "P_MAX_W": 0.2, "B_MIN_HZ": 2000000.0, "B_MAX_HZ": 10000000.0, "gamma": 1.0, "reward_family": "K10-A", "alpha": 0.1, "beta": 0.9, "d_ref_ms": 400.0}`.

## DDPG-2x256

| Field | Historical K12-A value | K12-C value | Allowed active change? |
|---|---|---|---|
| checkpoints | `[500, 1000, 1500, 2000, 2500, 3000, 3500, 4000]` | `[500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000]` | bookkeeping/endpoint/checkpoint metadata only |
| end_episode | `None` | `6000` | bookkeeping/endpoint/checkpoint metadata only |
| episodes | `4000` | `6000` | bookkeeping/endpoint/checkpoint metadata only |
| hidden_dims | `[256, 256, 256]` | `[256, 256]` | YES (active hidden_dims) |
| historical_comparison | `None` | `{'k12a_task_name': 'K12-Joint-A-DDPG-D2-B64', 'k12b_task_name': 'K12-Joint-B-DDPG-Continue6000', 'historical_hidden_dims': [256, 256, 256], 'new_hidden_dims': [256, 256], 'only_active_change': 'hidden_dims'}` | bookkeeping/endpoint/checkpoint metadata only |
| id | `ddpg_joint_a` | `ddpg_c_2x256` | bookkeeping/endpoint/checkpoint metadata only |
| label | `DDPG-Joint-A` | `DDPG-2x256` | bookkeeping/endpoint/checkpoint metadata only |
| new_episodes_target | `None` | `6000` | bookkeeping/endpoint/checkpoint metadata only |
| origin | `None` | `fresh Episode 0 seed42 independent random initialization; no historical DRL weights/optimizer/replay loaded` | bookkeeping/endpoint/checkpoint metadata only |
| route | `None` | `C` | bookkeeping/endpoint/checkpoint metadata only |
| run_dir | `/data/citynav_mec/runs/p9_k/k12_joint_a/runs/K12-Joint-A-DDPG-D2-B64` | `/data/citynav_mec/runs/p9_k/k12_joint_c/runs/K12-Joint-C-DDPG-2x256` | bookkeeping/endpoint/checkpoint metadata only |
| task_name | `K12-Joint-A-DDPG-D2-B64` | `K12-Joint-C-DDPG-2x256` | bookkeeping/endpoint/checkpoint metadata only |

- All other config keys identical between historical K12-A and K12-C: **True**; hidden_dims expected match = True.
- Historical K12-B effective_config core retained: `{"hidden_dims": [256, 256, 256], "state_dim": 159, "P_MIN_W": 0.05, "P_MAX_W": 0.2, "B_MIN_HZ": 2000000.0, "B_MAX_HZ": 10000000.0, "gamma": 1.0, "reward_family": "K10-A", "alpha": 0.1, "beta": 0.9, "d_ref_ms": 400.0}`.

## TD3-2x256

| Field | Historical K12-A value | K12-C value | Allowed active change? |
|---|---|---|---|
| checkpoints | `[500, 1000, 1500, 2000, 2500, 3000, 3500, 4000]` | `[500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000]` | bookkeeping/endpoint/checkpoint metadata only |
| end_episode | `None` | `6000` | bookkeeping/endpoint/checkpoint metadata only |
| episodes | `4000` | `6000` | bookkeeping/endpoint/checkpoint metadata only |
| hidden_dims | `[256, 256, 256]` | `[256, 256]` | YES (active hidden_dims) |
| historical_comparison | `None` | `{'k12a_task_name': 'K12-Joint-A-TD3-T0', 'k12b_task_name': 'K12-Joint-B-TD3-Continue6000', 'historical_hidden_dims': [256, 256, 256], 'new_hidden_dims': [256, 256], 'only_active_change': 'hidden_dims'}` | bookkeeping/endpoint/checkpoint metadata only |
| id | `td3_joint_a` | `td3_c_2x256` | bookkeeping/endpoint/checkpoint metadata only |
| label | `TD3-Joint-A` | `TD3-2x256` | bookkeeping/endpoint/checkpoint metadata only |
| new_episodes_target | `None` | `6000` | bookkeeping/endpoint/checkpoint metadata only |
| origin | `None` | `fresh Episode 0 seed42 independent random initialization; no historical DRL weights/optimizer/replay loaded` | bookkeeping/endpoint/checkpoint metadata only |
| route | `None` | `C` | bookkeeping/endpoint/checkpoint metadata only |
| run_dir | `/data/citynav_mec/runs/p9_k/k12_joint_a/runs/K12-Joint-A-TD3-T0` | `/data/citynav_mec/runs/p9_k/k12_joint_c/runs/K12-Joint-C-TD3-2x256` | bookkeeping/endpoint/checkpoint metadata only |
| task_name | `K12-Joint-A-TD3-T0` | `K12-Joint-C-TD3-2x256` | bookkeeping/endpoint/checkpoint metadata only |

- All other config keys identical between historical K12-A and K12-C: **True**; hidden_dims expected match = True.
- Historical K12-B effective_config core retained: `{"hidden_dims": [256, 256, 256], "state_dim": 159, "P_MIN_W": 0.05, "P_MAX_W": 0.2, "B_MIN_HZ": 2000000.0, "B_MAX_HZ": 10000000.0, "gamma": 1.0, "reward_family": "K10-A", "alpha": 0.1, "beta": 0.9, "d_ref_ms": 400.0}`.

## Trainer default hyperparameters read from code (not inferred from names)

- PPO: Adam optimizer, ReLU, gamma=1.0, rollout=2048, minibatch=128, epochs=4, clip=0.2, entropy=0.001, GAE lambda=0.99, target KL=0.02, value loss coef=0.5, grad clip=1.0, LR 5e-4→1e-4 linear over4000 then floor1e-4; log_std clamp [-5.0, 0.5]; resource head init uniform[-0.02,0.02], bias0; shared JointActorCritic trunk with 10 MEC logits + 4 resource Gaussian params + scalar value.
- DDPG: Adam optimizer, ReLU, gamma=1.0, fixed LR5e-5, batch64, warmup2000, update_every4, replay cap50000, tau0.005, eps max(0.05,1-0.95*(ep-1)/3999), grad clip1.0, SmoothL1 critic loss, deterministic actor + reparameterized conditional resource mapping, target networks soft-updated.
- TD3: Adam optimizer, ReLU, gamma=1.0, fixed LR1e-4, batch128, warmup2000, update_every4, replay cap50000, tau0.005, policy_delay2, target_noise_std0.2, target_noise_clip0.5, eps same schedule, grad clip1.0, twin critics min target, delayed actor/target updates.

