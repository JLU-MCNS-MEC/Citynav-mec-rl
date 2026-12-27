# K11-A-PPO-E-LR5 Config Consistency Audit

- Generated (Beijing): 2026-12-27 20:59:01
- Historical Original K11-A PPO configs read-only: ['/data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/ppo/effective_config.json', '/data/citynav_mec/runs/p9_k/k11/K11-A/D_ppo/effective_config.json']
- Overall: **True**

## Unchanged inherited fields vs Original K11-A PPO

| Field | New/expected | Original | Equal |
|---|---|---|---|
| config_vs_original / reward_family | `"K10"` | `"K10"` | True |
| config_vs_original / k10_config | `"K10-A"` | `"K10-A"` | True |
| config_vs_original / state_dim | `159` | `159` | True |
| config_vs_original / state_mode | `"pred"` | `"pred"` | True |
| config_vs_original / alpha | `0.1` | `0.1` | True |
| config_vs_original / beta | `0.9` | `0.9` | True |
| config_vs_original / lambda_hist | `0.0` | `0.0` | True |
| config_vs_original / d_ref_ms | `400.0` | `400.0` | True |
| config_vs_original / gamma | `1.0` | `1.0` | True |
| config_vs_original / ppo_rollout | `2048` | `2048` | True |
| config_vs_original / hidden | `256` | `256` | True |
| config_vs_original / hidden_dims | `[256, 256]` | `[256, 256]` | True |
| config_vs_original / ppo_minibatch | `128` | `128` | True |
| config_vs_original / ppo_entropy | `0.001` | `0.001` | True |
| config_vs_original / ppo_target_kl | `0.02` | `0.02` | True |
| config_vs_original / ppo_gae_lambda | `0.99` | `0.99` | True |
| config_vs_original / ppo_clip | `0.2` | `0.2` | True |
| config_vs_original / ppo_epochs | `4` | `4` | True |
| config_vs_original / seed | `42` | `42` | True |
| config_vs_original / action_dim | `10` | `10` | True |
| config_vs_original / tasks_sha256 | `"651d9eabb519a306106890a605a7163457367a7d306d4fbff5a566c3f0ccd4af"` | `"651d9eabb519a306106890a605a7163457367a7d306d4fbff5a566c3f0ccd4af"` | True |
| config_vs_original / orders_sha256 | `"83701280e8fec0a0a27a331a8e2790b000f49ddfb5119e8f372ed899fca1a41d"` | `"83701280e8fec0a0a27a331a8e2790b000f49ddfb5119e8f372ed899fca1a41d"` | True |
| config_vs_original / predictor_sha | `{"J1A_M": "a924ca3710c7f8fa8ddfd2b09e17ac73c3927ffa6f96b157b14155371dd8cffe", "J1BC_M": "2da1286a09a91d38ff1813bcbc4dfa7` | `{"J1A_M": "a924ca3710c7f8fa8ddfd2b09e17ac73c3927ffa6f96b157b14155371dd8cffe", "J1BC_M": "2da1286a09a91d38ff1813bcbc4dfa7` | True |
| config_vs_original / reward_formula | `"K10-A fixed additive single-step latency reward: G_i=0.1*S_i+0.9*(1-L_i/400), L_i=D_i/T_i, T_i>0; zero-service T_i=0 fa` | `"K10-A fixed additive single-step latency reward: G_i=0.1*S_i+0.9*(1-L_i/400), L_i=D_i/T_i, T_i>0; zero-service T_i=0 fa` | True |
| config_vs_original / schedule | `4000` | `4000` | True |
| task:ppo_e / hidden_dims | `true` | `true` | True |
| task:ppo_e / episodes | `true` | `true` | True |
| task:ppo_e / seed | `true` | `true` | True |
| task:ppo_e / fresh | `true` | `true` | True |
| task:ppo_e / reward_unchanged | `true` | `true` | True |
| task:ppo_e / action_dim_10 | `true` | `true` | True |
| task:ppo_e / dominance_mask | `true` | `true` | True |
| task:ppo_e / lr | `true` | `true` | True |
| task:ppo_lr5_decay / hidden_dims | `true` | `true` | True |
| task:ppo_lr5_decay / episodes | `true` | `true` | True |
| task:ppo_lr5_decay / seed | `true` | `true` | True |
| task:ppo_lr5_decay / fresh | `true` | `true` | True |
| task:ppo_lr5_decay / reward_unchanged | `true` | `true` | True |
| task:ppo_lr5_decay / action_dim_10 | `true` | `true` | True |
| task:ppo_lr5_decay / dominance_mask | `true` | `true` | True |
| task:ppo_lr5_decay / lr | `true` | `true` | True |
| task:ppo_lr5_fixed / hidden_dims | `true` | `true` | True |
| task:ppo_lr5_fixed / episodes | `true` | `true` | True |
| task:ppo_lr5_fixed / seed | `true` | `true` | True |
| task:ppo_lr5_fixed / fresh | `true` | `true` | True |
| task:ppo_lr5_fixed / reward_unchanged | `true` | `true` | True |
| task:ppo_lr5_fixed / action_dim_10 | `true` | `true` | True |
| task:ppo_lr5_fixed / dominance_mask | `true` | `true` | True |
| task:ppo_lr5_fixed / lr | `true` | `true` | True |
| lr_schedule:ppo_e / episode_1 | `0.0003` | `formula` | True |
| lr_schedule:ppo_e / episode_2 | `0.0002999499874968742` | `formula` | True |
| lr_schedule:ppo_e / episode_1000 | `0.0002500375093773443` | `formula` | True |
| lr_schedule:ppo_e / episode_2000 | `0.0002000250062515628` | `formula` | True |
| lr_schedule:ppo_e / episode_3000 | `0.0001500125031257814` | `formula` | True |
| lr_schedule:ppo_e / episode_4000 | `9.999999999999999e-05` | `formula` | True |
| lr_schedule:ppo_e / episode_4001 | `9.999999999999999e-05` | `formula` | True |
| lr_schedule:ppo_e / episode_5000 | `9.999999999999999e-05` | `formula` | True |
| lr_schedule:ppo_e / episode_6000 | `9.999999999999999e-05` | `formula` | True |
| lr_schedule:ppo_lr5_decay / episode_1 | `0.0005` | `formula` | True |
| lr_schedule:ppo_lr5_decay / episode_2 | `0.0004998999749937484` | `formula` | True |
| lr_schedule:ppo_lr5_decay / episode_1000 | `0.0004000750187546887` | `formula` | True |
| lr_schedule:ppo_lr5_decay / episode_2000 | `0.0003000500125031258` | `formula` | True |
| lr_schedule:ppo_lr5_decay / episode_3000 | `0.0002000250062515629` | `formula` | True |
| lr_schedule:ppo_lr5_decay / episode_4000 | `9.999999999999999e-05` | `formula` | True |
| lr_schedule:ppo_lr5_decay / episode_4001 | `9.999999999999999e-05` | `formula` | True |
| lr_schedule:ppo_lr5_decay / episode_5000 | `9.999999999999999e-05` | `formula` | True |
| lr_schedule:ppo_lr5_decay / episode_6000 | `9.999999999999999e-05` | `formula` | True |
| lr_schedule:ppo_lr5_fixed / episode_1 | `0.0005` | `formula` | True |
| lr_schedule:ppo_lr5_fixed / episode_2 | `0.0005` | `formula` | True |
| lr_schedule:ppo_lr5_fixed / episode_1000 | `0.0005` | `formula` | True |
| lr_schedule:ppo_lr5_fixed / episode_2000 | `0.0005` | `formula` | True |
| lr_schedule:ppo_lr5_fixed / episode_3000 | `0.0005` | `formula` | True |
| lr_schedule:ppo_lr5_fixed / episode_4000 | `0.0005` | `formula` | True |
| lr_schedule:ppo_lr5_fixed / episode_4001 | `0.0005` | `formula` | True |
| lr_schedule:ppo_lr5_fixed / episode_5000 | `0.0005` | `formula` | True |
| lr_schedule:ppo_lr5_fixed / episode_6000 | `0.0005` | `formula` | True |

## Source / implementation audit

- `learning_rate_applied_all_optimizer_param_groups`: **True**
- `lr_anomaly_guard`: **True**
- `ppo_e_mask_sampled_and_buffered`: **True**
- `ppo_e_no_silent_action_replacement`: **True**
- `buffer_m_is_mask_final_used_for_update`: **True**
- `actor_logits_10_dim`: **True**
- `no_expert_5dim_action`: **True**
- `reward_reused_k11_make_reward`: **True**
- `env_reused_k2env`: **True**
- `state_reused_build_state_k11`: **True**
- `original_ppo_update_unchanged`: **True**
- `ppo_out_features`: **True**
- `mask_toggle_lr5_no_dominance`: **True**
- `fresh_no_historical_load`: **True**
- `model_eval_no_grad_eval_in_worker`: **True**
- `ppo_param_count_109579`: **True**

## Architecture and research variables

- Network: ActorCritic17 hidden `[256,256]` ReLU shared trunk, pi Linear(256,10), v Linear(256,1); parameter count **109579**; no extra network/predictor/aux loss.
- State: K11-A 159-d original `k11_common.build_state_k11`; Action: original 10-d discrete MEC node index; Reward: original `k11_common.make_k11_reward()` / K10-A `G_i=0.1*S_i+0.9*(1-L_i/400)` unchanged; Env: original `k_common.K2Env`; frozen stage14r expert pool + predictors unchanged.
- PPO-E only adds decision-time physical dominance mask (10-d mask_final used in sampling, old_log_prob, buffer M, PPO new_log_prob/ratio/entropy, deterministic eval).
- LR5-Decay: same as Original PPO except `lr_start=5e-4` with original ep1..4000 linear decay to1e-4 then constant1e-4; LR5-Fixed: fixed5e-4 all 6000 episodes. All other optimizer/hyperparams unchanged.
- No historical weights initialization; fresh Episode 0 seed=42 for all three; checkpoints only own task resume.

## Errors

- none.