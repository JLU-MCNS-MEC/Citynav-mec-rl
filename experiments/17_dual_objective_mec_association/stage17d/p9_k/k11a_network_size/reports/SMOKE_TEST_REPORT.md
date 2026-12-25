# K11-A-NetSize — Smoke & Unit Test Report

Generated at: 2026-12-25 20:32:39

- **Overall: PASS** — 19 checks, 0 failed.
- Scope: 8 formal configs (DDQN/DDPG/TD3/SAC × hidden [128,128] and [256,128]); compatibility check [256,256]; CPU temporary smoke dirs only; no formal dirs/GPU/PPO processes touched.

## Unit / static tests

- [PASS] `1_2_3_8_9_10_11_networks_8_configs_forward_backward`
- [PASS] `256_256_compatibility_original_network_outputs`
  - detail: {"QNet17": {"max_abs_forward_diff": 0.0, "state_dict_keys_identical": true, "params_equal": true, "ok": true}, "ActorCritic17": {"max_abs_forward_diff": 0.0, "state_dict_keys_identical": true, "params_equal": true, "ok": true}}
- [PASS] `4_ddqn_double_target_online_selects_target_evaluates`
  - detail: {"max_diff_vs_manual_double": 0.0, "max_diff_vs_wrong_target_argmax": 0.7943291664123535, "source_verified_online_q_argmax_target_qt_gather": true}
- [PASS] `5_ddpg_discrete_association_update_original_impl`
- [PASS] `6_td3_twin_critics_policy_delay_original_impl`
- [PASS] `7_sac_auto_temperature_update_and_alpha_lr`
- [PASS] `12_illegal_mec_masking_and_zero_mask`
- [PASS] `13_original_k10a_reward_function_consistency`
- [PASS] `2_3_10_11_14_config_schedules_lr_epsilon_at_1_1000_2000_3000_4000`
- [PASS] `15_checkpoint_save_resume_roundtrip_replay_rng_state`
  - detail: {"ddqn": {"episode": 500, "global_step": 1234, "policy_params_equal": true, "forward_equal": true, "replay_size_roundtrip": {"before": 5, "after": 5}, "hidden_dims_saved": [128, 128], "task_name_saved": "K11-A-NetSize-128-128-DDQN", "ok": true}, "mismatched_hidden_dims_rejected": true, "ddpg": {"ok": true}}
- [PASS] `16_17_isolation_and_ppo_noninterference`
  - detail: {"checks": {"experiment_root_is_netsize": true, "server_root_is_netsize": true, "server_log_is_netsize": true, "all_run_dirs_under_netsize": true, "no_fixed_lr_base": true, "ppo_eval_processes_alive_untouched": true, "no_netsize_training_processes_during_smoke": true}, "ppo_eval_pids": [595485, 595489, 595491], "config_sha256": "1331df33ba4602bbb73be2aaeceee5f21ad6ae924d600c13a238eb11a0b3c014"}

## Actual environment smoke (CPU, 1 episode, temp dirs)

Total wall time (parallel max 4 workers): 302.4 s

| Algorithm | Hidden | RC | Wall (s) | Updates | Episode | LR ok | Epsilon | Reward err | Required fields | Finite | OK |
|---|---|---:|---:|---:|---:|---|---:|---:|---|---|---|
| DDPG | [128, 128] | 0 | 151.8 | 28 | 1 | True | 1.0 | 5.551115123125783e-17 | True | True | PASS |
| DDPG | [256, 128] | 0 | 113.2 | 28 | 1 | True | 1.0 | 5.551115123125783e-17 | True | True | PASS |
| DDQN | [128, 128] | 0 | 151.4 | 27 | 1 | True | 1.0 | 5.551115123125783e-17 | True | True | PASS |
| DDQN | [256, 128] | 0 | 113.1 | 27 | 1 | True | 1.0 | 5.551115123125783e-17 | True | True | PASS |
| SAC | [128, 128] | 0 | 170.6 | 39 | 1 | True | None | 3.3306690738754696e-16 | True | True | PASS |
| SAC | [256, 128] | 0 | 131.8 | 39 | 1 | True | None | 2.220446049250313e-16 | True | True | PASS |
| TD3 | [128, 128] | 0 | 152.0 | 28 | 1 | True | 1.0 | 5.551115123125783e-17 | True | True | PASS |
| TD3 | [256, 128] | 0 | 114.7 | 28 | 1 | True | 1.0 | 5.551115123125783e-17 | True | True | PASS |

Notes: Smoke uses `--warmup 8 --batch 8` overrides only to trigger updates inside 1 episode; formal runs use untouched warmup=2000, batch=128. Smoke runs on CPU in temporary directories under `/data/citynav_mec/runs/p9_k/k11a_network_size/smoke/`; no smoke data/weights/replay/optimizer enter formal runs. Original PPO closed-loop processes were alive/unmodified during smoke.
