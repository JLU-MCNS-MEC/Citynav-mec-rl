# K11-A-DDQN-DDPG-B64-LR-Compare-6000 — Config & Preflight Audit

- Generated: 2026-12-28 09:24:23; all_pass=True

| Task | Task Name | Algo | Fixed LR | Mode | Episodes | Batch | Hidden | Resume Source | Precondition |
|---|---|---|---:|---|---:|---:|---|---|---|
| D1 | K11-A-DDQN-B64-LR5e5-6000 | ddqn | 5e-05 | resume_5000 | 6000 | 64 | [256,256,256] | `/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr5e5/runs/K11-A-DDQN-B64-LR5e5/stage_5000.pt` | True |
| D2 | K11-A-DDPG-B64-LR5e5-6000 | ddpg | 5e-05 | resume_5000 | 6000 | 64 | [256,256,256] | `/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr5e5/runs/K11-A-DDPG-B64-LR5e5/stage_5000.pt` | True |
| D3 | K11-A-DDQN-B64-LR1e3-6000 | ddqn | 0.001 | fresh_ep0 | 6000 | 64 | [256,256,256] | `—` | True |
| D4 | K11-A-DDPG-B64-LR1e3-6000 | ddpg | 0.001 | fresh_ep0 | 6000 | 64 | [256,256,256] | `—` | True |

## Smoke / strict-resume preflight

- 1e-3 DDQN smoke: {"episode": 1, "smoke": null, "batch_size": 64, "actual_batch_size": 64, "optimizer_param_group_lrs": {"opt": [0.001]}, "lr_check_ok": true, "max_identity_error": 5.551115123125783e-17, "q_value": 0.020288489758968353, "td_error": 0.01832655444741249, "updates": 27, "pass": true}
- 1e-3 DDPG smoke: {"episode": 1, "smoke": null, "batch_size": 64, "actual_batch_size": 64, "optimizer_param_group_lrs": {"opt_q": [0.001], "opt_pi": [0.001]}, "lr_check_ok": true, "max_identity_error": 5.551115123125783e-17, "q_value": -0.00211864011362195, "td_error": 0.02236044406890869, "updates": 28, "pass": true}
- 1e-3 smoke temporary directories were cleared; formal D3/D4 start fresh Ep0 seed=42.
- Strict resume checkpoint validation: {"D1": {"algorithm": "ddqn", "checkpoint": "/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr5e5/runs/K11-A-DDQN-B64-LR5e5/stage_5000.pt", "episode": 5000, "global_step": 345820, "updates": 85955, "fixed_lr_value": 5e-05, "batch_size": 64, "has_replay": true, "replay_size": 50000, "has_state": true, "has_rng": true, "task_name_loaded": "K11-A-DDQN-B64-LR5e5", "experiment_name_loaded": "K11-A-DDQN-DDPG-B64-LR5e5", "loaded_ok": true}, "D2": {"algorithm": "ddpg", "checkpoint": "/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr5e5/runs/K11-A-DDPG-B64-LR5e5/stage_5000.pt", "episode": 5000, "global_step": 306984, "updates": 76247, "fixed_lr_value": 5e-05, "batch_size": 64, "has_replay": true, "replay_size": 50000, "has_state": true, "has_rng": true, "task_name_loaded": "K11-A-DDPG-B64-LR5e5", "experiment_name_loaded": "K11-A-DDQN-DDPG-B64-LR5e5", "loaded_ok": true}}
- D1/D2 resume source checkpoints contain policy, optimizers, state, RNG, hist_sr, full replay buffer (size=50000), global_step/updates; source Episode=5000; inherited history rows 1..5000 unchanged; new rows 5001..6000 appended.
- All other hyperparameters inherited from K11-A-DDQN-DDPG-B64-LR5e5 / K11-A: state159, action10, K10-A reward, gamma1.0, warmup2000, replay50000, update_every4, tau0.005, target_sync_steps200, n-step5, epsilon linear1.0->0.05 over4000 then0.05, Adam, ReLU, no Dueling/no PPO-E/no SEML.

- Errors: none
