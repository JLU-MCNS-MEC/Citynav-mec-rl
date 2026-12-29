# BASELINE_CONFIG_AUDIT — K11-A Task-Scale 1500x4 + C1 6000

Generated: 2026-12-29 09:18:56

Historical actual runtime configs loaded directly from selected formal checkpoints (`config` dict) and smoke effective configs from this experiment were compared field-by-field. Formal route-B configs normalize only documented smoke overrides (episodes/warmup/batch/rollout) back to formal values.

| Algorithm | Source task | Network hidden dims | LR | Batch | Gamma/Tau | Warmup/Replay/Update/TargetSync | PolicyDelay | Target/Entropy rule | Seed | Reward |
|---|---|---|---|---:|---|---|---:|---|---:|---|
| PPO | K11-A-PPO-LR5-Decay | [256, 256] | 0.0005->0.0001 linear over 4000, then 0.0001 fixed | 128 | 1.0/0.005 | 2000/50000/4/200 | 2 | clipped_ppo_gae | 42 | alpha=None,beta=None,lambda=None,dref=None,gamma=1.0 |
| SAC | K11-A-SAC-S3-Eta03-AlphaMax003-6000 | [256, 256, 256] | 0.0001 | 128 | 1.0/0.005 | 2000/50000/4/200 | 2 | auto_entropy_max0.003_eta0.3 | 42 | alpha=None,beta=None,lambda=None,dref=None,gamma=1.0 |
| TD3 | K11-A-NetDepth-FixedLR-TD3 | [256, 256, 256] | 0.0001 | 128 | 1.0/0.005 | 2000/50000/4/200 | 2 | twin_critic_delayed_policy_target_smoothing | 42 | alpha=None,beta=None,lambda=None,dref=None,gamma=1.0 |
| DDQN | K11-A-DDQN-B64-LR1e3-6000 | [256, 256, 256] | 0.001 | 64 | 1.0/0.005 | 2000/50000/4/200 | 2 | true_double_dqn_online_select_target_eval | 42 | alpha=None,beta=None,lambda=None,dref=None,gamma=1.0 |
| DDPG | K11-A-DDPG-B64-LR5e5-6000 | [256, 256, 256] | 5e-05 | 64 | 1.0/0.005 | 2000/50000/4/200 | 2 | actor_critic_td3 | 42 | alpha=None,beta=None,lambda=None,dref=None,gamma=1.0 |
| DQN | K11-A-DQN-B64-LR1e3-6000 | [256, 256, 256] | 0.001 | 64 | 1.0/0.005 | 2000/50000/4/200 | 2 | standard_dqn_max_target | 42 | alpha=None,beta=None,lambda=None,dref=None,gamma=1.0 |

## Key verified points

- **PPO-LR5-Decay**: hidden [256,256], lr 5e-4→1e-4 linear over 4000 then 1e-4 fixed; rollout 2048/minibatch 128/epochs 4, clip0.2, entropy0.001, target_kl0.02, GAE λ0.99, value coef0.5, grad clip1.0; no dominance mask (`dominance_mask=false`), 10-dim action space unchanged.
- **SAC-S3**: hidden3x256, actor/critic/alpha optimizers all lr1e-4 fixed, batch128, `sac_auto_alpha=true`, `sac_eta=0.3`, `sac_alpha_init=3e-4`, `sac_alpha_min=1e-5`, `sac_alpha_max=0.003`. Source code `hp_updates.py:148`: `htarget = cfg["sac_eta"] * log(K)`; `hp_updates.py:153` clamps auto alpha to `[sac_alpha_min,sac_alpha_max]`. Thus `sac_eta=0.3` is target-entropy coefficient and `alpha_max=0.003` is temperature upper bound, NOT fixed alpha=0.003.
- **TD3-T0**: hidden3x256, actor/critic lr1e-4 fixed, batch128, tau0.005, target_sync200, policy_delay2, gamma1, warmup2000, replay50000, update_every4, frozen experts/predictors; original run 0–5000 plus same-task baseline-final continuation checkpoints 5500/6000; no algorithm modification to remove collapse.
- **DDQN-D3**: hidden3x256, fixed lr1e-3, batch64, true Double DQN (online Q selects next action; target Q evaluates), n-step5, epsilon linear 1.0→0.05 over 4000 then0.05, gamma1,tau0.005,warmup2000,replay50000,target_sync200,update_every4.
- **DDPG-D2**: hidden3x256, actor/critic lr5e-5 fixed, batch64, original exploration noise/mapping/replay/target updates; gamma1,tau0.005,warmup2000,replay50000,target_sync200,update_every4.
- **Standard DQN**: hidden3x256, fixed lr1e-3, batch64, standard target `y=r+gamma*(1-done)*max_{feasible action} Q_target(s_next,a_next)`, `double_dqn=false`; no Dueling/PER/NoisyNet; same network/other hyperparams as DDQN-D3.

## Historical 1000×6 Ep5501–6000 reference verification (raw history recomputation)

| Algorithm | History path | Rows | Ep range | n 5501-6000 | Recomputed mean | Reference expected | Abs diff | Match |
|---|---|---:|---|---:|---:|---:|---:|---|
| PPO | `/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/runs/K11-A-PPO-LR5-Decay/history.jsonl` | 6000 | 1–6000 | 500 | 0.6736111802 | 0.673611 | 1.802e-07 | True |
| SAC | `/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/runs/K11-A-SAC-S3-Eta03-AlphaMax003-6000/history.jsonl` | 6000 | 1–6000 | 500 | 0.6755371863 | 0.675537 | 1.863e-07 | True |
| TD3 | `/data/citynav_mec/runs/p9_k/k11a_baseline_final/runs/K11-A-NetDepth-FixedLR-TD3/history.jsonl` | 6000 | 1–6000 | 500 | 0.5994555939 | 0.599456 | 4.061e-07 | True |
| DDQN | `/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDQN-B64-LR1e3-6000/history.jsonl` | 6000 | 1–6000 | 500 | 0.6233645159 | 0.623365 | 4.841e-07 | True |
| DDPG | `/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDPG-B64-LR5e5-6000/history.jsonl` | 6000 | 1–6000 | 500 | 0.6636004241 | 0.663600 | 4.241e-07 | True |
| DQN | `/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/runs/K11-A-DQN-B64-LR1e3-6000/history.jsonl` | 6000 | 1–6000 | 500 | 0.6133958138 | 0.613396 | 1.862e-07 | True |

## Config comparison summary

- Comparison rows: 180; mismatches excluding non-effective carried defaults: 0.
- Issues: none

Checkpoint candidate inventory: `audit/checkpoint_candidate_inventory.csv` (6 algorithms × 6 candidates = 36). Registry: `baseline_config_registry.json`. Comparison CSV: `baseline_config_comparison.csv`.

