# BASELINE_CONFIG_AUDIT — K12-Joint-A

本审计直接读取历史正式运行的 effective config / checkpoint 元数据 / history 与最终报告，不以实验名或 README 推断。

## 1. Historical 1000x6 task-order verification

| Algorithm | n | episodes 1..6000 | task seq identical | unique tasks | history SHA256 |
|---|---:|---|---|---:|---|
| PPO-LR5-Decay | 6000 | True | True | 1000 | `4c192bc9fb1cad8902b65bb9…` |
| SAC-S3 | 6000 | True | True | 1000 | `d698803cd8dbad39b85c6499…` |
| DDQN-D3-B128 | 6000 | True | True | 1000 | `8de41bc0f00bc947e6cf9de5…` |
| DDPG-D2-B64 | 6000 | True | True | 1000 | `36706ac3ca336ae68039270d…` |
| Standard-DQN-B128 | 6000 | True | True | 1000 | `91ef2054c2a0f5147b018888…` |
| TD3-T0 | 6000 | True | True | 1000 | `a984e877b3e1301ccf1b7f05…` |

## 2. Resolved formal hyperparameters (from actual checkpoints)

| Algorithm | Hidden | LR | Batch | Source checkpoint SHA256 |
|---|---|---|---:|---|
| PPO-LR5-Decay | [256,256] | 5e-4 linear -> 1e-4 over 4000, then 1e-4 | rollout2048/minibatch128 | `2f901f6d4394e7a4722ef4f6…` |
| SAC-S3 | [256,256,256] | 1e-4 actor/critic/alpha fixed | 128 | `407d6f9c82858e74555e045e…` |
| DDQN-D3-B128 | [256,256,256] | 1e-3 fixed | 128 | `0572d8bc8fc6001fc4568dff…` |
| DDPG-D2-B64 | [256,256,256] | 5e-5 actor/critic fixed | 64 | `8c2e54c88e552c0640da692e…` |
| Standard-DQN-B128 | [256,256,256] | 1e-3 fixed | 128 | `6dbb7958621496ed6a22f392…` |
| TD3-T0 | [256,256,256] | 1e-4 actor/critic fixed | 128 | `13be23afd35e03f408da77e2…` |

## 3. Common formal settings

- State: K11-A 159-d, state_mode=pred; predictors J1A_M SHA `a924ca37…`, J1BC_M SHA `2da1286a…`.
- Reward: K10-A unchanged; gamma=1.0; alpha=0.1; beta=0.9; d_ref=400ms; lambda_hist=0.
- Experts: frozen stage14r five checkpoints; no expert/predictor retraining.
- Task pool: historical Train1000 tasks in the exact historical 1000x6 sequence (reconstructed from all six formal histories; identical across algorithms).
- Env extras retained: `EXTRA_UAV_MS=0.00365`, `EXTRA_ENERGY_J=5.475e-5` (K2Env historical cost accounting).
- Optimizer: Adam; activation ReLU; gradient clipping 1.0; seed 42; fresh Ep0 every algorithm; no historical DRL weights/replay/optimizer.

## 4. SAC-S3 0.003 semantics (explicitly verified)

- `sac_eta=0.3`: target-entropy coefficient in `H_target(s)=0.3*log(K_feasible(s))`.
- `sac_alpha_init=0.0003`: initial temperature (log_alpha initialized log(3e-4)).
- `sac_auto_alpha=true`: alpha is auto-tuned by Adam (lr=1e-4) with loss `mean(log_alpha*(entropy-H_target))` over valid rows; after each step `log_alpha` is clamped to `[log(1e-5), log(0.003)]`.
- **0.003 is the upper clamp (`sac_alpha_max`) of auto-tuned alpha, NOT a fixed alpha and NOT an initial alpha.**
- Historical final checkpoint alpha: 0.0007688642363063991 (log_alpha=-7.170596122741699).

## 5. Fixed-resource historical data locations

- PPO-LR5-Decay: `/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/runs/K11-A-PPO-LR5-Decay/history.jsonl`; checkpoint `/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/runs/K11-A-PPO-LR5-Decay/last.pt`.
- SAC-S3: `/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/runs/K11-A-SAC-S3-Eta03-AlphaMax003-6000/history.jsonl`; checkpoint `/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/runs/K11-A-SAC-S3-Eta03-AlphaMax003-6000/last.pt`.
- DDQN-D3-B128: `/data/citynav_mec/runs/p9_k/k11a_batch128_ablation/runs/K11-A-DDQN-D3-B128/history.jsonl`; checkpoint `/data/citynav_mec/runs/p9_k/k11a_batch128_ablation/runs/K11-A-DDQN-D3-B128/last.pt`.
- DDPG-D2-B64: `/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDPG-B64-LR5e5-6000/history.jsonl`; checkpoint `/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDPG-B64-LR5e5-6000/last.pt`.
- Standard-DQN-B128: `/data/citynav_mec/runs/p9_k/k11a_batch128_ablation/runs/K11-A-DQN-B128/history.jsonl`; checkpoint `/data/citynav_mec/runs/p9_k/k11a_batch128_ablation/runs/K11-A-DQN-B128/last.pt`.
- TD3-T0: `/data/citynav_mec/runs/p9_k/k11a_baseline_final/runs/K11-A-NetDepth-FixedLR-TD3/history.jsonl`; checkpoint `/data/citynav_mec/runs/p9_k/k11a_baseline_final/runs/K11-A-NetDepth-FixedLR-TD3/last.pt`.
