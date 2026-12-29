# B128 Closed-Loop Setup / Checkpoint / Config Audit

Generated: 2026-12-29 14:24:06

- Overall: **True**
- Scope: DDQN-D3-B128 & Standard-DQN-B128 C1 Dev-300 (6 candidates each 3500-6000) + Val-Seen 2498; no retraining; DDPG remains D2-B64; 1500x4 untouched.

## DDQN-D3-B128 (K11-A-DDQN-D3-B128)
- run_dir: `/data/citynav_mec/runs/p9_k/k11a_batch128_ablation/runs/K11-A-DDQN-D3-B128`
- effective_config_ok=True, fresh_origin_ok=True, history_rows=6000, contiguous_1_6000=True
- last500 raw reward recomputed=0.6267411040 (reference approx 0.626741, match=True), std=0.094956
- checkpoints metadata ok: 6/6

| Episode | Path | SHA256 | Metadata OK |
|---:|---|---|---|
| 3500 | `/data/citynav_mec/runs/p9_k/k11a_batch128_ablation/runs/K11-A-DDQN-D3-B128/stage_3500.pt` | `452254158bb6e52936e0143d…` | True |
| 4000 | `/data/citynav_mec/runs/p9_k/k11a_batch128_ablation/runs/K11-A-DDQN-D3-B128/stage_4000.pt` | `2f6b51765b6a11011d509eac…` | True |
| 4500 | `/data/citynav_mec/runs/p9_k/k11a_batch128_ablation/runs/K11-A-DDQN-D3-B128/stage_4500.pt` | `5e1d4cdb34faef70b92c9fd7…` | True |
| 5000 | `/data/citynav_mec/runs/p9_k/k11a_batch128_ablation/runs/K11-A-DDQN-D3-B128/stage_5000.pt` | `6d1841f3d52e5fdb41d22648…` | True |
| 5500 | `/data/citynav_mec/runs/p9_k/k11a_batch128_ablation/runs/K11-A-DDQN-D3-B128/stage_5500.pt` | `905183a9ab2fa3addaeff7d7…` | True |
| 6000 | `/data/citynav_mec/runs/p9_k/k11a_batch128_ablation/runs/K11-A-DDQN-D3-B128/stage_6000.pt` | `0572d8bc8fc6001fc4568dff…` | True |

## Standard-DQN-B128 (K11-A-DQN-B128)
- run_dir: `/data/citynav_mec/runs/p9_k/k11a_batch128_ablation/runs/K11-A-DQN-B128`
- effective_config_ok=True, fresh_origin_ok=True, history_rows=6000, contiguous_1_6000=True
- last500 raw reward recomputed=0.6274772616 (reference approx 0.627477, match=True), std=0.099037
- checkpoints metadata ok: 6/6

| Episode | Path | SHA256 | Metadata OK |
|---:|---|---|---|
| 3500 | `/data/citynav_mec/runs/p9_k/k11a_batch128_ablation/runs/K11-A-DQN-B128/stage_3500.pt` | `4ca6039e7e8053ac4678e79b…` | True |
| 4000 | `/data/citynav_mec/runs/p9_k/k11a_batch128_ablation/runs/K11-A-DQN-B128/stage_4000.pt` | `a4a1c4dd58c15a94da4e57ba…` | True |
| 4500 | `/data/citynav_mec/runs/p9_k/k11a_batch128_ablation/runs/K11-A-DQN-B128/stage_4500.pt` | `f94f105f8c0d160e397d5e83…` | True |
| 5000 | `/data/citynav_mec/runs/p9_k/k11a_batch128_ablation/runs/K11-A-DQN-B128/stage_5000.pt` | `2f2626989e84fadb5f0108ee…` | True |
| 5500 | `/data/citynav_mec/runs/p9_k/k11a_batch128_ablation/runs/K11-A-DQN-B128/stage_5500.pt` | `76a599dbea45fec0d94064e6…` | True |
| 6000 | `/data/citynav_mec/runs/p9_k/k11a_batch128_ablation/runs/K11-A-DQN-B128/stage_6000.pt` | `6dbb7958621496ed6a22f392…` | True |

## Formal six baseline check
- {'DDPG_remains_D2_B64': True, 'DDPG_reference': {'batch_size': 64, 'fixed_lr': 5e-05, 'task_name': 'K11-A-DDPG-B64-LR5e5-6000'}, 'DDQN_formal': 'K11-A-DDQN-D3-B128 (batch128, lr1e-3)', 'DQN_formal': 'K11-A-DQN-B128 (batch128, lr1e-3)', 'others_unchanged': ['PPO-LR5-Decay', 'SAC-S3', 'TD3-T0']}

No B64, historical fixed1e-4, or 1500x4 checkpoint is used for the two new B128 closed-loop evaluations.
