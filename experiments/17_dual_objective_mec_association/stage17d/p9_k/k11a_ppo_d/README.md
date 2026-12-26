# K11-A-PPO-D

Independent training-only stage experiment for K11-A PPO (state 159, action 10,
reward K10-A unchanged, seed 42, 5000 episodes each).

## Formal tasks (exactly three, 3 × 5000 = 15000 episodes)

| ID | Task | Variant | Network | LR | GPUs (preferred) |
|---|---|---|---|---|---|
| PPO-NetDepth-FixedLR | K11-A-PPO-NetDepth-FixedLR | netdepth_fixedlr | ActorCriticPPONetDepth 3 hidden [256,256,256] ReLU + pi(256,10)/v(256,1) | fixed 1e-4 all optimizers all episodes, no scheduler | GPU 0 |
| PPO-D1 | K11-A-PPO-D1 | d1 | ActorCritic17 2 hidden [256,256] ReLU (original) | original linear 3e-4→1e-4 over 4000 then 1e-4 | GPU 1 |
| PPO-D3 | K11-A-PPO-D3 | d3 | ActorCritic17 2 hidden [256,256] ReLU (original) | original linear 3e-4→1e-4 over 4000 then 1e-4 | GPU 2 |

All begin from Episode 0 random initialization; no historical weights/optimizer/
buffer progress loaded. Original PPO comparison reuses the verified 5000-episode
real history from K11-A-PPO-Gradient-Diagnostic (exact match to historical
Original K11-A PPO first 5000 episodes). Four NetDepth-FixedLR baselines (DDQN/
DDPG/TD3/SAC) are reused read-only from `k11a_netdepth_fixedlr`.

## Methods

- **PPO-NetDepth-FixedLR**: only network depth (3×256 shared Actor-Critic) and
  fixed LR 1e-4 differ from original K11-A PPO; no D1/D3 mechanisms. Adam, GAE
  lambda=0.99, clip 0.2, rollout 2048, minibatch 128, epochs 4, entropy 0.001,
  value coef 0.5, target KL 0.02, grad clip 1.0, reward/env/state/action/masks
  inherited unchanged.
- **PPO-D1**: original PPO network/LR. Uses exact audited GD M1 causal
  cross-fitted task-fold ridge success value proxy (`gd_core.SuccessValueProxy`)
  + exact residual allocation, same joint advantage normalization/clamp and same
  joint PPO-Clip branch for J_S/J_L. When dot(g_S,g_L)<0 and sub-gradients are
  valid (norms >1e-8, finite), projects g_L opposite g_S with eps=1e-12 and
  actually replaces the policy gradient component in the optimizer step;
  entropy/value gradients, global grad clipping and Adam are preserved.
- **PPO-D3**: original PPO network/LR. Actor-only differential dual-objective
  GAE: lambda_S=1.00, lambda_L=0.99 on M1 sub-advantages; A_D3_raw =
  0.1*A_S + 0.9*A_L, normalized jointly with original denominator/clamp.
  Critic returns/value target remain original total-reward GAE lambda=0.99
  (`returns = A_total_raw + V`). No D1 projection, no extra network/layers.

## Explicit scope / prohibitions

Training and training-log analysis only. No Dev-300, C1, Val-Seen, Val-Unseen,
Test, fixed-policy test, no PPO retraining as a fourth task, no non-PPO
retraining, no PPO-E, no reward/state/action/expert/predictor changes, no
historical result overwrite, no interference with other users/experiments.

## Directory layout

- `configs/` — experiment config
- `scripts/` — `pd_common.py`, `pd_nets.py`, `pd_core.py`, `pd_train.py`,
  `pd_audit.py`, `pd_ops.py`, `pd_watchdog.py`, `pd_state.py`, plus analysis/
  plotting/report/finalize/push scripts
- `audit/` — preflight/network/config/D1/D3 audits
- `ppo_netdepth_fixedlr/`, `ppo_d1/`, `ppo_d3/` — exported training records
- `data/`, `plots/`, `plots/source/`, `reports/`, `monitor/`, `logs/`
- Server-only large checkpoints/replays: `/data/citynav_mec/runs/p9_k/k11a_ppo_d/runs/<task>/`
- Server operations/logs: `/data/citynav_mec/runs/p9_k/k11a_ppo_d/ops/`,
  `/data/citynav_mec/logs/p9_k/k11a_ppo_d/`
