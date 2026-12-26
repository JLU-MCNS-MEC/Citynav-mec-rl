# K11-A-PPO-FixedLR

Independent training-only experiment studying fixed optimizer learning rate for original K11-A PPO.

## Formal tasks (exactly two, 2 × 6000 = 12000 episodes)

| Task | Variant | Hidden | Fixed LR | Episodes | GPU (preferred) |
|---|---|---|---|---|---|
| K11-A-PPO-FixedLR-2 | fixedlr_2 | [256, 256] ActorCritic17 | 2e-4 all optimizers all episodes | 6000 | GPU 0 |
| K11-A-PPO-FixedLR-3 | fixedlr_3 | [256, 256] ActorCritic17 | 3e-4 all optimizers all episodes | 6000 | GPU 1 |

Both start from Episode 0 random initialization, seed 42; no historical weights/optimizer/rollout loaded. ONLY LR/schedule differs from Original K11-A PPO: linear decay disabled, fixed LR set on every optimizer param_group at every episode start, no scheduler/warmup/cosine/OneCycle/ReduceLROnPlateau. Original target-KL early stop preserved.

## Unchanged config (verified from original source)

State 159, action 10, ActorCritic17 hidden [256,256] ReLU shared body + pi(256,10) + v(256,1), 109579 params; Adam betas=(0.9,0.999) eps=1e-8 weight_decay=0; gamma=1.0; GAE lambda=0.99; clip=0.2; rollout=2048; minibatch=128; epochs=4; entropy=0.001; value coef=0.5; target KL=0.02 (early stop 1.5×=0.03); grad clip=1.0; K10-A reward `G_i=0.1*S_i+0.9*(1-L_i/400)` unchanged; state/action/mask/env/tasks/orders/experts/predictors/history SR unchanged.

## Historical comparison (read-only reuse)

- Original K11-A PPO: first 6000 rows of same seed=42 trajectory in `k10a_k11a_extended_training_7000/K11-A-7000/ppo/history.jsonl`; first 5000 exact match to D_ppo and GD reproduction; rows 5001-6000 continue same run resumed from D_ppo last.pt ep5000; LR 3e-4→1e-4 over first 4000 then constant 1e-4.
- Four non-PPO baselines (DDQN/DDPG/TD3/SAC NetDepth-FixedLR, 3×256 fixed 1e-4) reused first 5000 only for Figure 6; not a strictly same-network comparison.

## Explicit scope / prohibitions

No fixed 1e-4 PPO, no Original PPO retraining, no non-PPO retraining, no PPO-D1/D3, no PPO-E/F, no Dev-300, no C1, no Val-Seen, no Val-Unseen, no Test, no reward/state/action/expert/predictor change, no historical overwrite, no interference with other users/experiments.

## Directory

`configs/`, `scripts/`, `audit/`, `ppo_fixedlr_2/`, `ppo_fixedlr_3/`, `data/`, `plots/`, `plots/source/`, `reports/`, `monitor/`, `logs/`; server checkpoints/logs under `/data/citynav_mec/runs/p9_k/k11a_ppo_fixedlr/` and `/data/citynav_mec/logs/p9_k/k11a_ppo_fixedlr/`.
