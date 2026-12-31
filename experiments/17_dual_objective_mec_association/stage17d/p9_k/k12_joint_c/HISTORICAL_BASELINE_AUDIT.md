# HISTORICAL_BASELINE_AUDIT — K12-Joint-C Network Depth Ablation

- Generated: 2026-12-30 20:50:45 (Beijing; system clock)
- K12-Joint-A reference commit: `bef20c2e999ced9dfa53328c4b68988af76a4bfa`; K12-Joint-B reference commit: `284045efe77054276b8e43187541495db6ce716c`.
- Sources inspected (read-only): K12-A docs/configs/scripts/effective_configs; K12-B Route B reports/audit/data/effective_configs/checkpoint manifests; K12-A/B server history JSONL actual records.

## 1. Confirmed historical tasks, mapping and episodes
- Task list SHA256: `651d9eabb519a306106890a605a7163457367a7d306d4fbff5a566c3f0ccd4af` (K12-A = K12-B = K12-C exact copy of `train1000_tasks.json`, 1000 tasks).
- Mapping SHA256: `b514e4ed7f2a091d524e1fef008b789e7c50f68aff73d81147e77f5cddabd642` (exact 1000 tasks × 6 rounds mapping; episode order 1..6000; K12-A used rows 1..4000 in its revised target, K12-B Route B continued rows 4001..6000).
- K12-B PPO/DDPG/TD3 histories contain 6000 rows each; Ep1–4000 prefix is byte-identical to K12-A source history; Ep4001–6000 are continuation rows.

## 2. Confirmed actual PPO configuration (first 4000 and continuation 2000)
- K12-A PPO effective_config hidden_dims=[256, 256], episodes=4000; K12-B PPO effective_config hidden_dims=[256, 256], episodes=6000, route=B.
- Actual config (from config/effective config + trainer defaults): hidden [256,256], shared ActorCritic trunk `159→256→256`, heads 10 MEC logits + 4 Gaussian resource params (mu/logstd P,B) + scalar value; Adam, ReLU, gamma1.0, seed42; rollout=2048, minibatch=128, PPO epochs=4, clip=0.2, entropy=0.001, GAE lambda=0.99, target KL=0.02, value loss coef=0.5, grad clip=1.0.
- Observed actual history LR: K12-A first4000 lr_first=0.0005, lr_last=9.999999999999999e-05; K12-B prefix first4000 lr_first=0.0005, lr_last=9.999999999999999e-05; K12-B new4001–6000 lr_first=9.999999999999999e-05, lr_last=9.999999999999999e-05 (linear 5e-4→1e-4 over 4000 episodes then floor 1e-4; no reset/stretch in continuation).
- Epsilon: PPO is continuous stochastic policy (no epsilon field; `epsilon=None` in all historical rows).

## 3. Confirmed actual DDPG configuration (first 4000 and continuation 2000)
- K12-A DDPG effective_config hidden_dims=[256, 256, 256], episodes=4000; K12-B DDPG effective_config hidden_dims=[256, 256, 256], episodes=6000, route=B.
- Actual config: hidden [256,256,256]; actor deterministic JointActorCritic (2 continuous raw_u heads) + critic JointCritic(state159+action_vec12=171) + target actor/critic; Adam, ReLU, gamma1.0, seed42; fixed actor/critic LR=5e-5; batch_size=64; warmup=2000; update_every=4; replay_cap=50000; tau=0.005; grad_clip=1.0; epsilon_start=1.0→epsilon_end=0.05 over 4000 episodes (epsilon formula max(0.05,1-0.95*(ep-1)/3999)); target inputs copied from actor/critic.
- Observed actual history LR: K12-A first4000 lr_first=5e-05, lr_last=5e-05; K12-B new4001–6000 lr_first=5e-05, lr_last=5e-05; epsilon K12-B new first=0.05, last=0.05.

## 4. Confirmed actual TD3 configuration (first 4000 and continuation 2000)
- K12-A TD3 effective_config hidden_dims=[256, 256, 256], episodes=4000; K12-B TD3 effective_config hidden_dims=[256, 256, 256], episodes=6000, route=B.
- Actual config: hidden [256,256,256]; actor deterministic JointActorCritic; twin critics JointCritic(state+action_vec171 -> scalar each); target actor + two target critics; Adam, ReLU, gamma1.0, seed42; fixed actor/critic LR=1e-4; batch_size=128; warmup=2000; update_every=4; replay_cap=50000; tau=0.005; policy_delay=2; target_noise_std=0.2; target_noise_clip=0.5; grad_clip=1.0; epsilon_start=1.0→0.05 over 4000 episodes (floor 0.05).
- Observed actual history LR: K12-A first4000 lr_first=0.0001, lr_last=0.0001; K12-B new4001–6000 lr_first=0.0001, lr_last=0.0001; epsilon K12-B new first=0.05, last=0.05.

## 5. Historical continuation validity check (K12-Joint-B Route B)
- K12-B Route B used full-state continuation from K12-A Ep4000 checkpoints; PPO/DDPG/TD3 effective configs confirm same hidden dims across first4000/continuation2000; PPO LR schedule capped at4000 then floor1e-4; DDPG/TD3 fixed LRs and epsilon floor0.05; no reset. K12-B history total rows: PPO 6000, DDPG 6000, TD3 6000. K12-B Route B post-train integrity audit `all_pass` is in `audit/ROUTE_B_POST_TRAIN_INTEGRITY_AUDIT.json` (read-only reference).
- Therefore historical 2×256 PPO and 3×256 DDPG/TD3 comparison groups are valid full 6000-episode records, with the caveat that they comprise 4000 A episodes + 2000 full-state continuation episodes, while new K12-C groups are continuous fresh Ep0→6000.

