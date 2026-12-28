# K11-A Formal DRL Baseline Registry — K11-A-Baseline-Completion-TD3-Width

| Role | Algorithm | Task / config | Training source | C1 candidates | Selected (this experiment) | Notes |
|---|---|---|---|---|---|---|
| Formal baseline 1 | PPO | `K11-A-PPO-LR5-Decay` | historical PPO-LR5-Decay reused (0→6000 complete; verified) | [3500,4000,4500,5000] Dev-300 historical results verified & re-ranked | Ep4000 | old Ep5500 Val-Seen excluded as historical-only |
| Formal baseline 2 | DDQN | `K11-A-DDQN-B64-LR1e3-6000` (D3) | historical DDQN-D3 reused (0→6000) | [3500,4000,4500,5000] | Ep4500 | not retrained this round |
| Formal baseline 3 | DDPG | `K11-A-DDPG-B64-LR5e5-6000` (D2) | historical DDPG-D2 reused (0→6000) | [3500,4000,4500,5000] | Ep4500 | not retrained this round |
| Formal baseline 4 | DQN (Standard DQN) | `K11-A-DQN-B64-LR1e3-6000` | NEW fresh Ep0 seed42 0→6000 | [3500,4000,4500,5000] | Ep4000 | target = r+γ(1-done)max_feasible Q_target; aligned to DDQN-D3 except target; 9/9 unit tests pass |
| Formal baseline 5 | SAC | `K11-A-SAC-S3-Eta03-AlphaMax003-6000` | SAC-S3 strict resume from original `stage_4000.pt` to 6000; prefix1–4000 byte-identical; full state continuity | [3500,4000,4500,5000] (Ep3500/4000 historical S3 ckpts; 4500/5000 new resume ckpts) | Ep4000 | no alpha/optimizer/replay/exploration/RNG/reward reset; original S3 untouched |
| TD3 width diagnostic | TD3-T3 | `K11-A-TD3-T3-128-128-128` | NEW 0→5000 seed42 | NOT evaluated (per directive) | — | actual Linear hidden dims [128,128,128]; collapse (maxshare→~1, entropy→~0; offline probe node5 100%) |
| TD3 width diagnostic | TD3-T4 | `K11-A-TD3-T4-128-256-128` | NEW 0→5000 seed42 | NOT evaluated (per directive) | — | actual Linear hidden dims [128,256,128]; same collapse; not extended to 6000 |

## Fixed historical strategies (Val-Seen reuse only, audited)
- Min-Latency
- Max-Quality-SR
- RAGA-SR

## Rules
- C1 = maximize unrounded mean K10-A reward on fixed Dev-300 (300 tasks); tie: higher SR -> lower success latency -> lower episode.
- C1 candidate episodes strictly `[3500,4000,4500,5000]`; no <=3000 / 5500 / 6000; no final checkpoint substitution; no Val-Seen reverse selection.
- Val-Seen complete 2498 unique tasks per strategy, deterministic, no sharding; DRL five newly evaluated at selected C1 checkpoint (PPO/DDQN/DDPG historical checkpoint but new Val-Seen runs; DQN/SAC new).
- Training final statistic: mean raw `episode_reward` over episodes 4501..5000 (exact 500 rows, not M100/M200).
- No environment/reward changes; K10-A reward and K11-A state/protocol unchanged; no Val-Unseen/Test.
