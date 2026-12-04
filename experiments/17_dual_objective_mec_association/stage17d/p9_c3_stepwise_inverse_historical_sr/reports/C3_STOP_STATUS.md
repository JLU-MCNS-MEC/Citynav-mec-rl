# C3 stop status (2026-12-04)

Actual C3 latency weight in every effective_config/checkpoint: **0.30**, not
the documented 1.0. C3 results are therefore 0.3-weight results; mean latency
term ~-2.5 confirms it.

| C3 run | Final/stopped episode | Checkpoint | Status |
|---|---:|---:|---|
| DQN | 4000 | 4000 | COMPLETED |
| PPO | 4000 | 4000 | COMPLETED |
| SAC | 4000 | 4000 | COMPLETED |
| DDPG | 1800 | 1800 | STOPPED_BY_PLAN |
| TD3 | 500 | 500 | STOPPED_BY_PLAN |

All histories/checkpoints are retained. DDPG had 9 post-checkpoint rows;
original is backed up as `history.pre_stop.jsonl`, live history trimmed to
1800. No C3 process/queue remains. C1/C2 PPO/SAC remain CANCELLED_BY_PLAN;
P9-B remains disabled.
