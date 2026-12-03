# P9 smoke-test report

40 episodes per algorithm, S0, P9 reward, Dev evaluation disabled, update
diagnostics enabled.

| Algorithm | Episodes | Gradient updates observed | Finite | Notes |
|---|---:|---:|---|---|
| DQN | 40 | 86 (one per 4 valid steps after warmup) | yes | target sync unit test separate |
| PPO | 40 + final residual | 2 rollout updates | yes | approx KL 0.014 |
| SAC | 40 | 148 (one per 4 valid steps after warmup) | yes | alpha 2.95e-4, entropy 1.04 |

- No NaN/Inf/OOM, no illegal-node action, no exception termination.
- DQN `target_updates=0` at 40 episodes because only 86 gradient updates had
  occurred (<200); the target-sync test below verifies the condition.
- Unit tests: reward/telescoping, all-zero action mask, n-step terminal
  boundary, DQN target copy exactly at 200-update equivalent (test uses 2),
  SAC alpha bound/update, PPO episode-boundary GAE and non-negative KL.
- Actual checkpoint resume tests for DQN, PPO and SAC are run before formal
  training; results are recorded in `runs/resume_test/*/RESULT`.
