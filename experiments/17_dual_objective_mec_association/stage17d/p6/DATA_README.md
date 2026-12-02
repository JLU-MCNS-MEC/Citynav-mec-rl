# P6 per-episode data index

All files are JSONL unless noted. Checkpoints (`*.pt`) are intentionally not
pushed; they remain on the server.

- `history.jsonl`: one row per training episode. Key fields:
  `episode, reward (shaped), reward_base (original task return), success,
  d_sum_ms, energy_j, steps, failure, expert_selection, lr, epsilon,
  loss/grad/entropy diagnostics, elapsed_sec`.
- `dev.jsonl`: fixed Dev-60, every 100 episodes; `score` is the Dev selection
  score under λ_Q=1, λ_D=0.5.
- `convergence.jsonl`: fixed Dev-300, every 500 episodes, for completed runs.
- `effective_config.json`: resolved training configuration.

## Run index / validity

| Stage | Run | Reward | Algo | Episodes | Notes |
|---|---|---|---|---:|---|
| stage1 | R1_dqn | R1 progress | DQN | 1000 | valid |
| stage1 | R1_ppo | R1 progress | PPO | 1000 | valid |
| stage1 | R2_dqn | R2 length | DQN | 1000 | stage-2 continuation is authoritative |
| stage1 | R2_ppo_fixed | R2 length | PPO | 1000 | fixed PPO; old `R2_ppo` invalid (NaN) |
| stage1 | R3_dqn | R3 success | DQN | 1000 | stage-2/3 continuation authoritative |
| stage1 | R3_ppo_fixed | R3 success | PPO | 1000 | fixed PPO; old `R3_ppo` partial |
| stage1 | R4_dqn | R4 joint | DQN | 1000 | valid |
| stage1 | R4_ppo | R4 joint | PPO | 1000 | valid |
| stage2 | R2_dqn | R2 length | DQN | 2000 | valid |
| stage2 | R2_ppo_fixed | R2 length | PPO | 2000 | valid |
| stage2 | R3_dqn | R3 success | DQN | 2000 | valid |
| stage2 | R3_ppo_fixed | R3 success | PPO | 2000 | valid |
| stage3 | R3_dqn | R3 success | DQN | 4000 | failed branch |
| stage3 | R3_ppo_fixed | R3 success | PPO | 4000 | best candidate |
| stage1 | R2_ppo | R2 length | PPO | 1000 | **INVALID** NaN collapse after ep792 |
| stage1 | R3_ppo | R3 success | PPO | 500 | superseded by R3_ppo_fixed |
| stage4 | ddpg, sac | R3 success | DDPG/SAC | running | fixed potentials |
| stage4_pre_fix | ddpg, td3 | R3 success | DDPG/TD3 | 328/300 | **invalid pre-fix partial** |
| stage4_paused_20261202_0913 | ddpg, td3 | R3 success | DDPG/TD3 | 69/62 | paused pre-final partial |

The authoritative early/late convergence table and figures are in
`results_convergence/`; the reward conclusions are in
`reports/P6_REWARD_COMPARISON.md`.
