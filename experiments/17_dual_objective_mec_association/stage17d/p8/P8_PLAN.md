# Stage 17-P8 plan

P8 replaces P7-E's 20-task probe with the formal 4,000-episode training of all
five DRL baselines under the user-approved unified reward, S0 state and task
splits. No potential/progress/predicted reward is used.

## Stages

1. Archive P7 (no processes; final commit `613fb16dd`).
2. P8 reward implementation + unit tests.
3. P8 trainer (S0, 127 dims, 10 actions) with full checkpoint/resume.
4. Five-algorithm smoke tests (20–50 episodes), finite-only updates.
5. Dev-300 fixed-policy baselines under the **new** reward.
6. 4,000-episode training, ≤2–3 concurrent by measured GPU memory.
7. Per-500-episode full reports; per-30-minute brief reports.
8. Per-500 checkpoints/figures; final synthesis.

## Verified invariants

Train order[60:4060], Dev-300 order[4060:4360], seed 20261022; no overlap;
task hashes in `configs/task_order_hash.json`. All algorithms share tasks,
order, S0, reward, LR/epsilon schedules, Dev-300 and constraints. Seed 42.

## Current status

P8 reward tests pass; trainer smoke for DQN passed (40 episodes, update fired).
PPO/DDPG/TD3/SAC smoke running. Formal training starts only after all smoke
tests and the new Dev-300 fixed-policy baselines are complete.
