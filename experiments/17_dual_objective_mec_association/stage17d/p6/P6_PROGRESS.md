# Stage 17-P6 progress

Updated: 2026-12-01 21:00 (Asia/Shanghai)

## Completed: P6-A mechanism implementation and smoke tests

New independent directory `stage17d/p6/`; Stage 14/P4/P5 untouched.

- `PLAN.md`: task splits, mechanism fixes, R1–R4 design, staged budget,
  convergence criteria, checkpoint requirements.
- `tasks_p6.py`: verified P4 train tasks (order[60:4060]), Dev-60
  (order[:60]), independent Dev-300 (order[4060:4360]) and disjoint predictor
  splits.
- `train_p6.py`: P6 trainer with
  - episode-based epsilon over the fixed 4,000-episode horizon;
  - per-episode linear LR (DQN 1e-4→3e-5; others 3e-4→1e-4; SAC α LR fixed);
  - Double-DQN target + 5-step return with terminal/truncation flush;
  - 2,048-step cross-episode PPO rollout, minibatch 128, 4 epochs,
    entropy 0.01, target-KL early stop;
  - R0/R1 potential shaping, with `phi_start`, `phi_end`, `shaping_sum` and
    the unshaped base return logged separately;
  - checkpoint with policy/optimizers/replay/RNG/task pointer; resume test.
- `potentials.py`: R1 progress potential from the belief-filtered predicted
  target, heading error and revisit penalty (no true target/future/labels).
  R2/R3/R4 hooks are intentionally gated until predictors exist.

### Smoke results

| Test | Result |
|---|---|
| DQN R0, 5 ep | runs; shaped = base |
| DQN R1, 5 ep | runs; `shaping_sum = -phi_start` exactly (telescoping) |
| PPO R0, 50 ep | rollout update fires; approx-KL ≈0.024, 4 epochs; finite losses |
| DDPG/TD3/SAC R0, 3 ep | all run with P6 schedules |
| DQN checkpoint→resume | episodes 4–6 exactly match uninterrupted run |
| Schedule check | ep1 lr 1e-4/ε1.0; ep5 lr 9.99e-5/ε0.999 (4,000-episode plan) |

Early throughput is ~1–2 s/episode (short episodes), suggesting roughly
15–25 h for the full 28,000-episode staged budget; the formal Dev-300
evaluations will add time. Exact timings will be updated after 500 episodes.

## Running

- Stage-1 R1 DQN: `runs/stage1/R1_dqn/`, 1,000 episodes, Dev-60 every 100.
  Started 21:00; expected ~40–60 min.

## Not yet done

1. Predictor data collection on the disjoint predictor split (expert,
   Random, Max-Quality, mixtures) and R2/R3 MLP training/calibration.
2. R2/R3/R4 potential integration and telescoping/calibration validation.
3. Stage-1 R2/R3/R4 × {DQN, PPO}; candidate selection; stages 2–4.
4. Formal Dev-300 convergence reporting every 500 episodes and plots.

These are required before the P6-B/C conclusions; no reward-comparison result
is claimed yet.
