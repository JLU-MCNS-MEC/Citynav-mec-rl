# Stage 17-P5: reward-mechanism diagnosis and expert complementarity

Created 2026-12-01. P5 is independent of P4: it does not modify Stage 14 or
Stage 17-P4 results, does not resume P4 closed-loop evaluation, and does not
retrain the five DRL algorithms in full.

## Layout

```
p5/
  p5a/                      # reward / training-mechanism diagnosis
    configs/                # DQN train configs, lambda_D = 0.5 / 1 / 2 / 4
    runs/A1, A2, A3/        # 1000-episode DQN runs (A0 reuses P4 DQN first 1000)
    analyze_p5a.py          # P4 records + P5-A sensitivity analysis
    results/                # figures, JSON, CSVs
  p5b/                      # state-level expert complementarity
    expert_complementarity.py
    results_val_seen_quick/ # 256-state smoke run
    results_val_seen/       # 1,574-state full Val-Seen teacher states
    results_train_dev_5k/   # 5,000 Train-Dev states
    results_train_dev_20k/  # 20,000 Train-Dev states
  reports/                  # P5-A / P5-B / synthesis reports
  figures/                  # shared figures (if any)
```

## P5-A: reward and training-mechanism diagnosis

### Existing-record part (no retraining)

Uses P4 `history.jsonl` / `dev.jsonl` for DQN, DDPG, TD3, SAC, PPO:

- Dev-60 Reward / SR / cumulative-delay curves.
- Per-episode reward correlation across algorithms and map-level difficulty
  (the five algorithms share the same seeded task order).
- Exploration (epsilon), policy entropy, losses, gradients, Q statistics.
- Success vs failure delay / steps / reward / expert shares.
- Reward-code audit: `stage17c/reward17c.py` uses
  `scale_ms = d_max_ms * t_max = 400 * 200 = 80,000 ms`;
  episode reward = `lambda_Q * success - lambda_D * D_sum / 80,000`.
  The decomposition is checked numerically against every logged reward.

### Latency-weight sensitivity

Four DQN groups, 1,000 episodes, identical P4 pool, environment, constraints,
network, seed, task order and Dev-60 schedule:

| Group | lambda_Q | lambda_D |
|---|---:|---:|
| A0 | 1.0 | 0.5 |
| A1 | 1.0 | 1.0 |
| A2 | 1.0 | 2.0 |
| A3 | 1.0 | 4.0 |

A0 reuses P4 DQN episodes 1–1000. This is valid because DQN's epsilon depends
only on `total_steps` (`eps = max(0.05, 1 - total_steps/60000)`), the task
permutation is seeded by 42, and no schedule depends on the total episode
count; the first 1,000 episodes are therefore identical to a fresh A0 run.
A1–A3 are fresh. Configs are in `p5a/configs/`.

Outputs: MA100 curves, Dev-60 curves, expert-share evolution, reward-term
scales, success/failure statistics, failure taxonomy and a check for
"fail early / stop early to reduce cumulative delay".

## P5-B: state-level expert complementarity

Uses the Stage 14/11B teacher-state memmap and the five frozen P4 experts on
exactly the same inputs. The model's own training preprocessing is used:
small/medium raw inputs; ts/tm/large with the Stage 14 Train-only
normalisation statistics.

Metrics: per-expert accuracy / macro-F1 / per-class accuracy; pairwise
agreement, both-correct, both-wrong and complementary-correct; Oracle
accuracy; unique-correct counts; best-single vs Oracle gap; stratified
accuracy by history length (stage), action, match-offset distance and bearing;
low-complexity-correct / high-complexity-wrong counts.

Oracle uses true action labels **offline only** and is never an online
association input. Single-step accuracy is not a closed-loop SR.

Samples: 256-state smoke -> 1,574 Val-Seen teacher states -> 5,000 and 20,000
Train-Dev hold-out states.

## Status

- [x] P5-A configs and A1 launch; A2/A3 queued
- [x] P4 existing-record analysis (first pass)
- [x] P5-B 256 / 1,574 / 5,000; 20,000 running
- [ ] P5-A A1–A3 completion and final analysis
- [ ] P5 reports and final synthesis
