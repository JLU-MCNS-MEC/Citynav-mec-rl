# K11-A-PPO-FixedLR Stage 2 Milestone — Episode 4000
- Time: 2026-12-26 23:27:33
- Milestone: all two formal tasks reached >= 4000 episodes (snapshot truncated to Episode 4000); training continues in background.
- Scope: training logs only; no closed-loop evaluation; single seed 42.

| Group | Rows <= milestone | Last500 Reward | Last500 SR | Last500 latency ms |
|---|---:|---:|---:|---:|
| Original PPO | 4000 | 0.6526 | 50.80% | 129.35 |
| K11-A-PPO-FixedLR-2 | 4000 | 0.6163 | 49.60% | 143.83 |
| K11-A-PPO-FixedLR-3 | 4000 | 0.6355 | 46.40% | 137.64 |

Files:
- `stage_window_metrics.csv`
- `stage_curves_M100.csv`
- `stage_reward_m100.png`

