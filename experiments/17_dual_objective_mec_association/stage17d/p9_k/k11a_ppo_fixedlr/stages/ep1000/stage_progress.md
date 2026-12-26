# K11-A-PPO-FixedLR Stage 2 Milestone — Episode 1000
- Time: 2026-12-26 21:25:54
- Milestone: all two formal tasks reached >= 1000 episodes (snapshot truncated to Episode 1000); training continues in background.
- Scope: training logs only; no closed-loop evaluation; single seed 42.

| Group | Rows <= milestone | Last500 Reward | Last500 SR | Last500 latency ms |
|---|---:|---:|---:|---:|
| Original PPO | 1000 | 0.5836 | 56.40% | 160.73 |
| K11-A-PPO-FixedLR-2 | 1000 | 0.5729 | 53.40% | 166.79 |
| K11-A-PPO-FixedLR-3 | 1000 | 0.5854 | 54.00% | 158.00 |

Files:
- `stage_window_metrics.csv`
- `stage_curves_M100.csv`
- `stage_reward_m100.png`

