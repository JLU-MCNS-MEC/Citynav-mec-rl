# K11-A-PPO-FixedLR Stage 2 Milestone — Episode 2000
- Time: 2026-12-26 22:11:15
- Milestone: all two formal tasks reached >= 2000 episodes (snapshot truncated to Episode 2000); training continues in background.
- Scope: training logs only; no closed-loop evaluation; single seed 42.

| Group | Rows <= milestone | Last500 Reward | Last500 SR | Last500 latency ms |
|---|---:|---:|---:|---:|
| Original PPO | 2000 | 0.6083 | 53.40% | 148.65 |
| K11-A-PPO-FixedLR-2 | 2000 | 0.6047 | 51.20% | 150.99 |
| K11-A-PPO-FixedLR-3 | 2000 | 0.6125 | 47.40% | 149.51 |

Files:
- `stage_window_metrics.csv`
- `stage_curves_M100.csv`
- `stage_reward_m100.png`

