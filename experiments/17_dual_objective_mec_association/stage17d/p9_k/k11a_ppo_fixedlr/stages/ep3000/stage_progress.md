# K11-A-PPO-FixedLR Stage 2 Milestone — Episode 3000
- Time: 2026-12-26 22:44:06
- Milestone: all two formal tasks reached >= 3000 episodes (snapshot truncated to Episode 3000); training continues in background.
- Scope: training logs only; no closed-loop evaluation; single seed 42.

| Group | Rows <= milestone | Last500 Reward | Last500 SR | Last500 latency ms |
|---|---:|---:|---:|---:|
| Original PPO | 3000 | 0.6237 | 48.60% | 141.29 |
| K11-A-PPO-FixedLR-2 | 3000 | 0.6109 | 48.00% | 145.89 |
| K11-A-PPO-FixedLR-3 | 3000 | 0.6261 | 45.20% | 139.71 |

Files:
- `stage_window_metrics.csv`
- `stage_curves_M100.csv`
- `stage_reward_m100.png`

