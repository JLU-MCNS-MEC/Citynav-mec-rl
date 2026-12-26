# K11-A-PPO-D Stage 2 Milestone — Episode 3000
- Time: 2026-12-26 18:34:27
- Milestone: all three formal tasks reached >= 3000 episodes (snapshot truncated to Episode 3000); training continues in background.
- Scope: training logs only; no closed-loop evaluation; single seed 42.

| Group | Rows <= milestone | Last500 Reward | Last500 SR | Last500 latency ms |
|---|---:|---:|---:|---:|
| Original PPO | 3000 | 0.6237 | 48.60% | 141.29 |
| K11-A-PPO-NetDepth-FixedLR | 3000 | 0.5979 | 42.60% | 149.55 |
| K11-A-PPO-D1 | 3000 | 0.6104 | 44.60% | 147.15 |
| K11-A-PPO-D3 | 3000 | 0.6131 | 50.80% | 147.09 |

Files:
- `stage_window_metrics.csv`
- `stage_curves_M100.csv`
- `stage_reward_m100.png`

