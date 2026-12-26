# K11-A-PPO-D Stage 2 Milestone — Episode 1000
- Time: 2026-12-26 16:50:14
- Milestone: all three formal tasks reached >= 1000 episodes (snapshot truncated to Episode 1000); training continues in background.
- Scope: training logs only; no closed-loop evaluation; single seed 42.

| Group | Rows <= milestone | Last500 Reward | Last500 SR | Last500 latency ms |
|---|---:|---:|---:|---:|
| Original PPO | 1000 | 0.5836 | 56.40% | 160.73 |
| K11-A-PPO-NetDepth-FixedLR | 1000 | 0.5693 | 55.00% | 168.68 |
| K11-A-PPO-D1 | 1000 | 0.5744 | 53.20% | 163.95 |
| K11-A-PPO-D3 | 1000 | 0.5735 | 50.20% | 163.96 |

Files:
- `stage_window_metrics.csv`
- `stage_curves_M100.csv`
- `stage_reward_m100.png`

