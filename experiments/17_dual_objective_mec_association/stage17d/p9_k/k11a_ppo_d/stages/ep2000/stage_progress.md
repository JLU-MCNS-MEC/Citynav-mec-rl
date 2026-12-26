# K11-A-PPO-D Stage 2 Milestone — Episode 2000
- Time: 2026-12-26 17:39:58
- Milestone: all three formal tasks reached >= 2000 episodes (snapshot truncated to Episode 2000); training continues in background.
- Scope: training logs only; no closed-loop evaluation; single seed 42.

| Group | Rows <= milestone | Last500 Reward | Last500 SR | Last500 latency ms |
|---|---:|---:|---:|---:|
| Original PPO | 2000 | 0.6083 | 53.40% | 148.65 |
| K11-A-PPO-NetDepth-FixedLR | 2000 | 0.5857 | 50.00% | 159.76 |
| K11-A-PPO-D1 | 2000 | 0.5905 | 46.40% | 154.32 |
| K11-A-PPO-D3 | 2000 | 0.5993 | 54.40% | 153.66 |

Files:
- `stage_window_metrics.csv`
- `stage_curves_M100.csv`
- `stage_reward_m100.png`

