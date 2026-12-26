# K11-A-PPO-D Stage 2 Milestone — Episode 4000
- Time: 2026-12-26 19:27:58
- Milestone: all three formal tasks reached >= 4000 episodes (snapshot truncated to Episode 4000); training continues in background.
- Scope: training logs only; no closed-loop evaluation; single seed 42.

| Group | Rows <= milestone | Last500 Reward | Last500 SR | Last500 latency ms |
|---|---:|---:|---:|---:|
| Original PPO | 4000 | 0.6526 | 50.80% | 129.35 |
| K11-A-PPO-NetDepth-FixedLR | 4000 | 0.6107 | 44.00% | 145.87 |
| K11-A-PPO-D1 | 4000 | 0.6414 | 50.40% | 138.08 |
| K11-A-PPO-D3 | 4000 | 0.6271 | 53.40% | 141.16 |

Files:
- `stage_window_metrics.csv`
- `stage_curves_M100.csv`
- `stage_reward_m100.png`

