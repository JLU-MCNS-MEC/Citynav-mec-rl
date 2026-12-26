# K11-A-PPO-FixedLR Stage 2 Milestone — Episode 5000
- Time: 2026-12-27 00:16:43
- Milestone: all two formal tasks reached >= 5000 episodes (snapshot truncated to Episode 5000); training continues in background.
- Scope: training logs only; no closed-loop evaluation; single seed 42.

| Group | Rows <= milestone | Last500 Reward | Last500 SR | Last500 latency ms |
|---|---:|---:|---:|---:|
| Original PPO | 5000 | 0.6717 | 55.80% | 123.88 |
| K11-A-PPO-FixedLR-2 | 5000 | 0.6347 | 53.00% | 136.90 |
| K11-A-PPO-FixedLR-3 | 5000 | 0.6535 | 50.00% | 130.57 |

Files:
- `stage_window_metrics.csv`
- `stage_curves_M100.csv`
- `stage_reward_m100.png`

