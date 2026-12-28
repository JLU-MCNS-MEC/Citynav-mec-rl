# K11-A SAC Target-Entropy Sensitivity — Dev-300 Checkpoint Diagnostics

- Generated: 2026-12-28 14:43:38
- Split: full Dev-300 deterministic diagnostic (300 tasks, same manifest; no sharding; NOT Val-Seen/Val-Unseen/Test).
- New η=0.3/0.7 checkpoints Ep3000/3500/4000 evaluated in this supplement; η=0.5 old valid results reused read-only from k11a_baseline_final (not retrained/overwritten).
- All 9 diagnostic rows complete: **True**.

## Metrics table

| eta | checkpoint ep | source | status | AvgReward | SR% | success L(ms) | success C(ms) | SLE/SWSE | LCSR120% | audit_pass |
|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 0.3 | 3000 | new | done | 0.6978094915903952 | 40.0 | 104.11994032544197 | 3403.4340759458078 | 0.30629205370710233 | 29.0 | True |
| 0.3 | 3500 | new | done | 0.6908309507828374 | 40.666666666666664 | 109.0484330652809 | 3359.7475699882557 | 0.3068873504119346 | 29.0 | True |
| 0.3 | 4000 | new | done | 0.6917733673563733 | 40.666666666666664 | 107.77294200196519 | 3352.3860175209547 | 0.3080544247348686 | 30.0 | True |
| 0.5 | 3000 | old read-only | done_historical_readonly | 0.7006047749075016 | 45.0 | 106.04750899634675 | 3843.729471005075 | 0.34262689714119865 | 33.333333333333336 | True |
| 0.5 | 3500 | old read-only | done_historical_readonly | 0.6869530356553114 | 47.66666666666667 | 112.0108855308997 | 4141.500855512831 | 0.3565349919347769 | 31.333333333333332 | True |
| 0.5 | 4000 | old read-only | done_historical_readonly | 0.6901168749696432 | 49.333333333333336 | 111.63982537460627 | 4224.63828921002 | 0.36941312716752017 | 34.333333333333336 | True |
| 0.7 | 3000 | new | done | 0.7085249123830046 | 43.333333333333336 | 98.78798557278337 | 3690.4555619187063 | 0.33701504739986937 | 37.666666666666664 | True |
| 0.7 | 3500 | new | done | 0.7114115392894653 | 44.666666666666664 | 98.78924768981557 | 3773.359174293172 | 0.3473834727384021 | 38.333333333333336 | True |
| 0.7 | 4000 | new | done | 0.7100214624842976 | 44.333333333333336 | 100.12394247474306 | 3921.7641779543264 | 0.343459700714777 | 38.666666666666664 | True |

## Best checkpoint per eta (diagnostic only; SAC not in formal C1 ranking)

- **eta03**: {"best_by_avg_reward_episode": 3000, "best_by_avg_reward": 0.6978094915903952, "best_by_sr_episode": 3500, "best_by_sr_pct": 40.666666666666664, "best_by_sle_episode": 4000, "best_by_sle": 0.3080544247348686}
- **eta05**: {"best_by_avg_reward_episode": 3000, "best_by_avg_reward": 0.7006047749075016, "best_by_sr_episode": 4000, "best_by_sr_pct": 49.333333333333336, "best_by_sle_episode": 4000, "best_by_sle": 0.36941312716752017}
- **eta07**: {"best_by_avg_reward_episode": 3500, "best_by_avg_reward": 0.7114115392894653, "best_by_sr_episode": 3500, "best_by_sr_pct": 44.666666666666664, "best_by_sle_episode": 3500, "best_by_sle": 0.3473834727384021}
- Overall max Dev-300 AvgReward row: {"eta_key": "eta07", "eta": 0.7, "episode": 3500, "avg_reward": 0.7114115392894653, "sr_pct": 44.666666666666664, "L_success_ms": 98.78924768981557, "SLE_swse": 0.3473834727384021, "note": "SAC diagnostic only; SAC not in formal C1 ranking"}

## Metric definitions & source verification

- AvgReward = mean per-task original K10-A episode reward over 300 Dev-300 tasks; SR = success/tasks; success L = mean per-success-task single-step latency; success C = mean per-success-task cumulative latency; SLE/SWSE = SR*(1-0.9*L/400) (SR as 0–1).
- New eval completion JSONs include independent audit_pass flags; recomputed-from-journal values and absolute diffs are stored in `data/sac_dev300_metrics.json`.