# K12-Joint-E-DDPG-A-Eval Dev-300 C1 Selection Report

- Generated: 2027-01-01 10:21:42 (Beijing)
- Official C1 rule: maximum **full-precision Dev-300 mean K10-A actual_episode_reward over all 300 tasks**; exact tie-break: higher SR, lower successful-task avg single-step latency ms, lower episode. No SLE/SR gate/Val-Seen used.

## Selected checkpoint

- **DDPG-A Ep5000** — Dev-300 Avg Reward = 0.8067027664; SR = 52.3333% (157/300); success single-step latency = 64.910272 ms; cumulative = 2816.200649 ms; SLE = 0.44690149; SHA256 `61e27ea9c817713fff0f8289113f9b71aa1239ddf910e78d0d52c41bb0126535`.

## All six candidate checkpoints (ranked)

| Rank | Ep | Avg Reward | SR% | Single L(ms) | Cumulative L(ms) | SLE | Mean P(W) | Mean B(MHz) | JointSat95 | Mean Energy(J) | Max Energy(J) | TX Energy(J) | Selected |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 5000 | 0.80670277 | 52.33 | 64.9103 | 2816.20 | 0.446901 | 0.1932 | 9.6714 | 78.35% | 17223.39 | 54731.27 | 0.67697 | True |
| 2 | 6000 | 0.80564423 | 50.67 | 63.2562 | 2739.07 | 0.434555 | 0.1848 | 9.9479 | 77.35% | 17390.25 | 54473.16 | 0.64589 | False |
| 3 | 4000 | 0.80403746 | 50.00 | 63.8352 | 2839.75 | 0.428185 | 0.1893 | 9.8672 | 84.43% | 16693.77 | 54527.04 | 0.66560 | False |
| 4 | 5500 | 0.80054921 | 52.00 | 66.8836 | 2968.04 | 0.441746 | 0.1788 | 9.5324 | 62.14% | 17712.17 | 54617.36 | 0.67399 | False |
| 5 | 3500 | 0.79949932 | 54.67 | 66.3731 | 2927.66 | 0.465028 | 0.1629 | 9.6659 | 62.14% | 17197.68 | 54972.35 | 0.63110 | False |
| 6 | 4500 | 0.79372845 | 54.00 | 71.1439 | 3334.20 | 0.453560 | 0.1924 | 9.7234 | 84.94% | 17468.22 | 55036.84 | 0.74276 | False |

## Audit and integrity

- All 6 checkpoint audits passed: True; each has 300 unique Dev-300 tasks in exact manifest order; reward identity, latency identity D/T, energy identities, 360000J budget, zero constraint violations, strict load report verified; candidate resource index illegal=0, mismatch=0.
- Dev-300 manifest SHA256 `a1477d253c240bdcc283331ba735cc93f4b701e5c07f38afb23c71d428c1e239`; Val-Seen was not used for selection.
- Files: `dev300/all_6_checkpoint_metrics.csv`, `dev300/c1_ranking_ddpg_a.csv`, `dev300/c1_selected_checkpoint.json`, `dev300/checkpoint_audit.json`, `dev300/ep{3500..6000}/`.
