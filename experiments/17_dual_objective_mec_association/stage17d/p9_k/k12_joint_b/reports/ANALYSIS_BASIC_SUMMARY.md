# K12-Joint-B — Basic Analysis Summary (All Six Algorithms, Actual Endpoints)

- Time: 2026-12-30 21:30:42 (Beijing)
- Scope: training-only basic stats; no Dev-300/C1/Val-Seen/Val-Unseen or any closed-loop; no full counterfactual/deterministic diagnostic; no average resource budgets/penalties/heuristics.
- Route A = restored original hyperparameters, fresh Ep0→4000 (4000 new). Route B = full-state continuation K12-A Ep4000→6000 (2000 new; merged 6000 rows incl. preserved prefix).

## Unified 4000-episode fair comparison (Ep3501–4000, all six K12-B)

| Algorithm | Route | Reward mean | Reward std | SR% | L_succ(ms) | Cum latency succ(ms) | SLE | MeanP(W) | MeanB(MHz) | PowerSat95 | BwSat95 | JointSat95 | MaxNodeShare | Entropy |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO-Continue6000 | B | 0.7343 | 0.0679 | 52.00 | 95.87 | 4279.09 | 0.4078 | 0.1596 | 8.951 | 21.28% | 25.68% | 6.24% | 0.566 | 0.531 |
| SAC-Original | A | 0.6493 | 0.1231 | 55.00 | 134.93 | 6485.47 | 0.3830 | 0.1370 | 6.953 | 18.69% | 26.33% | 4.72% | 0.548 | 0.480 |
| DDQN-Original | A | 0.5514 | 0.1184 | 52.40 | 174.46 | 7921.68 | 0.3183 | 0.1268 | 5.767 | 27.18% | 13.81% | 3.90% | 0.489 | 0.592 |
| DDPG-Continue6000 | B | 0.7606 | 0.0701 | 54.00 | 86.13 | 4097.04 | 0.4354 | 0.1729 | 9.209 | 72.45% | 78.66% | 63.27% | 0.660 | 0.397 |
| DQN-Original | A | 0.4590 | 0.1449 | 45.60 | 213.84 | 9445.34 | 0.2366 | 0.1327 | 4.571 | 29.82% | 7.40% | 2.08% | 0.633 | 0.431 |
| TD3-Continue6000 | B | 0.7519 | 0.0666 | 39.80 | 83.85 | 2746.90 | 0.3229 | 0.1720 | 9.483 | 69.72% | 87.19% | 68.10% | 0.717 | 0.341 |

## Actual endpoints (Route B Ep5501–6000, Route A Ep3501–4000; budget caveat: Route B has 2000 new episodes vs Route A 4000)

| Algorithm | Route | Endpoint | Window | Reward mean | Reward std | SR% | L_succ(ms) | SLE | MeanP(W) | MeanB(MHz) | PowerSat95 | BwSat95 | JointSat95 | MaxNodeShare | Entropy |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO-Continue6000 | B | 6000 | 5501-6000 | 0.7532 | 0.0681 | 50.20 | 86.14 | 0.4047 | 0.1742 | 9.043 | 36.41% | 23.50% | 11.05% | 0.603 | 0.476 |
| SAC-Original | A | 4000 | 3501-4000 | 0.6493 | 0.1231 | 55.00 | 134.93 | 0.3830 | 0.1370 | 6.953 | 18.69% | 26.33% | 4.72% | 0.548 | 0.480 |
| DDQN-Original | A | 4000 | 3501-4000 | 0.5514 | 0.1184 | 52.40 | 174.46 | 0.3183 | 0.1268 | 5.767 | 27.18% | 13.81% | 3.90% | 0.489 | 0.592 |
| DDPG-Continue6000 | B | 6000 | 5501-6000 | 0.7866 | 0.0655 | 51.20 | 71.38 | 0.4298 | 0.1728 | 9.647 | 73.79% | 89.90% | 70.38% | 0.652 | 0.376 |
| DQN-Original | A | 4000 | 3501-4000 | 0.4590 | 0.1449 | 45.60 | 213.84 | 0.2366 | 0.1327 | 4.571 | 29.82% | 7.40% | 2.08% | 0.633 | 0.431 |
| TD3-Continue6000 | B | 6000 | 5501-6000 | 0.7750 | 0.0647 | 42.40 | 73.87 | 0.3535 | 0.1830 | 9.773 | 82.75% | 94.68% | 82.13% | 0.734 | 0.284 |

## Audits

- LR schedule all rows exact within 1e-12: **True**
- Reward identity (K10-A) all rows pass: **True**
- Completeness/task sequence/prefix/origin all pass: **True**
- Merged history rows total: 30000; new episodes total: 18000
