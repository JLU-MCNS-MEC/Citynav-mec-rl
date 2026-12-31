# K12-Joint-D Val-Seen Full Closed-loop Report — DDPG-2x256

- Generated: 2026-12-31 14:15:31 (Beijing)
- Running status: completed; progress: this algorithm 2498/2498 Val-Seen tasks (100%); overall Dev-300 5400/5400 completed; ETA: remaining algorithms/figures/final report.

- Checkpoint: C1-selected Ep5000; SHA256 `776ada3518e9daad414ff3faca5485c9c0b61aea67180782d294e1b3e7345e2b`; source `/data/citynav_mec/runs/p9_k/k12_joint_c/runs/K12-Joint-C-DDPG-2x256/stage_5000.pt`
- Val-Seen tasks: 2498/2498 unique, exact manifest order preserved (manifest SHA256 `2da3781677e1376c7ff37ee029956c3a8d54aa0a85f81feca5858fe611123446`).

## Official metrics

| Metric | Value |
|---|---:|
| Average Reward | 0.8105 |
| SR | 53.64% (1340/2498) |
| Success Avg Single-Step Latency (ms) | 63.649 |
| Success Avg Cumulative Latency (ms) | 3233.139 |
| SLE | 0.4596 |
| SLE independent formula | 0.4596 (error 0.000e+00) |
| Step-weighted success latency supplementary (not official) | 64.576 |

## Resource statistics (task-equal A vs valid-service-step-weighted B)

| Subset | Method | Avg P (W) | Avg B (MHz) | PowerSat90/95/99 | BwSat90/95/99 | JointSat95 | JointSat99 | JointExactMax |
|---|---|---:|---:|---|---|---:|---:|---:|
| all | task_equal | 0.1995 | 10.000 | 99.48% / 99.35% / 98.94% | 100.00% / 100.00% / 100.00% | 99.35% | 98.94% | 94.50% |
| all | step_weighted | 0.1997 | 10.000 | 99.67% / 99.58% / 99.30% | 100.00% / 100.00% / 100.00% | 99.58% | 99.30% | 95.92% |
| success | task_equal | 0.1997 | 10.000 | 99.61% / 99.54% / 99.19% | 100.00% / 100.00% / 100.00% | 99.54% | 99.19% | 94.70% |
| success | step_weighted | 0.1998 | 10.000 | 99.80% / 99.75% / 99.57% | 100.00% / 100.00% / 100.00% | 99.75% | 99.57% | 96.37% |
| failure | task_equal | 0.1993 | 10.000 | 99.32% / 99.14% / 98.65% | 100.00% / 100.00% / 100.00% | 99.14% | 98.65% | 94.27% |
| failure | step_weighted | 0.1996 | 10.000 | 99.60% / 99.48% / 99.15% | 100.00% / 100.00% / 100.00% | 99.48% | 99.15% | 95.67% |

## Energy statistics

| Subset | Mean total (J) | Max total (J) | Mean TX (J) | Mean hover (J) | Mean enc (J) | Mean service (J) | Mean motion (J) | TX share | Hover share | Service share | Motion share | Min remaining (J) | Max battery usage | Energy violations | Energy-related failures | Candidate energy infeasible events | Deadline violations | OOB events |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 20524.21 | 54776.87 | 0.8145 | 838.64 | 8.86 | 848.32 | 19675.89 | 0.00% | 4.09% | 4.13% | 95.87% | 305223.13 | 15.22% | 0 | 0 | 0 | 0 | 0 |
| success | 13186.28 | 51754.16 | 0.5268 | 544.75 | 5.79 | 551.07 | 12635.21 | 0.00% | 4.13% | 4.18% | 95.82% | 308245.84 | 14.38% | 0 | 0 | 0 | 0 | 0 |
| failure | 29015.43 | 54776.87 | 1.1474 | 1178.72 | 12.42 | 1192.29 | 27823.14 | 0.00% | 4.06% | 4.11% | 95.89% | 305223.13 | 15.22% | 0 | 0 | 0 | 0 | 0 |

## Identity audits

- Max reward identity error: None; analysis file `data/val_seen_ddpg_metrics.json` contains full identities; max task energy identity error 2.503e-09 J; max SLE formula error 0.000e+00.
- Termination reasons (all): {"success": 1340, "premature_stop": 187, "out_of_bounds": 701, "step_cap": 269, "collision": 1}
- Per-task results: `val_seen/ddpg/journal.jsonl`, `task_results.csv`, `metrics.json`; detailed step log server-side: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_d/val_seen/ddpg` (server path recorded in complete.json).
