# K12-Joint-D Val-Seen Full Closed-loop Report — TD3-2x256

- Generated: 2026-12-31 13:06:31 (Beijing)
- Running status: completed; progress: this algorithm 2498/2498 Val-Seen tasks (100%); overall Dev-300 5400/5400 completed; ETA: remaining algorithms/figures/final report.

- Checkpoint: C1-selected Ep5500; SHA256 `c3a62843b7ff715d6c82d44c40415b5881a0417450f749654d96ecc73e675df0`; source `/data/citynav_mec/runs/p9_k/k12_joint_c/runs/K12-Joint-C-TD3-2x256/stage_5500.pt`
- Val-Seen tasks: 2498/2498 unique, exact manifest order preserved (manifest SHA256 `2da3781677e1376c7ff37ee029956c3a8d54aa0a85f81feca5858fe611123446`).

## Official metrics

| Metric | Value |
|---|---:|
| Average Reward | 0.7987 |
| SR | 42.03% (1050/2498) |
| Success Avg Single-Step Latency (ms) | 62.698 |
| Success Avg Cumulative Latency (ms) | 2400.977 |
| SLE | 0.3610 |
| SLE independent formula | 0.3610 (error 5.551e-17) |
| Step-weighted success latency supplementary (not official) | 64.310 |

## Resource statistics (task-equal A vs valid-service-step-weighted B)

| Subset | Method | Avg P (W) | Avg B (MHz) | PowerSat90/95/99 | BwSat90/95/99 | JointSat95 | JointSat99 | JointExactMax |
|---|---|---:|---:|---|---|---:|---:|---:|
| all | task_equal | 0.1801 | 10.000 | 81.35% / 79.02% / 73.59% | 100.00% / 100.00% / 99.99% | 79.02% | 73.59% | 43.47% |
| all | step_weighted | 0.1775 | 10.000 | 79.10% / 76.49% / 70.65% | 100.00% / 100.00% / 99.99% | 76.49% | 70.64% | 41.64% |
| success | task_equal | 0.1804 | 10.000 | 81.70% / 79.53% / 74.26% | 100.00% / 100.00% / 99.99% | 79.53% | 74.25% | 41.49% |
| success | step_weighted | 0.1762 | 10.000 | 77.93% / 75.31% / 69.01% | 100.00% / 100.00% / 99.99% | 75.31% | 69.00% | 36.78% |
| failure | task_equal | 0.1798 | 10.000 | 81.09% / 78.65% / 73.11% | 100.00% / 100.00% / 99.99% | 78.65% | 73.10% | 44.91% |
| failure | step_weighted | 0.1780 | 10.000 | 79.56% / 76.96% / 71.29% | 100.00% / 100.00% / 99.99% | 76.96% | 71.29% | 43.55% |

## Energy statistics

| Subset | Mean total (J) | Max total (J) | Mean TX (J) | Mean hover (J) | Mean enc (J) | Mean service (J) | Mean motion (J) | TX share | Hover share | Service share | Motion share | Min remaining (J) | Max battery usage | Energy violations | Energy-related failures | Candidate energy infeasible events | Deadline violations | OOB events |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 15365.81 | 53937.14 | 0.5363 | 621.56 | 6.60 | 628.70 | 14737.11 | 0.00% | 4.05% | 4.09% | 95.91% | 306062.86 | 14.98% | 0 | 0 | 0 | 0 | 0 |
| success | 10011.55 | 40190.96 | 0.3374 | 404.54 | 4.42 | 409.30 | 9602.26 | 0.00% | 4.04% | 4.09% | 95.91% | 319809.04 | 11.16% | 0 | 0 | 0 | 0 | 0 |
| failure | 19248.38 | 53937.14 | 0.6805 | 778.93 | 8.17 | 787.79 | 18460.59 | 0.00% | 4.05% | 4.09% | 95.91% | 306062.86 | 14.98% | 0 | 0 | 0 | 0 | 0 |

## Identity audits

- Max reward identity error: None; analysis file `data/val_seen_td3_metrics.json` contains full identities; max task energy identity error 2.037e-09 J; max SLE formula error 5.551e-17.
- Termination reasons (all): {"success": 1050, "premature_stop": 137, "out_of_bounds": 1308, "step_cap": 3}
- Per-task results: `val_seen/td3/journal.jsonl`, `task_results.csv`, `metrics.json`; detailed step log server-side: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_d/val_seen/td3` (server path recorded in complete.json).
