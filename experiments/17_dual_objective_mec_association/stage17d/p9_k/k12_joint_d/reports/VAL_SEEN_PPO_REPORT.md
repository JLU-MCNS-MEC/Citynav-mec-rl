# K12-Joint-D Val-Seen Full Closed-loop Report — PPO-2x256

- Generated: 2026-12-31 13:36:02 (Beijing)
- Running status: completed; progress: this algorithm 2498/2498 Val-Seen tasks (100%); overall Dev-300 5400/5400 completed; ETA: remaining algorithms/figures/final report.

- Checkpoint: C1-selected Ep6000; SHA256 `843b2eb5398a9c44587e54cbf210bcdd16657c84505c4260cc77bcf0a8a9af2b`; source `/data/citynav_mec/runs/p9_k/k12_joint_b/runs/K12-Joint-B-PPO-Continue6000/stage_6000.pt`
- Val-Seen tasks: 2498/2498 unique, exact manifest order preserved (manifest SHA256 `2da3781677e1376c7ff37ee029956c3a8d54aa0a85f81feca5858fe611123446`).

## Official metrics

| Metric | Value |
|---|---:|
| Average Reward | 0.7684 |
| SR | 53.52% (1337/2498) |
| Success Avg Single-Step Latency (ms) | 81.711 |
| Success Avg Cumulative Latency (ms) | 3988.403 |
| SLE | 0.4368 |
| SLE independent formula | 0.4368 (error 5.551e-17) |
| Step-weighted success latency supplementary (not official) | 84.817 |

## Resource statistics (task-equal A vs valid-service-step-weighted B)

| Subset | Method | Avg P (W) | Avg B (MHz) | PowerSat90/95/99 | BwSat90/95/99 | JointSat95 | JointSat99 | JointExactMax |
|---|---|---:|---:|---|---|---:|---:|---:|
| all | task_equal | 0.1829 | 9.112 | 63.13% / 20.88% / 0.03% | 64.87% / 8.35% / 0.00% | 7.32% | 0.00% | 0.00% |
| all | step_weighted | 0.1828 | 9.090 | 62.47% / 22.02% / 0.04% | 61.69% / 7.82% / 0.00% | 6.72% | 0.00% | 0.00% |
| success | task_equal | 0.1831 | 9.139 | 63.86% / 20.42% / 0.04% | 68.88% / 9.21% / 0.00% | 8.18% | 0.00% | 0.00% |
| success | step_weighted | 0.1829 | 9.126 | 63.07% / 20.17% / 0.05% | 66.80% / 8.57% / 0.00% | 7.31% | 0.00% | 0.00% |
| failure | task_equal | 0.1827 | 9.082 | 62.28% / 21.41% / 0.02% | 60.27% / 7.36% / 0.00% | 6.32% | 0.00% | 0.00% |
| failure | step_weighted | 0.1828 | 9.070 | 62.15% / 23.03% / 0.03% | 58.90% / 7.41% / 0.00% | 6.40% | 0.00% | 0.00% |

## Energy statistics

| Subset | Mean total (J) | Max total (J) | Mean TX (J) | Mean hover (J) | Mean enc (J) | Mean service (J) | Mean motion (J) | TX share | Hover share | Service share | Motion share | Min remaining (J) | Max battery usage | Energy violations | Energy-related failures | Candidate energy infeasible events | Deadline violations | OOB events |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 19646.21 | 56307.17 | 0.9869 | 1039.77 | 8.37 | 1049.13 | 18597.08 | 0.01% | 5.29% | 5.34% | 94.66% | 303692.83 | 15.64% | 0 | 0 | 0 | 0 | 0 |
| success | 12717.25 | 48944.95 | 0.6355 | 672.01 | 5.52 | 678.16 | 12039.09 | 0.00% | 5.28% | 5.33% | 94.67% | 311055.05 | 13.60% | 0 | 0 | 0 | 0 | 0 |
| failure | 27625.55 | 56307.17 | 1.3916 | 1463.29 | 11.64 | 1476.33 | 26149.22 | 0.01% | 5.30% | 5.34% | 94.66% | 303692.83 | 15.64% | 0 | 0 | 0 | 0 | 0 |

## Identity audits

- Max reward identity error: None; analysis file `data/val_seen_ppo_metrics.json` contains full identities; max task energy identity error 2.561e-09 J; max SLE formula error 5.551e-17.
- Termination reasons (all): {"success": 1337, "premature_stop": 151, "out_of_bounds": 798, "step_cap": 212}
- Per-task results: `val_seen/ppo/journal.jsonl`, `task_results.csv`, `metrics.json`; detailed step log server-side: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_d/val_seen/ppo` (server path recorded in complete.json).
