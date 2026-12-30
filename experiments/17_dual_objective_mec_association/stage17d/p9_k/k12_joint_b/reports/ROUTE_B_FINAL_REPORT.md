# K12-Joint-B Route B — Full-State Continuation Ep4000→6000: Final Report

- Generated: 2026-12-30 19:47:03 (Beijing); K12-Joint-A Ep1–4000 history preserved byte-identically; new Ep4001–6000 (2000 new each; 6000 new total).
- Scope: training-only basic stats; no closed-loop; no full counterfactual/deterministic offline diagnostic; single seed.

## Conclusions first

- **PPO-Continue6000**: focus window Ep3501–4000→Ep5501–6000 Reward 0.7343→0.7532 (Δ 0.0189), SR 52.00%→50.20%, L_success 95.87→86.14 ms, SLE 0.4078→0.4047, JointSat95 6.24%→11.05%, MaxNodeShare 0.5660→0.6025, Entropy 0.5306→0.4763.
- **DDPG-Continue6000**: focus window Ep3501–4000→Ep5501–6000 Reward 0.7606→0.7866 (Δ 0.0260), SR 54.00%→51.20%, L_success 86.13→71.38 ms, SLE 0.4354→0.4298, JointSat95 63.27%→70.38%, MaxNodeShare 0.6598→0.6515, Entropy 0.3975→0.3756.
- **TD3-Continue6000**: focus window Ep3501–4000→Ep5501–6000 Reward 0.7519→0.7750 (Δ 0.0232), SR 39.80%→42.40%, L_success 83.85→73.87 ms, SLE 0.3229→0.3535, JointSat95 68.10%→82.13%, MaxNodeShare 0.7167→0.7337, Entropy 0.3413→0.2837.

## Continuation windows (raw basic statistics)

| Algorithm | Window | Reward mean | Reward std | SR% | L_success(ms) | SLE | MeanP(W) | MeanB(MHz) | PowerSat95 | BwSat95 | JointSat95 | MaxNodeShare | Entropy | Last LR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO-Continue6000 | 3501-4000 | 0.7343 | 0.0679 | 52.00 | 95.87 | 0.4078 | 0.1596 | 8.9506 | 21.28% | 25.68% | 6.24% | 0.5660 | 0.5306 | 9.999999999999999e-05 |
| PPO-Continue6000 | 4001-4500 | 0.7407 | 0.0668 | 49.40 | 92.19 | 0.3915 | 0.1690 | 8.9135 | 27.60% | 22.08% | 6.96% | 0.5763 | 0.5066 | 9.999999999999999e-05 |
| PPO-Continue6000 | 4501-5000 | 0.7505 | 0.0691 | 53.80 | 87.98 | 0.4315 | 0.1672 | 8.8501 | 27.02% | 20.59% | 6.51% | 0.5779 | 0.4958 | 9.999999999999999e-05 |
| PPO-Continue6000 | 5001-5500 | 0.7528 | 0.0638 | 51.80 | 89.34 | 0.4139 | 0.1680 | 9.0497 | 26.54% | 24.97% | 8.37% | 0.5913 | 0.4900 | 9.999999999999999e-05 |
| PPO-Continue6000 | 5501-6000 | 0.7532 | 0.0681 | 50.20 | 86.14 | 0.4047 | 0.1742 | 9.0426 | 36.41% | 23.50% | 11.05% | 0.6025 | 0.4763 | 9.999999999999999e-05 |
| DDPG-Continue6000 | 3501-4000 | 0.7606 | 0.0701 | 54.00 | 86.13 | 0.4354 | 0.1729 | 9.2091 | 72.45% | 78.66% | 63.27% | 0.6598 | 0.3975 | 5e-05 |
| DDPG-Continue6000 | 4001-4500 | 0.7701 | 0.0637 | 50.00 | 80.18 | 0.4098 | 0.1799 | 9.8014 | 79.89% | 94.68% | 79.13% | 0.6591 | 0.3685 | 5e-05 |
| DDPG-Continue6000 | 4501-5000 | 0.7944 | 0.0582 | 53.60 | 70.70 | 0.4507 | 0.1753 | 9.8180 | 77.86% | 95.37% | 77.62% | 0.6493 | 0.3688 | 5e-05 |
| DDPG-Continue6000 | 5001-5500 | 0.7900 | 0.0613 | 47.80 | 70.45 | 0.4022 | 0.1825 | 9.8158 | 83.40% | 95.26% | 82.98% | 0.6568 | 0.3674 | 5e-05 |
| DDPG-Continue6000 | 5501-6000 | 0.7866 | 0.0655 | 51.20 | 71.38 | 0.4298 | 0.1728 | 9.6474 | 73.79% | 89.90% | 70.38% | 0.6515 | 0.3756 | 5e-05 |
| TD3-Continue6000 | 3501-4000 | 0.7519 | 0.0666 | 39.80 | 83.85 | 0.3229 | 0.1720 | 9.4832 | 69.72% | 87.19% | 68.10% | 0.7167 | 0.3413 | 0.0001 |
| TD3-Continue6000 | 4001-4500 | 0.7577 | 0.0690 | 35.40 | 75.93 | 0.2935 | 0.1749 | 9.7600 | 75.54% | 94.15% | 75.03% | 0.7542 | 0.2675 | 0.0001 |
| TD3-Continue6000 | 4501-5000 | 0.7724 | 0.0636 | 39.60 | 73.24 | 0.3307 | 0.1819 | 9.7381 | 81.71% | 93.22% | 80.27% | 0.7524 | 0.2669 | 0.0001 |
| TD3-Continue6000 | 5001-5500 | 0.7680 | 0.0607 | 38.40 | 76.83 | 0.3176 | 0.1824 | 9.7418 | 82.19% | 93.85% | 80.68% | 0.7661 | 0.2513 | 0.0001 |
| TD3-Continue6000 | 5501-6000 | 0.7750 | 0.0647 | 42.40 | 73.87 | 0.3535 | 0.1830 | 9.7730 | 82.75% | 94.68% | 82.13% | 0.7337 | 0.2837 | 0.0001 |

## Audits

- Prefix byte identity / continuity / task sequence / source unchanged / LR / reward identity: `audit/ROUTE_B_POST_TRAIN_INTEGRITY_AUDIT.json/.md`, `data/routeB_continuation_windows.csv`, `data/lr_audit_routeB.csv`.
- Figures: `plots/fig3_routeB_continuation_m200_metrics_ep1_6000.png`, `plots/fig9_routeB_last500_ep3501_4000_vs_ep5501_6000_bars.png` (PNG300dpi + PDF + source CSV/script).
- Caveat: Route B is full-state continuation (not fresh 6000-from-zero); only 2000 new episodes per algorithm; single seed; training-only metrics not closed-loop.

