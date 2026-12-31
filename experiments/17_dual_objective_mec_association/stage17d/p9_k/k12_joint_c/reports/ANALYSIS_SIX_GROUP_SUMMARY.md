# K12-Joint-C Analysis Summary (Six Depth Groups, Full 6000 Episodes)

- Time: 2026-12-31 09:10:33 (Beijing)
- Running status: completed; progress: all three new algorithms 6000/6000 each and 18000/18000 total (100%); six depth groups full Ep1–6000 analyzed; ETA: deliverable complete (no further training).
- Six groups: PPO/DDPG/TD3 × two network depths. Historical groups = K12-Joint-A Ep1–4000 + K12-Joint-B full-state continuation Ep4001–6000 (merged6000); new K12-C groups = continuous fresh Ep0→6000. Training-only basic statistics; no closed-loop.

## Final last-500 (Ep5501–6000) ranking

- Reward: DDPG-2x256 0.7905 > DDPG-3x256 0.7866 > TD3-2x256 0.7840 > TD3-3x256 0.7750 > PPO-2x256 0.7532 > PPO-3x256 0.7524
- SR%: DDPG-2x256 51.8000 > DDPG-3x256 51.2000 > PPO-2x256 50.2000 > PPO-3x256 45.6000 > TD3-3x256 42.4000 > TD3-2x256 40.0000
- L_success(ms，越小越优): TD3-2x256 67.27 > DDPG-2x256 70.79 > DDPG-3x256 71.38 > TD3-3x256 73.87 > PPO-3x256 84.98 > PPO-2x256 86.14
- SLE_train: DDPG-2x256 0.4355 > DDPG-3x256 0.4298 > PPO-2x256 0.4047 > PPO-3x256 0.3688 > TD3-3x256 0.3535 > TD3-2x256 0.3395
- JointSat95: DDPG-2x256 0.8348 > TD3-3x256 0.8213 > TD3-2x256 0.7539 > DDPG-3x256 0.7038 > PPO-2x256 0.1105 > PPO-3x256 0.0115

| Group | Depth | Source | Last500 Reward | Reward std | SR% | L(ms) | SLE | MeanP(W) | MeanB(MHz) | PowerSat95 | BwSat95 | JointSat95 | MaxNodeShare | Entropy |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO-2x256 | 2 | historical | 0.7532 | 0.0681 | 50.20 | 86.14 | 0.4047 | 0.1742 | 9.043 | 36.41% | 23.50% | 11.05% | 0.603 | 0.476 |
| DDPG-3x256 | 3 | historical | 0.7866 | 0.0655 | 51.20 | 71.38 | 0.4298 | 0.1728 | 9.647 | 73.79% | 89.90% | 70.38% | 0.652 | 0.376 |
| TD3-3x256 | 3 | historical | 0.7750 | 0.0647 | 42.40 | 73.87 | 0.3535 | 0.1830 | 9.773 | 82.75% | 94.68% | 82.13% | 0.734 | 0.284 |
| PPO-3x256 | 3 | new_K12C | 0.7524 | 0.0656 | 45.60 | 84.98 | 0.3688 | 0.1520 | 9.091 | 10.60% | 32.24% | 1.15% | 0.577 | 0.490 |
| DDPG-2x256 | 2 | new_K12C | 0.7905 | 0.0647 | 51.80 | 70.79 | 0.4355 | 0.1822 | 9.812 | 83.78% | 95.19% | 83.48% | 0.664 | 0.363 |
| TD3-2x256 | 2 | new_K12C | 0.7840 | 0.0623 | 40.00 | 67.27 | 0.3395 | 0.1765 | 9.824 | 75.71% | 95.52% | 75.39% | 0.653 | 0.358 |

## Depth-pair changes (new minus historical, Ep5501–6000)

- PPO: PPO-2x256→PPO-3x256: Reward Δ-0.0008, SR Δ-4.60 pp, L_success Δ-1.16 ms, SLE Δ-0.0359, MeanP Δ-0.0222, MeanB Δ0.048, JointSat95 Δ-0.0990.
- DDPG: DDPG-3x256→DDPG-2x256: Reward Δ0.0040, SR Δ0.60 pp, L_success Δ-0.59 ms, SLE Δ0.0057, MeanP Δ0.0094, MeanB Δ0.165, JointSat95 Δ0.1310.
- TD3: TD3-3x256→TD3-2x256: Reward Δ0.0089, SR Δ-2.40 pp, L_success Δ-6.60 ms, SLE Δ-0.0141, MeanP Δ-0.0065, MeanB Δ0.051, JointSat95 Δ-0.0674.

## Unified depth groups

- All 2×256: DDPG-2x256 0.7905 > DDPG-3x256 0.7866 > TD3-2x256 0.7840 > TD3-3x256 0.7750 > PPO-2x256 0.7532 > PPO-3x256 0.7524 (all six shown above; unified tables in data/unified_2x256_last500.csv vs unified_3x256_last500.csv)
- All 3×256: see data/unified_3x256_last500.csv

## Audits

- Completeness/LR/epsilon/reward/historical traceability all_pass=True; details `audit/COMPLETENESS_LR_REWARD_AUDIT.json`.
