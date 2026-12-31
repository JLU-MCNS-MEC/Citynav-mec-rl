# K12-Joint-E-Branch-6000 Dev-300 C1 Selection Report

- Generated: 2026-12-31 23:04:07 (Beijing)
- Official historical C1 rule: maximum **full-precision Dev-300 mean K10-A actual_episode_reward over all 300 tasks**; tie-break: higher SR, lower successful-task avg single-step latency ms, lower episode. No SLE used for C1, no SR threshold, no Val-Seen used.

## DDQN-Branch selected checkpoint

- Selected episode: **Ep4000**
- Checkpoint: `/data/citynav_mec/runs/p9_k/k12_joint_e/runs/K12-Joint-E-DDQN-Branch/stage_4000.pt`
- SHA256: `31d63460d862aa13aba32d6c7939206e460fd933cd9f34dca4ce5a1a8b935060`
- C1 score: 0.7436421203; SR: 53.6667%; single-step latency: 88.774326 ms; SLE: 0.42947167

| Rank | Ep | Dev-300 Avg Reward | SR% | Single-step L(ms) | Cumulative L(ms) | SLE | Mean P(W) | Mean B(MHz) | JointSat95 | Mean total E(J) | TX E(J) | Constraint violations | Selected |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 4000 | 0.7436421203 | 53.6667 | 88.7743 | 3992.2558 | 0.42947167 | 0.167606 | 7.930173 | 21.41% | 17871.51 | 0.9215 | 0 | True |
| 2 | 4500 | 0.7369399755 | 52.6667 | 93.2120 | 4335.9533 | 0.41621040 | 0.141757 | 8.341587 | 24.86% | 18272.06 | 0.8314 | 0 | False |
| 3 | 5000 | 0.7368495416 | 53.3333 | 93.2488 | 4342.9796 | 0.42143481 | 0.136835 | 7.809061 | 14.62% | 18477.26 | 0.7709 | 0 | False |
| 4 | 5500 | 0.7356952372 | 52.3333 | 95.4097 | 4114.9496 | 0.41098838 | 0.143068 | 8.056525 | 14.03% | 17999.86 | 0.7923 | 0 | False |
| 5 | 3500 | 0.7194938526 | 55.0000 | 101.2827 | 4529.5863 | 0.42466260 | 0.156518 | 7.254097 | 6.63% | 17807.47 | 1.0275 | 0 | False |
| 6 | 6000 | 0.7121965323 | 53.3333 | 105.7777 | 4642.8177 | 0.40640004 | 0.143873 | 6.886986 | 7.68% | 17936.36 | 0.9131 | 0 | False |

- Files: `dev300/c1_ranking_ddqn_branch.csv`, `dev300/c1_selected_ddqn_branch.json`, `dev300/checkpoint_audit.json`, `dev300/ddqn_branch/ep<ep>/task_results.csv`.
