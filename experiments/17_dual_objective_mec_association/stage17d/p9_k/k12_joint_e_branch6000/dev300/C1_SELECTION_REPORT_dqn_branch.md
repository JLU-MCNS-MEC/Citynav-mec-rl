# K12-Joint-E-Branch-6000 Dev-300 C1 Selection Report

- Generated: 2027-01-01 02:28:03 (Beijing)
- Official historical C1 rule: maximum **full-precision Dev-300 mean K10-A actual_episode_reward over all 300 tasks**; tie-break: higher SR, lower successful-task avg single-step latency ms, lower episode. No SLE used for C1, no SR threshold, no Val-Seen used.

## DQN-Branch selected checkpoint

- Selected episode: **Ep5500**
- Checkpoint: `/data/citynav_mec/runs/p9_k/k12_joint_e_branch6000/runs/K12-Joint-E-DQN-Branch-6000/stage_5500.pt`
- SHA256: `672fdf9d0bf534409d24108fe009ad5758318308ed8959d573f053e6246b23ba`
- C1 score: 0.7355405129; SR: 56.3333%; single-step latency: 93.174742 ms; SLE: 0.44523435

| Rank | Ep | Dev-300 Avg Reward | SR% | Single-step L(ms) | Cumulative L(ms) | SLE | Mean P(W) | Mean B(MHz) | JointSat95 | Mean total E(J) | TX E(J) | Constraint violations | Selected |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 5500 | 0.7355405129 | 56.3333 | 93.1747 | 4480.2732 | 0.44523435 | 0.146302 | 7.717364 | 13.52% | 17721.26 | 0.8640 | 0 | True |
| 2 | 5000 | 0.7270349215 | 54.0000 | 97.8248 | 4806.5064 | 0.42114283 | 0.137700 | 8.001025 | 12.83% | 16799.19 | 0.8079 | 0 | False |
| 3 | 6000 | 0.7212255730 | 54.3333 | 101.0145 | 4928.8131 | 0.41984305 | 0.148361 | 7.559761 | 11.32% | 18246.27 | 0.9599 | 0 | False |
| 4 | 4500 | 0.7060488751 | 53.6667 | 105.4358 | 5018.0421 | 0.40935292 | 0.153164 | 7.299768 | 14.56% | 16800.38 | 1.0174 | 0 | False |
| 5 | 4000 | 0.6862114018 | 57.0000 | 118.1001 | 5484.1741 | 0.41853665 | 0.143052 | 7.022230 | 11.00% | 17721.20 | 0.9787 | 0 | False |
| 6 | 3500 | 0.6127149085 | 51.3333 | 147.6935 | 6777.4618 | 0.34274731 | 0.129185 | 5.721557 | 2.33% | 17187.54 | 1.1249 | 0 | False |

- Files: `dev300/c1_ranking_dqn_branch.csv`, `dev300/c1_selected_dqn_branch.json`, `dev300/checkpoint_audit.json`, `dev300/dqn_branch/ep<ep>/task_results.csv`.
