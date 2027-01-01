# K12-Joint-E-DDPG-A-Eval

Independent evaluation experiment for **DDPG-A** (K12-Joint-E-DDPG-A, MEC-conditioned 30-output actor):
1. Dev-300 C1 checkpoint screening for Ep3500/4000/4500/5000/5500/6000 (6 x 300 = 1800 tasks);
2. Val-Seen full single-process unsharded closed-loop evaluation (2498 tasks) using the unique C1-selected checkpoint;
3. DDPG-A vs original DDPG-2x256 specialized comparison (paired task analysis, bootstrap, MEC association behavior, candidate-MEC conditional resource diagnostics);
4. Seven-algorithm unified comparison (PPO, DDPG, TD3, SAC-Hybrid, DDQN-Branch, DQN-Branch, DDPG-A), rankings, Pareto analysis;
5. Resource/energy/constraint analysis, 11 figures, final Chinese report, staged GitHub pushes and verification.

- No retraining, no DDPG-B test, no reward/env/hyperparameter changes, no fixed-resource ablation, no Val-Unseen/Test.
- Existing six algorithms are read from their original raw records; never re-run or modify them.
- Server runs: `/data/citynav_mec/runs/p9_k/k12_joint_e_ddpg_a_eval`; logs: `/data/citynav_mec/logs/p9_k/k12_joint_e_ddpg_a_eval`.
- Services: independent tmux session `citynav_k12_joint_e_ddpg_a_eval` (a_ops scheduler, a_reporter 30-min, a_watchdog 5-min).
