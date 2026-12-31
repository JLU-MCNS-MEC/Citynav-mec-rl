# K12-Joint-E-Branch-6000 Recovery Log

All incidents/recoveries for K12-Joint-E-Branch-6000 only. Formal hyperparameters, reward, network
architecture, task sequence and objective are never auto-modified. Original K12-Joint-E results
(including DDQN-Branch Ep4000 source and DQN-Original baseline), K12-Joint-D, K12-Joint-E-SAC6000,
original E DDPG-A/B and other users/experiments are never touched or stopped.

## 2026-12-31 — Stage0 preparation

- New independent directory `k12_joint_e_branch6000/`; source DDQN-Branch Ep4000 checkpoint and
  original 1–4000 history remain read-only in `/data/citynav_mec/runs/p9_k/k12_joint_e/runs/K12-Joint-E-DDQN-Branch/`.
- Stage0 audit/pre-training validation to be run: architecture/action mapping (240 actions), DDQN
  resume completeness, DQN/DDQN target mechanism unit tests, hyperparameter consistency.
- New training/Dev-300/Val-Seen has not started yet at service setup; no incident yet.
