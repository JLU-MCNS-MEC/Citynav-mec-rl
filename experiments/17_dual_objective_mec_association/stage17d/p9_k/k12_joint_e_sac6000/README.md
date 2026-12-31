# K12-Joint-E-SAC-Hybrid-6000

Independent continuation experiment for SAC-Hybrid from the original K12-Joint-E Ep4000 complete
checkpoint (K12-Joint-E-SAC-Hybrid) to Episode 6000 (+2000 episodes), followed by Dev-300 C1
screening (Ep3500,4000,4500,5000,5500,6000; 6×300 tasks), Val-Seen full 2498-task single-process
closed-loop evaluation, unified four-algorithm comparison with K12-Joint-D PPO/DDPG/TD3, figures,
and Chinese final report.

## Hard constraints

- Only SAC-Hybrid continuation; no fresh training, no retrain of PPO/DDPG/TD3, no new algorithm,
  no reward/environment/hyperparameter change, no fixed-resource ablation, no Val-Unseen/Test.
- Original K12-Joint-E `/data/citynav_mec/runs/p9_k/k12_joint_e/` is read-only; Ep3500/4000
  checkpoints remain there. This experiment writes only under its own root and server run root.
- Other running experiments/users are never killed, paused, preempted, modified, or configured.
- All checkpoints/replay/logs remain on server; repository holds lightweight results/figures/reports.

## Layout

- `configs/` effective experiment config, copied identical task manifests (SHA-recorded)
- `scripts/` continuation trainer (`j_train.py`), evaluation worker (`s_eval_worker.py`), scheduler
  (`s_ops.py`), watchdog (`s_watchdog.py`), 30-min reporter (`s_reporter.py`), selection/export/
  analysis/plot/report/git-push scripts
- `audit/` Stage0 resume audit, source checkpoint manifest, config diff
- `data/`, `dev300/`, `val_seen/`, `plots/`, `reports/`, `final_status/`, `training/`
- `RECOVERY_LOG.md`, `REPRODUCE.md`
