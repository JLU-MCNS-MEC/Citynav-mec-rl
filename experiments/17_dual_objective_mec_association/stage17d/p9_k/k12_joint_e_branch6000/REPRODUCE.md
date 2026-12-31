# Reproduce K12-Joint-E-Branch-6000

Python: `/home/zhangty/envs/citynav-mec/bin/python -I`; branch `exp/citynav-mec-fixed50m-topdown`.

1. Stage0:
   - `python -I scripts/s00_audit.py` → `audit/ddqn_branch_architecture.md`,
     `audit/ddqn_branch_effective_config.json`, `audit/action_mapping_audit.json`,
     `audit/network_parameter_count.csv`, `audit/ddqn_resume_audit.json/.md`,
     `audit/ddqn_prefix_history_verify.json`, `audit/ddqn_resume_config_diff.json`.
   - `python -I scripts/s_pretrain_tests.py` → `audit/dqn_ddqn_target_unit_test.json`,
     `audit/branch_action_mapping_test.json`, `audit/hyperparameter_comparison.csv`,
     `audit/pretrain_validation.json/.md`.
2. Services (own tmux session `citynav_k12_joint_e_branch6000`):
   - `scripts/s_ops.py --interval 10` dynamic GPU scheduler (safe high-memory threshold + sustained
     checks; DDQN priority when only one slot; DQN starts as soon as resources allow; independent
     Dev-300/C1/Val-Seen per algorithm; defers to K12-Joint-E-SAC6000 pending-job scheduler when
     free memory < concurrent guard).
   - `scripts/s_watchdog.py --interval 300` 5-min checks and >45-min no-progress recovery.
   - `scripts/s_reporter.py --interval 1800` 30-min required-template progress report.
3. DDQN-Branch continuation:
   `j_train.py --algorithm ddqn_branch --episodes 6000 --seed 42 --resume <original Ep4000 stage_4000.pt>
   --device cuda:X --out /data/citynav_mec/runs/p9_k/k12_joint_e_branch6000/runs/K12-Joint-E-DDQN-Branch-6000`.
4. DQN-Branch fresh:
   `j_train.py --algorithm dqn_branch --episodes 6000 --seed 42 --device cuda:X
   --out /data/citynav_mec/runs/p9_k/k12_joint_e_branch6000/runs/K12-Joint-E-DQN-Branch-6000`.
5. Dev-300: `s_eval_worker.py --split dev300 --algorithm <algo> --episode <ep> --out
   /data/citynav_mec/runs/p9_k/k12_joint_e_branch6000/dev300/<algo>/ep<ep>` for ep in 3500..6000;
   `s_select.py --algorithm <algo>` writes `dev300/c1_ranking_<algo>.csv`,
   `dev300/c1_selected_<algo>.json`, `dev300/all_12_checkpoint_metrics.csv`,
   `dev300/checkpoint_audit.json`, per-checkpoint task results.
6. Val-Seen: `s_eval_worker.py --split val_seen --algorithm <algo> --episode <C1 ep> --out
   /data/citynav_mec/runs/p9_k/k12_joint_e_branch6000/val_seen/<algo>/ep<ep>` single process 2498 tasks.
7. Training analysis, Val/resource/energy analysis, six-algorithm comparison, Figure 1–11 and
   `K12_JOINT_E_BRANCH6000_FINAL_REPORT.md` via `s_train_export.py`, `s_analysis.py`,
   `s_val_analysis.py`, `s_compare6.py`, `s_plots.py`, `s_final_report.py`.
