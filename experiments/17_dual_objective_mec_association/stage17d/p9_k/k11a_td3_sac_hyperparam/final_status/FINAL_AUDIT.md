# Final audit (K11-A-TD3-SAC-Hyperparam)

- Time: 2026-12-28 19:10:56
- Training-only; no Dev-300/C1/Val-Seen/Val-Unseen/Test/closed-loop evaluation.

- Pre-push audit failed checks: ['T1_fresh_ep0', 'T2_fresh_ep0', 'S3_fresh_ep0', 'S4_fresh_ep0']

| Check | Pass | Detail |
|---|---|---|
| T1_history_rows_and_sequence | PASS | rows=5000/5000, unique_ordered=True, DONE=True |
| T1_fresh_ep0 | FAIL | initialization=random from Episode 0; no historical/K10/K11/NetSize/FixedLR/other-task weights or replay loaded |
| T1_records_valid | PASS | bad_records=0 |
| T1_reward_identity_if_logged | PASS | n=5000, max_abs_err=8.881784197001252e-16 |
| T1_actual_lr_and_batch | PASS | actor_lr=5e-05, critic_lr=5e-05, actual_batch=128 |
| T1_checkpoints_every_500 | PASS | missing=[] |
| T1_no_closed_loop_outputs | PASS | found=[] |
| T2_history_rows_and_sequence | PASS | rows=5000/5000, unique_ordered=True, DONE=True |
| T2_fresh_ep0 | FAIL | initialization=random from Episode 0; no historical/K10/K11/NetSize/FixedLR/other-task weights or replay loaded |
| T2_records_valid | PASS | bad_records=0 |
| T2_reward_identity_if_logged | PASS | n=5000, max_abs_err=8.881784197001252e-16 |
| T2_actual_lr_and_batch64 | PASS | actor_lr=0.0001, critic_lr=0.0001, actual_batch=64 |
| T2_checkpoints_every_500 | PASS | missing=[] |
| T2_no_closed_loop_outputs | PASS | found=[] |
| S3_history_rows_and_sequence | PASS | rows=4000/4000, unique_ordered=True, DONE=True |
| S3_fresh_ep0 | FAIL | initialization=random from Episode 0; no historical/K10/K11/NetSize/FixedLR/other-task weights or replay loaded |
| S3_records_valid | PASS | bad_records=0 |
| S3_reward_identity_if_logged | PASS | n=4000, max_abs_err=6.661338147750939e-16 |
| S3_actual_alpha_max_runtime | PASS | alpha_max_logged=0.003, want=0.003 |
| S3_checkpoints_every_500 | PASS | missing=[] |
| S3_no_closed_loop_outputs | PASS | found=[] |
| S4_history_rows_and_sequence | PASS | rows=4000/4000, unique_ordered=True, DONE=True |
| S4_fresh_ep0 | FAIL | initialization=random from Episode 0; no historical/K10/K11/NetSize/FixedLR/other-task weights or replay loaded |
| S4_records_valid | PASS | bad_records=0 |
| S4_reward_identity_if_logged | PASS | n=4000, max_abs_err=6.661338147750939e-16 |
| S4_actual_alpha_max_runtime | PASS | alpha_max_logged=0.01, want=0.01 |
| S4_checkpoints_every_500 | PASS | missing=[] |
| S4_no_closed_loop_outputs | PASS | found=[] |
| config_audit_all_pass | PASS | audit/config_audit.json |
| preflight_unit_and_smoke_all_pass | PASS | audit/preflight_tests.json |
| all_milestone_and_task_final_stages_pushed_and_verified | PASS | required=22, missing_or_unverified=[] |
| figures_1_to_7_complete_png_pdf_csv_script | PASS | missing=[], files_ok=True, figures=8 |
| td3_offline_probe_15_checkpoints | PASS | available=15/15, errors=[] |
| sac_update_level_alpha_clamp_diagnostics_present | PASS | {'S1': {'updates': 53152, 'high': 13717}, 'S3': {'updates': 54195, 'high': 0}, 'S4': {'updates': 54195, 'high': 0}} |
| fig7_no_extrapolation | PASS | source CSV records actual_endpoint_episode; curves stop at true history endpoint |
| checkpoint_manifest_sha_all | PASS | n_new_checkpoints=62, sample=/data/citynav_mec/runs/p9_k/k11a_td3_sac_hyperparam/runs/K11-A-TD3-T1-LR5e5-B128/last.pt |
| final_report_generated | PASS | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/K11A_TD3_SAC_HYPERPARAM_FINAL_REPORT.md |
| training_only_no_closed_loop_in_report | PASS | report contains training-only declaration |
