# K11-A-PPO-E-LR5 — Acceptance Checklist

- Generated (Beijing): 2026-12-28 08:22:34
- Total checks: 26; passed: 26; failed: []

| # | Check | Pass | Detail |
|---:|---|---|---|
| 1 | `config_consistency_audit_pass` | **True** | all_pass=True param_count=109579 |
| 2 | `unit_tests_pass` | **True** | 11/11 |
| 3 | `three_training_6000_export_audit_pass` | **True** | {'ppo_e': {'pass': True, 'rows': 6000, 'errors': []}, 'ppo_lr5_decay': {'pass': True, 'rows': 6000, 'errors': []}, 'ppo_lr5_fixed': {'pass': True, 'rows': 6000, 'errors': []}} |
| 4 | `ppo_e_6000_rows_fresh_ep0_seed42` | **True** | rows=6000 lr_dev=0 lr_group_dev=0 sha=d584779e49acc92d |
| 5 | `ppo_lr5_decay_6000_rows_fresh_ep0_seed42` | **True** | rows=6000 lr_dev=0 lr_group_dev=0 sha=2f901f6d4394e7a4 |
| 6 | `ppo_lr5_fixed_6000_rows_fresh_ep0_seed42` | **True** | rows=6000 lr_dev=0 lr_group_dev=0 sha=ada164cf6b46abb4 |
| 7 | `ppo_e_mask_triggered_in_training` | **True** | triggered_steps=397890 |
| 8 | `all_three_smoke_pass_and_cleared` | **True** | {'ppo_e': {'pass': True, 'episodes': 5, 'mask_triggers': 618}, 'ppo_lr5_decay': {'pass': True, 'episodes': 5, 'mask_triggers': None}, 'ppo_lr5_fixed': {'pass': True, 'episodes': 5, 'mask_triggers': None}} |
| 9 | `required_files_present` | **True** | missing=[] |
| 10 | `ppo_e_c1_11_candidates_and_val_seen_2498` | **True** | executed=['ppo_e', 'ppo_lr5_decay'] c1_rows=11 |
| 11 | `ppo_lr5_decay_training_decision_and_eval_compliance` | **True** | qualifies=True triggered=['last500_5501_6000:D_joint_sle_train', 'F_mid_learning_potential:2501-3000+3001-3500;3001-3500+3501-4000'] report=LR5_DECAY_EVALUATION_DECISION.md C1/ValSeen executed=True |
| 12 | `ppo_lr5_decay_c1_11_candidates_and_val_seen` | **True** | qualifies=True triggered=['last500_5501_6000:D_joint_sle_train', 'F_mid_learning_potential:2501-3000+3001-3500;3001-3500+3501-4000'] report=LR5_DECAY_EVALUATION_DECISION.md C1/ValSeen executed=True |
| 13 | `ppo_lr5_fixed_training_decision_and_eval_compliance` | **True** | qualifies=False triggered=[] report=LR5_FIXED_EVALUATION_DECISION.md not executed in ValSeen=True |
| 14 | `closed_loop_audit_all_pass` | **True** | all_pass=True executed=['ppo_e', 'ppo_lr5_decay'] checks=25 |
| 15 | `ppo_e_same_expert_analysis_present` | **True** | same-expert regret/mask/common-success stats present (from real Val-Seen steps) |
| 16 | `val_seen_metrics_csv_has_executed` | **True** | {'ppo_e': {'avg_reward': '0.6837009235989836', 'sr': '0.48638911128903123', 'L': '118.66794787813802', 'sle': '0.35652181644841474'}, 'ppo_lr5_decay': {'avg_reward': '0.6985019334389014', 'sr': '0.5412329863891113', 'L': '112.8... |
| 17 | `figures_1_7_png_300dpi_pdf_sources` | **True** | missing=[] low_dpi=[] pdf_bad=[] src_missing=[] |
| 18 | `final_report_required_content` | **True** | bytes=25679 missing_terms=[] |
| 19 | `historical_reference_reuse_verified` | **True** | rows=7 pass=7 |
| 20 | `checkpoint_manifest_server_paths_exist` | **True** | rows=39 |
| 21 | `no_large_weights_in_repo` | **True** | weights=[] |
| 22 | `scope_no_val_unseen_or_test` | **True** | no val_unseen/test dirs |
| 23 | `prior_experiments_preserved` | **True** | baseline_status=all_eval_done bb_status=all_train_done (only read; untouched) |
| 24 | `report_and_watchdog_artifacts` | **True** | monitor latest, watchdog state, recovery log present |
| 25 | `github_final_push_and_remote_verification` | **True** | stage1/2/3/4 remote verified; stage4 commit=aa5a0fa56aa9dbffc37c7a0e949745cc942302f4; tree_match=True; checked_files=212 |
| 26 | `github_stage1_stage2_stage3_verified` | **True** | stage1=e18c2c3fa5e25efc237f4f230cb9041fb8973427/True; stage2=['2_ppo_e', '2_ppo_lr5_decay', '2_ppo_lr5_fixed'] ok=True; stage3=['3_ppo_e', '3_ppo_lr5_decay'] ok=True |

## Scope notes

- Three fresh Ep0 seed42 trainings to 6000 each: PPO-E, PPO-LR5-Decay, PPO-LR5-Fixed; no historical weight/optimizer/rollout loading.
- Original reward/state/action/experts/predictors unchanged; PPO-E keeps 10-dim action space and adds decision-time dominance mask only.
- PPO-E always C1+Val-Seen; LR5 groups only if pre-registered conditions met; all training retained and reported.
- Historical experiments read-only; no Val-Unseen/Test; no automatic replacement of prior baselines.
