# ACCEPTANCE_CHECKLIST — 最终验收清单

生成时间：2026-12-23 00:52:59

- 总检查项：15；通过：15；全部通过：YES

| 检查项 | 通过 | 说明 |
|---|---|---|
| 7_drl_names_and_history_dqn_audited | PASS | inventory pass 154/154; mapping file exists |
| k10a_k11a_7_c1_selected_all_le_6000 | PASS | n=14; max_ep=6000 |
| all_154_candidates_ep_le_6000_audit_pass | PASS | n=154 |
| all_18_datasets_2498_rows_exact_alignment | PASS | n_datasets=18 |
| 14_drl_full_val_seen_valid | PASS | n=14 |
| four_fixed_policies_complete_2498 | PASS | 3 historical reused + 1 new RAGA-F1; shared across both groups |
| reward_consistency_swse_identity | PASS | max_swse_diff=7.216e-16, max_contrib_diff=8.882e-16 |
| all_metrics_analysis_csv_present | PASS |  |
| bootstrap_10000_fixed_seed_map_cluster | PASS | reps=10000, seed=20261222, maps=24 |
| 7_figures_png300dpi_pdf_sources_scripts | PASS | n_figs=7, dpi=320, source_csv=9 |
| chinese_report_ge_18_sections_and_12_answers | PASS | chars=52750, sections=19 |
| per_strategy_raw_journal_jsonl_and_csv | PASS | missing=[] |
| no_multi_region_sharding | PASS | all 18 datasets exact manifest order 0..2497, unique tasks, no shard merge |
| no_active_own_eval_workers_at_finalize | PASS | active=[] |
| historical_data_untouched_readonly | PASS | read-only audits; 90 historical Dev300 reused |

