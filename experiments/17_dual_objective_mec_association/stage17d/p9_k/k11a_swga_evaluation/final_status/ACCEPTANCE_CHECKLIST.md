# ACCEPTANCE_CHECKLIST — K11-A SWGA 最终验收

生成时间：2026-12-23 12:52:51

- 总检查项：14；通过：14；全部通过：YES

| 检查项 | 结果 | 说明 |
|---|---|---|
| swga_formula_correct | PASS | implemented Q*(1-0.9*D/400); unit tests distinguish wrong formulas; smoke trace independent recompute 0 mismatch |
| expert_quality_same_as_K11A | PASS | same Q_SR loader/table as K11-A/RAGA-SR; prior SHA matched |
| per_step_mec_reselect | PASS | total decision steps=192555; candidate table recomputed every step |
| val_seen_2498_complete | PASS | n=2498, audit=True |
| no_missing_or_duplicate_tasks | PASS | 11 datasets exact manifest order, unique tasks |
| no_sharding | PASS | single continuous non-sharded 2498-task job |
| reward_formula_unchanged | PASS | max reward formula err=5.551e-16, decomp diff=8.882e-16 |
| sle_consistency | PASS | |SLE-SR*(1-0.9L/400)|=5.551e-16, |SLE-R_success_contrib|=0.000e+00 |
| 7drl_plus_4fixed_11_unified | PASS | 11 strategies metrics recomputed from raw; RAGA-F1 excluded; historical reused files SHA verified vs prior manifest |
| fixed_boundary_updated | PASS | 3-fixed and 4-fixed boundaries, exact/at-least/budget, breakthrough comparison |
| bootstrap_done | PASS | reps=10000, seed=20261222, focus rows=24 |
| figures_and_sources_complete | PASS | n_figs=4, dpi=320, source_csv=9 |
| final_report_complete | PASS | chars=22122, sections=16 |
| github_push_and_remote_verified | PASS | result_commit=9bbca7d14baccd2433ea23c5c4b815334bfaf1ae remote_verified=True |
