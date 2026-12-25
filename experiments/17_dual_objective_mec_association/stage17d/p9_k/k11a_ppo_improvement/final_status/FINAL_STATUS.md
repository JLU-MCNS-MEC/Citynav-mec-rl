# K11-A PPO 改进实验最终状态（Training-Only）

- 生成时间：2026-12-25 17:26:00
- 累计运行时间：5.445 h (19604 s)
- **范围**：按用户 2026-12-25 指令，仅完成训练；Dev-300 C1 筛选与 Val-Seen 2498 闭环验证已跳过；不包含任何闭环性能声称。
- 验收检查：32/32 通过；all_passed=True

## 验收清单

- [x] train_A_DONE: /data/citynav_mec/runs/p9_k/k11a_ppo_improvement/runs/A/DONE
- [x] train_A_6000_episodes: history lines=6000
- [x] train_A_final_episode_6000: training_state=None summary=6000
- [x] train_A_stage6000_checkpoint: /data/citynav_mec/runs/p9_k/k11a_ppo_improvement/runs/A/stage_6000.pt bytes=1342621
- [x] train_A_no_numeric_failure: NUMERIC_FAILURE exists=False
- [x] train_B_DONE: /data/citynav_mec/runs/p9_k/k11a_ppo_improvement/runs/B/DONE
- [x] train_B_6000_episodes: history lines=6000
- [x] train_B_final_episode_6000: training_state=None summary=6000
- [x] train_B_stage6000_checkpoint: /data/citynav_mec/runs/p9_k/k11a_ppo_improvement/runs/B/stage_6000.pt bytes=1342621
- [x] train_B_no_numeric_failure: NUMERIC_FAILURE exists=False
- [x] train_C_DONE: /data/citynav_mec/runs/p9_k/k11a_ppo_improvement/runs/C/DONE
- [x] train_C_6000_episodes: history lines=6000
- [x] train_C_final_episode_6000: training_state=None summary=6000
- [x] train_C_stage6000_checkpoint: /data/citynav_mec/runs/p9_k/k11a_ppo_improvement/runs/C/stage_6000.pt bytes=1348069
- [x] train_C_no_numeric_failure: NUMERIC_FAILURE exists=False
- [x] ops_ALL_TRAINING_DONE: /data/citynav_mec/runs/p9_k/k11a_ppo_improvement/ops/ALL_TRAINING_DONE.json
- [x] closed_loop_artifacts_absent_by_instruction: present=[]
- [x] no_dev300_or_val_seen_eval_started: hits=[]
- [x] repo_required_training_data_files: missing=[]
- [x] ppo_a_manifest_stage6000: manifest rows=19 stage6000=True summary=True
- [x] ppo_b_manifest_stage6000: manifest rows=19 stage6000=True summary=True
- [x] ppo_c_manifest_stage6000: manifest rows=19 stage6000=True summary=True
- [x] plots_training_only_manifest_mode: mode=training_only n_figs=3
- [x] plots_3_training_figures_png_pdf_source: [{"stem": "fig1_four_ppo_training_curves", "png": true, "pdf": true, "source": true, "ok": true}, {"stem": "fig2_four_ppo_grouped_training_curves", "png": true, "pdf": true, "source": true, "ok": true}, {"stem": "fig6_method_specific_diagnostics", "png": true, "pdf": true, "source": true, "ok": true}]
- [x] plots_script_exists: /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_improvement/scripts/imp_plot.py
- [x] reports_required_training: missing=[]
- [x] final_report_scope_statement: final report states training-only scope and skipped closed-loop validation
- [x] unit_tests_7_passed: UNIT_TEST_OUTPUT contains 7 passed
- [x] no_val_unseen_or_swga_paths: hits=[]
- [x] no_checkpoint_binaries_in_repo_dir: hits=[]
- [x] historical_diagnostic_tracked_files_untouched: git tracked status output=
- [x] tracked_no_heavy_binaries: hits=[]

## GitHub 推送核验

```json
{
  "result_commit": "049d1761b3a054b6edc908256355c8be578baa1b",
  "result_pushed": true,
  "result_remote_verified": true,
  "time": "2026-12-25 17:25:39",
  "final_commit": "e69af11f96308aba66e8539d56f657f6c4570c4c",
  "final_remote_verified": true,
  "marker_commit": "b977979cb07b90bc8df16a4b70c09597d365ab2a",
  "marker_remote_verified": true
}
```

## 训练窗口摘要（last50 / last10）

| variant | n_episodes | last50 Reward | last50 SR | last50 L_succ(ms) | last50 SLE/SWSE | last10 Reward | last10 SR |
|---|---|---|---|---|---|---|---|
| BASE | 6000 | 0.6734557874523168 | 0.46 | 119.53105149136441 | 0.33628536170643786 | 0.6618620279764446 | 0.3 |
| A | 6000 | 0.6738283178132055 | 0.46 | 119.52764844794311 | 0.33628888385637884 | 0.6736786705017137 | 0.4 |
| B | 6000 | 0.6849689953998105 | 0.4 | 113.6427745224062 | 0.29772150292983446 | 0.7011858591265291 | 0.4 |
| C | 6000 | 0.6564408421285051 | 0.5 | 124.50591891333292 | 0.35993084122250046 | 0.6127162983155868 | 0.2 |
