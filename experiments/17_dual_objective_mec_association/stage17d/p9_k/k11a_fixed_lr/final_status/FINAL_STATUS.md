# K11-A-FixedLR 最终状态

- 生成时间：2026-12-25 19:14:41
- 累计运行时间：3.706 h (13343 s)
- 范围：仅训练与训练分析；未执行 Dev-300/C1/Val-Seen/Val-Unseen/Test 闭环验证。
- 验收检查：38/38 通过；all_passed=True

## 验收清单

- [x] ddpg_DONE: /data/citynav_mec/runs/p9_k/k11a_fixed_lr/runs/ddpg/DONE
- [x] ddpg_5000_contiguous_unique: rows=5000 unique=5000 first=[1] last=[5000]
- [x] ddpg_final_checkpoint_stage5000: /data/citynav_mec/runs/p9_k/k11a_fixed_lr/runs/ddpg/stage_5000.pt bytes=98212637
- [x] ddpg_no_failure_flags: flags=[]
- [x] ddpg_required_log_fields_all_rows: missing_counts={}
- [x] td3_DONE: /data/citynav_mec/runs/p9_k/k11a_fixed_lr/runs/td3/DONE
- [x] td3_5000_contiguous_unique: rows=5000 unique=5000 first=[1] last=[5000]
- [x] td3_final_checkpoint_stage5000: /data/citynav_mec/runs/p9_k/k11a_fixed_lr/runs/td3/stage_5000.pt bytes=99944387
- [x] td3_no_failure_flags: flags=[]
- [x] td3_required_log_fields_all_rows: missing_counts={}
- [x] sac_DONE: /data/citynav_mec/runs/p9_k/k11a_fixed_lr/runs/sac/DONE
- [x] sac_5000_contiguous_unique: rows=5000 unique=5000 first=[1] last=[5000]
- [x] sac_final_checkpoint_stage5000: /data/citynav_mec/runs/p9_k/k11a_fixed_lr/runs/sac/stage_5000.pt bytes=99529679
- [x] sac_no_failure_flags: flags=[]
- [x] sac_required_log_fields_all_rows: missing_counts={}
- [x] ops_ALL_TRAINING_DONE: /data/citynav_mec/runs/p9_k/k11a_fixed_lr/ops/ALL_TRAINING_DONE.json
- [x] lr_consistency_csv_3_rows: rows=3
- [x] lr_fixed_ddpg_1e-4_all_5000: {"algorithm": "ddpg", "expected_actor_lr": "0.0001", "actual_actor_min": "0.0001", "actual_actor_max": "0.0001", "actual_actor_mean": "0.0001", "expected_critic_lr": "0.0001", "actual_critic_min": "0.0001", "actual_critic_max": "0.0001", "actual_critic_mean": "0.0001", "expected_alpha_lr": "", "actual_alpha_min": "", "actual_alpha_max": "", "actual_alpha_mean": "", "abnormal_episode_count": "0", "
- [x] lr_fixed_td3_1e-4_all_5000: {"algorithm": "td3", "expected_actor_lr": "0.0001", "actual_actor_min": "0.0001", "actual_actor_max": "0.0001", "actual_actor_mean": "0.0001", "expected_critic_lr": "0.0001", "actual_critic_min": "0.0001", "actual_critic_max": "0.0001", "actual_critic_mean": "0.0001", "expected_alpha_lr": "", "actual_alpha_min": "", "actual_alpha_max": "", "actual_alpha_mean": "", "abnormal_episode_count": "0", "a
- [x] lr_fixed_sac_1e-4_all_5000: {"algorithm": "sac", "expected_actor_lr": "0.0001", "actual_actor_min": "0.0001", "actual_actor_max": "0.0001", "actual_actor_mean": "0.0001", "expected_critic_lr": "0.0001", "actual_critic_min": "0.0001", "actual_critic_max": "0.0001", "actual_critic_mean": "0.0001", "expected_alpha_lr": "0.0003", "actual_alpha_min": "0.0003", "actual_alpha_max": "0.0003", "actual_alpha_mean": "0.0003", "abnormal
- [x] required_analysis_data_files: missing=[]
- [x] ddpg_repo_snapshot_files: /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_fixed_lr/ddpg
- [x] ddpg_snapshot_stage5000_sha: manifest rows=16
- [x] td3_repo_snapshot_files: /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_fixed_lr/td3
- [x] td3_snapshot_stage5000_sha: manifest rows=16
- [x] sac_repo_snapshot_files: /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_fixed_lr/sac
- [x] sac_snapshot_stage5000_sha: manifest rows=16
- [x] plots_4_figures_manifest: n=4
- [x] plots_4_png_320dpi_pdf_source: {"dpi": 320, "details": [{"stem": "fig1_original_vs_fixedlr_2x3_training_curves", "png": true, "pdf": true, "source": true, "ok": true}, {"stem": "fig2_per_algorithm_original_vs_fixedlr_3x3", "png": true, "pdf": true, "source": true, "ok": true}, {"stem": "fig3_reward_convergence_zoom", "png": true, "pdf": true, "source": true, "ok": true}, {"stem": "fig4_mec_action_heatmap", "png": true, "pdf": true, "source": true, "ok": true}]}
- [x] plots_reproducible_script: /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_fixed_lr/scripts/fixedlr_plot.py
- [x] required_reports_and_manifest: missing=[]
- [x] unit_smoke_16_of_16: unit smoke report
- [x] actual_smoke_passed: actual smoke report
- [x] no_closed_loop_or_test_artifacts: hits=[]
- [x] no_closed_loop_jobs_started: hits=[]
- [x] no_heavy_binaries_in_repo_dir: hits=[]
- [x] previous_ppo_runs_present_untouched_by_fixedlr: {"A": {"DONE": true, "history_lines": 6000}, "B": {"DONE": true, "history_lines": 6000}, "C": {"DONE": true, "history_lines": 6000}}
- [x] fixedlr_logs_no_ppo_interference: no PPO markers in FixedLR recovery log

## GitHub 推送核验

```json
{
  "result_commit": "158108527efb522af43f232fcb1c8b27a6795030",
  "result_pushed": true,
  "result_remote_verified": true,
  "time": "2026-12-25 19:14:11",
  "final_commit": "fd1eade622573865287f671c9affe6b93b3f155f",
  "final_remote_verified": true,
  "marker_commit": "4a5384d42300d9a793f2d695c4582ab7f3603059",
  "marker_remote_verified": true,
  "cleanup_commit": "c6816b94d23f0331cc68387fabcec3f878189ee5",
  "cleanup_remote_verified": true
}
```
