# Stage3_ddqn_branch 完成报告 — DDQN-Branch

- 生成时间 (BJT): 2026-12-31 18:44:21
- 运行状态: 完成（DONE: episode=4000, hist_rows=4000, updates=68701, global_step=276806）
- 范围: 仅训练记录（fresh Ep0 seed42, 任务序列/映射与历史一致: True）；未进行新增 Dev-300/C1/Val-Seen 闭环测试。

## 最终训练统计

| 指标 | last500 | last1000 | 基线 last500 | Δ last500 |
|---|---:|---:|---:|---:|
| Reward mean | 0.6883 | 0.6728 | 0.5514 | 0.1368 |
| SR | 53.40% | 51.40% | 52.40% | 1.00pp |
| Success single-step latency (ms) | 112.64 | 119.24 | 174.46 | -61.82 |
| SLE_train | 0.3987 | 0.3761 | 0.3183 | 0.0804 |
| Mean power (W) | 0.1356 | 0.1343 | 0.1268 | — |
| Mean bandwidth (MHz) | 7.43 | 7.22 | 5.77 | — |
| Joint sat95 | 0.1029 | 0.0887 | 0.0390 | — |
| MEC concentration | 0.4912 | 0.4669 | 0.4886 | — |
| TD error | 0.0102 | 0.0102 | 0.5276 | — |

## 退化与诊断指标

- best500=0.6883, best500-last500=0.0000, last500-prev500=0.0309
- last1000 M200 slope/ep=5.275420700344516e-05, M200 std=0.018050698981586028, max drawdown=0.020062207371235208, persistent_degradation_flag=False
- numerical_divergence_flag=False, all_finite_history=True, last1000 corr(SR,reward)=0.6560536778307473
- updates 总数=68701, alpha_clamp_high_rate=None, diag_rows=0
- update 汇总: `{"loss_q": {"n": 68701, "mean": 0.0005861611305967676, "min": 3.9804559492040426e-05, "max": 0.05847078561782837}, "loss_pi": null, "td_error": {"n": 68701, "mean": 0.017908381718784967, "min": 0.006715382914990187, "max": 0.2914696931838989}, "td_error_nav": null, "td_error_lat": null, "mean_q": {"n": 68701, "mean": 1.0050208870848523, "min": 0.008846323005855083, "max": 1.1531211137771606}, "mean_q_nav": null, "mean_q_lat": null, "alpha": null, "entropy": null, "entropy_gap": null, "grad_power_head": null, "grad_bw_head": null, "grad_mec_head": null, "diag_nav_grad_norm": null, "diag_lat_grad_norm": null, "diag_nav_lat_grad_cosine": null, "diag_nav_lat_grad_conflict_element_fraction": null}`

## 产物与检查点

- 压缩逐episode: `training/per_episode_ddqn_branch.csv.gz`；滚动窗口: `training/rolling_m100/150/200_ddqn_branch.csv.gz`
- update统计: `training/update_stats_ddqn_branch.json`, `training/update_sample_ddqn_branch.csv.gz`；资源/能量: `training/resource_energy_stats_ddqn_branch.csv`
- checkpoint manifest: `training/checkpoint_manifest_ddqn_branch.csv/json`（9 条，全部存在: True）
- 图: `plots/figures/Stage3_ddqn_branch_metrics.png`, `plots/figures/Stage3_ddqn_branch_metrics.pdf`, `plots/source/Stage3_ddqn_branch_metrics_source.csv`, `plots/source/plot_Stage3_ddqn_branch.py`
- 汇总JSON: `data/Stage3_ddqn_branch_summary.json`；原始server数据保留于 `/data/citynav_mec/runs/p9_k/k12_joint_e/runs/K12-Joint-E-DDQN-Branch`
