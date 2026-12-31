# Stage4_ddpg_a 完成报告 — DDPG-A

- 生成时间 (BJT): 2026-12-31 23:07:42
- 运行状态: 完成（DONE: episode=6000, hist_rows=6000, updates=105865, global_step=425457）
- 范围: 仅训练记录（fresh Ep0 seed42, 任务序列/映射与历史一致: True）；未进行新增 Dev-300/C1/Val-Seen 闭环测试。

## 最终训练统计

| 指标 | last500 | last1000 | 基线 last500 | Δ last500 |
|---|---:|---:|---:|---:|
| Reward mean | 0.7811 | 0.7833 | 0.7905 | -0.0094 |
| SR | 46.40% | 48.70% | 51.80% | -5.40pp |
| Success single-step latency (ms) | 72.51 | 73.35 | 70.79 | 1.72 |
| SLE_train | 0.3883 | 0.4066 | 0.4355 | -0.0472 |
| Mean power (W) | 0.1814 | 0.1751 | 0.1822 | — |
| Mean bandwidth (MHz) | 9.46 | 9.42 | 9.81 | — |
| Joint sat95 | 0.6619 | 0.6108 | 0.8348 | — |
| MEC concentration | 0.6714 | 0.6593 | 0.6645 | — |
| TD error | 0.0031 | 0.0031 | — | — |

## 退化与诊断指标

- best500=0.7907, best500-last500=0.0096, last500-prev500=-0.0043
- last1000 M200 slope/ep=-3.292235829574787e-06, M200 std=0.0045152320524386854, max drawdown=0.024418696017026176, persistent_degradation_flag=True
- numerical_divergence_flag=False, all_finite_history=True, last1000 corr(SR,reward)=0.7721215184250009
- updates 总数=105865, alpha_clamp_high_rate=None, diag_rows=0
- update 汇总: `{"loss_q": {"n": 105865, "mean": 0.00016147644589724648, "min": 1.2247228369233198e-06, "max": 0.02570430003106594}, "loss_pi": {"n": 105865, "mean": -0.9276623266085462, "min": -1.0788629055023193, "max": -0.1412665843963623}, "td_error": {"n": 105865, "mean": 0.005804821591333758, "min": 0.0011890316382050514, "max": 0.0923302099108696}, "td_error_nav": null, "td_error_lat": null, "mean_q": {"n": 105865, "mean": 0.9258965511775651, "min": 0.14117397367954254, "max": 1.073531150817871}, "mean_q_nav": null, "mean_q_lat": null, "alpha": null, "entropy": null, "entropy_gap": null, "grad_power_head": {"n": 105865, "mean": 0.001026939863077571, "min": 2.393729286585341e-08, "max": 0.03577325202092558}, "grad_bw_head": {"n": 105865, "mean": 0.0006180860700405653, "min": 6.435110609696703e-09, "max": 0.015677074841190738}, "grad_mec_head": {"n": 105865, "mean": 0.0013121999043200635, "min": 2.8866117436594075e-06, "max": 0.05704652189615204}, "diag_nav_grad_norm": null, "diag_lat_grad_norm": null, "diag_nav_lat_grad_cosine": null, "diag_nav_lat_grad_conflict_element_fraction": null}`

## 产物与检查点

- 压缩逐episode: `training/per_episode_ddpg_a.csv.gz`；滚动窗口: `training/rolling_m100/150/200_ddpg_a.csv.gz`
- update统计: `training/update_stats_ddpg_a.json`, `training/update_sample_ddpg_a.csv.gz`；资源/能量: `training/resource_energy_stats_ddpg_a.csv`
- checkpoint manifest: `training/checkpoint_manifest_ddpg_a.csv/json`（13 条，全部存在: True）
- 图: `plots/figures/Stage4_ddpg_a_metrics.png`, `plots/figures/Stage4_ddpg_a_metrics.pdf`, `plots/source/Stage4_ddpg_a_metrics_source.csv`, `plots/source/plot_Stage4_ddpg_a.py`
- 汇总JSON: `data/Stage4_ddpg_a_summary.json`；原始server数据保留于 `/data/citynav_mec/runs/p9_k/k12_joint_e/runs/K12-Joint-E-DDPG-A`
