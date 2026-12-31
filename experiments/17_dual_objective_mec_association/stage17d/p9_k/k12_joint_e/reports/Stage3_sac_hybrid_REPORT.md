# Stage3_sac_hybrid 完成报告 — SAC-Hybrid

- 生成时间 (BJT): 2026-12-31 15:44:25
- 运行状态: 完成（DONE: episode=4000, hist_rows=4000, updates=64040, global_step=258157）
- 范围: 仅训练记录（fresh Ep0 seed42, 任务序列/映射与历史一致: True）；未进行新增 Dev-300/C1/Val-Seen 闭环测试。

## 最终训练统计

| 指标 | last500 | last1000 | 基线 last500 | Δ last500 |
|---|---:|---:|---:|---:|
| Reward mean | 0.7567 | 0.7577 | 0.6493 | 0.1074 |
| SR | 48.60% | 50.00% | 55.00% | -6.40pp |
| Success single-step latency (ms) | 81.52 | 80.92 | 134.93 | -53.42 |
| SLE_train | 0.3969 | 0.4090 | 0.3830 | 0.0138 |
| Mean power (W) | 0.1395 | 0.1394 | 0.1370 | — |
| Mean bandwidth (MHz) | 8.20 | 8.24 | 6.95 | — |
| Joint sat95 | 0.0436 | 0.0431 | 0.0472 | — |
| MEC concentration | 0.4930 | 0.4959 | 0.5478 | — |
| TD error | 0.0039 | 0.0039 | — | — |

## 退化与诊断指标

- best500=0.7642, best500-last500=0.0075, last500-prev500=-0.0020
- last1000 M200 slope/ep=-3.501432805925996e-07, M200 std=0.003409558799931741, max drawdown=0.05328696796068155, persistent_degradation_flag=False
- numerical_divergence_flag=False, all_finite_history=True, last1000 corr(SR,reward)=0.7764546398923087
- updates 总数=64040, alpha_clamp_high_rate=0.3198469706433479, diag_rows=0
- update 汇总: `{"loss_q": {"n": 64040, "mean": 0.0006569669405841485, "min": 1.023847744363593e-05, "max": 0.035270124673843384}, "loss_pi": {"n": 64040, "mean": -0.8220985906631415, "min": -0.9400933384895325, "max": -0.0636528730392456}, "td_error": {"n": 64040, "mean": 0.010216793017821104, "min": 0.002291989978402853, "max": 0.07146022468805313}, "td_error_nav": null, "td_error_lat": null, "mean_q": {"n": 64040, "mean": 0.8167641419130869, "min": 0.06263359636068344, "max": 0.937229335308075}, "mean_q_nav": null, "mean_q_lat": null, "alpha": {"n": 64040, "mean": 0.0007067606590242964, "min": 0.0002967980981338769, "max": 0.0009999999310821295}, "entropy": {"n": 64040, "mean": 1.2587515138713834, "min": -5.866123676300049, "max": 3.66207218170166}, "entropy_gap": {"n": 64040, "mean": -0.5841166885733807, "min": -7.709328651428223, "max": 1.8180440664291382}, "grad_power_head": null, "grad_bw_head": null, "grad_mec_head": null, "diag_nav_grad_norm": null, "diag_lat_grad_norm": null, "diag_nav_lat_grad_cosine": null, "diag_nav_lat_grad_conflict_element_fraction": null}`

## 产物与检查点

- 压缩逐episode: `training/per_episode_sac_hybrid.csv.gz`；滚动窗口: `training/rolling_m100/150/200_sac_hybrid.csv.gz`
- update统计: `training/update_stats_sac_hybrid.json`, `training/update_sample_sac_hybrid.csv.gz`；资源/能量: `training/resource_energy_stats_sac_hybrid.csv`
- checkpoint manifest: `training/checkpoint_manifest_sac_hybrid.csv/json`（9 条，全部存在: True）
- 图: `plots/figures/Stage3_sac_hybrid_metrics.png`, `plots/figures/Stage3_sac_hybrid_metrics.pdf`, `plots/source/Stage3_sac_hybrid_metrics_source.csv`, `plots/source/plot_Stage3_sac_hybrid.py`
- 汇总JSON: `data/Stage3_sac_hybrid_summary.json`；原始server数据保留于 `/data/citynav_mec/runs/p9_k/k12_joint_e/runs/K12-Joint-E-SAC-Hybrid`
