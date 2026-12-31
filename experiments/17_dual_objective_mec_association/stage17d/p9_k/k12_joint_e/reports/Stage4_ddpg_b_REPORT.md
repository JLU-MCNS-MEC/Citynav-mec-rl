# Stage4_ddpg_b 完成报告 — DDPG-B

- 生成时间 (BJT): 2026-12-31 20:46:07
- 运行状态: 完成（DONE: episode=6000, hist_rows=6000, updates=107079, global_step=430314）
- 范围: 仅训练记录（fresh Ep0 seed42, 任务序列/映射与历史一致: True）；未进行新增 Dev-300/C1/Val-Seen 闭环测试。

## 最终训练统计

| 指标 | last500 | last1000 | 基线 last500 | Δ last500 |
|---|---:|---:|---:|---:|
| Reward mean | 0.7600 | 0.7506 | 0.7905 | -0.0306 |
| SR | 50.20% | 52.00% | 51.80% | -1.60pp |
| Success single-step latency (ms) | 81.10 | 86.15 | 70.79 | 10.30 |
| SLE_train | 0.4104 | 0.4192 | 0.4355 | -0.0251 |
| Mean power (W) | 0.1850 | 0.1720 | 0.1822 | — |
| Mean bandwidth (MHz) | 9.82 | 9.82 | 9.81 | — |
| Joint sat95 | 0.8426 | 0.7507 | 0.8348 | — |
| MEC concentration | 0.6162 | 0.6203 | 0.6645 | — |
| TD error | 0.0220 | 0.0231 | — | — |

## 退化与诊断指标

- best500=0.7600, best500-last500=0.0000, last500-prev500=0.0187
- last1000 M200 slope/ep=2.6886155806506202e-05, M200 std=0.016291340131154377, max drawdown=0.05416523657885908, persistent_degradation_flag=False
- numerical_divergence_flag=False, all_finite_history=True, last1000 corr(SR,reward)=0.7216589799373082
- updates 总数=107079, alpha_clamp_high_rate=None, diag_rows=1070
- update 汇总: `{"loss_q": {"n": 107079, "mean": 0.0008994030608109561, "min": 3.094568455708213e-05, "max": 0.03159571439027786}, "loss_pi": {"n": 107079, "mean": -0.9166896166669224, "min": -1.0873610973358154, "max": 0.12540259957313538}, "td_error": {"n": 107079, "mean": 0.022154466109157674, "min": 0.0060309553518891335, "max": 0.08031207323074341}, "td_error_nav": {"n": 107079, "mean": 0.022154466109157674, "min": 0.0060309553518891335, "max": 0.08031207323074341}, "td_error_lat": {"n": 107079, "mean": 0.008365127121260226, "min": 0.0016771061345934868, "max": 0.10180176794528961}, "mean_q": {"n": 107079, "mean": 0.38532141190853225, "min": 0.007865912280976772, "max": 0.5470328330993652}, "mean_q_nav": {"n": 107079, "mean": 0.38532141190853225, "min": 0.007865912280976772, "max": 0.5470328330993652}, "mean_q_lat": {"n": 107079, "mean": 0.9734172378132258, "min": -0.1405140459537506, "max": 1.1453664302825928}, "alpha": null, "entropy": null, "entropy_gap": null, "grad_power_head": null, "grad_bw_head": null, "grad_mec_head": null, "diag_nav_grad_norm": {"n": 1070, "mean": 0.018405691806997315, "min": 0.00011121305243463595, "max": 0.06700166259496786}, "diag_lat_grad_norm": {"n": 1070, "mean": 0.005672112681691569, "min": 0.00013130841439517755, "max": 0.026288903378544972}, "diag_nav_lat_grad_cosine": {"n": 1070, "mean": -0.10569005132548231, "min": -0.9920009921347627, "max": 0.9967507334418928}, "diag_nav_lat_grad_conflict_element_fraction": {"n": 1070, "mean": 0.37216959570090624, "min": 0.018600458279252052, "max": 0.598710834980011}}`

## 产物与检查点

- 压缩逐episode: `training/per_episode_ddpg_b.csv.gz`；滚动窗口: `training/rolling_m100/150/200_ddpg_b.csv.gz`
- update统计: `training/update_stats_ddpg_b.json`, `training/update_sample_ddpg_b.csv.gz`；资源/能量: `training/resource_energy_stats_ddpg_b.csv`
- checkpoint manifest: `training/checkpoint_manifest_ddpg_b.csv/json`（13 条，全部存在: True）
- 图: `plots/figures/Stage4_ddpg_b_metrics.png`, `plots/figures/Stage4_ddpg_b_metrics.pdf`, `plots/source/Stage4_ddpg_b_metrics_source.csv`, `plots/source/plot_Stage4_ddpg_b.py`
- 汇总JSON: `data/Stage4_ddpg_b_summary.json`；原始server数据保留于 `/data/citynav_mec/runs/p9_k/k12_joint_e/runs/K12-Joint-E-DDPG-B`
