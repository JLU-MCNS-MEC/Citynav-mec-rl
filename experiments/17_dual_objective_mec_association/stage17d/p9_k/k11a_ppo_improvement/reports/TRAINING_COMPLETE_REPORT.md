# K11-A PPO 改进实验 6000 Episode 训练结果报告

- 生成时间：2026-12-25 17:22:24
- Baseline: K11-A PPO 历史日志（<=6000 Ep）复用；A/B/C 为本次全新 0→6000 Episode 训练，seed=42。
- 指标均从训练 history.jsonl 按 Episode 窗口重算；Reward=原始 K10-A episode reward；L_succ 为成功任务平均单步时延。

## K11-A PPO

- episodes: 6000；last episode: 6000

| window | n | reward mean | reward std | SR | L_succ(ms) | C_succ(ms) | SLE/SWSE | LCSR@120 |
|---|---|---|---|---|---|---|---|---|
| first10 | 10 | 0.52644 | 0.08828 | 10.00% | 111.085 | 1999.52 | 0.07501 | 10.00% |
| first50 | 50 | 0.54517 | 0.09055 | 48.00% | 183.598 | 8421.09 | 0.28171 | 6.00% |
| first100 | 100 | 0.54334 | 0.09108 | 48.00% | 183.844 | 8113.59 | 0.28145 | 4.00% |
| first500 | 500 | 0.54944 | 0.08966 | 47.20% | 175.093 | 7096.21 | 0.28605 | 2.40% |
| last10 | 10 | 0.66186 | 0.05599 | 30.00% | 122.857 | 5239.20 | 0.21707 | 10.00% |
| last50 | 50 | 0.67346 | 0.06683 | 46.00% | 119.531 | 4351.73 | 0.33629 | 24.00% |
| last100 | 100 | 0.68018 | 0.07916 | 56.00% | 123.007 | 4662.35 | 0.40501 | 30.00% |
| last500 | 500 | 0.67295 | 0.08326 | 52.60% | 122.500 | 5757.03 | 0.38102 | 28.20% |
| last1000 | 1000 | 0.67361 | 0.08295 | 53.00% | 122.671 | 5682.83 | 0.38372 | 27.70% |
| all | 6000 | 0.62923 | 0.09402 | 52.13% | 140.632 | 6466.43 | 0.35637 | 16.23% |

## K11-A-PPO-A

- episodes: 6000；last episode: 6000

| window | n | reward mean | reward std | SR | L_succ(ms) | C_succ(ms) | SLE/SWSE | LCSR@120 |
|---|---|---|---|---|---|---|---|---|
| first10 | 10 | 0.52644 | 0.08828 | 10.00% | 111.085 | 1999.52 | 0.07501 | 10.00% |
| first50 | 50 | 0.54491 | 0.09077 | 48.00% | 183.648 | 8425.31 | 0.28166 | 6.00% |
| first100 | 100 | 0.54524 | 0.08568 | 49.00% | 182.941 | 8286.46 | 0.28831 | 4.00% |
| first500 | 500 | 0.55175 | 0.08784 | 49.20% | 175.444 | 8017.74 | 0.29778 | 2.20% |
| last10 | 10 | 0.67368 | 0.06104 | 40.00% | 122.429 | 4884.34 | 0.28981 | 10.00% |
| last50 | 50 | 0.67383 | 0.06982 | 46.00% | 119.528 | 4747.84 | 0.33629 | 20.00% |
| last100 | 100 | 0.67454 | 0.08321 | 54.00% | 126.516 | 4699.76 | 0.38628 | 28.00% |
| last500 | 500 | 0.67555 | 0.08466 | 48.60% | 121.022 | 5698.41 | 0.35366 | 28.40% |
| last1000 | 1000 | 0.67640 | 0.08476 | 48.30% | 120.081 | 5402.96 | 0.35250 | 28.40% |
| all | 6000 | 0.64339 | 0.09283 | 48.08% | 134.680 | 5967.95 | 0.33513 | 18.65% |

诊断字段（全训练窗口统计，详见曲线源数据）：
- same_expert_min_latency_hit_rate_mean: mean=0.810811, last=0.400000
- same_expert_latency_regret_mean: mean=10.675152, last=7.887705
- instantaneous_dominance_violation_rate_mean: mean=0.188500, last=0.600000
- dominated_probability_mass_mean: mean=0.187710, last=0.166832
- valid_pair_count_mean: mean=4.976782, last=5.000000
- physical_ranking_loss_mean: mean=0.058066, last=0.038473
- weighted_physical_loss_mean: mean=0.005807, last=0.003847
- auxiliary_gradient_norm_mean: mean=0.011567, last=0.009485
- policy_gradient_norm_mean: mean=0.801154, last=0.994595
- critic_explained_variance_mean: mean=0.418250, last=0.362182
- combined_value_loss_mean: mean=0.002579, last=0.001334
- actor_loss_mean: mean=-0.004825, last=-0.001738
- critic_loss_mean: mean=0.002579, last=0.001334
- entropy_mean: mean=1.158762, last=0.783473
- approx_kl_mean: mean=0.005229, last=0.004115
- clip_fraction_mean: mean=0.067771, last=0.057617
- gradient_norm_mean: mean=0.811885, last=1.004081

## K11-A-PPO-B

- episodes: 6000；last episode: 6000

| window | n | reward mean | reward std | SR | L_succ(ms) | C_succ(ms) | SLE/SWSE | LCSR@120 |
|---|---|---|---|---|---|---|---|---|
| first10 | 10 | 0.64393 | 0.04175 | 0.00% | N/A | N/A | 0.00000 | 0.00% |
| first50 | 50 | 0.66744 | 0.06302 | 46.00% | 130.393 | 6257.81 | 0.32504 | 18.00% |
| first100 | 100 | 0.66528 | 0.06643 | 46.00% | 128.768 | 5690.49 | 0.32672 | 20.00% |
| first500 | 500 | 0.66835 | 0.06641 | 45.00% | 123.857 | 5246.52 | 0.32459 | 23.40% |
| last10 | 10 | 0.70119 | 0.06399 | 40.00% | 103.989 | 6396.30 | 0.30641 | 40.00% |
| last50 | 50 | 0.68497 | 0.06029 | 40.00% | 113.643 | 5246.01 | 0.29772 | 26.00% |
| last100 | 100 | 0.68861 | 0.06766 | 50.00% | 119.723 | 4608.12 | 0.36531 | 30.00% |
| last500 | 500 | 0.68842 | 0.07348 | 47.20% | 114.048 | 5561.62 | 0.35088 | 31.20% |
| last1000 | 1000 | 0.69280 | 0.07303 | 48.60% | 111.902 | 5154.19 | 0.36364 | 34.10% |
| all | 6000 | 0.68619 | 0.07067 | 49.72% | 116.122 | 5239.24 | 0.36727 | 31.42% |

诊断字段（全训练窗口统计，详见曲线源数据）：
- same_expert_min_latency_hit_rate_mean: mean=0.869862, last=0.800000
- same_expert_latency_regret_mean: mean=5.617050, last=6.398054
- instantaneous_dominance_violation_rate_mean: mean=0.129856, last=0.200000
- dominated_probability_mass_mean: mean=0.129547, last=0.221227
- valid_pair_count_mean: mean=4.976219, last=5.000000
- prior_policy_entropy_mean: mean=1.749756, last=2.106711
- fused_policy_entropy_mean: mean=1.282505, last=1.363485
- residual_logit_mean_mean: mean=-0.349400, last=-0.542287
- residual_logit_std_mean: mean=1.332405, last=1.717060
- residual_logit_norm_mean: mean=4.363536, last=5.695371
- centered_residual_logit_norm_mean: mean=4.205908, last=5.429822
- prior_logit_range_mean: mean=3.874517, last=2.179759
- ppo_raga_action_agreement_rate_mean: mean=0.423470, last=0.200000
- ppo_raga_expert_agreement_rate_mean: mean=0.460600, last=0.200000
- prior_correction_rate_mean: mean=0.576530, last=0.800000
- correction_latency_diff_ms_mean_mean: mean=45.502871, last=13.572645
- correction_quality_diff_mean_mean: mean=-0.005517, last=-0.001667
- kl_fused_prior_mean: mean=0.327885, last=0.629903
- kl_prior_fused_mean: mean=0.553211, last=1.013674
- critic_explained_variance_mean: mean=0.369093, last=0.479285
- combined_value_loss_mean: mean=0.002145, last=0.001561
- actor_loss_mean: mean=-0.005129, last=-0.001120
- critic_loss_mean: mean=0.002145, last=0.001561
- entropy_mean: mean=1.258655, last=0.877821
- approx_kl_mean: mean=0.004148, last=0.002079

## K11-A-PPO-C

- episodes: 6000；last episode: 6000

| window | n | reward mean | reward std | SR | L_succ(ms) | C_succ(ms) | SLE/SWSE | LCSR@120 |
|---|---|---|---|---|---|---|---|---|
| first10 | 10 | 0.52644 | 0.08828 | 10.00% | 111.085 | 1999.52 | 0.07501 | 10.00% |
| first50 | 50 | 0.54585 | 0.08986 | 48.00% | 183.197 | 8422.62 | 0.28215 | 6.00% |
| first100 | 100 | 0.54888 | 0.08657 | 51.00% | 181.183 | 8217.21 | 0.30209 | 4.00% |
| first500 | 500 | 0.54731 | 0.08621 | 46.40% | 177.567 | 7479.22 | 0.27862 | 2.20% |
| last10 | 10 | 0.61272 | 0.07859 | 20.00% | 132.777 | 2784.96 | 0.14025 | 10.00% |
| last50 | 50 | 0.65644 | 0.07916 | 50.00% | 124.506 | 4720.89 | 0.35993 | 22.00% |
| last100 | 100 | 0.65182 | 0.08890 | 55.00% | 131.538 | 4836.22 | 0.38722 | 24.00% |
| last500 | 500 | 0.64999 | 0.08546 | 49.60% | 130.937 | 5908.11 | 0.34987 | 19.80% |
| last1000 | 1000 | 0.64861 | 0.08485 | 48.10% | 131.960 | 5617.84 | 0.33819 | 18.70% |
| all | 6000 | 0.61883 | 0.08908 | 48.85% | 145.151 | 6383.25 | 0.32896 | 11.33% |

诊断字段（全训练窗口统计，详见曲线源数据）：
- same_expert_min_latency_hit_rate_mean: mean=0.747878, last=0.550000
- same_expert_latency_regret_mean: mean=15.322637, last=12.986952
- instantaneous_dominance_violation_rate_mean: mean=0.251243, last=0.450000
- dominated_probability_mass_mean: mean=0.250466, last=0.505949
- valid_pair_count_mean: mean=4.976828, last=5.000000
- success_explained_variance_mean: mean=0.103028, last=0.089583
- latency_explained_variance_mean: mean=0.595253, last=0.665150
- combined_explained_variance_mean: mean=0.414370, last=0.300711
- critic_explained_variance_mean: mean=0.414370, last=0.300711
- success_value_loss_mean: mean=0.094751, last=0.048732
- latency_value_loss_mean: mean=0.001889, last=0.000973
- combined_value_loss_mean: mean=0.048320, last=0.024853
- success_advantage_mean_mean: mean=-0.003389, last=-0.141540
- success_advantage_std_mean: mean=0.331898, last=0.247150
- latency_advantage_mean_mean: mean=0.004819, last=-0.009304
- latency_advantage_std_mean: mean=0.039700, last=0.033074
- combined_advantage_mean_mean: mean=0.003998, last=-0.022528
- combined_advantage_std_mean: mean=0.050750, last=0.039841
- success_return_mae_mean: mean=0.286136, last=0.239263
- latency_return_mae_mean: mean=0.034100, last=0.026236
- combined_return_mae_mean: mean=0.043808, last=0.035972
- reward_decomposition_error_mean: mean=0.000000, last=0.000000
- gae_identity_error_mean: mean=0.000000, last=0.000000
- V_S_mean_mean: mean=0.331383, last=0.296912
- V_L_mean_mean: mean=0.975664, last=0.998270

## M100 最终窗口核心指标

| variant | episode | reward M100 | SR M100 (%) | L_succ M100(ms) |
|---|---|---|---|---|
| Original PPO | 6000 | 0.68018 | 56.00 | 123.007 |
| K11-A-PPO-A | 6000 | 0.67454 | 54.00 | 126.516 |
| K11-A-PPO-B | 6000 | 0.68861 | 50.00 | 119.723 |
| K11-A-PPO-C | 6000 | 0.65182 | 55.00 | 131.538 |

