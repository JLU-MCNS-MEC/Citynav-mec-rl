# Figures 1–7 source manifest (K11-A-TD3-SAC-Hyperparam)

Generated: 2026-12-28 19:10:42

All figures are 300 dpi PNG + vector PDF with source CSV and the generating Python script (`*_source.py`) in this folder.
All plotted curves use solid lines with distinct colours; reward windows are strict complete rolling means of raw episode reward with no secondary smoothing.
Historical Figure 7 curves are drawn only up to their true recorded history endpoint (4000/5000/6000) and are never extrapolated.

| Figure | PNG | PDF | Source CSV | Script |
|---|---|---|---|---|
| Figure1 | `fig1_td3_training_comparison.png` | `fig1_td3_training_comparison.pdf` | `fig1_td3_training_comparison_source.csv` | `fig1_td3_training_comparison_source.py` |
| Figure2 | `fig2_td3_reward_m100_m150_m200.png` | `fig2_td3_reward_m100_m150_m200.pdf` | `fig2_td3_reward_m100_m150_m200_source.csv` | `fig2_td3_reward_m100_m150_m200_source.py` |
| Figure3 | `fig3_td3_policy_collapse_diagnostics.png` | `fig3_td3_policy_collapse_diagnostics.pdf` | `fig3_td3_segment_stats_source.csv`, `fig3_td3_offline_probe_source.csv`, `fig3_td3_rolling_source.csv` | `fig3_td3_policy_collapse_diagnostics_source.py` |
| Figure4 | `fig4_sac_training_comparison.png` | `fig4_sac_training_comparison.pdf` | `fig4_sac_training_comparison_source.csv` | `fig4_sac_training_comparison_source.py` |
| Figure5 | `fig5_sac_reward_m100_m200.png` | `fig5_sac_reward_m100_m200.pdf` | `fig5_sac_reward_m100_m200_source.csv` | `fig5_sac_reward_m100_m200_source.py` |
| Figure6 | `fig6_sac_temperature_diagnostics.png` | `fig6_sac_temperature_diagnostics.pdf` | `fig6_sac_temperature_diagnostics_source.csv` | `fig6_sac_temperature_diagnostics_source.py` |
| Figure6b | `fig6b_sac_log_alpha.png` | `fig6b_sac_log_alpha.pdf` | `fig6_sac_temperature_diagnostics_source.csv` | `fig6b_sac_log_alpha_source.py` |
| Figure7 | `fig7_ddpg_td3_historical_hyperparam.png` | `fig7_ddpg_td3_historical_hyperparam.pdf` | `fig7_ddpg_td3_historical_hyperparam_source.csv` | `fig7_ddpg_td3_historical_hyperparam_source.py` |
