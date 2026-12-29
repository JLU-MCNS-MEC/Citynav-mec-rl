# Figures source manifest — K11-A Task-Scale 1500x4 + C1 6000

Generated: 2026-12-29 19:29:51

All figures 300dpi PNG+PDF + source CSV + reproducible script in plots/source. Solid fixed-color lines, white background, light gray grid; reward curves x0–6000, y0.5–0.8; M100/M150/M200 strict backward windows; no secondary smoothing; no interpolation.

| Figure | PNG | PDF | Source CSV | Script | Notes |
|---|---|---|---|---|---|
| Figure1 | `fig1_1000x6_reward_m100_m150_m200.png` | `fig1_1000x6_reward_m100_m150_m200.pdf` | `fig1_1000x6_reward_m100_m150_m200_source.csv` | `fig1_1000x6_reward_m100_m150_m200_source.py` | 1x3 M100/M150/M200 raw strict rolling; x0-6000; y0.5-0.8; six fixed colors; solid lines. |
| Figure2 | `fig2_1500x4_reward_m100_m150_m200.png` | `fig2_1500x4_reward_m100_m150_m200.pdf` | `fig2_1500x4_reward_m100_m150_m200_source.csv` | `fig2_1500x4_reward_m100_m150_m200_source.py` | 1x3 M100/M150/M200 raw strict rolling; x0-6000; y0.5-0.8; six fixed colors; solid lines. |
| Figure3 | `fig3_reward_1000x6_vs_1500x4.png` | `fig3_reward_1000x6_vs_1500x4.pdf` | `fig3_reward_1000x6_vs_1500x4_source.csv` | `fig3_reward_1000x6_vs_1500x4_source.py` | 2x3 core ablation: rows 1000x6/1500x4; cols M100/M150/M200 reward; x0-6000 y0.5-0.8. |
| Figure4 | `fig4_dual_objective_m100.png` | `fig4_dual_objective_m100.pdf` | `fig4_dual_objective_m100_source.csv` | `fig4_dual_objective_m100_source.py` | 2x3 rows 1000x6/1500x4; cols Reward M100, SR M100, successful single-step latency M100; x0-6000. |
| Figure5 | `fig5_dual_objective_m200.png` | `fig5_dual_objective_m200.pdf` | `fig5_dual_objective_m200_source.csv` | `fig5_dual_objective_m200_source.py` | 2x3 rows 1000x6/1500x4; cols Reward M200, SR M200, successful single-step latency M200; x0-6000. |
| Figure6 | `fig6_per_algorithm_m200.png` | `fig6_per_algorithm_m200.pdf` | `fig6_per_algorithm_m200_source.csv` | `fig6_per_algorithm_m200_source.py` | 2x3 per-algorithm: 1000x6 deep-blue solid vs 1500x4 orange solid; Reward M200 only. |
| Figure7 | `fig7_last500_training_bars.png` | `fig7_last500_training_bars.pdf` | `fig7_last500_training_bars_source.csv` | `fig7_last500_training_bars_source.py` | 2x2 grouped bars last500 raw training metrics; exact labels; explicitly training-stage not Val-Seen. |
| Figure8 | `fig8_val_seen_9strategies.png` | `fig8_val_seen_9strategies.pdf` | `fig8_val_seen_9strategies_source.csv` | `fig8_val_seen_9strategies_source.py` | 2x2 horizontal bars; order PPO,SAC,DDQN,DDPG,DQN,TD3,Min-Latency,Max-Quality-SR,RAGA-SR; value labels 4/4/2/2; zero baseline; fixed strategies gray-blue/light band; route-A only. |
| Figure9 | `fig9_dev300_c1_candidates.png` | `fig9_dev300_c1_candidates.pdf` | `fig9_dev300_c1_candidates_source.csv` | `fig9_dev300_c1_candidates_source.py` | 2x3 per algorithm six Dev-300 candidate AvgRewards; selected checkpoint circled/annotated. |
| Figure10 | `fig10_td3_concentration.png` | `fig10_td3_concentration.pdf` | `fig10_td3_concentration_source.csv` | `fig10_td3_concentration_source.py` | 2x3: Reward M200, SR M200, maxshare roll100, entropy roll100 + two 500-ep MEC node share heatmaps (TD3 1000x6 vs 1500x4). |
