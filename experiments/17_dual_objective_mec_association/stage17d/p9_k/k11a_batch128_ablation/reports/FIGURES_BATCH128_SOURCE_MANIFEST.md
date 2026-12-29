# Batch128 Figures Source Manifest — K11-A Batch Size=128 Ablation

Generated: 2026-12-29 13:35:12

All figures: 300dpi PNG + vector PDF + source CSV + reproducible script (plots/source), white background, light gray grid, uniform font, solid lines linewidth 2.0–2.5, no secondary smoothing/interpolation; M100/M150/M200 strict backward full windows.

| Figure | PNG | PDF | Source CSV | Script | Notes |
|---|---|---|---|---|---|
| FigureC1 | `figC1_batch64_vs_batch128_reward_m100_m200.png` | `figC1_batch64_vs_batch128_reward_m100_m200.pdf` | `figC1_batch64_vs_batch128_reward_source.csv` | `figC1_batch64_vs_batch128_reward_m100_m200_source.py` | 2x3; rows M100/M200; cols DDQN/DQN/DDPG; Batch64 deep blue solid vs Batch128 orange solid; fixed LR annotations; x0-6000 y0.5-0.8. |
| FigureC2 | `figC2_batch64_vs_batch128_reward_sr_latency_m200.png` | `figC2_batch64_vs_batch128_reward_sr_latency_m200.pdf` | `figC2_batch64_vs_batch128_reward_sr_latency_m200_source.csv` | `figC2_batch64_vs_batch128_reward_sr_latency_m200_source.py` | 3x3; rows DDQN/DQN/DDPG; cols Reward M200, SR M200, successful single-step latency M200; Batch64 deep blue vs Batch128 orange solid; shared latency range. |
| FigureC3 | `figC3_six_algo_reward_m100_m150_m200.png` | `figC3_six_algo_reward_m100_m150_m200.pdf` | `figC3_six_algo_reward_m100_m150_m200_source.csv` | `figC3_six_algo_reward_m100_m150_m200_source.py` | 1x3 Reward M100/M150/M200 six algorithms (three reused 1000x6 histories + three new B128), x0-6000 y0.5-0.8; fixed colors; solid lines. |
| FigureC3_y05_10 | `figC3_six_algo_reward_m100_m150_m200_y05_10.png` | `figC3_six_algo_reward_m100_m150_m200_y05_10.pdf` | `figC3_six_algo_reward_m100_m150_m200_y05_10_source.csv` | `figC3_six_algo_reward_m100_m150_m200_y05_10_source.py` | 1x3 Reward M100/M150/M200 six algorithms (three reused 1000x6 histories + three new B128), x0-6000 y0.5-1.0; fixed colors; solid lines. |
| FigureC4 | `figC4_core_ablation_batch64_vs_batch128.png` | `figC4_core_ablation_batch64_vs_batch128.pdf` | `figC4_core_ablation_source.csv` | `figC4_core_ablation_batch64_vs_batch128_source.py` | 2x3 core ablation; row1 current formal six (B64); row2 DDQN/DQN/DDPG replaced by B128; cols Reward M100/M150/M200; y0.5-0.8. |
| FigureC5 | `figC5_last500_training_bars_batch64_vs_batch128.png` | `figC5_last500_training_bars_batch64_vs_batch128.pdf` | `figC5_last500_training_bars_source.csv` | `figC5_last500_training_bars_batch64_vs_batch128_source.py` | 2x2 grouped bars last500 raw training Reward/SR/successful single-step latency/Training SLE; exact labels; explicitly training-stage not Val-Seen. |
| FigureC6 | `figC6_stability_and_policy_concentration.png` | `figC6_stability_and_policy_concentration.pdf` | `figC6_stability_concentration_source.csv` | `figC6_stability_and_policy_concentration_source.py` | 3x4: rows DDQN/DQN/DDPG; cols Reward fluctuation M100 std, max node share M200, action entropy M200, late reward drawdown ep>=3000; B64 vs B128 solid. |
