# B128 Closed-Loop Figures Source Manifest

Generated: 2026-12-29 21:55:32

All figures: white bg, light gray grid, uniform font, large size, solid lines, 300dpi PNG+PDF+source CSV+reproducible script.

| Figure | PNG | PDF | Source CSV | Script | Notes |
|---|---|---|---|---|---|
| Figure1 | `fig1_dev300_c1_candidates_b64_vs_b128.png` | `fig1_dev300_c1_candidates_b64_vs_b128.pdf` | `fig1_c1_candidates_source.csv` | `fig1_dev300_c1_candidates_b64_vs_b128_source.py` | 1x2; cols DDQN/DQN; candidates 3500-6000; B64 deep blue vs B128 orange solid; best checkpoints circled/annotated; source CSV. |
| Figure2 | `fig2_batch_adjustment_closed_loop_effect.png` | `fig2_batch_adjustment_closed_loop_effect.pdf` | `fig2_batch_adjustment_closed_loop_source.csv` | `fig2_batch_adjustment_closed_loop_effect_source.py` | 2x2 grouped bars: Average Reward, SLE, Navigation Success Rate, Successful Mean Single-step Latency; DDQN/DQN; B64 deep blue vs B128 orange; values labeled. |
| Figure3 | `fig3_formal_six_training_convergence_m200.png` | `fig3_formal_six_training_convergence_m200.pdf` | `fig3_formal_six_training_m200_source.csv` | `fig3_formal_six_training_convergence_m200_source.py` | 1x3 panels Reward M200, SR M200, Successful Mean Single-step Latency M200; x0-6000; reward y0.5-0.8; six formal DRL colors; solid lw2.4. |
| Figure4 | `fig4_nine_strategy_closed_loop_combined.png` | `fig4_nine_strategy_closed_loop_combined.pdf` | `fig4_fig5_nine_strategy_closed_loop_source.csv` | `fig4_nine_strategy_closed_loop_combined_source.py` | 1x2 combined: left SLE blue bars + AverageReward orange line/circle + SR green line/diamond (shared 0-1); right latency purple line/circle ms; fixed strategies light gray background; no checkpoint on x; labels 4/4/2% and 2ms. |
| Figure4_left | `fig4_nine_strategy_closed_loop_{side}.png` | `fig4_nine_strategy_closed_loop_{side}.pdf` | `fig4_fig5_nine_strategy_closed_loop_source.csv` | `fig4_nine_strategy_closed_loop_{side}_source.py` | Separate high-res left subplot of Figure 4. |
| Figure4_right | `fig4_nine_strategy_closed_loop_{side}.png` | `fig4_nine_strategy_closed_loop_{side}.pdf` | `fig4_fig5_nine_strategy_closed_loop_source.csv` | `fig4_nine_strategy_closed_loop_{side}_source.py` | Separate high-res right subplot of Figure 4. |
| Figure5 | `fig5_nine_strategy_four_metrics_horizontal.png` | `fig5_nine_strategy_four_metrics_horizontal.pdf` | `fig4_fig5_nine_strategy_closed_loop_source.csv` | `fig5_nine_strategy_four_metrics_horizontal_source.py` | 2x2 horizontal bars; nine strategies order PPO,SAC,DDQN,DDPG,DQN,TD3,Min-Latency,Max-Quality-SR,RAGA-SR; labels accurate; fixed gray-blue/light bands; zero baseline. |
