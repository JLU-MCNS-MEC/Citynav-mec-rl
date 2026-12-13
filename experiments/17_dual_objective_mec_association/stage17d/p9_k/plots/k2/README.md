# P9-K2 M100 训练曲线

每个算法一张图，三个面板：G1-C 奖励、成功率、累积协作时延（均为 100 Episode
滑动平均，从第 100 Episode 起绘制）。纵轴与 K1、与六面板汇总图完全一致：
奖励 0.75–0.95，成功率 0–1.0，累积时延 0–18000 ms。

- ![DQN](k2_dqn_m100.png)
- ![SAC](k2_sac_m100.png)
- ![PPO](k2_ppo_m100.png)
- ![TD3](k2_td3_m100.png)
- ![DDPG](k2_ddpg_m100.png)

生成脚本：`../../scripts/plot_k2_m100.py`（共享常量见
`../../scripts/plot_k_common.py`）。K1 vs K2 汇总见
`../compare/k1_k2_m100_compare.png`。
