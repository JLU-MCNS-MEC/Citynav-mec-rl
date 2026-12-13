# P9-K1 M100 训练曲线

每个算法一张图，三个面板：G1-C 奖励、成功率、累积协作时延（均为 100 Episode
滑动平均，从第 100 Episode 起绘制）。三个指标的纵轴范围在五张图之间完全一致：
奖励 0.80–0.95，成功率 0–1.0，累积时延 0–16000 ms。

- ![DQN](k1_dqn_m100.png)
- ![SAC](k1_sac_m100.png)
- ![PPO](k1_ppo_m100.png)
- ![TD3](k1_td3_m100.png)
- ![DDPG](k1_ddpg_m100.png)

生成脚本：`../../scripts/plot_k1_m100.py`。
