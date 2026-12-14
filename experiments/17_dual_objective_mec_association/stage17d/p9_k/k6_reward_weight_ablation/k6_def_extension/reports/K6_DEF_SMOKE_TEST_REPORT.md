# K6 拓展 Smoke Test 报告

日期：2026-12-14。六个新 Run 各 2 Episode（`/tmp/k6ext_smoke`，独立目录，
不继承到正式训练）：

- K6-D/E/F-DQN：state_dim=159，a/b=0.30/0.70、0.40/0.60、0.50/0.50；
  奖励恒等式 `reward=r_lat_sum+terminal_reward` 全部零误差；DQN 更新
  loss_q 有限。
- K6-B-TD3/DDPG/PPO：a/b=0.10/0.90，159 维；恒等式全部零误差；
  TD3/DDPG 离线更新正常，PPO 以 `--ppo-rollout 64` 触发
  `ppo_update_p9`，loss_v/approx_kl 有限。
- 权重单元测试：`k6_def_extension/tests/test_k6_def_rewards.py` 全部通过
  （公式、SR 截断 [0.2,1.0]、Beta 先验权重 20、窗口更新、逐步求和、终止）。
- 评测器 CPU Smoke：固定策略 weighted05 与 K6-B-DQN ep5000 各完成 1 条
  Dev-300 任务，159 维/预测器 SHA 正确写入 journal。

正式训练于 22:07–22:10 启动，六进程两卡并行（2/GPU），显存约 23.9 GB/卡。
