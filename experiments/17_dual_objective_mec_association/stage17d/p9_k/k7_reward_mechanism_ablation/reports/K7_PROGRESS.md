# P9-K7 进度

- 2026-12-14 16:00–16:15：完成 K5/K6 代码与配置审计；构建 Dev-300
  （排除 train1000、Val-Seen、K4-A dev300、K4-B train500，22 张地图，
  距离四分位 76/76/76/72）。
- 16:10：K6 补充诊断在 3 张 GPU 启动（4 Run × 6 checkpoint × 300 任务），
  每卡一个诊断进程，约 13.7 GB。
- 16:12：K7 三种奖励类与单元测试完成，全部通过；DQN/SAC Smoke 各 3 组
  通过，奖励恒等式零误差。
- 16:19：K7 正式训练启动；每卡先跑一个 DQN（诊断占用显存，暂不能双训练），
  队列在诊断结束后自动补齐 A/B/C 的 SAC。全部随机初始化。
- 16:23：K7-A/B/C-DQN 正常写入 history；K6 诊断每卡约完成 1.5–2 个
  checkpoint，预计 30–50 分钟后全部完成。
- 16:24：从 A_dqn ep100 checkpoint 在 CPU 上完成断点恢复验证：只续写
  Episode 101，Replay/更新计数/RNG 正常，奖励恒等式通过；未改动正式目录。
- 20:27：六个 K7 训练全部完成 5000 Episode（ALL_DONE，无重复/NaN/OOM）。
- 20:50–21:09：6 个 Run × ep4500/5000 × Dev-300 冻结评测完成（12 个
  checkpoint 各 300 条）。按用户指示未开展 Val-Seen。结果见
  `K7_DEV300_EVAL.md`、`K7_CLOSED_LOOP_EVALUATION.md` 与 `P9_K7_RESULTS.md`。
- 21:10：最终指标、趋势、九面板、K6-B/K7 十二面板、对比图、checkpoint
  SHA 清单全部生成；监控与定时任务停止；未启动 K8。
