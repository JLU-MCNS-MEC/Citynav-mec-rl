# K10-C / K10-D 训练进度与阶段报告

- 任务启动：2026-12-19 07:34:29 北京时间（tmux `citynav_k10_cd_training`，窗口 queue/monitor/watchdog/gpu/report；orchestrator pid 1677346）。
- 正式训练：K10-C/K10-D × DQN/PPO/DDPG，6 个独立 Run 从 Episode 0 随机初始化，各 5000 Episode，共 30,000 Episode；输出 `/data/citynav_mec/runs/p9_k/k10_cd/{K10-C,K10-D}/D_{dqn,ppo,ddpg}`；日志 `/data/citynav_mec/logs/p9_k10_cd`。
- 启动时 GPU 实际状态：GPU0/1/2 均被其他用户 qiuyh 各占约 11.3–11.9 GiB，本实验每卡仅安全容纳 1 个进程（≈13.7 GiB），因此动态三卡并行启动 K10-C-DQN(GPU0)、K10-C-PPO(GPU1)、K10-C-DDPG(GPU2)；K10-D-DQN/PPO/DDPG 排队，由编排器按显存/进程结束自动补位（每卡最多2个本实验进程，绝不影响他人进程）。
- 启动前已完成：K10-A/B 历史原始配置/审计核对；K10-C/D 奖励实现、16类单元测试（80 PASS，含K10-A精确回归0误差）、真实环境6 Run 1-Episode smoke（全部 PASS，缺字段0，buffer审计PASS）与 DQN/PPO 断点恢复等价性（episode2逐字段一致，max diff=0.0）；smoke临时目录已清理。
- K10-CD 奖励：K10-C `0.2*S+0.8*(1-L/400)`；K10-D `0.3*S+0.7*(1-L/400)`；λ_hist=0、D_ref=400ms、γ=1、无成功门控/失败退款/裁剪；T=0失败G=0；历史SR仅作状态特征；统一参考 R_ref_10A/10C/10D/9A/9C 离线计算。
- K10-A/B 历史报告修正已完成并单独提交：内容修正 `79e73fdf579d43ca0e2d5bfc7c709c1abd7529f4`，最终报告/清单重签 `4fac31fed0735e403cfaad7b06a230a296977b39`（10/10真实审计 PASS、总计50000/50000 Episode；详见 reports/K10_AB_REPORT_CORRECTION.md；未重训、未覆盖K10-A/B原始数据）。

## 2026-12-19 07:52 初始进展（测试通过，正式训练已启动）

- 当前状态：stage=training，updated=2026-12-19 07:54:19，总进度 1283/30000；3 Run 运行中（K10-C-DQN/P PO/DDPG 各5000目标），3 Run 排队（K10-D-*），编排器动态调度。
- 初始 ETA（启动阶段粗略，待30min按实测校准）：当前单Run约 2.8–3.2s/ep；若其他用户持续占卡，先完成3个C Run再启动3个D Run，总训练预计约 7–9 小时；若显存释放可双进程并行则约 4–5 小时；最终化约15–30分钟，动态更新。
- 监控：cd_monitor_state.json 每60s心跳；watchdog 每180s检查/自动重启编排器；gpu_history.csv 每30s只读采样；report daemon 每1800s生成本地报告；30分钟持久cron ea0a7382 负责汇报/进展推送/异常修复（若未全部完成绝不停止/删除）。


## 2026-12-19 07:59 自动化检查快照
- 已运行 24.5 分钟；总进度 1669/30000；3 Run 运行中（K10-C-DQN 575、K10-C-PPO 571、K10-C-DDPG 523），3 Run 排队（K10-D-*）；monitor 已修复配置路径并确认读取真实日志（total_episodes=1669）；orchestrator/monitor/watchdog/gpu_sampler/report 全部存活；无 OOM/NaN/Inf/异常退出；K10-C/D 单元测试 80 PASS、smoke 6/6 PASS+resume等价、静态文档已提交 cd4c0548f；K10-A/B历史报告修正已提交并推送 79e73fdf5 / 4fac31fed。
- 初始 ETA 校准：当前约 2.4–2.7s/Episode（C-DQN/PPO），C-DDPG ~2.8s/ep；若其他用户持续占卡，C 三Run约11:10–11:30完成，D三Run随后约14:40–15:10完成；若他人释放显存可双进程并行则全部约11:40前后完成；最终化+15–30分钟；动态更新。

## 2026-12-19 08:01 30分钟自动化检查快照（cron/托管）
- 已运行 26.7 分钟；总进度 1796/30000（5.99%）；K10-C 三 Run 运行中：DQN 615/5000（GPU0，12.3%，M100 R=0.5755，SR=66.0%，单步174.8ms）、PPO 610/5000（GPU1，12.2%，M100 R=0.5620，SR=58.0%，单步175.1ms）、DDPG 571/5000（GPU2，11.4%，M100 R=0.5854，SR=65.0%，单步170.2ms）；K10-D 三 Run 排队（0/5000，等待 GPU 容量：各卡 free≈7.0–7.6GB < single_need=15000MiB，本实验每卡1进程，max 2/卡）。
- 检查：orchestrator/watchdog/gpu_sampler/report daemon/monitor 全部存活；watchdog 重启 0 次、事件 0；训练日志无 Traceback/OOM/NaN/Inf；stage_500.pt 三 Run 均已落盘，milestone 500 files_ok=True；monitor 修复后正常读取真实 episodes；GPU0/1/2 利用率 80–100%（瞬时采样 80/93/24%）、显存 25.0/25.3/25.6 GB、温度 52–59°C，他人 qiuyh 进程未受影响；内存 20/94 GiB used、/data 36% used、load 20.9/18.7/15.2。
- ETA：按当前实测吞吐，K10-C-DQN 约 10:37、K10-C-PPO 约 10:39、K10-C-DDPG 约 10:48；K10-D 三 Run 待 K10-C 完成/显存释放后动态补位（若随后三卡并行约额外 2.5–3 小时，即全部训练约 13:30–14:00，若显存提前释放可双进程并行则更早）；最终化/绘图/报告/推送/远端验证约 15–30 分钟；动态更新。
- GitHub：最近成功推送 commit `316a65eebf6f734c8a350c487fc22a452f5eeafa`（07:54 修复 monitor 配置路径/初始进度/恢复日志）；K10-A/B 修正提交 `79e73fdf5`、`4fac31fed` 已在远端；本次仅追加本进度文件并单独提交推送，不触碰其他文件/用户修改；无 force push。
