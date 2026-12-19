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

## 2026-12-19 08:08 30分钟自动化检查快照（cron/托管，含动态调度补位与终稿脚本dry-run）
- 已运行 34.3 分钟；总进度 2469/30000（8.23%）；4 Run 运行中：K10-C-DQN 797/5000（GPU0，15.9%，M100 R=0.5634，SR=57.0%，单步170.6ms）、K10-C-PPO 813/5000（GPU1，16.3%，M100 R=0.5649，SR=56.0%，单步173.1ms）、K10-C-DDPG 732/5000（GPU2，14.6%，M100 R=0.5607，SR=50.0%，单步166.7ms）、K10-D-DQN 127/5000（GPU1，2.5%，M100 R=0.5315，SR=50.0%，单步181.9ms）；K10-D-PPO/DDPG 排队（各GPU free 7.6/5.1/7.0GB < 15000MiB，本实验 own=1/2/1，max 2/卡）。
- 动态调度：08:03:03 GPU1 其他用户进程结束释放容量，编排器自动补位启动 K10-D-DQN（pid 1704058，fresh，GPU1 现 2 个本实验进程共约27.5GB，其余用户进程未触碰/未影响）；K10-C/D 三卡运行正常，milestone 500 已在 C 三个 Run 落盘，D-DQN 启动后加载正常并开始产出 Episode。
- 检查：orchestrator/watchdog/gpu_sampler/report daemon/monitor 全部存活；watchdog 重启 0 次；训练日志无 Traceback/OOM/NaN/Inf；GPU0/1/2 利用率 83–100%、显存 25.0/27.5/25.6GB、温度 52/49/60°C；内存 20/94GiB used、/data 36%、load 正常。
- 终稿脚本离线dry-run：在临时目录用合成完整 6×5000 数据跑通 analysis/plots/report draft/final 全流程（rc=0，verify all_required_present=True），修复 last1000周期、PPO buffer审计增强(逐局n_learning_transitions+日志buffer一致+final_buffer_audit)、report审计键大小写/f-string/mean helper/第5节表格变量、plots source CSV裁剪（减小仓库体积）；未触碰正式运行数据；修复与记录已提交推送 `89bcf57b0`。
- ETA：K10-C-DQN 约10:54、K10-C-PPO 约10:49、K10-C-DDPG 约11:38、K10-D-DQN 约11:06（按当前实测吞吐动态）；K10-D-PPO/DDPG 待 GPU 容量释放后自动启动（若后续三卡并行约12:30–13:30完成训练；若维持当前4路则约13:00–14:00）；最终化/绘图/报告/推送/远端验证约15–30分钟；动态更新。
- GitHub：最近成功 commit `89bcf57b09e8d7dbaee53fbcf7f4559cf53c06bb`（终稿脚本dry-run修复+恢复日志）；此前进度 `f0eb6267e`、monitor修复 `316a65eeb`、stage2 `cd4c0548f` 均在远端；K10-A/B 修正 `79e73fdf5`/`4fac31fed` 已在远端；无 force push；未提交任何其他用户/无关改动。

## 2026-12-19 08:20 30分钟自动化检查快照（1000 Episode里程碑）
- 已运行 46.4 分钟；总进度 3671/30000（12.24%）；4 Run 运行中：K10-C-DQN 1079/5000（GPU0，21.6%，M100 R=0.5603，SR=51.0%，单步171.9ms）、K10-C-PPO 1132/5000（GPU1，22.6%，M100 R=0.5614，SR=53.0%，单步164.5ms）、K10-C-DDPG 1000/5000（GPU2，20.0%，M100 R=0.5384，SR=44.0%，单步178.8ms）、K10-D-DQN 460/5000（GPU1，9.2%，M100 R=0.5164，SR=44.0%，单步178.9ms）；K10-D-PPO/DDPG 排队（free≈7.6/5.1/7.0GB < 15000MiB，own=1/2/1，max 2/卡；GPU1 的 qiuyh 进程结束释放容量后已动态补位 D-DQN）。
- 里程碑：K10-C-PPO milestone 1000 files_ok=True（08:16:09）；K10-C-DQN milestone 1000 files_ok=True（08:17:50）；K10-C-DDPG 已生成 stage_1000.pt、checkpoints/milestone_1000.pt、stage_stats_ep1000.json（08:20，等待编排器下一tick记录文件核对日志）。各Run stage_500.pt 齐全。
- 历史记录审计（当前部分日志）：K10-C-DQN 1080/PPO 1133/DDPG 1000/D-DQN 460，全部 episode 连续无重复、必需字段缺失0；奖励恒等最大误差 7.22e-16；历史SR无泄漏 bad=0；buffer_reward_matches_log 不一致=0；零服务奖励规则 bad=0；数值非有限=0。训练日志无 Traceback/OOM/NaN/Inf；连续训练日志中的 `divide by zero encountered` RuntimeWarning 仅启动时各出现1次，与历史 K10-A/B 同源（每条日志1次），非训练异常。
- 检查：orchestrator/watchdog/gpu_sampler/report daemon/monitor 全部存活；watchdog 重启 0 次、事件 0；GPU0/1/2 利用率 84%/70%/99%，显存 25.0/27.5/25.6GB，温度 52/48/59°C；内存 22/94GiB used、可用72GiB；/data 36%（4.5T可用）；load 15.94/19.68/18.08；未触碰其他用户进程/文件。
- K10-A/B 历史修正复核（只读检查）：K10_AB_REPORT_CORRECTION.md 存在；K10_FINAL_REPORT.md 10/10 Run 审计列 PASS；K10_REWARD_CORRECTNESS_AUDIT.md 总体严格 50000/50000 Episode、audit_pass=True；K10_COMPLETION_MANIFEST.json all_tasks_complete=True/audit_pass=True/total_episodes=50000/expected=50000/remote_verified=True、run_audit_pass 10/10 true；修正提交 79e73fdf5 与最终报告清单 4fac31fed 均在当前远端分支祖先链（远端 HEAD a6fa48e91 已包含），无重训/无覆盖历史数据。
- ETA：K10-C-DQN 约10:47、K10-C-PPO 约10:45、K10-C-DDPG 约11:19、K10-D-DQN 约11:07（按当前实测吞吐）；K10-D-PPO/DDPG 待显存容量释放后自动启动（若维持4路并行训练约13:00–14:00完成；若后续补位5–6路可提前）；最终化约15–30分钟；动态更新。
- GitHub：最近成功 commit `a6fa48e917d45aa66ce010f850eb043900bf1d68`（08:08进度快照）；本次仅追加本进度文件并单独提交推送；无 force push、无无关文件提交。

## 2026-12-19 08:50 30分钟自动化检查快照（1500里程碑 + D-DQN 1000里程碑）
- 已运行 76.4 分钟；总进度 6690/30000（22.30%）；4 Run 运行中：K10-C-DQN 1798/5000（GPU0，36.0%，M100 R=0.5566，SR=48.0%，单步168.8ms）、K10-C-PPO 1893/5000（GPU1，37.9%，M100 R=0.5604，SR=49.0%，单步163.3ms）、K10-C-DDPG 1748/5000（GPU2，35.0%，M100 R=0.5610，SR=50.0%，单步165.2ms）、K10-D-DQN 1251/5000（GPU1，25.0%，M100 R=0.5326，SR=51.0%，单步181.6ms）；K10-D-PPO/DDPG 继续排队等待显存（free≈7.6/5.1/7.0GB < 15000MiB，own=1/2/1，max 2/卡）。
- 里程碑（files_ok）：K10-D-DQN 500（08:22:33）；K10-C-PPO 1500（08:34:58）；K10-C-DQN 1500（08:38:40）；K10-C-DDPG 1500（08:41:22）；K10-D-DQN 1000（08:41:22，08:41:01 曾等待 stage_stats_ep1000.json，随后齐全）；各Run stage_500/1000/1500（D 至1000）及 milestone_1000、stage_stats_ep1000 等文件齐全。
- 当前部分日志审计：K10-C-DQN 1797 / PPO 1890 / DDPG 1748 / D-DQN 1251 条记录，episode 连续无重复、必需字段缺失 0；奖励恒等最大误差 7.22e-16；历史SR无泄漏 bad=0；buffer_reward_matches_log 不一致=0；零服务奖励规则 bad=0、零服务任务=0；数值非有限=0；训练日志无 Traceback/OOM/NaN/Inf。
- 检查：orchestrator/watchdog/gpu_sampler/report daemon/monitor 全部存活；watchdog 重启 0 次、事件 0；GPU0/1/2 利用率 75%/75%/100%，显存 25.0/27.5/25.6GB，温度 51/49/61°C；内存 22/94GiB used、可用72GiB；/data 36%（4.5T可用）；load 20.25/16.70/18.10；他人 qiuyh 等进程未被触碰。
- K10-A/B 历史修正复核：K10_AB_REPORT_CORRECTION.md 存在；K10_FINAL_REPORT.md 10/10 Run 审计列 PASS；K10_REWARD_CORRECTNESS_AUDIT.md 总体 50000/50000 Episode、audit_pass=True；K10_COMPLETION_MANIFEST.json all_tasks_complete=True/audit_pass=True/total_episodes=50000/expected=50000/remote_verified=True/run_audit_pass 10/10；79e73fdf5 与 4fac31fed 均为当前远端 HEAD a5d2d5627 祖先，已推送。
- ETA：K10-C-DQN 约11:12、K10-C-PPO 约11:08、K10-C-DDPG 约10:58、K10-D-DQN 约11:19（动态）；K10-D-PPO/DDPG 待显存释放自动启动；若维持4路并行全部训练约13:00–14:00，若后续补位5–6路可提前；最终化约15–30分钟。
- GitHub：最近成功 commit `a5d2d5627c21a332966773ed7cd80e968786dc5d`；本次仅追加本进度文件并单独提交推送；无 force push、无无关文件提交。

## 2026-12-19 09:20 30分钟自动化检查快照（2500里程碑）
- 已运行 106.4 分钟；总进度 9748/30000（32.49%）；4 Run 运行中：K10-C-DQN 2509/5000（GPU0，50.2%，M100 R=0.5814，SR=57.0%，单步162.7ms）、K10-C-PPO 2673/5000（GPU1，53.5%，M100 R=0.5951，SR=55.0%，单步158.6ms）、K10-C-DDPG 2514/5000（GPU2，50.3%，M100 R=0.5665，SR=49.0%，单步161.4ms）、K10-D-DQN 2052/5000（GPU1，41.0%，M100 R=0.5434，SR=51.0%，单步178.7ms）；K10-D-PPO/DDPG 继续排队等待显存（free≈7.6/5.1/7.0GB < 15000MiB，own=1/2/1，max 2/卡）。
- 里程碑（files_ok）：K10-C-PPO 2000（08:55:08）、2500（09:13:57）；K10-C-DQN 2000（09:00:10）、2500（09:20:20）；K10-C-DDPG 2000（09:00:51）、2500（09:20:20）；K10-D-DQN 1500（09:00:30）、2000（09:18:59）。对应 stage_500..2500（D-DQN 至2000）、checkpoints/milestone_1000..2500、stage_stats_ep1000..2000 等文件已落盘。
- 当前部分日志审计：K10-C-DQN 2509 / PPO 2673 / DDPG 2514 / D-DQN 2052 条记录，episode 连续无重复、必需字段缺失 0；奖励恒等最大误差 7.22e-16；历史SR无泄漏 bad=0；buffer_reward_matches_log 不一致=0；零服务任务=0、零服务奖励规则 bad=0；数值非有限=0；训练日志无 Traceback/OOM/NaN/Inf。
- 检查：orchestrator/watchdog/gpu_sampler/report daemon/monitor 全部存活；watchdog 重启 0 次、事件 0；GPU0/1/2 利用率 70%/74%/89%，显存 25.0/27.5/25.6GB，温度 51/50/62°C；内存 23/94GiB used、可用70GiB；/data 36%（4.5T可用）；load 12.46/18.56/19.95；他人 qiuyh 等进程未被触碰。
- K10-A/B 历史修正复核：K10_AB_REPORT_CORRECTION.md 存在；K10_FINAL_REPORT.md 10/10 Run 审计列 PASS；K10_REWARD_CORRECTNESS_AUDIT.md 总体 50000/50000 Episode、audit_pass=True；K10_COMPLETION_MANIFEST.json all_tasks_complete=True/audit_pass=True/total_episodes=50000/expected=50000/remote_verified=True/run_audit_pass 10/10；79e73fdf5 与 4fac31fed 均为当前远端 HEAD 4e0df646b 祖先，已推送。
- ETA：K10-C-DQN 约10:53、K10-C-PPO 约10:52、K10-C-DDPG 约10:45、K10-D-DQN 约11:13（按当前实测动态）；K10-D-PPO/DDPG 待显存容量释放后自动启动；若维持4路并行训练约13:00–14:00完成，若后续补位5–6路可提前；最终化约15–30分钟。
- GitHub：最近成功 commit `4e0df646b52b52d7c345a26d1a895550f0ba0d4d`；本次仅追加本进度文件并单独提交推送；无 force push、无无关文件提交。

## 2026-12-19 09:50 30分钟自动化检查快照（3000里程碑）
- 已运行 136.4 分钟；总进度 12896/30000（42.99%）；4 Run 运行中：K10-C-DQN 3207/5000（GPU0，64.1%，M100 R=0.5786，SR=50.0%，单步165.8ms）、K10-C-PPO 3448/5000（GPU1，69.0%，M100 R=0.6052，SR=59.0%，单步151.5ms）、K10-C-DDPG 3424/5000（GPU2，68.5%，M100 R=0.5471，SR=37.0%，单步158.8ms）、K10-D-DQN 2817/5000（GPU1，56.3%，M100 R=0.5360，SR=47.0%，单步174.2ms）；K10-D-PPO/DDPG 继续排队（free≈7.6/5.1/7.0GB < 15000MiB，own=1/2/1，max 2/卡）。
- 里程碑（files_ok）：K10-C-PPO 3000（09:33:26）；K10-D-DQN 2500（09:37:27）；K10-C-DDPG 3000（09:37:48）；K10-C-DQN 3000（09:41:49）。对应 stage_500..3000（D-DQN 至2500）、milestone_1000..3000、stage_stats_ep1000..3000 等文件落盘。
- 当前部分日志审计：K10-C-DQN 3206 / PPO 3446 / DDPG 3422 / D-DQN 2816 条记录，episode 连续无重复、必需字段缺失 0；奖励恒等最大误差 7.22e-16；历史SR无泄漏 bad=0；buffer_reward_matches_log 不一致=0；零服务任务=0、零服务奖励规则 bad=0；数值非有限=0；训练日志无 Traceback/OOM/NaN/Inf。
- 需关注：K10-C-DDPG M100 SR 由前次快照 49% 回落至 37%（last500 SR≈38%），零服务=0、early_fail≈3%，无奖励恒等错误；不改变奖励/超参/轮数，继续监控并在最终5000局统一评估，必要时如实分析。
- 检查：orchestrator/watchdog/gpu_sampler/report daemon/monitor 全部存活；watchdog 重启 0 次、事件 0；GPU0/1/2 利用率 85%/73%/91%，显存 25.0/27.5/25.6GB，温度 53/48/57°C；内存 23/94GiB used、可用70GiB；/data 36%（4.5T可用）；load 15.58/17.28/18.15；他人 qiuyh 等进程未被触碰。
- K10-A/B 历史修正复核：K10_AB_REPORT_CORRECTION.md 存在；K10_FINAL_REPORT.md 10/10 Run 审计列 PASS；K10_REWARD_CORRECTNESS_AUDIT.md 总体 50000/50000 Episode、audit_pass=True；K10_COMPLETION_MANIFEST.json all_tasks_complete=True/audit_pass=True/total_episodes=50000/expected=50000/remote_verified=True/run_audit_pass 10/10；79e73fdf5 与 4fac31fed 均在当前提交祖先链（上次远端 ls-remote 验证 HEAD 5831b2417；本轮 ls-remote 遇 GitHub 临时 TLS 错误，稍后自动重试，不影响训练）。
- ETA：K10-C-DQN 约11:16、K10-C-PPO 约10:52、K10-C-DDPG 约10:38、K10-D-DQN 约11:22（动态）；C 三 Run 预计 10:38–11:16 完成，释放容量后 D-PPO/DDPG 自动补位；若维持4路全部训练约13:00–14:00，若后续补位5–6路可提前；最终化约15–30分钟。
- GitHub：最近成功 commit `5831b2417c342c7dcbb92f03ce1f636f98750a5c`；本次仅追加本进度文件并单独提交推送（如遇临时网络失败将重试）；无 force push、无无关文件提交。

## 2026-12-19 10:20 30分钟自动化检查快照（4000里程碑）
- 已运行 166.4 分钟；总进度 16043/30000（53.48%）；4 Run 运行中：K10-C-DQN 3868/5000（GPU0，77.4%，M100 R=0.6040，SR=46.0%，单步146.9ms）、K10-C-PPO 4209/5000（GPU1，84.2%，M100 R=0.5965，SR=46.0%，单步145.3ms）、K10-C-DDPG 4387/5000（GPU2，87.7%，M100 R=0.5375，SR=49.0%，单步173.0ms）、K10-D-DQN 3579/5000（GPU1，71.6%，M100 R=0.5575，SR=43.0%，单步149.4ms）；K10-D-PPO/DDPG 继续排队（free≈7.6/5.1/7.0GB < 15000MiB，own=1/2/1，max 2/卡）。
- 里程碑（files_ok）：K10-C-PPO 3500（09:53:15）、4000（10:12:44）；K10-C-DDPG 3500（09:53:35）、4000（10:09:02）；K10-D-DQN 3000（09:57:57）、3500（10:18:06，曾短暂等待 stage_3500.pt 后齐全）；K10-C-DQN 3500（10:04:20）。stage_500..4000（D-DQN 至3500）、milestone_1000..4000、stage_stats_ep1000..4000 落盘。
- 当前部分日志审计：K10-C-DQN 3866 / PPO 4207 / DDPG 4386 / D-DQN 3578 条记录，episode 连续无重复、必需字段缺失 0；奖励恒等最大误差 1.50e-15；历史SR无泄漏 bad=0；buffer_reward_matches_log 不一致=0；零服务任务=0、零服务奖励规则 bad=0；数值非有限=0；训练日志无 Traceback/OOM/NaN/Inf。
- 需关注：C-DDPG M100 SR 49%（last500 SR≈33.2%，阶段波动较大）；C-DQN/PPO M100 SR 46%，D-DQN 43%；零服务均=0、无奖励恒等错误，不改变奖励/超参/轮数，继续监控并在完整5000局统一评估。
- 检查：orchestrator/watchdog/gpu_sampler/report daemon/monitor 全部存活；watchdog 重启 0 次、事件 0；GPU0/1/2 利用率 88%/69%/85%，显存 25.0/27.5/25.6GB，温度 53/48/57°C；内存 22/94GiB used、可用71GiB；/data 36%（4.5T可用）；load 23.45/19.95/18.41；他人 qiuyh 等进程未被触碰。
- K10-A/B 历史修正复核：K10_AB_REPORT_CORRECTION.md 存在；K10_FINAL_REPORT.md 10/10 Run 审计列 PASS；K10_REWARD_CORRECTNESS_AUDIT.md 总体 50000/50000 Episode、audit_pass=True；K10_COMPLETION_MANIFEST.json all_tasks_complete=True/audit_pass=True/total_episodes=50000/expected=50000/remote_verified=True/run_audit_pass 10/10；79e73fdf5 与 4fac31fed 在当前提交祖先链；最近确认远端成功提交 3829531cf（10:00:30）；本轮 ls-remote 临时超时，稍后重试，不影响训练。
- ETA：K10-C-DQN 约11:06、K10-C-PPO 约10:53、K10-C-DDPG 约10:40、K10-D-DQN 约11:16（动态）；C 三 Run 将陆续完成，释放容量后 D-PPO/DDPG 自动补位；若维持4路全部训练约13:00–14:00（若补位更早）；最终化约15–30分钟。
- GitHub：最近成功 commit `3829531cf19da6f26adb11dff57bb3558b74e96f`；本次仅追加本进度文件并单独提交推送（临时网络失败将记录恢复日志并重试）；无 force push、无无关文件提交。

## 2026-12-19 10:50 30分钟自动化检查快照（首个Run完成：K10-C-DDPG 5000/5000 审计PASS；D-PPO/DDPG自动补位与OOM恢复）
- 已运行 196.6 分钟；总进度 18992/30000（63.31%）；1 Run 完成、4 Run 运行中、1 Run 排队：K10-C-DQN 4577/5000（GPU0，91.5%，M100 R=0.6596，SR=66.0%，单步136.7ms）、K10-C-PPO 4953/5000（GPU1，99.1%，M100 R=0.6222，SR=49.0%，单步132.7ms）、K10-C-DDPG **done 5000/5000**（GPU2，100%，M100 R=0.5614，SR=35.0%，单步150.2ms）、K10-D-DQN 4342/5000（GPU1，86.8%，M100 R=0.5875，SR=52.0%，单步145.5ms）、K10-D-PPO 120/5000（GPU2，2.4%，M100 R=0.5353，SR=50.0%，单步181.5ms，attempt2 fresh 自动重启）、K10-D-DDPG pending（0/5000，attempts=1，等待显存）。
- 首个完成 Run 最终审计（K10-C-DDPG）：history 5000 行连续无重复、必需字段缺失0；奖励恒等最大误差 1.50e-15、步和误差 2.22e-16；历史SR无泄漏 bad=0、零服务规则 bad=0/零服务任务0、buffer不一致0；last.pt episode=5000、k10_cd=True/k10=False、config/algorithm/alpha_beta/lambda_hist(0)/d_ref(400)匹配、hist_sr窗口匹配；Replay size=50000 行审计 pass（max_abs_reward_identity_diff=0、bad_terminal_comp=0、bad_zero_service=0、finite=True）；last.pt/prev.pt/stage_5000.pt/milestone_5000.pt/stage_stats_ep5000.json/final_buffer_audit.json/training_summary.json/effective_config.json/training_state.json/DONE 全部存在；DONE时间 2026-12-19 10:44:18（orchestrator记录）；training_summary n_updates=71887。
- 里程碑（files_ok）：K10-C-DDPG 4500（10:26:10）、DONE 5000（10:44:18）；K10-C-DQN 4000（10:26:30）、4500（10:48:21）；K10-C-PPO 4500（10:32:53），截至快照 4953 将完成；K10-D-DQN 4000（10:37:15）。
- 异常与恢复：10:44:18 K10-C-DDPG 完成释放 GPU2 后，编排器先在 GPU2 启动 D-PPO（pid 1836044 attempt1），21秒后又启动 D-DDPG（pid 1836432 attempt1）；两者加载期间显存叠加导致 10:45:19 均 OOM 退出（ep=0，无数据/checkpoint损失），编排器自动检测 EXIT_WITHOUT_DONE 并于 10:45:19 将 D-PPO fresh 重启为 attempt2（pid 1837198）并运行正常（已120+ Episode），D-DDPG 回到 pending（attempts=1）等待显存容量。未触碰其他用户进程；后续仅剩1个排队Run，不再存在同卡双启动条件。详细见 K10_CD_RECOVERY_LOG.md。
- 其他检查：orchestrator/watchdog/gpu_sampler/report daemon/monitor 全部存活；watchdog 重启 0 次；GPU0/1/2 利用率 87%/71%/83%，显存 25.0/27.5/25.6GB，温度 53/51/61°C；内存 22/94GiB used、可用71GiB；/data 36%（4.5T可用）；load 13.31/18.89/19.64；K10-C-DQN/PPO/D-DQN 部分日志审计连续无重复、缺失字段0、奖励恒等误差≤7.77e-16、历史SR/零服务/buffer无异常；D-DDPG 当前无数据（attempt1 OOM 未产出）；除上述 OOM 外训练日志无 NaN/Inf/Traceback。
- K10-A/B 历史修正复核：K10_AB_REPORT_CORRECTION.md 存在；K10_FINAL_REPORT.md 10/10 Run 审计列 PASS；K10_REWARD_CORRECTNESS_AUDIT.md 总体 50000/50000 Episode、audit_pass=True；K10_COMPLETION_MANIFEST.json all_tasks_complete=True/audit_pass=True/total_episodes=50000/expected=50000/remote_verified=True/run_audit_pass 10/10；79e73fdf5 与 4fac31fed 在当前提交祖先链。
- ETA：K10-C-PPO 约10:52、K10-C-DQN 约11:06、K10-D-DQN 约11:16；K10-D-PPO 新启动约14:20（约209分，待实测校准）；K10-D-DDPG 待 C Run 完成释放容量后自动启动；最终化约15–30分钟。
- GitHub：此前 10:20 进度快照 `c3f259a13` 与恢复日志 `939503a75` 因 GitHub 临时网络失败未推送；本轮网络恢复检查成功，正在重试推送并提交本 10:50 快照；无 force push、无无关文件提交。

## 2026-12-19 11:20 30分钟自动化检查快照（4/6 Run 完成并通过最终审计；D-PPO/D-DDPG并行收尾）
- 已运行 226.6 分钟；总进度 21608/30000（72.03%）；4 Run 完成、2 Run 运行中、0 排队：K10-C-DQN **done 5000/5000**（GPU0，M100 R=0.6314，SR=48.0%，单步129.9ms）、K10-C-PPO **done 5000/5000**（GPU1，M100 R=0.6120，SR=47.0%，单步136.4ms）、K10-C-DDPG **done 5000/5000**（GPU2，M100 R=0.5614，SR=35.0%，单步150.2ms）、K10-D-DQN **done 5000/5000**（GPU1，M100 R=0.5836，SR=47.0%，单步144.8ms）、K10-D-PPO running 832/5000（GPU2，16.6%，M100 R=0.5750，SR=58.0%，单步169.8ms，attempt2 fresh）、K10-D-DDPG running 776/5000（GPU1，15.5%，M100 R=0.5522，SR=48.0%，单步169.0ms，attempt2 fresh）。
- 已完成4 Run最终审计（全部 PASS）：K10-C-DQN / K10-C-PPO / K10-C-DDPG / K10-D-DQN，每 Run 5000 行连续无重复、必需字段缺失0；奖励恒等最大误差 ≤1.50e-15、步和误差 2.22e-16；历史SR无泄漏 bad=0、零服务规则 bad=0/零服务任务0、buffer不一致0；last.pt episode=5000、k10_cd=True/k10=False、config/algorithm/alpha/beta/lambda_hist(0)/d_ref(400)匹配、hist_sr窗口匹配；DQN/DDPG Replay size=50000 行审计 pass，PPO rollout 日志转移数与最终 buffer 审计 pass（最终 ppo_buf 清空按日志+final_buffer_audit+真实smoke验证）；各Run last.pt/prev.pt/stage_5000.pt/milestone_5000.pt/stage_stats_ep5000.json/final_buffer_audit/training_summary/effective_config/training_state/DONE 齐全；DONE时间：C-DDPG 10:44:18、C-PPO 10:53:03、C-DQN 11:09:10、D-DQN 11:16:54。
- D 两 Run 状态与恢复：D-PPO attempt2（pid1837198，GPU2）自10:45:19 fresh运行，已832；D-DDPG 于 C-PPO 完成释放 GPU1 后 10:53:03 由编排器 fresh 启动 attempt2（pid1843904，GPU1），已776；二者均 stage_500.pt 已落盘、D-PPO 已过 milestone 500（11:07:10 files_ok=True），当前部分日志审计连续无重复、缺失字段0、奖励恒等误差≤8.33e-16、零服务0、buffer不一致0；日志仅保留首次OOM尝试记录及同源环境启动 RuntimeWarning，无新异常/无 NaN/Inf。GPU0 目前无本实验进程（显存11.3GB为他人qiuyh进程），GPU1仅D-DDPG，GPU2 D-PPO+其他用户。
- 检查：orchestrator/watchdog/gpu_sampler/report daemon/monitor 全部存活；watchdog 重启 0 次；GPU0/1/2 利用率 37%/23%/97%，显存 11.3/13.7/25.6GB，温度 48/43/59°C；内存 16/94GiB used、可用77GiB；/data 36%（4.5T可用）；load 14.71/13.05/16.41；他人 qiuyh 等进程未受影响。
- K10-A/B 历史修正复核通过：K10_AB_REPORT_CORRECTION.md 存在；K10_FINAL_REPORT.md 10/10 Run 审计列 PASS；K10_REWARD_CORRECTNESS_AUDIT.md 总体 50000/50000 Episode、audit_pass=True；K10_COMPLETION_MANIFEST.json all_tasks_complete=True/audit_pass=True/total_episodes=50000/expected=50000/remote_verified=True/run_audit_pass 10/10；79e73fdf5 与 4fac31fed 在当前祖先链且远端已有（远端 HEAD c3ee68bc4）。
- ETA：K10-D-PPO 约14:38（约197分）；K10-D-DDPG 约13:29（约128分）；按实测动态更新；全部训练完成后最终化（分析/绘图/报告/推送/远端验证）约15–30分钟。
- GitHub：最近成功 commit `c3ee68bc4c59796b0d2c16c0cd75bcfc62344e78`；本轮仅追加本进度文件并单独提交推送；无 force push、无无关文件提交。

## 2026-12-19 11:50 30分钟自动化检查快照（4/6 DONE；D-PPO/D-DDPG 1500里程碑；C组三算法对比图已发布）
- 已运行 256.4 分钟；总进度 23191/30000（77.30%）；4 Run 完成、2 Run 运行中、0 排队：K10-C-DQN done 5000（M100 R=0.6314，SR=48.0%，129.9ms）、K10-C-PPO done 5000（M100 R=0.6120，SR=47.0%，136.4ms）、K10-C-DDPG done 5000（M100 R=0.5614，SR=35.0%，150.2ms）、K10-D-DQN done 5000（M100 R=0.5836，SR=47.0%，144.8ms）、K10-D-PPO running 1496/5000（GPU2，29.9%，M100 R=0.5797，SR=55.0%，161.6ms，ETA14:12约142分）、K10-D-DDPG running 1695/5000（GPU1，33.9%，M100 R=0.5778，SR=51.0%，149.8ms，ETA13:46约116分）。
- 里程碑：K10-D-PPO 1000（11:28:39 files_ok=True）；K10-D-DDPG 1000（11:28:39 files_ok=True，曾等待stage_1000后齐全）、1500（11:44:47 files_ok=True）；对应 stage_500/1000/1500（D-PPO至1000）、milestone_1000、stage_stats_ep1000 等落盘。
- 当前部分日志审计：D-PPO 1495 / D-DDPG 1692 条记录，连续无重复、必需字段缺失0；奖励恒等最大误差 8.33e-16；历史SR无泄漏 bad=0；buffer不一致0；零服务任务0、零服务规则bad=0；数值非有限0；无新异常/无NaN/Inf/Traceback（D两Run日志中仅保留10:44首轮OOM尝试的traceback及同源启动RuntimeWarning）。
- 补充交付：应用户要求，已基于 K10-C 三个已完成且最终审计PASS的5000局历史生成 C组三算法对比曲线（M100奖励、M100 SR、成功单步时延；DQN蓝/PPO红/DDPG绿；PNG 300dpi+PDF+源CSV），提交推送 `3fdf24ca7b4b6e90feba812f692f643052c1a811`；文件位于 cd_plots/K10_C_THREE_ALGORITHMS_M100.{png,pdf} 与 _source.csv。
- 检查：orchestrator/watchdog/gpu_sampler/report daemon/monitor 全部存活；watchdog 重启0次；GPU0/1/2 利用率 62%/17%/82%，显存 11.3/13.7/25.6GB，温度 52/41/55°C；内存 16/94GiB used、可用77GiB；/data 36%（4.5T可用）；load 23.09/15.10/13.29；他人 qiuyh 等进程未受影响。
- K10-A/B 历史修正复核通过：K10_AB_REPORT_CORRECTION.md存在；K10_FINAL_REPORT.md 10/10 Run审计列PASS；K10_REWARD_CORRECTNESS_AUDIT.md总体50000/50000 Episode、audit_pass=True；K10_COMPLETION_MANIFEST.json all_tasks_complete=True/audit_pass=True/total_episodes=50000/expected=50000/remote_verified=True/run_audit_pass10/10；79e73fdf5与4fac31fed在当前祖先链且远端已有（远端HEAD 3fdf24ca7）。
- ETA：K10-D-PPO约14:12（约142分）；K10-D-DDPG约13:46（约116分）；全部训练完成后最终化约15–30分钟。
- GitHub：最近成功commit `3fdf24ca7b4b6e90feba812f692f643052c1a811`；本次仅追加本进度文件并单独提交推送；无force push、无无关文件提交。

## 2026-12-19 12:03 用户追加任务快照：K10-C TD3/SAC 扩展补训已启动（8 Run 托管）
- 用户指令：利用空闲GPU资源补训 K10-C 的 TD3 与 SAC。已实现 `cd_scripts/train_p9k10_cd_ext.py`（K10-C reward 0.2/0.8, lambda_hist=0, D_ref=400, gamma=1；159-d状态/同一环境/任务/seed42；TD3/SAC 从0独立训练5000 Episode；沿用K10-A/B验证过的TD3/SAC超参数）；`k10_cd_common.py` 支持 TD3/SAC Replay；checkpoint flags `k10_cd=True,k10_cd_ext=True,k10=False`，拒绝非K10-CD恢复。
- 验证：已有16类奖励单测 80 PASS；新增 TD3/SAC 各1局真实环境smoke（warmup5,batch8,GPU0）+ resume至ep2全部通过：奖励恒等误差≤1.11e-16、步和误差0、零服务0、Replay final audit pass（TD3 209行/SAC 250行）、episode 1→2 连续；smoke临时目录已清理；记录于 cd_configs/k10_c_ext_runs.json 与 cd_data/k10_cd_ext_smoke_result.json。
- 调度：主编排器队列扩展为8 Run（基础6 + K10-C-TD3 + K10-C-SAC），仅重启本实验自建orchestrator进程；新编排器在12:02:02检测到原D-PPO/D-DDPG因旧tmux队列窗口挂断退出，自动从prev.pt(ep1500)断点恢复为attempt3（历史备份 `history.jsonl.truncated_bak_20261219_120220`，截断至1500后继续，当前1527+连续无重复）；12:02:22自动启动 K10-C-TD3（GPU2，fresh，pid1902258）与 K10-C-SAC（GPU1，fresh，pid1902259）。重启用时短暂、未改写任何实验数据。
- 当前8 Run 状态（12:03:18）：完成4（C-DQN/C-PPO/C-DDPG/D-DQN 各5000，最终审计PASS）；运行4：K10-D-PPO 1527/5000（GPU0，M100 R=0.5890, SR=57.0%, 162.3ms, ETA约14:11）、K10-D-DDPG 1527/5000（GPU1，M100 R=0.5874, SR=54.0%, 155.0ms, ETA约13:55）、K10-C-TD3 10/5000（GPU2，早期M100 R=0.4916, SR=20.0%, 179.2ms，ETA约15:48）、K10-C-SAC 13/5000（GPU1，早期M100 R=0.5167, SR=30.8%, 171.3ms，ETA约15:19）；新增总量 23077/40000（57.69%；基础6 23054/30000，扩展2 23/10000）。
- 当前部分日志审计：D-PPO 1527 / D-DDPG 1527 / TD3 / SAC 均连续无重复、必需字段缺失0、奖励恒等最大误差≤8.33e-16、历史SR无泄漏bad=0、零服务0、buffer不一致0；TD3/SAC早期M100 SR较低属初始探索阶段，持续监控。
- GPU：GPU0/1/2 显存 25.0/27.5/25.6GB，利用率约86/80/90%，温度51/46/57°C；每卡本实验进程数1/2/2（均≤2）；未触碰其他用户进程。
- 计数口径更新：本次新增 = 基础6 Run/30,000 + K10-C扩展2 Run/10,000 = 8 Run/40,000；历史 K10-A/B 10 Run/50,000；累计 K10-A/B/C/D = 18 Run/90,000。原6-run核心交付保持不变，扩展结果将另行纳入最终报告与图表。
- GitHub：最近成功 commit `0732e7704`；本轮将提交扩展训练器/配置/测试记录/编排与监控更新/恢复日志/进度快照，仅提交K10相关文件。

## 2026-12-19 12:20 30分钟自动化检查快照（8 Run：基础6+K10-C扩展2）
- 已运行 286.4 分钟；总进度 25007/40000（62.52%）：基础6 23906/30000（4/6 完成：C-DQN/C-PPO/C-DDPG/D-DQN 各5000 审计PASS）；扩展2 1101/10000；运行中4：K10-D-PPO 1928/5000（GPU0，M100 R=0.5871, SR=60.0%, 165.7ms, ETA14:30）、K10-D-DDPG 1978/5000（GPU1，M100 R=0.5937, SR=57.0%, 158.1ms, ETA14:10）、K10-C-TD3 401/5000（GPU2，M100 R=0.5392, SR=48.0%, 176.6ms, ETA15:48）、K10-C-SAC 700/5000（GPU1，M100 R=0.4939, SR=33.0%, 197.9ms, ETA14:08）；4个已完成Run末100局：C-DQN 0.6314/48.0%/129.9ms，C-PPO 0.6120/47.0%/136.4ms，C-DDPG 0.5614/35.0%/150.2ms，D-DQN 0.5836/47.0%/144.8ms。
- 里程碑：K10-C-SAC 500（12:16:08 files_ok=True）；stage_500.pt已落盘；TD3 当前401接近500；D两Run当前1928/1978，stage_1000/1500 与 milestone_1000 已落盘，下一里程碑2000待到达。
- 当前日志审计：TD3 400 / SAC 698 / D-PPO 1927 / D-DDPG 1978 条记录均连续无重复、必需字段缺失0；奖励恒等最大误差≤8.33e-16；历史SR无泄漏bad=0；零服务任务0、零服务规则bad=0；buffer不一致0；数值非有限0；训练日志无新Traceback/OOM/NaN/Inf（D两Run日志保留首轮OOM尝试记录及12:02重启resume记录）。
- 检查：orchestrator pid1901325/watchdog/gpu_sampler/monitor(新)/progress daemon(新)全部存活；watchdog重启0次；GPU0/1/2 利用率 80%/69%/86%，显存25.0/27.5/25.6GB，温度51/47/59°C；每卡本实验进程1/2/2（≤2）；内存22/94GiB used；/data 36%（4.5T可用）；load 22.68/21.29/17.88；他人qiuyh等进程未受影响。
- 说明：K10-D-PPO/D-DDPG于12:02因自建orchestrator纳入扩展队列重启，原进程退出后自动从prev.pt(ep1500)断点恢复为attempt3，历史备份并截断后连续写入，当前1927/1978无重复无异常；SAC早期M100 SR=33%、TD3=48%，为零服务0、无奖励错误的初始探索阶段值，继续监控。
- K10-A/B历史修正复核通过：K10_AB_REPORT_CORRECTION.md存在；K10_FINAL_REPORT.md 10/10 Run审计列PASS；K10_REWARD_CORRECTNESS_AUDIT.md总体50000/50000 Episode、audit_pass=True；K10_COMPLETION_MANIFEST.json all_tasks_complete=True/audit_pass=True/total_episodes=50000/expected=50000/remote_verified=True/run_audit_pass10/10；79e73fdf5、4fac31fed在当前祖先链且远端已有（远端HEAD e42dc7778）。
- ETA：D-PPO约14:30、D-DDPG约14:10、TD3约15:48、SAC约14:08（动态）；全部训练完成后最终化约15–30分钟；扩展结果将纳入最终报告/图表。
- GitHub：最近成功commit `e42dc77787d3f2638f7c6d67624a17dc012def58`；本次仅追加本进度文件并单独提交推送；无force push、无无关文件提交。

## 2026-12-19 12:50 30分钟自动化检查快照（8 Run；D两Run 2500、SAC 1500、TD3 1000里程碑）
- 已运行 316.5 分钟；总进度 28129/40000（70.32%）：基础6 25364/30000（4/6完成），扩展2 2765/10000；运行中4：K10-D-PPO 2634/5000（GPU0，52.7%，M100 R=0.5972, SR=56.0%, 158.1ms, ETA14:32）、K10-D-DDPG 2730/5000（GPU1，54.6%，M100 R=0.5814, SR=55.0%, 158.2ms, ETA14:17）、K10-C-TD3 1115/5000（GPU2，22.3%，M100 R=0.5630, SR=50.0%, 165.9ms, ETA15:21）、K10-C-SAC 1650/5000（GPU1，33.0%，M100 R=0.5734, SR=31.0%, 146.3ms, ETA14:21）；4个已完成Run（C-DQN 0.6314/48.0%/129.9ms，C-PPO 0.6120/47.0%/136.4ms，C-DDPG 0.5614/35.0%/150.2ms，D-DQN 0.5836/47.0%/144.8ms，均5000/5000审计PASS）。
- 里程碑（files_ok）：D-DDPG 2000（12:21:51）、2500（12:42:00）；D-PPO 2000（12:24:12）、2500（12:44:41）；TD3 500（12:25:12）、1000（12:46:22）；SAC 500（12:16:08）、1000（12:28:54）、1500（12:46:42）。对应 stage_500..2500（D）/1000（TD3）/1500（SAC）、milestone 与 stage_stats 落盘。
- 当前日志审计：TD3 1112 / SAC 1646 / D-PPO 2631 / D-DDPG 2726 条记录均连续无重复、必需字段缺失0；奖励恒等最大误差≤8.33e-16；历史SR无泄漏bad=0；零服务任务0、零服务规则bad=0；buffer不一致0；数值非有限0；训练日志无新Traceback/OOM/NaN/Inf。
- 备注：SAC M100 SR=31.0%、last500 SR≈42.2%（阶段回升中），TD3 M100 SR=50.0%/last500≈49.6%；零服务=0、无奖励错误，仍属阶段波动，继续监控。D两Run自12:02断点恢复后持续正常，当前2631/2726连续无重复。
- 检查：orchestrator pid1901325/watchdog/gpu_sampler/monitor/progress daemon全部存活；watchdog重启0次；GPU0/1/2利用率89%/72%/91%，显存25.0/27.5/25.6GB，温度54/48/58°C；每卡本实验进程1/2/2（≤2）；内存21/94GiB used、可用72GiB；/data 36%（4.5T可用）；load 17.11/20.53/19.96；他人qiuyh等进程未受影响。
- K10-A/B历史修正复核通过：K10_AB_REPORT_CORRECTION.md存在；K10_FINAL_REPORT.md 10/10 Run审计列PASS；K10_REWARD_CORRECTNESS_AUDIT.md总体50000/50000 Episode、audit_pass=True；K10_COMPLETION_MANIFEST.json all_tasks_complete=True/audit_pass=True/total_episodes=50000/expected=50000/remote_verified=True/run_audit_pass10/10；79e73fdf5/4fac31fed在当前祖先链且远端已有（HEAD 5757eac15）。
- ETA：D-PPO约14:32、D-DDPG约14:17、TD3约15:21、SAC约14:21（动态）；全部训练完成后最终化约15–30分钟；扩展结果将纳入最终报告/图表。
- GitHub：最近成功commit `5757eac15a3dfdf20809cf31ce5f4b4bb3b6eca6`；本次仅追加本进度文件并单独提交推送；无force push、无无关文件提交。

## 2026-12-19 13:20 30分钟自动化检查快照（8 Run；D两Run 3000、SAC 2500、TD3 1500里程碑）
- 已运行 346.4 分钟；总进度 31242/40000（78.11%）：基础6 26786/30000（4/6完成），扩展2 4456/10000；运行中4：K10-D-PPO 3312/5000（GPU0，66.2%，M100 R=0.5840, SR=51.0%, 154.6ms, ETA14:38）、K10-D-DDPG 3474/5000（GPU1，69.5%，M100 R=0.5788, SR=52.0%, 156.5ms, ETA14:24）、K10-C-TD3 1813/5000（GPU2，36.3%，M100 R=0.5674, SR=45.0%, 162.5ms, ETA15:30）、K10-C-SAC 2643/5000（GPU1，52.9%，M100 R=0.6334, SR=35.0%, 111.9ms, ETA14:34）；4个已完成Run（C-DQN 0.6314/48.0%/129.9ms，C-PPO 0.6120/47.0%/136.4ms，C-DDPG 0.5614/35.0%/150.2ms，D-DQN 0.5836/47.0%/144.8ms，均5000审计PASS）。
- 里程碑（files_ok）：D-DDPG 3000（13:01:30）；D-PPO 3000（13:07:53）；SAC 2000（13:01:50曾等待stage_stats后齐全）、2500（13:16:37）；TD3 1500（13:07:53）。对应 stage_500..3000（D）/2500（SAC）/1500（TD3）、milestone、stage_stats落盘。
- 当前日志审计：TD3 1812 / SAC 2640 / D-PPO 3311 / D-DDPG 3474 条记录均连续无重复、必需字段缺失0；奖励恒等最大误差≤8.88e-16；历史SR无泄漏bad=0；零服务任务0、零服务规则bad=0；buffer不一致0；数值非有限0；训练日志无新Traceback/OOM/NaN/Inf。
- 备注：SAC M100奖励0.6334、M100 SR=35.0%（last500 SR≈38.6%，阶段值仍偏低）；TD3 M100 R=0.5674、SR=45.0%；零服务=0、无奖励错误；继续监控并在最终完整5000局统一评估。D两Run自12:02断点恢复后持续正常（当前3311/3474连续无重复）。
- 检查：orchestrator pid1901325/watchdog/gpu_sampler/monitor/progress daemon全部存活；watchdog重启0次；GPU0/1/2利用率88%/71%/89%，显存25.0/27.5/25.6GB，温度52/48/58°C；每卡本实验进程1/2/2（≤2）；内存20/94GiB used、可用73GiB；/data 36%（4.5T可用）；load 15.42/17.84/18.29；他人qiuyh等进程未受影响。
- K10-A/B历史修正复核通过：K10_AB_REPORT_CORRECTION.md存在；K10_FINAL_REPORT.md 10/10 Run审计列PASS；K10_REWARD_CORRECTNESS_AUDIT.md总体50000/50000 Episode、audit_pass=True；K10_COMPLETION_MANIFEST.json all_tasks_complete=True/audit_pass=True/total_episodes=50000/expected=50000/remote_verified=True/run_audit_pass10/10；79e73fdf5/4fac31fed在当前祖先链且远端已有（HEAD 860a107cd）。
- ETA：D-PPO约14:38、D-DDPG约14:24、TD3约15:30、SAC约14:34（动态）；全部训练完成后最终化约15–30分钟；扩展结果将纳入最终报告/图表。
- GitHub：最近成功commit `860a107cd558dc0784b50906e42d5def5a5ca2e4`；本次仅追加本进度文件并单独提交推送；无force push、无无关文件提交。

## 2026-12-19 13:50 30分钟自动化检查快照（8 Run；D-DDPG 4000、SAC 3500、TD3 2500、D-PPO 3500里程碑）
- 已运行 376.5 分钟；总进度 34402/40000（86.00%）：基础6 28182/30000（4/6完成），扩展2 6220/10000；运行中4：K10-D-PPO 3983/5000（GPU0，79.7%，M100 R=0.6172, SR=66.0%, 160.4ms, ETA14:25）、K10-D-DDPG 4199/5000（GPU1，84.0%，M100 R=0.5604, SR=43.0%, 156.0ms, ETA14:29）、K10-C-TD3 2553/5000（GPU2，51.1%，M100 R=0.5612, SR=40.0%, 163.7ms, ETA15:32）、K10-C-SAC 3667/5000（GPU1，73.3%，M100 R=0.6534, SR=46.0%, 120.0ms, ETA14:29）；4个已完成Run（C-DQN 0.6314/48.0%/129.9ms，C-PPO 0.6120/47.0%/136.4ms，C-DDPG 0.5614/35.0%/150.2ms，D-DQN 0.5836/47.0%/144.8ms，均审计PASS）。
- 里程碑（files_ok）：D-DDPG 3500（13:22:20）、4000（13:41:49）；TD3 2000（13:28:23）、2500（13:48:32）；D-PPO 3500（13:30:03）；SAC 3000（13:31:24）、3500（13:46:11）。对应 stage/milestone/stage_stats 落盘。
- 当前日志审计：TD3 2548 / SAC 3663 / D-PPO 3983 / D-DDPG 4195 条记录均连续无重复、必需字段缺失0；奖励恒等最大误差≤8.88e-16；历史SR无泄漏bad=0；零服务任务0、零服务规则bad=0；buffer不一致0；数值非有限0；无新异常/OOM/NaN/Inf/Traceback（D日志保留首轮OOM及12:02 resume记录）。
- 检查：orchestrator/watchdog/gpu_sampler/monitor/progress daemon全部存活；watchdog重启0次；GPU0/1/2利用率95%/78%/95%，显存25.0/27.5/25.6GB，温度54/50/58°C；每卡本实验进程1/2/2（≤2）；内存20/94GiB used、可用73GiB；/data 36%（4.5T可用）；load 13.31/15.51/16.79；他人qiuyh等进程未受影响。
- K10-A/B历史修正复核通过（文件/manifest/审计50000/50000均一致，仍由主流程跟踪）；GitHub最近成功commit `862fefe19`；本次仅追加本进度文件并单独提交推送。
- ETA：D-PPO约14:25、D-DDPG约14:29、TD3约15:32、SAC约14:29（动态）；全部训练完成后最终化约15–30分钟。

## 2026-12-19 14:20 30分钟自动化检查快照（8 Run；D-DDPG 近完成，SAC/D-PPO 4500+，TD3 3000）
- 已运行 406.4 分钟；总进度 37591/40000（93.98%）：基础6 29559/30000（4/6完成），扩展2 8032/10000；运行中4：K10-D-PPO 4675/5000（GPU0，93.5%，M100 R=0.5991, SR=57.0%, 155.5ms, ETA14:35）、K10-D-DDPG 4884/5000（GPU1，97.7%，M100 R=0.5811, SR=51.0%, 146.4ms, ETA14:25）、K10-C-TD3 3341/5000（GPU2，66.8%，M100 R=0.5696, SR=44.0%, 158.2ms, ETA15:32）、K10-C-SAC 4691/5000（GPU1，93.8%，M100 R=0.6474, SR=37.0%, 110.6ms, ETA14:29）；4个已完成Run（C-DQN 0.6314/48%/129.9ms，C-PPO 0.6120/47%/136.4ms，C-DDPG 0.5614/35%/150.2ms，D-DQN 0.5836/47%/144.8ms，均审计PASS）。
- 里程碑（files_ok）：D-PPO 4000（13:51:53）、4500（14:14:04）；SAC 4000（14:00:38）、4500（14:15:45）；D-DDPG 4500（14:05:00）；TD3 3000（14:07:41）。stage/milestone/stage_stats落盘。
- 当前日志审计：TD3 3340 / SAC 4688 / D-PPO 4674 / D-DDPG 4882 条记录均连续无重复、必需字段缺失0；奖励恒等最大误差≤8.88e-16；历史SR无泄漏bad=0；零服务任务0、零服务规则bad=0；buffer不一致0；数值非有限0；无新异常/OOM/NaN/Inf/Traceback。
- 检查：orchestrator/watchdog/gpu_sampler/monitor/progress daemon全部存活；watchdog重启0次；GPU0/1/2利用率89%/77%/87%，显存25.0/27.5/25.6GB，温度53/49/59°C；每卡本实验进程1/2/2（≤2）；内存21/94GiB used、可用72GiB；/data 36%（4.5T可用）；load 11.16/16.81/18.49；他人qiuyh等进程未受影响。
- GitHub：网络恢复，待推送13:50本地提交 `c5c856270`、恢复日志更新及本14:20快照；K10-A/B历史修正未受影响且已推送。
- ETA：D-DDPG约14:25、SAC约14:29、D-PPO约14:35、TD3约15:32（动态）；全部训练完成后最终化约15–30分钟，扩展结果纳入最终报告/图表。

## 2026-12-19 14:50 30分钟自动化检查快照（7/8 DONE；仅K10-C-TD3运行中）
- 已运行 436.6 分钟；总进度 39194/40000（97.98%）；7 Run 已完成并通过最终审计：C-DQN 0.6314/48.0%/129.9ms、C-PPO 0.6120/47.0%/136.4ms、C-DDPG 0.5614/35.0%/150.2ms、D-DQN 0.5836/47.0%/144.8ms、D-PPO 最终末100局0.5742/49.0%/148.8ms、D-DDPG 0.5954/52.0%/139.2ms、C-SAC 0.6445/32.0%/106.4ms（各5000/5000，审计PASS）；仅 K10-C-TD3 运行中 4194/5000（GPU2，M100 R=0.5830, SR=39.0%, 142.4ms, ETA15:17约27分）。
- 里程碑：D-DDPG DONE 14:26:10；SAC DONE 14:29:51；D-PPO DONE 14:35:14；TD3 3500（14:27:50）、4000（14:44:39）。D-PPO/DDPG/SAC 已完成最终审计 PASS（5000行连续无重复、恒等误差≤1.50e-15、Replay/PPO/checkpoint/hist_sr/零服务/buffer全通过）；TD3 当前连续无重复、maxid≤8.88e-16、零服务0、无错误。
- 系统：orchestrator/watchdog/gpu_sampler/monitor/progress daemon均存活；watchdog重启0次；GPU0/1/2利用率约39%/0%/87%（GPU0仅其他人qiuyh+gnome；GPU1空闲；GPU2 TD3+qiuyh），显存11.3/0/25.6GB，温度52/30/59°C；无OOM/NaN/Inf/新异常。
- GitHub：最近成功commit `abff62a5b`；本次仅追加本进度文件并单独提交推送。
- ETA：TD3约15:17完成；随后自动最终化（分析/绘图/报告/推送/远端验证）约15–30分钟；已同步更新分析/绘图/报告脚本以纳入K10-C TD3/SAC扩展（总数：基础6/30,000+扩展2/10,000=新增8/40,000；历史10/50,000；累计18/90,000）。
