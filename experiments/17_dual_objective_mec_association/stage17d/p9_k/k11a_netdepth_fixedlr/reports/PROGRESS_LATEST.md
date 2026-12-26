# 【K11-A-NetDepth-FixedLR实验进展】

北京时间：2026-12-26 13:15:02；累计运行时间：3.40 h；trigger=ops30min
当前阶段：全部训练完成

## 一、四算法训练进度

| 算法 | 状态 | Episode / 5000 | 完成% | Reward M100 | SR M100 | 成功单步时延 M100(ms) | 实际优化器LR (actor/critic/alpha) | 速度 |
|---|---|---|---|---|---|---|---|---|---|---|
| D1 DDQN | done | 5000/5000 | 100.00% | 0.6467 | 42.00% | 130.39 | 0.0001/0.0001/N/A | 1.44s/ep |
| D2 DDPG | done | 5000/5000 | 100.00% | 0.6885 | 52.00% | 116.07 | 0.0001/0.0001/N/A | 1.63s/ep |
| D3 TD3 | done | 5000/5000 | 100.00% | 0.5945 | 36.00% | 149.96 | 0.0001/0.0001/N/A | 1.68s/ep |
| D4 SAC | done | 5000/5000 | 100.00% | 0.6710 | 42.00% | 109.73 | 0.0001/0.0001/0.0001 | 2.00s/ep |

## 二、GPU 使用情况

- GPU0 NVIDIA GeForce RTX 5090：利用率 1%；显存 576/32607 MiB（free 31536）；本次：无本次训练进程；PPO梯度诊断：无；其他占用约 557 MiB
- GPU1 NVIDIA GeForce RTX 5090：利用率 0%；显存 11/32607 MiB（free 32101）；本次：无本次训练进程；PPO梯度诊断：无；其他占用约 0 MiB
- GPU2 NVIDIA GeForce RTX 5090：利用率 0%；显存 679/32607 MiB（free 31433）；本次：无本次训练进程；PPO梯度诊断：无；其他占用约 506 MiB
- 主机：可用内存 88443 MiB；loadavg [1.27978515625, 3.12109375, 5.4736328125]；/data 剩余 4598.861729792 GB；未触碰其他用户/实验。

## 三、预计完成时间与整体状态

- 整体进度：20000/20000 Episode（100.00%）；已完成任务 4/4；运行中 []；等待 []
- 四任务全部训练完成预计：**2026-12-26 13:15:00**；统计/绘图/报告/GitHub 推送（估算约 0.6 h）后全部完成预计：**2026-12-26 13:51:00**（动态估算）
- 异常记录（最近）：10 条；ops心跳：2026-12-26 13:15:00；watchdog心跳：2026-12-26 13:14:13；autopilot心跳：2026-12-26 13:14:53；GitHub 最新 stage=1b_extension5000 commit=b53de75c32f71796bcf0aeaf2daa5ec463cc0194 remote_verified=True
  - 2026-12-26 10:14:52 network_config_mismatch: D2 eff hidden=[256, 256, 256] algo=ddpg eps=4000 fixed_lr=True lr_bad=False expected=[256, 256, 256]/ddpg/5000/fixed1e-4
  - 2026-12-26 10:14:52 network_config_mismatch: D4 eff hidden=[256, 256, 256] algo=sac eps=4000 fixed_lr=True lr_bad=False expected=[256, 256, 256]/sac/5000/fixed1e-4
  - 2026-12-26 13:12:13 autopilot_restart: autopilot process dead pid=2682319

> ETA 按实际训练日志/实测速度动态更新；队列任务使用历史速度估算并已标注。
