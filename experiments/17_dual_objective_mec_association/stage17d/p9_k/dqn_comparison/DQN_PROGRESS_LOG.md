

<!-- report 20261221_150703 startup -->
# 【K10-A-DQN / K11-A-DQN 实验进展】

当前北京时间：2026-12-21 15:07:03（Asia/Shanghai）
启动时间：2026-12-21 15:07:02
累计运行时间：00:00:00

## 一、各任务训练进展
- **K10-A-DQN / Standard DQN**：0/6000（0.00%），状态 queued，GPU 0；最近100轮平均奖励 N/A；最近100轮SR N/A；最近100轮成功任务平均单步时延 N/A；当前速度 N/A ep/min；最近学习率 N/A，epsilon N/A；预计完成 N/A
- **K10-A-DQN / Dueling DQN**：0/6000（0.00%），状态 queued，GPU 1；最近100轮平均奖励 N/A；最近100轮SR N/A；最近100轮成功任务平均单步时延 N/A；当前速度 N/A ep/min；最近学习率 N/A，epsilon N/A；预计完成 N/A
- **K11-A-DQN / Standard DQN**：0/6000（0.00%），状态 queued，GPU 0；最近100轮平均奖励 N/A；最近100轮SR N/A；最近100轮成功任务平均单步时延 N/A；当前速度 N/A ep/min；最近学习率 N/A，epsilon N/A；预计完成 N/A
- **K11-A-DQN / Dueling DQN**：0/6000（0.00%），状态 queued，GPU 1；最近100轮平均奖励 N/A；最近100轮SR N/A；最近100轮成功任务平均单步时延 N/A；当前速度 N/A ep/min；最近学习率 N/A，epsilon N/A；预计完成 N/A
- 历史 DDQN 结果复用：K10-A-DQN / DDQN 与 K11-A-DQN / DDQN 直接复用历史 Episode 1–6000 真实训练数据（已验证连续完整；不重新训练）。

## 二、GPU使用情况
- GPU0 NVIDIA GeForce RTX 5090：本实验任务：无；利用率 0%；显存 12/32607 MiB；温度 28°C；其他用户进程：无；本实验使用卡
- GPU1 NVIDIA GeForce RTX 5090：本实验任务：无；利用率 0%；显存 11/32607 MiB；温度 29°C；其他用户进程：无；本实验使用卡
- GPU2 NVIDIA GeForce RTX 5090：本实验任务：无；利用率 0%；显存 642/32607 MiB；温度 29°C；其他用户进程：pid 3514599 /usr/libexec/gnome-remote-desktop-daemon (506 MiB)；本实验不使用该卡

## 三、总体进度
- 已完成新增Episode：0/24000（0.00%）
- 已完成训练任务：0/4
- 正在运行任务：无
- 等待任务：['K10-A-DQN_standard', 'K10-A-DQN_dueling', 'K11-A-DQN_standard', 'K11-A-DQN_dueling']
- 异常情况：无
- 自动恢复记录：无

## 四、预计完成时间
- K10-A-DQN_standard：N/A
- K10-A-DQN_dueling：N/A
- K11-A-DQN_standard：N/A
- K11-A-DQN_dueling：N/A
- 全部训练预计完成：N/A（剩余 24000 Episode；当前活动吞吐 0.00 ep/min）
- 绘图分析预计完成：N/A
- 全部结果推送GitHub预计完成：N/A

## 五、GitHub同步情况
- 最新Commit SHA：80bb40e1a7f70d53c2098565360b496a6b1a6570
- 最近推送时间：N/A
- 待完成阶段：[]

说明：本报告由服务器持久化 ops 守护进程每30分钟自动生成并写入独立进度日志；聊天窗口定时汇报由 cron 触发，仅在会话空闲时发送。


<!-- report 20261221_150847 FORCE_REPORT -->
# 【K10-A-DQN / K11-A-DQN 实验进展】

当前北京时间：2026-12-21 15:08:47（Asia/Shanghai）
启动时间：2026-12-21 15:07:02
累计运行时间：00:01:44

## 一、各任务训练进展
- **K10-A-DQN / Standard DQN**：30/6000（0.50%），状态 running，GPU 0；最近100轮平均奖励 0.5372；最近100轮SR 33.33%；最近100轮成功任务平均单步时延 171.97 ms；当前速度 17.30 ep/min；最近学习率 9.94924e-05，epsilon 0.993111；预计完成 2026-12-21 20:53:57
- **K10-A-DQN / Dueling DQN**：30/6000（0.50%），状态 running，GPU 1；最近100轮平均奖励 0.5372；最近100轮SR 33.33%；最近100轮成功任务平均单步时延 171.97 ms；当前速度 17.30 ep/min；最近学习率 9.94924e-05，epsilon 0.993111；预计完成 2026-12-21 20:53:58
- **K11-A-DQN / Standard DQN**：30/6000（0.50%），状态 running，GPU 0；最近100轮平均奖励 0.5372；最近100轮SR 33.33%；最近100轮成功任务平均单步时延 171.97 ms；当前速度 17.30 ep/min；最近学习率 9.94924e-05，epsilon 0.993111；预计完成 2026-12-21 20:53:58
- **K11-A-DQN / Dueling DQN**：30/6000（0.50%），状态 running，GPU 1；最近100轮平均奖励 0.5372；最近100轮SR 33.33%；最近100轮成功任务平均单步时延 171.97 ms；当前速度 17.29 ep/min；最近学习率 9.94924e-05，epsilon 0.993111；预计完成 2026-12-21 20:53:58
- 历史 DDQN 结果复用：K10-A-DQN / DDQN 与 K11-A-DQN / DDQN 直接复用历史 Episode 1–6000 真实训练数据（已验证连续完整；不重新训练）。

## 二、GPU使用情况
- GPU0 NVIDIA GeForce RTX 5090：本实验任务：K10-A-DQN_standard (pid 32267, ep 30), K11-A-DQN_standard (pid 32269, ep 30)；利用率 72%；显存 21962/32607 MiB；温度 43°C；其他用户进程：无；本实验使用卡
- GPU1 NVIDIA GeForce RTX 5090：本实验任务：K10-A-DQN_dueling (pid 32268, ep 30), K11-A-DQN_dueling (pid 32270, ep 30)；利用率 64%；显存 21961/32607 MiB；温度 45°C；其他用户进程：无；本实验使用卡
- GPU2 NVIDIA GeForce RTX 5090：本实验任务：无；利用率 0%；显存 642/32607 MiB；温度 29°C；其他用户进程：pid 3514599 /usr/libexec/gnome-remote-desktop-daemon (506 MiB)；本实验不使用该卡

## 三、总体进度
- 已完成新增Episode：120/24000（0.50%）
- 已完成训练任务：0/4
- 正在运行任务：['K10-A-DQN_standard', 'K10-A-DQN_dueling', 'K11-A-DQN_standard', 'K11-A-DQN_dueling']
- 等待任务：无
- 异常情况：无
- 自动恢复记录：无

## 四、预计完成时间
- K10-A-DQN_standard：2026-12-21 20:53:57
- K10-A-DQN_dueling：2026-12-21 20:53:58
- K11-A-DQN_standard：2026-12-21 20:53:58
- K11-A-DQN_dueling：2026-12-21 20:53:58
- 全部训练预计完成：2026-12-21 20:53:58（剩余 23880 Episode；当前活动吞吐 69.18 ep/min）
- 绘图分析预计完成：2026-12-21 21:33:58
- 全部结果推送GitHub预计完成：2026-12-21 21:33:58

## 五、GitHub同步情况
- 最新Commit SHA：80bb40e1a7f70d53c2098565360b496a6b1a6570
- 最近推送时间：N/A
- 待完成阶段：[]

说明：本报告由服务器持久化 ops 守护进程每30分钟自动生成并写入独立进度日志；聊天窗口定时汇报由 cron 触发，仅在会话空闲时发送。


<!-- report 20261221_151119 FORCE_REPORT -->
# 【K10-A-DQN / K11-A-DQN 实验进展】

当前北京时间：2026-12-21 15:11:19（Asia/Shanghai）
启动时间：2026-12-21 15:07:02
累计运行时间：00:04:16

## 一、各任务训练进展
- **K10-A-DQN / Standard DQN**：101/6000（1.68%），状态 running，GPU 0；最近100轮平均奖励 0.5459；最近100轮SR 51.00%；最近100轮成功任务平均单步时延 182.61 ms；当前速度 23.62 ep/min；最近学习率 9.82496e-05，epsilon 0.976244；预计完成 2026-12-21 19:21:03
- **K10-A-DQN / Dueling DQN**：102/6000（1.70%），状态 running，GPU 1；最近100轮平均奖励 0.5430；最近100轮SR 50.00%；最近100轮成功任务平均单步时延 183.96 ms；当前速度 23.85 ep/min；最近学习率 9.82321e-05，epsilon 0.976007；预计完成 2026-12-21 19:18:34
- **K11-A-DQN / Standard DQN**：102/6000（1.70%），状态 running，GPU 0；最近100轮平均奖励 0.5430；最近100轮SR 50.00%；最近100轮成功任务平均单步时延 183.98 ms；当前速度 23.85 ep/min；最近学习率 9.82321e-05，epsilon 0.976007；预计完成 2026-12-21 19:18:35
- **K11-A-DQN / Dueling DQN**：101/6000（1.68%），状态 running，GPU 1；最近100轮平均奖励 0.5437；最近100轮SR 50.00%；最近100轮成功任务平均单步时延 183.98 ms；当前速度 23.62 ep/min；最近学习率 9.82496e-05，epsilon 0.976244；预计完成 2026-12-21 19:21:04
- 历史 DDQN 结果复用：K10-A-DQN / DDQN 与 K11-A-DQN / DDQN 直接复用历史 Episode 1–6000 真实训练数据（已验证连续完整；不重新训练）。

## 二、GPU使用情况
- GPU0 NVIDIA GeForce RTX 5090：本实验任务：K10-A-DQN_standard (pid 32267, ep 101), K11-A-DQN_standard (pid 32269, ep 102)；利用率 66%；显存 21964/32607 MiB；温度 44°C；其他用户进程：无；本实验使用卡
- GPU1 NVIDIA GeForce RTX 5090：本实验任务：K10-A-DQN_dueling (pid 32268, ep 102), K11-A-DQN_dueling (pid 32270, ep 101)；利用率 72%；显存 21965/32607 MiB；温度 46°C；其他用户进程：无；本实验使用卡
- GPU2 NVIDIA GeForce RTX 5090：本实验任务：无；利用率 0%；显存 642/32607 MiB；温度 29°C；其他用户进程：pid 3514599 /usr/libexec/gnome-remote-desktop-daemon (506 MiB)；本实验不使用该卡

## 三、总体进度
- 已完成新增Episode：406/24000（1.69%）
- 已完成训练任务：0/4
- 正在运行任务：['K10-A-DQN_standard', 'K10-A-DQN_dueling', 'K11-A-DQN_standard', 'K11-A-DQN_dueling']
- 等待任务：无
- 异常情况：无
- 自动恢复记录：无

## 四、预计完成时间
- K10-A-DQN_standard：2026-12-21 19:21:03
- K10-A-DQN_dueling：2026-12-21 19:18:34
- K11-A-DQN_standard：2026-12-21 19:18:35
- K11-A-DQN_dueling：2026-12-21 19:21:04
- 全部训练预计完成：2026-12-21 19:21:04（剩余 23594 Episode；当前活动吞吐 94.95 ep/min）
- 绘图分析预计完成：2026-12-21 20:01:04
- 全部结果推送GitHub预计完成：2026-12-21 20:01:04

## 五、GitHub同步情况
- 最新Commit SHA：0be24cc333c16e0557864c747ea1efd5dffb4631
- 最近推送时间：2026-12-21 15:11:03
- 待完成阶段：[]

说明：本报告由服务器持久化 ops 守护进程每30分钟自动生成并写入独立进度日志；聊天窗口定时汇报由 cron 触发，仅在会话空闲时发送。


<!-- report 20261221_153747 FORCE_REPORT -->
# 【K10-A-DQN / K11-A-DQN 实验进展】

当前北京时间：2026-12-21 15:37:47（Asia/Shanghai）
启动时间：2026-12-21 15:07:02
累计运行时间：00:30:44

## 一、各任务训练进展
- **K10-A-DQN / Standard DQN**：864/6000（14.40%），状态 running，GPU 0；最近100轮平均奖励 0.5526；最近100轮SR 50.00%；最近100轮成功任务平均单步时延 172.16 ms；当前速度 33.04 ep/min；最近学习率 8.48937e-05，epsilon 0.794986；预计完成 2026-12-21 18:13:15
- **K10-A-DQN / Dueling DQN**：836/6000（13.93%），状态 running，GPU 1；最近100轮平均奖励 0.5599；最近100轮SR 52.00%；最近100轮成功任务平均单步时延 167.32 ms；当前速度 32.47 ep/min；最近学习率 8.53838e-05，epsilon 0.801638；预计完成 2026-12-21 18:16:50
- **K11-A-DQN / Standard DQN**：853/6000（14.22%），状态 running，GPU 0；最近100轮平均奖励 0.5472；最近100轮SR 47.00%；最近100轮成功任务平均单步时延 175.32 ms；当前速度 32.86 ep/min；最近学习率 8.50863e-05，epsilon 0.797599；预计完成 2026-12-21 18:14:25
- **K11-A-DQN / Dueling DQN**：835/6000（13.92%），状态 running，GPU 1；最近100轮平均奖励 0.5643；最近100轮SR 53.00%；最近100轮成功任务平均单步时延 169.42 ms；当前速度 33.44 ep/min；最近学习率 8.54014e-05，epsilon 0.801875；预计完成 2026-12-21 18:12:13
- 历史 DDQN 结果复用：K10-A-DQN / DDQN 与 K11-A-DQN / DDQN 直接复用历史 Episode 1–6000 真实训练数据（已验证连续完整；不重新训练）。

## 二、GPU使用情况
- GPU0 NVIDIA GeForce RTX 5090：本实验任务：K10-A-DQN_standard (pid 32267, ep 864), K11-A-DQN_standard (pid 32269, ep 853)；利用率 78%；显存 21964/32607 MiB；温度 43°C；其他用户进程：无；本实验使用卡
- GPU1 NVIDIA GeForce RTX 5090：本实验任务：K10-A-DQN_dueling (pid 32268, ep 836), K11-A-DQN_dueling (pid 32270, ep 835)；利用率 75%；显存 21965/32607 MiB；温度 45°C；其他用户进程：无；本实验使用卡
- GPU2 NVIDIA GeForce RTX 5090：本实验任务：无；利用率 0%；显存 642/32607 MiB；温度 29°C；其他用户进程：pid 3514599 /usr/libexec/gnome-remote-desktop-daemon (506 MiB)；本实验不使用该卡

## 三、总体进度
- 已完成新增Episode：3388/24000（14.12%）
- 已完成训练任务：0/4
- 正在运行任务：['K10-A-DQN_standard', 'K10-A-DQN_dueling', 'K11-A-DQN_standard', 'K11-A-DQN_dueling']
- 等待任务：无
- 异常情况：无
- 自动恢复记录：无

## 四、预计完成时间
- K10-A-DQN_standard：2026-12-21 18:13:15
- K10-A-DQN_dueling：2026-12-21 18:16:50
- K11-A-DQN_standard：2026-12-21 18:14:25
- K11-A-DQN_dueling：2026-12-21 18:12:13
- 全部训练预计完成：2026-12-21 18:16:50（剩余 20612 Episode；当前活动吞吐 131.81 ep/min）
- 绘图分析预计完成：2026-12-21 18:56:50
- 全部结果推送GitHub预计完成：2026-12-21 18:56:50

## 五、GitHub同步情况
- 最新Commit SHA：0be24cc333c16e0557864c747ea1efd5dffb4631
- 最近推送时间：2026-12-21 15:33:07
- 待完成阶段：[]

说明：本报告由服务器持久化 ops 守护进程每30分钟自动生成并写入独立进度日志；聊天窗口定时汇报由 cron 触发，仅在会话空闲时发送。


<!-- report 20261221_160746 FORCE_REPORT -->
# 【K10-A-DQN / K11-A-DQN 实验进展】

当前北京时间：2026-12-21 16:07:46（Asia/Shanghai）
启动时间：2026-12-21 15:07:02
累计运行时间：01:00:43

## 一、各任务训练进展
- **K10-A-DQN / Standard DQN**：1722/6000（28.70%），状态 running，GPU 0；最近100轮平均奖励 0.5649；最近100轮SR 55.00%；最近100轮成功任务平均单步时延 166.37 ms；当前速度 42.61 ep/min；最近学习率 6.9875e-05，epsilon 0.59116；预计完成 2026-12-21 17:48:09
- **K10-A-DQN / Dueling DQN**：1674/6000（27.90%），状态 running，GPU 1；最近100轮平均奖励 0.5554；最近100轮SR 47.00%；最近100轮成功任务平均单步时延 168.68 ms；当前速度 31.93 ep/min；最近学习率 7.07152e-05，epsilon 0.602563；预计完成 2026-12-21 18:23:16
- **K11-A-DQN / Standard DQN**：1701/6000（28.35%），状态 running，GPU 0；最近100轮平均奖励 0.5714；最近100轮SR 49.00%；最近100轮成功任务平均单步时延 155.71 ms；当前速度 46.15 ep/min；最近学习率 7.02426e-05，epsilon 0.596149；预计完成 2026-12-21 17:40:55
- **K11-A-DQN / Dueling DQN**：1646/6000（27.43%），状态 running，GPU 1；最近100轮平均奖励 0.5529；最近100轮SR 52.00%；最近100轮成功任务平均单步时延 175.06 ms；当前速度 35.79 ep/min；最近学习率 7.12053e-05，epsilon 0.609215；预计完成 2026-12-21 18:09:26
- 历史 DDQN 结果复用：K10-A-DQN / DDQN 与 K11-A-DQN / DDQN 直接复用历史 Episode 1–6000 真实训练数据（已验证连续完整；不重新训练）。

## 二、GPU使用情况
- GPU0 NVIDIA GeForce RTX 5090：本实验任务：K10-A-DQN_standard (pid 32267, ep 1722), K11-A-DQN_standard (pid 32269, ep 1701)；利用率 71%；显存 21964/32607 MiB；温度 44°C；其他用户进程：无；本实验使用卡
- GPU1 NVIDIA GeForce RTX 5090：本实验任务：K10-A-DQN_dueling (pid 32268, ep 1674), K11-A-DQN_dueling (pid 32270, ep 1646)；利用率 69%；显存 21965/32607 MiB；温度 46°C；其他用户进程：无；本实验使用卡
- GPU2 NVIDIA GeForce RTX 5090：本实验任务：无；利用率 37%；显存 14963/32607 MiB；温度 46°C；其他用户进程：pid 3514599 /usr/libexec/gnome-remote-desktop-daemon (506 MiB), pid 65420 /home/qiuyh/miniconda3/envs/openflyv2-eval/bin/python (9318 MiB), pid 66195 /data/openflyv2/runs/R1.1.7/20261218-r117v2-main/venues/phase1_airsh_candidate/upstream/envs/airsim/env_airsim_sh/LinuxNoEditor/shanghai/Binaries/Linux/shanghai (5933 MiB)；本实验不使用该卡

## 三、总体进度
- 已完成新增Episode：6743/24000（28.10%）
- 已完成训练任务：0/4
- 正在运行任务：['K10-A-DQN_standard', 'K10-A-DQN_dueling', 'K11-A-DQN_standard', 'K11-A-DQN_dueling']
- 等待任务：无
- 异常情况：无
- 自动恢复记录：无

## 四、预计完成时间
- K10-A-DQN_standard：2026-12-21 17:48:09
- K10-A-DQN_dueling：2026-12-21 18:23:16
- K11-A-DQN_standard：2026-12-21 17:40:55
- K11-A-DQN_dueling：2026-12-21 18:09:26
- 全部训练预计完成：2026-12-21 18:23:16（剩余 17257 Episode；当前活动吞吐 156.48 ep/min）
- 绘图分析预计完成：2026-12-21 19:03:16
- 全部结果推送GitHub预计完成：2026-12-21 19:03:16

## 五、GitHub同步情况
- 最新Commit SHA：0be24cc333c16e0557864c747ea1efd5dffb4631
- 最近推送时间：2026-12-21 16:01:46
- 待完成阶段：[]

说明：本报告由服务器持久化 ops 守护进程每30分钟自动生成并写入独立进度日志；聊天窗口定时汇报由 cron 触发，仅在会话空闲时发送。


<!-- report 20261221_163746 FORCE_REPORT -->
# 【K10-A-DQN / K11-A-DQN 实验进展】

当前北京时间：2026-12-21 16:37:46（Asia/Shanghai）
启动时间：2026-12-21 15:07:02
累计运行时间：01:30:43

## 一、各任务训练进展
- **K10-A-DQN / Standard DQN**：2506/6000（41.77%），状态 running，GPU 0；最近100轮平均奖励 0.5821；最近100轮SR 53.00%；最近100轮成功任务平均单步时延 164.61 ms；当前速度 43.48 ep/min；最近学习率 5.61515e-05，epsilon 0.404914；预计完成 2026-12-21 17:58:07
- **K10-A-DQN / Dueling DQN**：2460/6000（41.00%），状态 running，GPU 1；最近100轮平均奖励 0.5896；最近100轮SR 53.00%；最近100轮成功任务平均单步时延 159.31 ms；当前速度 48.07 ep/min；最近学习率 5.69567e-05，epsilon 0.415841；预计完成 2026-12-21 17:51:24
- **K11-A-DQN / Standard DQN**：2524/6000（42.07%），状态 running，GPU 0；最近100轮平均奖励 0.5897；最近100轮SR 54.00%；最近100轮成功任务平均单步时延 159.51 ms；当前速度 33.77 ep/min；最近学习率 5.58365e-05，epsilon 0.400638；预计完成 2026-12-21 18:20:42
- **K11-A-DQN / Dueling DQN**：2426/6000（40.43%），状态 running，GPU 1；最近100轮平均奖励 0.5924；最近100轮SR 58.00%；最近100轮成功任务平均单步时延 155.73 ms；当前速度 36.86 ep/min；最近学习率 5.75519e-05，epsilon 0.423918；预计完成 2026-12-21 18:14:44
- 历史 DDQN 结果复用：K10-A-DQN / DDQN 与 K11-A-DQN / DDQN 直接复用历史 Episode 1–6000 真实训练数据（已验证连续完整；不重新训练）。

## 二、GPU使用情况
- GPU0 NVIDIA GeForce RTX 5090：本实验任务：K10-A-DQN_standard (pid 32267, ep 2506), K11-A-DQN_standard (pid 32269, ep 2524)；利用率 65%；显存 21964/32607 MiB；温度 43°C；其他用户进程：无；本实验使用卡
- GPU1 NVIDIA GeForce RTX 5090：本实验任务：K10-A-DQN_dueling (pid 32268, ep 2460), K11-A-DQN_dueling (pid 32270, ep 2426)；利用率 72%；显存 21965/32607 MiB；温度 48°C；其他用户进程：无；本实验使用卡
- GPU2 NVIDIA GeForce RTX 5090：本实验任务：无；利用率 38%；显存 16491/32607 MiB；温度 49°C；其他用户进程：pid 3514599 /usr/libexec/gnome-remote-desktop-daemon (506 MiB), pid 65420 /home/qiuyh/miniconda3/envs/openflyv2-eval/bin/python (9318 MiB), pid 66195 /data/openflyv2/runs/R1.1.7/20261218-r117v2-main/venues/phase1_airsh_candidate/upstream/envs/airsim/env_airsim_sh/LinuxNoEditor/shanghai/Binaries/Linux/shanghai (6521 MiB)；本实验不使用该卡

## 三、总体进度
- 已完成新增Episode：9916/24000（41.32%）
- 已完成训练任务：0/4
- 正在运行任务：['K10-A-DQN_standard', 'K10-A-DQN_dueling', 'K11-A-DQN_standard', 'K11-A-DQN_dueling']
- 等待任务：无
- 异常情况：无
- 自动恢复记录：无

## 四、预计完成时间
- K10-A-DQN_standard：2026-12-21 17:58:07
- K10-A-DQN_dueling：2026-12-21 17:51:24
- K11-A-DQN_standard：2026-12-21 18:20:42
- K11-A-DQN_dueling：2026-12-21 18:14:44
- 全部训练预计完成：2026-12-21 18:20:42（剩余 14084 Episode；当前活动吞吐 162.17 ep/min）
- 绘图分析预计完成：2026-12-21 19:00:42
- 全部结果推送GitHub预计完成：2026-12-21 19:00:42

## 五、GitHub同步情况
- 最新Commit SHA：0be24cc333c16e0557864c747ea1efd5dffb4631
- 最近推送时间：2026-12-21 16:31:51
- 待完成阶段：[]

说明：本报告由服务器持久化 ops 守护进程每30分钟自动生成并写入独立进度日志；聊天窗口定时汇报由 cron 触发，仅在会话空闲时发送。


<!-- report 20261221_170746 FORCE_REPORT -->
# 【K10-A-DQN / K11-A-DQN 实验进展】

当前北京时间：2026-12-21 17:07:46（Asia/Shanghai）
启动时间：2026-12-21 15:07:02
累计运行时间：02:00:43

## 一、各任务训练进展
- **K10-A-DQN / Standard DQN**：3319/6000（55.32%），状态 running，GPU 0；最近100轮平均奖励 0.6217；最近100轮SR 49.00%；最近100轮成功任务平均单步时延 141.12 ms；当前速度 30.54 ep/min；最近学习率 4.19205e-05，epsilon 0.211778；预计完成 2026-12-21 18:35:32
- **K10-A-DQN / Dueling DQN**：3263/6000（54.38%），状态 running，GPU 1；最近100轮平均奖励 0.6215；最近100轮SR 51.00%；最近100轮成功任务平均单步时延 139.13 ms；当前速度 44.21 ep/min；最近学习率 4.29007e-05，epsilon 0.225081；预计完成 2026-12-21 18:09:40
- **K11-A-DQN / Standard DQN**：3339/6000（55.65%），状态 running，GPU 0；最近100轮平均奖励 0.6225；最近100轮SR 45.00%；最近100轮成功任务平均单步时延 137.47 ms；当前速度 32.73 ep/min；最近学习率 4.15704e-05，epsilon 0.207027；预计完成 2026-12-21 18:29:05
- **K11-A-DQN / Dueling DQN**：3239/6000（53.98%），状态 running，GPU 1；最近100轮平均奖励 0.6387；最近100轮SR 52.00%；最近100轮成功任务平均单步时延 143.28 ms；当前速度 40.10 ep/min；最近学习率 4.33208e-05，epsilon 0.230783；预计完成 2026-12-21 18:16:37
- 历史 DDQN 结果复用：K10-A-DQN / DDQN 与 K11-A-DQN / DDQN 直接复用历史 Episode 1–6000 真实训练数据（已验证连续完整；不重新训练）。

## 二、GPU使用情况
- GPU0 NVIDIA GeForce RTX 5090：本实验任务：K10-A-DQN_standard (pid 32267, ep 3319), K11-A-DQN_standard (pid 32269, ep 3339)；利用率 68%；显存 21964/32607 MiB；温度 43°C；其他用户进程：无；本实验使用卡
- GPU1 NVIDIA GeForce RTX 5090：本实验任务：K10-A-DQN_dueling (pid 32268, ep 3263), K11-A-DQN_dueling (pid 32270, ep 3239)；利用率 76%；显存 21965/32607 MiB；温度 48°C；其他用户进程：无；本实验使用卡
- GPU2 NVIDIA GeForce RTX 5090：本实验任务：无；利用率 0%；显存 642/32607 MiB；温度 29°C；其他用户进程：pid 3514599 /usr/libexec/gnome-remote-desktop-daemon (506 MiB)；本实验不使用该卡

## 三、总体进度
- 已完成新增Episode：13160/24000（54.83%）
- 已完成训练任务：0/4
- 正在运行任务：['K10-A-DQN_standard', 'K10-A-DQN_dueling', 'K11-A-DQN_standard', 'K11-A-DQN_dueling']
- 等待任务：无
- 异常情况：无
- 自动恢复记录：无

## 四、预计完成时间
- K10-A-DQN_standard：2026-12-21 18:35:32
- K10-A-DQN_dueling：2026-12-21 18:09:40
- K11-A-DQN_standard：2026-12-21 18:29:05
- K11-A-DQN_dueling：2026-12-21 18:16:37
- 全部训练预计完成：2026-12-21 18:35:32（剩余 10840 Episode；当前活动吞吐 147.58 ep/min）
- 绘图分析预计完成：2026-12-21 19:15:32
- 全部结果推送GitHub预计完成：2026-12-21 19:15:32

## 五、GitHub同步情况
- 最新Commit SHA：0be24cc333c16e0557864c747ea1efd5dffb4631
- 最近推送时间：2026-12-21 17:07:24
- 待完成阶段：[]

说明：本报告由服务器持久化 ops 守护进程每30分钟自动生成并写入独立进度日志；聊天窗口定时汇报由 cron 触发，仅在会话空闲时发送。


<!-- report 20261221_173748 FORCE_REPORT -->
# 【K10-A-DQN / K11-A-DQN 实验进展】

当前北京时间：2026-12-21 17:37:48（Asia/Shanghai）
启动时间：2026-12-21 15:07:02
累计运行时间：02:30:45

## 一、各任务训练进展
- **K10-A-DQN / Standard DQN**：4126/6000（68.77%），状态 running，GPU 0；最近100轮平均奖励 0.6615；最近100轮SR 59.00%；最近100轮成功任务平均单步时延 130.55 ms；当前速度 43.93 ep/min；最近学习率 3e-05，epsilon 0.05；预计完成 2026-12-21 18:20:27
- **K10-A-DQN / Dueling DQN**：4056/6000（67.60%），状态 running，GPU 1；最近100轮平均奖励 0.6403；最近100轮SR 40.00%；最近100轮成功任务平均单步时延 128.13 ms；当前速度 32.48 ep/min；最近学习率 3e-05，epsilon 0.05；预计完成 2026-12-21 18:37:39
- **K11-A-DQN / Standard DQN**：4147/6000（69.12%），状态 running，GPU 0；最近100轮平均奖励 0.6533；最近100轮SR 50.00%；最近100轮成功任务平均单步时延 130.71 ms；当前速度 34.51 ep/min；最近学习率 3e-05，epsilon 0.05；预计完成 2026-12-21 18:31:30
- **K11-A-DQN / Dueling DQN**：4023/6000（67.05%），状态 running，GPU 1；最近100轮平均奖励 0.6507；最近100轮SR 43.00%；最近100轮成功任务平均单步时延 123.67 ms；当前速度 31.33 ep/min；最近学习率 3e-05，epsilon 0.05；预计完成 2026-12-21 18:40:54
- 历史 DDQN 结果复用：K10-A-DQN / DDQN 与 K11-A-DQN / DDQN 直接复用历史 Episode 1–6000 真实训练数据（已验证连续完整；不重新训练）。

## 二、GPU使用情况
- GPU0 NVIDIA GeForce RTX 5090：本实验任务：K10-A-DQN_standard (pid 32267, ep 4126), K11-A-DQN_standard (pid 32269, ep 4147)；利用率 76%；显存 21964/32607 MiB；温度 44°C；其他用户进程：无；本实验使用卡
- GPU1 NVIDIA GeForce RTX 5090：本实验任务：K10-A-DQN_dueling (pid 32268, ep 4056), K11-A-DQN_dueling (pid 32270, ep 4023)；利用率 66%；显存 21965/32607 MiB；温度 45°C；其他用户进程：无；本实验使用卡
- GPU2 NVIDIA GeForce RTX 5090：本实验任务：无；利用率 0%；显存 642/32607 MiB；温度 30°C；其他用户进程：pid 3514599 /usr/libexec/gnome-remote-desktop-daemon (506 MiB)；本实验不使用该卡

## 三、总体进度
- 已完成新增Episode：16352/24000（68.13%）
- 已完成训练任务：0/4
- 正在运行任务：['K10-A-DQN_standard', 'K10-A-DQN_dueling', 'K11-A-DQN_standard', 'K11-A-DQN_dueling']
- 等待任务：无
- 异常情况：无
- 自动恢复记录：无

## 四、预计完成时间
- K10-A-DQN_standard：2026-12-21 18:20:27
- K10-A-DQN_dueling：2026-12-21 18:37:39
- K11-A-DQN_standard：2026-12-21 18:31:30
- K11-A-DQN_dueling：2026-12-21 18:40:54
- 全部训练预计完成：2026-12-21 18:40:54（剩余 7648 Episode；当前活动吞吐 142.25 ep/min）
- 绘图分析预计完成：2026-12-21 19:20:54
- 全部结果推送GitHub预计完成：2026-12-21 19:20:54

## 五、GitHub同步情况
- 最新Commit SHA：0be24cc333c16e0557864c747ea1efd5dffb4631
- 最近推送时间：2026-12-21 17:31:09
- 待完成阶段：[]

说明：本报告由服务器持久化 ops 守护进程每30分钟自动生成并写入独立进度日志；聊天窗口定时汇报由 cron 触发，仅在会话空闲时发送。
