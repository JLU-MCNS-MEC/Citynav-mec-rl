# Stage 17D-P9-K8-C 实验计划：指数型成功门控奖励机制双目标联合优化

生成时间：2026-12-17 22:31:11（北京时间 UTC+8）
实验名称：K8-C（Exponential Gated Reward），独立目录 `k8c_exponential_gated_reward/`，
内部独立配置目录 `K8-C1/` 与 `K8-C2/`。不覆盖/不修改 K6/K7/K8-A/K8-B 历史结果、配置与代码。

## 1. 研究目标
基于指数型成功门控奖励机制，开展 SR 与累积服务时延双目标联合优化，并对比两种固定奖励权重：
- K8-C1：α=0.3，β=0.7（0.3/0.7）
- K8-C2：α=0.2，β=0.8（0.2/0.8）
D_ref=10000 ms，α+β=1，gamma=1。

## 2. 奖励定义（摘要）
`G_i = S_i × [α + β × exp(−D_i / D_ref)]`，D_ref=10000 ms。
- 成功：`G_i = α + β exp(−D_i/10000)`；
- 失败：`G_i = 0`（与步数/时延/失败类型无关，严格为 0）。
训练按每有效 MEC 服务步 r_latency,t = β[exp(−C_t/10000) − exp(−C_{t−1}/10000)] ≤ 0，
成功终止 +1 一次，失败终止 +β[1 − exp(−D_i/10000)] 一次。详见 `K8C_REWARD_SPEC.md`。
不使用历史 SR 分母，不使用 K8-A 动态 η，不使用拉格朗日乘子或额外辅助奖励。

## 3. 训练矩阵（10 组，全部从 Episode 0 开始，各 5000 Episodes）
| 配置 | 权重 α/β | D_ref ms | 算法 | Episodes | 起始 Episode | 输出目录 |
|---|---|---:|---|---:|---:|---|
| K8-C1 | 0.3/0.7 | 10000 | DQN | 5000 | 0 | `/data/citynav_mec/runs/p9_k/k8c/K8-C1/D_dqn` |
| K8-C1 | 0.3/0.7 | 10000 | SAC | 5000 | 0 | `/data/citynav_mec/runs/p9_k/k8c/K8-C1/D_sac` |
| K8-C1 | 0.3/0.7 | 10000 | TD3 | 5000 | 0 | `/data/citynav_mec/runs/p9_k/k8c/K8-C1/D_td3` |
| K8-C1 | 0.3/0.7 | 10000 | DDPG | 5000 | 0 | `/data/citynav_mec/runs/p9_k/k8c/K8-C1/D_ddpg` |
| K8-C1 | 0.3/0.7 | 10000 | PPO | 5000 | 0 | `/data/citynav_mec/runs/p9_k/k8c/K8-C1/D_ppo` |
| K8-C2 | 0.2/0.8 | 10000 | DQN | 5000 | 0 | `/data/citynav_mec/runs/p9_k/k8c/K8-C2/D_dqn` |
| K8-C2 | 0.2/0.8 | 10000 | SAC | 5000 | 0 | `/data/citynav_mec/runs/p9_k/k8c/K8-C2/D_sac` |
| K8-C2 | 0.2/0.8 | 10000 | TD3 | 5000 | 0 | `/data/citynav_mec/runs/p9_k/k8c/K8-C2/D_td3` |
| K8-C2 | 0.2/0.8 | 10000 | DDPG | 5000 | 0 | `/data/citynav_mec/runs/p9_k/k8c/K8-C2/D_ddpg` |
| K8-C2 | 0.2/0.8 | 10000 | PPO | 5000 | 0 | `/data/citynav_mec/runs/p9_k/k8c/K8-C2/D_ppo` |

总计 10 组 × 5000 = 50,000 Episode 记录。所有算法随机初始化从 Episode 0 开始；严禁加载 K6/K7/K8-A/K8-B DRL 权重/Replay/优化器。

## 4. 保持不变的基线配置
159 维状态、两个冻结预测器、专家质量先验、历史 SR 状态通道及更新机制、五类 MEC 专家/权重、10 个 MEC 节点部署、通信/计算/覆盖/能耗、400ms 单步时延约束、最大 200 导航步、成功判据、网络结构、优化器/lr 调度、探索、gamma=1、训练任务与顺序、每个算法相同 seed=42。
仅改变奖励实现；DPPO/PPO rollout、DQN n-step、SAC/TD3/DDPG 更新公式沿用统一 P9 实现。

## 5. 预训练验证（已完成，见 `K8C_UNIT_TEST_REPORT.md`）
- 单元测试：双权重公式/单调性/失败零奖励/步和恒等/终止补偿一次/Replay 与 PPO Buffer 一致性/PPO 跨 episode 与跨 rollout 终止/8 类终止场景 × 5 算法 × 2 配置共 80 组合，全部通过。
- 真实环境 smoke：5 算法 × 2 配置共 10 组短训练全部通过（奖励恒等、步和、终止事件、Buffer 一致、权重字段、最终审计）。
- Checkpoint 隔离：10 个 smoke checkpoint 均通过；跨 K8-C1/K8-C2 resume 与权重/D_ref/算法不匹配全部拒绝。
- 端到端 resume：K8-C1 SAC 与 K8-C2 PPO 断点恢复 2→4 Episode 通过、history 连续、跨配置恢复被拒绝。

## 6. 托管与 GPU 调度
- 独立 tmux 会话/持久化调度器 `k8c_queue.py`（单实例 flock、动态调度、自动续跑）；监控 `k8c_monitor.py`；独立 watchdog `k8c_watchdog.py`；只读 GPU 采样 `k8c_gpu_sampler.py`；GitHub 分阶段推送 `k8c_publish.py`（仅 K8-C 目录，不 force push）。
- 3 张 GPU，每卡最多 2 个训练进程，全局最多 6 个并发。
- 初始分配建议：GPU0 = K8-C1-DQN + K8-C2-DQN；GPU1 = K8-C1-SAC + K8-C2-SAC；GPU2 = K8-C1-TD3 + K8-C2-TD3；之后队列顺序 K8-C1-DDPG、K8-C2-DDPG、K8-C1-PPO、K8-C2-PPO；任一任务完成后立即按 nvidia-smi 空闲显存与安全余量动态拉起下一任务。
- 启动第二个进程前检查实际空闲显存；如不足则不强行占用；严禁终止其他用户进程/修改其他用户环境/占用无余量的他人 GPU/重复启动已运行任务/超过 6 组正式训练。
- 断点：每 100 Episode 保存 last.pt，每 500 Episode 保存 stage_*.pt；恢复仅使用对应配置/算法自身 last.pt，校验权重/优化器/Replay 或 PPO 状态/RNG/历史 SR 窗口/Episode/权重配置。

## 7. 统计、分析与图表
- 每局日志字段：Episode/task ID、S_i、D_i、导航步数、有效 MEC 服务次数、单步均值时延、实际 K8-C 奖励、SR 子奖励、指数时延子奖励、累计时延反馈、终止奖励/补偿、恒等误差、Buffer 一致性、失败原因、历史 SR、专家/节点选择份额、lr/探索、单局耗时；并保存统一离线参考 Reference-C1/C2/K8B 及历史参考 K7-D/K8-A。
- 每 500 Episode 指标：平均奖励、SR、全任务平均累积 D、成功平均累积 D、成功平均单步 D、失败平均累积 D、失败平均步数、SR 加权成功平均累积 D（= D_success_avg/SR，无成功记 NA 不补零）、指数时延效用均值、两个子奖励实际平均贡献、失败类型计数/占比。
- 核心图：2×3 六面板综合图（上排 K8-C1：a 奖励 M100、b SR M100、c 成功平均累积时延 M100；下排 K8-C2：d/e/f），五种算法曲线，x=1..5000，同列共享 y 轴范围，SR 50% 横线，时延主曲线为成功平均累积时延（秒），另存全任务平均 D M100 到 CSV；无插值/平滑/删点。输出 300dpi PNG+PDF 综合图 + 6 张单图 + 源数据/脚本。
- 收敛与区分度、权重消融、快速失败、五算法结果、与 K7-D/K8-A/K8-B 统一参考对比、最终报告回答 13 问。

## 8. 严格排除
不开展 Dev-300、Val-Seen、Val-Unseen、固定策略复评、其他权重、其他 D_ref、其他奖励函数、状态/预测器消融；训练完成后不自动扩展。

## 9. 交付物
- K8C_EXPERIMENT_PLAN.md
- K8C_REWARD_SPEC.md
- K8C_EFFECTIVE_CONFIG_MATRIX.md
- K8C_UNIT_TEST_REPORT.md
- K8C_REWARD_CORRECTNESS_AUDIT.md
- K8C_TRAINING_PROGRESS_REPORT.md
- K8C_TRAINING_STATISTICS.csv
- K8C1_FIVE_ALGORITHMS_RESULTS.md
- K8C2_FIVE_ALGORITHMS_RESULTS.md
- K8C_WEIGHT_ABLATION_REPORT.md
- K8C_FAST_FAILURE_ANALYSIS_REPORT.md
- K8C_CONVERGENCE_ANALYSIS_REPORT.md
- K8C_GPU_RESOURCE_REPORT.md
- K8C_FINAL_REPORT.md
- K8C_COMPLETION_MANIFEST.json

## 10. 预计时间（预启动）
基于历史 K8-A（均值 1.75–2.00 s/ep）与 K8-B（均值 1.66–2.04 s/ep，单卡单进程）速度，考虑每卡 2 进程并发带来的减速（待实测，保守 1.3–1.5×），每组 5000 Episode 预计约 3.0–4.2 小时；6 并发槽完成 10 组（1.67 波）总 makespan 预计约 5.5–7.5 小时，将在启动后 30 分钟内用实测双进程速度更新 ETA。
