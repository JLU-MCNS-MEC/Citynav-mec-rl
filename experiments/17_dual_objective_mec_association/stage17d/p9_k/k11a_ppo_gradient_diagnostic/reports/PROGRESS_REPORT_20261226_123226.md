# 【K11-A-PPO-Gradient-Diagnostic 实验进展】

北京时间：2026-12-26 12:32:25
累计运行时间：3.69 h（221.2 min；trigger=cron_30min）
当前实验阶段：正式训练 + 同步梯度诊断运行中

## 一、历史数据复用审计

- 已检查 checkpoint 数量：28（含非空残余 rollout buffer 的 checkpoint：22）
- 已检查 rollout 数量：22 个 checkpoint 内含残余 ppo_buf.rows_raw（合计为各 checkpoint 保存时尚未消费的残余 rollout，不是完整历史更新 buffer；详见 historical_checkpoint_inventory.csv）
- 历史数据可用性等级：Level C (insufficient): no pre-update parameter snapshots, no complete per-update rollout buffers for majority of updates, no per-update minibatch shuffle/RNG/order history, no stored per-transition old logp/advantage/gradients, no per-update optimizer state snapshots；offline residual analysis: Level B
- 是否需要复现训练：**是**（初始设计 4000 Episode；按用户 2026-12-26 指令延长至 **5000 Episode**，其余配置/诊断保持不变；单正式训练进程）
- 缺失数据及处理方式：历史缺乏 pre-update 参数快照、完整每次更新 rollout buffer、minibatch shuffle/order、逐 transition old logp/advantage、逐更新 Adam state；已启动独立 Original K11-A PPO 复现训练（初始 4000，按用户 2026-12-26 指令延长至 5000 Episode，LR 调度仍为 4000 Episode 不变）并同步记录真实训练梯度诊断。历史 checkpoint 仅作只读一致性与非干扰测试（stage_500 残余 buffer），未修改任何历史文件。

## 二、正式训练进度（阶段性）

- 当前 Episode / 5000：**4942 / 5000**（98.84%）
- Reward M100：**0.6698**；SR M100：**52.00%**；成功任务平均单步时延 M100：**119.64 ms**
- 当前学习率：0.0001；当前环境步数：354134；PPO 更新次数：172；minibatch 更新次数：11008
- 训练速度：23.28 ep/min（近20 Episode 均值 2.577 s/ep，含诊断更新开销）
- 训练进程 PID：2334258；存活：True；输出目录：`/data/citynav_mec/runs/p9_k/k11a_ppo_gradient_diagnostic/runs/K11-A-PPO-Gradient-Diagnostic`

## 三、梯度诊断阶段性结果（阶段性数据）

- 已完成梯度诊断的 minibatch 数量：**11008**（已验证 update 数：172；日志记录 minibatch 总数：11008）
- 有效梯度样本数量（两个子梯度均非零，阈值 1e-08）：**11008**；成功梯度近零数量/比例：0 / 0.00%；时延梯度近零数量/比例：0 / 0.00%；两者均近零：0
- 双目标梯度冲突（cos_SL<0，仅在有效梯度样本中统计）：数量 4740；有效样本冲突比例 **43.06%**；占全部更新比例 **43.06%**；强冲突(< -0.5)占有效 11.21%
- cos_SL：均值 0.0764，中位数 0.0982，P10/P25/P75/P90=-0.5265/-0.2612/0.4230/0.6470（M2 敏感性均值 -0.0859）
- 加权梯度尺度中位数：0.1||g_S||=0.4040；0.9||g_L||=0.4264；R_grad 中位数 1.0673；时延占主导比例 55.79%（>2x 10.33%，>5x 0.52%）；梯度抵消 C 中位数 0.7607
- 实际更新类型（阶段性）：Type I=7538，Type II=1436，Type III=1700，Type IV=334，近零/其他=0；Type III 占全部更新 **15.44%**；按阶段分布 {"1-1000": 278, "1001-2000": 335, "2001-3000": 355, "3001-4000": 374, "4001-5000": 358}
- 投影触发比例（离线模拟，仅统计）：4740 / 11008 = **43.06%**
- 当前梯度重构一致性最大绝对误差：M1 1.095e-05，M2 1.179e-05；Advantage 恒等最大误差 M1 2.578e-05，M2 2.658e-05；Reward 恒等最大误差 1.192e-07
- Shadow optimizer 核验：shadow original Δθ vs 实际 Δθ 最大相对误差 **9.404e-06**；shadow 异常：False
> 以上均为阶段性累计统计（早期数据尚未覆盖全部训练阶段/epoch），最终以完整 5000 Episode 统计为准。

## 四、GPU 使用情况（实测）

- GPU0 NVIDIA GeForce RTX 5090：利用率 12%；显存 8729/32607 MiB（free 23383）；本次训练进程 无本次训练进程；其他任务/用户占用约 8705 MiB；本次仅新增 1 个正式训练进程，位于 GPU2，未终止/暂停/修改其他用户任务
- GPU1 NVIDIA GeForce RTX 5090：利用率 73%；显存 16329/32607 MiB（free 15783）；本次训练进程 无本次训练进程；其他任务/用户占用约 16308 MiB；本次仅新增 1 个正式训练进程，位于 GPU2，未终止/暂停/修改其他用户任务
- GPU2 NVIDIA GeForce RTX 5090：利用率 48%；显存 17013/32607 MiB（free 15098）；本次训练进程 PID=2334258（本次进程显存 8166 MiB）；其他任务/用户占用约 8664 MiB；本次仅新增 1 个正式训练进程，位于 GPU2，未终止/暂停/修改其他用户任务
- 主机：可用内存 75337.6 MiB；loadavg=(15.05, 15.17, 17.27)；磁盘 /data 剩余 /dev/sda        7.3T  2.7T  4.2T  39% /data
- 是否影响其他任务：未影响（仅自有 GPU2 单训练进程；其他用户进程未触碰；未运行额外训练/闭环实验）

## 五、预计完成时间（基于实测动态更新）

- 当前阶段（正式训练+同步诊断）预计剩余：约 **0.04 h**；预计复现训练完成时间：**2026-12-26 12:34**（按近20 Episode 实测均速 2.577 s/ep 动态估算，含诊断开销；若 GPU/其他用户竞争变化将更新）
- 数据统计/绘图/报告/GitHub 收尾预计：训练完成后约 0.5–0.8 h（估算，动态）；预计全部实验及 GitHub 推送完成时间：**2026-12-26 13:04**（估算）

## 推送与审计摘要

- 历史审计文件：`HISTORICAL_DATA_AVAILABILITY_AUDIT.md`, `historical_checkpoint_inventory.csv`, `historical_reuse_decision.json`, `audit/PPO_IMPLEMENTATION_AUDIT.md`
- 测试：非干扰/奖励优势分解/PPO-Clip梯度恒等/Shadow Adam 测试通过（见 `audit/DIAGNOSTIC_NON_INTERFERENCE_AUDIT.md` 等）
- 最新 GitHub 推送：stage=3_ep4000 commit=bb4fd47c966f478b378d251b54a7437c72b4c062 remote_verified=True time=2026-12-26 11:53:48 stages=['1', '2', '3_ep1000', '3_ep2000', '3_ep3000', '3_ep4000']

> 注：本报告三/二节在训练期间为阶段性数据；M100 为最近 100 条真实训练 Episode 窗口；历史 data 审计已完成并决定从 0 复现；按用户 2026-12-26 指令正式训练延长至 5000 Episode，其余保持不变。
