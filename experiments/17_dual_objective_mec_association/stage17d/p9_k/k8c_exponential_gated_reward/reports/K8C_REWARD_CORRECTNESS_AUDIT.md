# K8-C 奖励正确性审计（Phase-0 预训练 + 启动前）

生成时间：2026-12-17 22:31:11。最终 50,000 Episode 审计将在全部训练完成后由分析脚本追加/重生成。

## 1. 奖励实现审计
- 任务公式：`G_i = S_i[α + β exp(−D_i/10000)]`；K8-C1 0.3/0.7，K8-C2 0.2/0.8。
- 步级公式：`r_latency,t = β[exp(−C_t/10000) − exp(−C_{t−1}/10000)] ≤ 0`；成功终止 +1 一次；失败终止 `β[1−exp(−D_i/10000)]` 一次。
- 失败总奖励严格 0；不涉及历史 SR 分母/动态 η/拉格朗日乘子/额外辅助奖励（代码中无 eta 更新、无 SR 分母、无额外项）。
- 平均奖励正确公式 `G_avg = SR×[α + β×E(exp(−D_i/10000)|S=1)]` 已写入分析设计；禁止 `exp(−D_success_avg/10000)` 近似。

## 2. 审计结果（预训练）
| 检查 | 结果 |
|---|---|
| 单元测试（80 场景×算法×配置组合 + 公式/单调/失败零/步和/终止一次/Replay/PPO 跨 rollout） | PASS |
| Smoke 10/10 真实环境运行 | PASS |
| Smoke 每局最大奖励恒等误差 | 6.661e-16（阈值 1e-5） |
| Smoke 失败局奖励为 0 | 10/10 组通过 |
| Smoke terminal_events=1 / 终止补偿一次 | 10/10 组通过 |
| Smoke Buffer/PPO rollout 每局一致性 | 10/10 组通过 |
| Smoke 最终 Replay/PPO Buffer audit | 10/10 pass |
| Checkpoint 隔离（跨配置/权重/D_ref/算法拒绝） | 10/10 PASS |
| 端到端 resume（K8-C1 SAC、K8-C2 PPO） | True |

## 3. 训练期持续审计与最终审计计划
- 训练期：每局内建上述恒等与终止补偿校验；队列完成时 audit_done 检查 5000 局连续、配置/权重、恒等误差、Buffer 一致性、terminal_events=1、失败奖励0、字段齐全、final_buffer_audit、last.pt/stage_5000.pt。
- 最终：对 50,000 局逐局重算公式审计；对所有 10 个 checkpoint 的 Replay/PPO state 重放审计；审计报告最终版将写入完整统计与结论。
