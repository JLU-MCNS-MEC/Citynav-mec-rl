# K12-B 奖励恒等式审计报告

## 审计范围与执行环境
- 实验：K12-B（专家级5维动作空间 + 选定专家内确定性最小时延可行 MEC 选择）
- 审计时间（北京时间）：2026-12-20 21:57:49；耗时 21.5s；检查项 28 项，全部通过：**True**
- 审计在正式训练启动前独立执行；不加载任何 K10/K11/K11-A/K12-A 权重，不修改历史实验原始结果、checkpoint、训练日志或报告。
- 单元测试：`data/k12b_unit_tests.txt`（7 passed）。

## 奖励定义（未修改 K10-A）
- 直接调用原始 `K10Reward("K10-A")` / `ref_k10a`；未新增奖励项、门控、惩罚、SEML bonus 或均匀性 bonus。
- `R_i = 0.1*S_i + 0.9*(1 - L_i/400)`，其中 `L_i = D_i/T_i`（T_i>0）；零服务 `T_i=0` 失败奖励严格为 0；步级反馈 `r_latency,t = -0.9*(c_t-c_{t-1})`，`c_t=C_t/(N_t*400)`；终态补偿 `+0.9+0.1*S_i`（T>0）；`gamma=1.0`，`lambda_hist=0.0`。
- 权重 α=0.1、β=0.9、D_ref=400ms、λ_hist=0、γ=1 与 K10-A/K12-A 完全一致。

## 固定轨迹 K12-A vs K12-B 奖励恒等验证
- 任务：`train:2550`；步数 68；执行 MEC 序列长度 68（固定确定性策略；K12-B 以专家动作经确定性映射执行，K12-A 以完全相同的已执行 MEC 序列重放）。
- K12-B: D=6593.750207 ms, T=68, success=False, episode_reward=0.681824441669
- K12-A replay: D=6593.750207 ms, T=68, success=False, episode_reward=0.681824441669
- 每步奖励最大绝对差：0；整轨迹奖励绝对差：0
- 闭式 `K10Reward.components()` 与 `ref_k10a` 绝对差：0；奖励类同一对象：True
- 步级与终态奖励和恒等、零服务恒等、缓冲区奖励一致性在训练/评估 worker 中逐步断言；任何不一致将中止并隔离结果。

## 历史实现核对
- 文本/代码边界：历史 K10-A/K11-A/K12-A 奖励均调用同一 `k10_common.K10Reward`；K12-B 未复制或修改公式，直接导入同一实现。
- 元数据记录：checkpoint/effective config 明确 `reward_mechanism` 为 K10-A unchanged；每 episode/任务记录 `reward_identity_error`、`formula_episode_reward`、`reference_k10a`。

## 结论
- 奖励恒等审计通过：固定轨迹 K12-B 与 K12-A 奖励逐步骤/整轨迹完全一致（差 0.0），无文本与代码边界不一致需要覆盖历史实现。
