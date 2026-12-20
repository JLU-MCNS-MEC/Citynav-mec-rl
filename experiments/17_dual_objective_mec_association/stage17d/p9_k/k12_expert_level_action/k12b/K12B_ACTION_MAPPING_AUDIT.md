# K12-B 动作映射与状态一致性审计报告

## 审计范围与执行环境
- 实验：K12-B（专家级5维动作空间 + 选定专家内确定性最小时延可行 MEC 选择）
- 审计时间（北京时间）：2026-12-20 21:57:49；耗时 21.5s；检查项 28 项，全部通过：**True**
- 审计在正式训练启动前独立执行；不加载任何 K10/K11/K11-A/K12-A 权重，不修改历史实验原始结果、checkpoint、训练日志或报告。
- 单元测试：`data/k12b_unit_tests.txt`（7 passed）。

## 动作空间定义（从代码与真实部署动态核验）
- 专家顺序：`0 small, 1 medium, 2 ts, 3 tm, 4 large`（`k_common.TYPES` 与 `k12b_common.EXPERT_ORDER` 一致）。
- 真实环境部署节点模型类型（任务启动后动态读取）：`['small', 'medium', 'ts', 'tm', 'large', 'small', 'medium', 'ts', 'tm', 'large']`；代码按 `candidate_table().model_type` 动态推导 `expert_id -> feasible MEC IDs`，不硬编码节点编号。
- 可行性掩码：`mask[m]=1` 当且仅当当前快照中该专家至少存在一个可行 MEC。
- 执行映射：`selected_mec = argmin_{j in feasible MEC of selected expert} (d_coll_ms, node_index)`，使用当前 Stage17 实际 `d_coll_ms`（含 K2Env extra UAV 时延/能耗）；精确浮点时延最小，平局确定性地取较低节点编号 `0..9`。
- 每个决策只读取一次 `env.candidate_table()` 快照；状态、掩码、专家映射、执行和奖励共享同一快照，无重采样/额外 RNG。
- 全不可行时继承 K12-A/K10 无可行终止与零服务奖励规则（无新 fallback/惩罚/跳过）。

## 动态映射与真机检查结果
| Split | Task | state_dim | state vs K12-A max abs diff | predictor max diff | latency identity max err (ms) | mask/expert mapping |
|---|---|---|---|---|---|---|
| dev | train:2503 | 159 | 0 | 0 | 1.53e-05 | [1.0, 1.0, 1.0, 1.0, 1.0] -> [5, 6, 2, 8, 9] |
| dev | train:3012 | 159 | 0 | 0 | 3.05e-05 | [1.0, 1.0, 1.0, 1.0, 1.0] -> [5, 6, 7, 3, 9] |
| dev | train:7980 | 159 | 0 | 0 | 1.53e-05 | [1.0, 1.0, 1.0, 1.0, 1.0] -> [0, 1, 2, 3, 4] |
| val | val_seen:01942 | 159 | 0 | 0 | 1.53e-05 | [1.0, 1.0, 1.0, 1.0, 1.0] -> [5, 6, 2, 8, 9] |
| val | val_seen:02458 | 159 | 0 | 0 | 1.53e-05 | [1.0, 1.0, 1.0, 1.0, 1.0] -> [5, 6, 7, 8, 4] |

## 单元/机制验证结论
- 动态映射：重排节点 `model_type` 后 `expert_to_mec` 随类型变化，证明非按节点编号推断。
- 单可行同专家：唯一可行节点映射到该节点自身。
- 双可行同专家：选取 `d_coll_ms` 严格最小节点（真机及合成用例均验证）。
- 精确时延平局：选择较低节点编号（合成用例 G1/G6 平局 10.0ms 选 G1）。
- 不可行专家：掩码为 0，映射为 -1；`choose_mec_for_expert` 拒绝不可行专家。
- 全不可行：专家掩码全 0，`next_state_has_feasible_k12b=False`，零服务终态奖励严格 0。
- 执行 MEC 专家一致性：所选 MEC 的 `model_type` 与所选专家一致；训练/评估中 mismatch=0、infeasible=0、same-expert slower=0、同专家最低时延选择率 100%、regret=0（float 容差 1e-9）。
- 真实环境状态与 K12-A 逐元素完全一致（max abs diff 0.0）；预测器分支输出与 K12-A 最大差 0.0；`q_sr` 末5维一致。
- 状态时延恒等：真机状态 `base[9+7i]*100`、`state[77+i]*400` 与当前 `d_coll_ms` 最大误差 3.05e-05 ms（容差 1e-3 ms）。
- 训练/Dev-300/Val-Seen 全部调用同一个 `k12b.build_state_k12b` 与 `choose_mec_for_expert`，映射逻辑一致。

## 注记
- 100% 同专家最低时延选择率是由确定性映射机制保证的机制正确性指标，不代表 DRL 学习增益。
- 专家动作分布/集中度等学习行为诊断将在训练、Dev-300 与 Val-Seen 完成后于 `K12B_EXPERT_ACTION_DIAGNOSTICS.md` 和 `K12B_MEC_SELECTION_DIAGNOSTICS.md` 报告。
