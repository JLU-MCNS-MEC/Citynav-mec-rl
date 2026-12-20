# RAGA Implementation Audit — Reward-Aligned Greedy Association

**实验**：Stage17D-P9-K11-A Extension  
**实现文件**：`k11a_extension/scripts/ext_common.py::choose_raga`，闭环评估入口 `k11a_extension/scripts/ext_eval_worker.py::eval_one_task_raga`（`--kind raga`）。

## 1. 规则定义与硬性约束
每个导航决策步 t，基于 `env.candidate_table()` 得到当前可行 MEC 集合 F_t；对每个可行 MEC m：
- `Q_m`：该 MEC 部署专家对应的冻结专家闭环导航成功率原始概率（K7-D-SR `Q_SR`，按 expert order `small,medium,ts,tm,large` 从冻结先验文件读取，SHA256 校验）；
- `D_m,t`：当前决策步原始 `d_coll_ms`（单位 ms）；
- `U_m,t = 0.1 * Q_m + 0.9 * (1 - D_m,t / 400)`；
- `m_t* = argmax_{m∈F_t} U_m,t`，完全相同时取候选表中的确定性首个候选 `np.argmax`（不引入二次排序）。

禁止项核查（代码直接检查）：无 `q_norm`/`d_norm` min-max 归一化；无动态最大最小时延/质量缩放；无历史 DRL SR；无当前任务最终成功/未来信息；无无可行 MEC 特殊伪造动作（沿用 `env.step(None)` 原环境规则）；无任务级固定专家选择；每步重新调用 environment candidate table、执行所选专家真实闭环推理并推进环境。最终评价奖励仍由 `K10Reward("K10-A")` + `ref_k10a` 计算，`U_m,t` 只用于即时选点，不参与最终奖励。

## 2. 同状态 Weighted01 反事实审计
`choose_weighted01_counterfactual` 在每个 RAGA 实际访问的同一 `candidate_table` 状态上计算历史 Weighted01 规则（0.1*minmax(Q_SR)+0.9*(1-minmax(D))，argmax first feasible tie），仅记录候选动作以及是否与 RAGA 动作不同，不改变实际执行动作，也不额外执行任何专家闭环推理。journal 每任务记录 `raga_counterfactual_weighted01_mismatch`、`raga_decision_steps`、`boundary_audit`（含 `mismatch_weighted01`、候选模型类型是否相同等），用于 13.2 分析。

## 3. 单元测试（10/10 通过）
`tests/test_raga.py` 覆盖：质量相同/时延不同；时延相同/质量不同；高质量高时延 vs 低质量低时延；质量极差很小与时延极差很小（原始尺度 vs 动态归一化差异）；仅一个可行；无可行；精确相同效用取首个候选；RAGA 与 Weighted01 在同一候选集产生不同选择；解析阈值验证。

解析检查：两个专家质量差 0.2 时，`Delta_D = 400*(0.1/0.9)*0.2 = 8.888888... ms`。测试验证时延差为 0.99×Delta_D 时选高质量专家，1.01×Delta_D 时选低时延专家；结果与解析一致。测试结果文件：`data/raga_unit_tests_result.json`、`data/raga_pytest.txt`。

## 4. 闭环评估口径
Dev-300（300 条）与 Val-Seen（2498 条）均使用与 K11-A 完全相同的环境/专家池/预测器/任务顺序/奖励实现，连续非分片执行，独立初始化历史 SR（空启动 Beta 先验 0.5 weight20 window100，任务结束后更新）；评估指标使用 `k11_metrics.py` 统一定义（成功任务单步时延为逐任务等权平均，LCSR 分母为全部 N）。
