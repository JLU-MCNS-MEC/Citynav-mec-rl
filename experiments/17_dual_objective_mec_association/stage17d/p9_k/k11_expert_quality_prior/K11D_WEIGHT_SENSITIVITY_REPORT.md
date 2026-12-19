# K11-D：Weighted 权重敏感性分析报告

**实验**：Stage17D-P9-K11-D — Quality-Latency Weighted Greedy Sensitivity Analysis  
**实现**：严格复用 K7-D-SR `choose_fixed_policy` 的加权贪心实现；每决策步在当前可行 MEC 集合 F_t 上计算 `q_norm=(Q_SR-Q_min)/(Q_max-Q_min)`、`d_norm=(D-D_min)/(D_max-D_min)`，`U(alpha)=alpha*q_norm+(1-alpha)*(1-d_norm)`，取 argmax（相同分数取可行候选列表首个，确定性下标优先）。每个任务连续执行至终止，不切分任务集；Q_SR 使用冻结 K7-D-SR 先验，不更新；D 为当前端边协同服务时延 d_coll_ms；奖励计分统一 K10-A `ref_k10a`。

## 1. 边界策略等价性审计

- 合成/穷举边界测试（57 个候选集用例，覆盖无可行/单可行/全相等质量/全相等时延/最小值并列/最大质量并列/随机可行子集）：
  - alpha=0.0 vs Min-Latency 不一致数：0 → 严格等价（确定性首个最小 D）。
  - alpha=0.5 vs Weighted05-SR 不一致数：0 → 严格等价。
  - alpha=1.0 vs Max-Quality-SR 不一致用例数：9 / 56（其中 qmax 并列决策 17 个）→ **不等价**：Weighted alpha=1 使用确定性首个并列选择，历史 Max-Quality-SR 使用 `sha256(seed|task_id|decision_step)` 纯随机并列选择。
- 真实 Dev-300/Val-Seen 运行日志中的逐步边界计数（`K11_WEIGHT_SENSITIVITY.csv` 的 boundary_* 列）：alpha=0 mismatch_min_latency 与 alpha=0.5 mismatch_weighted05_ref 应为 0；alpha=1 记录与历史 Max-Quality-SR 随机并列规则不同的决策数（不平滑处理、如实报告）。

## 2. Dev-300 权重敏感性结果（11 个 alpha，300 任务）

| alpha | Avg Reward | SR | Success Single-step L(ms) | Success Cum. L(ms) | LCSR@120 | 来源 | mismatch MinLat | mismatch W05 | mismatch MaxQ(random tie) |
|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 0.745132 | 47.67% | 88.57 | 3855.8 | 44.33% | new_continuous_k11d | 0 | 0 | 0 |
| 0.1 | 0.745961 | 50.67% | 89.35 | 4017.9 | 47.33% | new_continuous_k11d | 0 | 0 | 0 |
| 0.2 | 0.745232 | 53.00% | 90.87 | 4090.3 | 49.00% | new_continuous_k11d | 0 | 0 | 0 |
| 0.3 | 0.742231 | 57.67% | 93.15 | 4377.9 | 53.67% | new_continuous_k11d | 0 | 0 | 0 |
| 0.4 | 0.732616 | 57.67% | 98.18 | 4377.3 | 51.00% | new_continuous_k11d | 0 | 0 | 0 |
| 0.5 | 0.717665 | 56.33% | 104.71 | 4578.4 | 44.67% | new_continuous_k11d | 0 | 0 | 0 |
| 0.6 | 0.708460 | 57.33% | 109.04 | 5048.3 | 39.00% | new_continuous_k11d | 0 | 0 | 0 |
| 0.7 | 0.698735 | 57.33% | 113.68 | 5246.1 | 35.67% | new_continuous_k11d | 0 | 0 | 0 |
| 0.8 | 0.664958 | 60.00% | 132.50 | 6234.3 | 28.33% | new_continuous_k11d | 0 | 0 | 0 |
| 0.9 | 0.659985 | 60.33% | 135.61 | 6438.1 | 27.67% | new_continuous_k11d | 0 | 0 | 0 |
| 1.0 | 0.567022 | 60.33% | 176.81 | 8308.1 | 11.67% | new_continuous_k11d | 0 | 0 | 9890 |

### Dev-300 预先固定规则选出的推荐权重（所有正式推荐仅由 Dev-300 选出）

| Dev-300 标准 | 选中 alpha | Avg Reward | SR | Success Single-step L(ms) | LCSR@120 |
|---|---|---|---|---|---|
| D1 最高平均奖励 | 0.1 | 0.745961 | 50.67% | 89.35 | 47.33% |
| D2 最高 SR | 0.9 | 0.659985 | 60.33% | 135.61 | 27.67% |
| D3 最高 LCSR@120 | 0.3 | 0.742231 | 57.67% | 93.15 | 53.67% |
| D4 SR≥50% 下最低单步时延 | 0.1 | 0.745961 | 50.67% | 89.35 | 47.33% |

**主官方推荐权重**：按预先固定规则 D1（Dev-300 平均 K10-A 奖励最高）选择 **alpha=0.1**；同时完整报告 D2/D3/D4 的 Dev-300 选择结果。Val-Seen 全部 11 个 alpha 仅用于敏感性与 Pareto 边界展示，不用于无偏选择。

## 3. Val-Seen 权重敏感性结果（11 个 alpha，2498 任务）

| alpha | Avg Reward | SR | Success Single-step L(ms) | Success Cum. L(ms) | LCSR@120 | 来源 | mismatch MinLat | mismatch W05 | mismatch MaxQ(random tie) |
|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 0.745031 | 48.24% | 91.03 | 4265.8 | 43.71% | historical_reused_exact_equivalent |  |  |  |
| 0.1 | 0.744584 | 49.52% | 91.30 | 4275.9 | 44.84% | new_continuous_k11d | 0 | 0 | 0 |
| 0.2 | 0.742351 | 51.68% | 92.71 | 4444.5 | 46.80% | new_continuous_k11d | 0 | 0 | 0 |
| 0.3 | 0.736212 | 53.40% | 95.86 | 4704.7 | 47.24% | new_continuous_k11d | 0 | 0 | 0 |
| 0.4 | 0.726918 | 54.68% | 100.34 | 4991.4 | 46.60% | new_continuous_k11d | 0 | 0 | 0 |
| 0.5 | 0.711138 | 55.76% | 107.90 | 5454.9 | 41.55% | historical_reused_exact_equivalent |  |  |  |
| 0.6 | 0.697998 | 56.61% | 113.97 | 5820.1 | 35.87% | new_continuous_k11d | 0 | 0 | 0 |
| 0.7 | 0.685195 | 57.05% | 119.30 | 6099.2 | 31.31% | new_continuous_k11d | 0 | 0 | 0 |
| 0.8 | 0.647073 | 58.21% | 136.61 | 7009.4 | 22.26% | new_continuous_k11d | 0 | 0 | 0 |
| 0.9 | 0.642877 | 58.33% | 138.76 | 7140.0 | 22.02% | new_continuous_k11d | 0 | 0 | 0 |
| 1.0 | 0.536056 | 58.33% | 186.82 | 9639.0 | 7.81% | new_continuous_k11d | 0 | 0 | 95784 |

Val-Seen 11 个 alpha 中按 SR(高)-成功单步时延(低) 的真实非支配权重：**alpha=0.0, alpha=0.1, alpha=0.2, alpha=0.3, alpha=0.4, alpha=0.5, alpha=0.6, alpha=0.7, alpha=0.8, alpha=0.9**（仅事后敏感性观察，不作为无偏选择）。

## 4. 历史结果复用判定与数据完整性

- 复用历史 Val-Seen 结果：alpha=0.0 → K10-A 历史 Min-Latency（严格等价，确定性 argmin D 首个并列）；alpha=0.5 → K10-A 历史 Weighted05-SR（严格等价公式）；两者均通过 2498 任务顺序、checkpoint/协议、K10-A 奖励恒等式、历史 SR 字段独立审计（`data/k11d_boundary_equivalence_audit.json`、`k11d_weight_sensitivity/val_seen/weighted_alpha_*/complete.json`）。
- 不复用历史结果：alpha=1.0（与 Max-Quality-SR 随机并列规则不等价）；alpha=0.1-0.4,0.6-0.9（无历史等价实现）；以上 9 个 alpha 的 Val-Seen 均为本次连续非分片新增执行；Dev-300 11 个 alpha 均为本次新增执行。
- 合成边界审计详见 `data/k11d_boundary_equivalence_audit.json`；权重逐行结果见 `K11_WEIGHT_SENSITIVITY.csv`；新增/复用结果均经过逐任务审计（n=300/2498、任务顺序、reward 恒等式、历史 SR、LCSR）。
- 图 4：`plots/fig4_weight_sensitivity_2x2.png/.pdf`；图 5（含 11 权重 + K10-A/K11-A/K11-B DRL + 参考 Max-Quality-SR）见 `plots/fig5_sr_latency_pareto_scatter.png/.pdf`；源数据 `plots/data/fig4_source.csv`、`fig5_source.csv`。

## 5. 结论摘要

- Dev-300 上最高平均奖励权重为 alpha=0.1（reward 0.7460，SR 50.67%，单步时延 89.35ms）；最高 SR 权重 alpha=0.9（SR 60.33%，时延 135.61ms）；最高 LCSR@120 权重 alpha=0.3；SR≥50% 约束最低时延权重 alpha=0.1。
- 权重敏感性曲线（图 4）显示 Dev-300 与 Val-Seen 上四条指标随 alpha 的权衡关系；Weighted05-SR（alpha=0.5）是否为最佳折中点需结合上述 Dev-300 选择与 Val-Seen 非支配集合判断；Val-Seen 上非支配 alpha 不应被表述为独立测试选出的最优权重。
