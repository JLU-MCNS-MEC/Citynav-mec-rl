# K7-D 固定策略代码审计与公平性检查

日期：2026-12-16。相关代码：历史 `k6b_val_seen_evaluation/scripts/k6b_eval.py::choose_fixed` 与K7-D新评测器 `k7d/scripts/k7d_eval.py::choose_fixed`。

## 1. 三种固定策略定义

三种策略均为“固定关联决策规则”，每条导航任务内部每个决策步重新选择MEC，不是固定使用某一节点：

1. **Min-Latency（保持不变）**：当前可行MEC集合中取单次端边协同服务时延 `d_coll_ms` 最小者；`argmin d_coll_ms`。不考虑未来动作/成功标签/轨迹。保留原实现与既有Val轨迹（完整性与配置核验后复用）。
2. **Max-Quality（本次修正为 Max-Quality-Pure / Max-Quality-RandomTie）**：当前可行MEC集合中先取专家质量先验最高的全部MEC：
   - 若最高质量MEC唯一，直接选择；
   - 若有多个最高质量MEC，在这些MEC中均匀随机选择，**不再使用时延、传输速率、距离、能量、预测器或未来表现作次级选择**；
   - 随机数由 `sha256(f"{seed}|{task_id}|{decision_step}")` 生成独立 `np.random.default_rng`，Seed=42；只依赖全局Seed、任务ID和该任务决策步号，不依赖并行调度/任务顺序/断点恢复。选择集合按节点索引升序后取均匀下标。
   - 覆盖/时延/能量可行性约束仍保留（约束不是额外优化目标）。
   - 专家质量使用现有Stage 14专家池的Dev Macro-F1质量先验（`pool.quality[model_type]`），不使用Val-Seen/Val-Unseen真实成功率。
   - 旧版Max-Quality（质量优先、时延次级）代码与历史结果保留作为历史对照，不覆盖。
3. **Weighted05（保持不变）**：当前可行MEC集合上对质量与单次时延分别Min-Max归一化，最大化 `0.5*q_norm + 0.5*(1-d_norm)`；若所有候选质量相同或时延相同，相应归一化置0，避免除零/NaN（沿用原实现）。

## 2. 公平性检查

- 三种固定策略与五种DRL使用同一MEC部署、同一Stage14r专家池/权重、同一候选表、同一可行性掩码、同一导航环境、服务时延定义、成功判定、最大步数、能量预算与任务集合。
- 固定策略仅访问当前决策时刻信息：当前候选表（`candidate_table()`返回的候选模型类型/距离/时延/覆盖/deadline/能量/feasible）与Stage14质量先验；不调用专家真实导航结果、未来任务标签、Val/Unseen成功率或DRL预测器输出（Max-Quality-Pure不使用预测器/时延平局）。
- 历史Min-Latency与Weighted05逐任务日志复用前将做完整性（2498/2826唯一、无缺失/重复/额外）、任务顺序、策略实现一致性核验；Max-Quality-Pure不使用旧Max-Quality逐任务结果，必须重新执行完整Val-Seen/Val-Unseen轨迹。
- 所有固定策略与DRL统一按K7-D奖励公式 `G=0.3S+0.7(1-D/80000)` 评价；K7-D奖励不依赖历史SR分母，固定策略轨迹不依赖奖励/历史SR状态。

## 3. 代码路径与smoke

- 新评测器 `k7d_eval.py` 保留 `min_latency`、`max_quality`（旧规则参照）与新增 `max_quality_pure`；`weighted05` 最小必要正确性保持不变。
- Smoke（Val-Seen前3条，`--policy max_quality_pure`）：在线/离线奖励差≤2.2e-16；动态历史SR上下文记录与前序任务成功一致（0.5→0.5238→0.5455）；专家/节点选择记录正常；完整Val-Seen/Val-Unseen正式评测已启动（`fixed_max_quality_pure`独立目录，不覆盖旧Max-Quality日志）。
