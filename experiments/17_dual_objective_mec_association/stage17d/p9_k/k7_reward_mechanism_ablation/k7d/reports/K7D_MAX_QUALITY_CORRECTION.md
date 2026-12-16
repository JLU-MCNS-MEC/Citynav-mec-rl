# Max-Quality 策略修正说明（旧版 vs Max-Quality-Pure）

日期：2026-12-16。

## 1. 旧版实现（历史保留）

历史 `choose_fixed` 的 `max_quality`：

`m* = argmax_{(q_i, -d_i)}`，即先取专家质量最高，若多个MEC质量相同再取服务时延最小者。

该实现实际是“质量优先、时延次级优化”的字典序策略，并非纯Max-Quality。

## 2. 新版 Max-Quality-Pure 规则

- 可行集合 `F` 中 `q_max = max_{i∈F} q_i`（q_i为Stage14专家池质量先验 `pool.quality[model_type]`）。
- 平局集合 `T = {i∈F | q_i = q_max}`（按节点索引升序）。
- 若 `|T|=1`：选择该唯一MEC。
- 若 `|T|>1`：`T` 中等概率均匀随机选一个MEC（`int(rng.integers(0,len(T)))`）。
- 平局随机数：`rng = np.random.default_rng(int.from_bytes(sha256(f"{seed}|{episode_id}|{decision_step}").digest()[:8], "little"))`，全局Seed=42；不依赖服务的其他属性、预测器输出、任务顺序、并发调度或断点恢复。
- 不得使用时延/上行速率/通信距离/剩余能量/未来导航表现作为平局选择依据；覆盖、时延、能量可行性约束仍保留。
- 不修改Min-Latency与Weighted05；旧版Max-Quality代码和历史结果保留，新策略目录/方法名使用 `max_quality_pure`，报告简称Max-Quality时明确说明已取消时延次级优化。

## 3. 验证计划与结果入口

- 单元/确定性验证：同seed、task_id、decision_step的平局选择在重复运行/不同顺序/恢复后一致；待新Max-Quality-Pure完整Val-Seen与Val-Unseen评测完成后，与旧版Max-Quality历史逐任务结果按同一K7-D奖励公式对比SR、平均累积E2E、SR加权E2E、K7-D平均奖励、平均步数、专家/节点选择、单步服务时延、失败类型分布。
- 结果报告：`K7D_MAX_QUALITY_OLD_VS_NEW.md` 与 `K7D_FIXED_STRATEGIES_COMPARISON.md`（评测完成后生成）。
## 4. 平局确定性/可行性单元测试（2026-12-16）

- `k7d/tests/test_maxq_pure_ties.py` 通过（`ALL_MAXQ_PURE_TIETEST_PASSED`）：相同seed/task_id/decision_step重复调用完全一致且结果落在最高质量平局集合；在其他任务调用穿插后结果不变（不依赖执行顺序/全局RNG流/断点恢复）；存在纯随机平局选择非最低时延节点的情况（区别于旧版字典序）；不可行节点绝不会被选择；无可行MEC返回None；Min-Latency仍选最低时延；Weighted05在质量/时延全相等时无除0/NaN并返回可行节点。
- 独立smoke输出：`/data/citynav_mec/runs/p9_k/k7d_smoke/val_seen/smoke_fixed_max_quality_pure/journal.jsonl`（3任务成功，reward_online≈offline diff≤2.2e-16，动态sr_base_start按任务更新）；完整Val-Seen/Val-Unseen评测结果见 `K7D_MAX_QUALITY_OLD_VS_NEW.md`。
