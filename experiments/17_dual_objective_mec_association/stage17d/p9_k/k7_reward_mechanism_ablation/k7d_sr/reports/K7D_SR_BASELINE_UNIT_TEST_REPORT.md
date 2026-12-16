# K7-D-SR 新增策略单元测试报告（Phase 4）

日期：2026-12-16 15:58:57。测试命令：`python -I k7d_sr/tests/test_new_policies.py`。

- 执行返回码：0；输出：`ALL_K7D_SR_NEW_POLICY_TESTS_PASSED`；通过：**True**。

## 覆盖用例

1. F1最高专家与SR最高专家不一致：max_quality_f1选F1最高专家(ts)，max_quality_sr选SR最高专家(small)，证明两者使用不同质量来源。
2. 多个MEC具有相同最高专家SR：平局在最高SR可行节点中按确定性 `sha256(seed|task_id|decision_step)` 均匀随机选择；测试验证高/低时延平局节点均被选择（非按时延偏置），重复调用一致。
3. 最高SR专家当前不可行：从可行集合选次高SR专家（不选不可行节点）；只保留更低SR可行专家时继续选可行最高SR。
4. SR质量归一化分母为0：所有可行节点同SR，Weighted05-SR不除零/NaN，退化为选择最低时延节点。
5. 时延归一化分母为0：所有可行节点同时延，Weighted05-SR不除零/NaN，退化为选择最高SR节点。
6. 可行MEC集合为空：五种策略全部返回None。
7. 只有一个可行MEC：五种策略全部返回该唯一节点。
8. 相同输入与随机种子可复现相同选择结果；不同任务/步号间穿插调用不影响结果（局部独立RNG，支持断点恢复）；不同seed改变平局抽样且仍在最优集合。
9. Manual公式核对：Min-Latency argmin；Weighted05-SR与Weighted05-F1按归一化公式手工计算一致；max_quality_f1与K7-D原始 `max_quality_pure`随机平局实现逐样本一致。
10. SR先验缺失时max_quality_sr/weighted05_sr抛错拒绝运行（防止意外无先验）。

## 结论

- 所有测试通过=True；代码可用于正式闭环评测。

