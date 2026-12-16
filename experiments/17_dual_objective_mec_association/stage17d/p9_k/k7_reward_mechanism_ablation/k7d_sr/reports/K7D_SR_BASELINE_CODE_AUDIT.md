# K7-D-SR 新增策略代码审计（Phase 4）

日期：2026-12-16 15:58:59。代码：`k7d_sr/scripts/k7d_sr_eval.py`（基于K7-D `k7d_eval.py`的K7-D动态历史SR状态协议与固定分母奖励，新增SR质量先验策略）；K7-D历史代码与结果未修改。

## 1. 五种固定关联策略数学定义与实现审计

1. **Min-Latency**：可行集合内 `argmin d_coll_ms`；与历史Min-Latency一致，无其他项。
2. **Max-Quality-F1**：可行集合内 `argmax Macro-F1(model_type)`；多个最高质量可行MEC时在最优候选中用 `sha256(f"{seed}|{task_id}|{decision_step}")` 初始化独立 `np.random.default_rng` 均匀随机选择，`seed=42`；不使用任何时延/速率/距离/能量/预测器/未来信息作次级排序；继承K7-D修正后的纯Max-Quality随机平局规则（非旧字典序版）。
3. **Max-Quality-SR**：可行集合内 `argmax Q_SR(model_type)`（Q_SR来自已冻结的独立闭环导航SR先验JSON）；平局规则与随机种子机制与Max-Quality-F1逐字一致；若最高质量专家当前不可行，则在当前可行集合中选择Q_SR最高者，不强制选择不可行节点；所有MEC不可行时返回None并按统一终止协议处理。
4. **Weighted05-F1**：可行集合内分别对Macro-F1与 `d_coll_ms` Min-Max归一化（仅一个值或极差为0时对应归一化置0），`argmax [0.5*q_norm + 0.5*(1-d_norm)]`；平局/极差处理继承原Weighted05-F1实现。
5. **Weighted05-SR**：与Weighted05-F1完全相同的归一化、权重0.5/0.5、极差为0置0、np.argmax确定性平局规则，仅质量输入替换为冻结 `Q_SR(model_type)`。

## 2. 公平性与防泄漏检查

- 五种策略共用同一评测器环境 `k_common.K2Env`/Stage17 `EpisodeEnv17`、同一 `env500.json` 配置、同一MEC部署文件、同一10候选MEC/可行性掩码（覆盖/时延/能量约束）、同一专家权重（stage14r五checkpoint，SHA256逐项匹配）、同一单次服务时延定义、同一导航环境/运动/碰撞/越界/STOP(20m)/200步判定。
- 固定策略每导航决策步重新调用 `choose_fixed` 选择MEC（不是每条任务只选择一次）；Max-Quality-SR/Weighted05-SR只读取冻结先验文件（启动时校验 `frozen=true`、五专家键齐全、且 `no_val_seen_or_val_unseen_used=true`），不读取当前任务未来轨迹、真实成功标签或动态历史SR作为质量先验；历史SR仅存在于状态通道/日志，不进入K7-D奖励分母。
- `weighted05_sr` 的SR质量只来自专家先验，不由当前任务或Val历史在线更新；先验文件运行期间只读，journal记录prior_sha256/prior_frozen。

## 3. 原Weighted05特殊情形继承

- 所有可行候选Q_SR相同 → `q_norm=0`（不除零/NaN）；所有可行候选时延相同 → `d_norm=0`；两者都相同 → 所有评分0.5，`np.argmax`取可行列表首个（确定性，无NaN）；
- 仅一个可行MEC → Min-Max归一化置0且唯一候选被选；无可行MEC → 返回None，env统一终止并按K7-D奖励协议记录。

## 4. 结论

- 代码实现与数学定义一致；未修改Min-Latency/旧Weighted05-F1/K7-D五DRL/K7-D历史结果。单元测试结果见 `K7D_SR_BASELINE_UNIT_TEST_REPORT.md`。

