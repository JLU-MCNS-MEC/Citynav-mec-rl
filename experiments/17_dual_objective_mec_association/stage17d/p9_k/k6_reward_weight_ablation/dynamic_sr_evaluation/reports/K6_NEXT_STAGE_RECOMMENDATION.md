# K6 动态历史SR阶段下一步研究建议

生成时间：2026-12-16 06:41。

1. 闭环最优结果概览：K6-B Val-Seen {'reward': 'min_latency', 'sr': 'max_quality', 'e2e': 'SAC', 'sr_e2e': 'min_latency'}；K6-B Val-Unseen {'reward': 'min_latency', 'sr': 'max_quality', 'e2e': 'min_latency', 'sr_e2e': 'min_latency'}；K6-D Val-Seen {'reward': 'weighted05', 'sr': 'max_quality', 'e2e': 'min_latency', 'sr_e2e': 'min_latency'}；K6-D Val-Unseen {'reward': 'min_latency', 'sr': 'max_quality', 'e2e': 'min_latency', 'sr_e2e': 'min_latency'}。固定策略仍在多数指标占优，DRL尚未在全部四指标上稳定超越简单固定关联。
2. 奖励函数方向：K6-B/K6-D权重差异与动态历史SR协议带来的变化小于策略/算法差异；建议暂不继续扩展新奖励机制或更多权重扫描，优先分析终止/停止行为与信用分配。
3. 状态空间与专家适用性预测：单步诊断确认历史SR通道会影响动作/专家选择，说明状态通道被模型使用；后续可在不改变实验公平性的前提下研究专家适用性特征、可靠性预测与不确定性感知停止策略。
4. 多Seed复现：当前全部结论基于Seed=42；若要比较算法/配置优劣，建议对K6-B与K6-D代表算法做多Seed复现后再下统计结论。
5. 164维状态：本次无证据支持恢复164维消融；暂不启动，待状态空间研究形成明确假设。
6. 不自动启动K8；本次所有历史固定0.5结果保留，新旧协议文件已独立命名。

