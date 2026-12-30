# K12-Joint-A Acceptance Checklist

Generated: 2026-12-30 17:18:26 | status: **pre_push_acceptance_ready_pending_GitHub_verify**

- [x] 六算法配置与指定正式基线一致
- [x] 六算法使用原1000任务×4完整轮（原映射前4000条；用户将目标由6000调整为4000）
- [x] 六算法均从Episode 0随机初始化（seed=42，无历史权重/replay/optimizer）
- [x] 六算法全部达到4000 episode（用户指令目标4000）
- [x] 共24000条完整episode记录
- [x] 无重复、缺失或错误拼接（episode连续1..4000且task序列与官方mapping前4000条一致）
- [x] PPO、SAC、DDPG、TD3连续资源动作正确（tanh+条件可行区间映射并经梯度/smoke验证）
- [x] DQN、DDQN为240维离散联合动作（10×4×6）
- [x] Standard DQN与Double DQN实现正确（目标规则差异测试PASS）
- [x] 159维K11-A状态空间已核验（参考资源特征+联合节点mask语义审计）
- [x] 实际功率/带宽影响通信速率、噪声功率随带宽变化、服务时延与UAV能耗正确更新
- [x] 联合动作满足原物理可行性要求（400ms/覆盖/剩余能量；训练逐步审计）
- [x] K10-A奖励函数保持不变（全量24000 ep逐条复算一致）
- [x] 未引入平均资源约束及额外惩罚（无功率/带宽惩罚，无Lagrange，无新奖励项）
- [x] 未开展Dev-300或Val-Seen/Val-Unseen/Test闭环评测（本阶段仅训练）
- [x] 完成功率和带宽饱和率诊断（8个500-ep窗口、步级/任务级/成功失败分解、可行界压缩区分）
- [x] 完成确定性策略离线前向诊断（固定训练状态样本，无额外导航任务）
- [x] 完成相同状态下固定资源反事实分析（Actual/Historical/Max/Min，仅离线同状态；全4000训练步）
- [x] 完成新旧六算法逐项对比（固定资源 vs 联合优化，匹配Ep3501–4000，逐算法不按均值判断）
- [x] 完成全部10组图表（Figure1-10 + PNG/PDF）
- [x] 原始绘图数据与可复现代码完整（每图source CSV+脚本+300dpi PNG+PDF）
- [x] 原始逐步日志/状态/checkpoint保留服务器并生成路径大小SHA清单
- [x] 最终报告完成（结论先行，回答20问，训练/闭环口径明确）
- [x] checkpoint路径及SHA清单完整（每算法last.pt + stage_500..4000）
- [x] 最终验收/审计/清单/复现交付物齐全（final_status + REPRODUCE + 顶层最终报告）
- [ ] GitHub推送成功并完成远端验证（Stage0-5/5b）
- [x] 无遗留异常及重复训练进程
