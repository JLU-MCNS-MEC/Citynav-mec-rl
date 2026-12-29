# Batch128 Final Acceptance Checklist

Generated: 2026-12-29 13:35:29

- [x] 三组 Batch128 均 fresh Ep0 seed42（未加载B64权重/优化器/replay/RNG）
- [x] 三组均完整训练6000 episode、history连续1..6000，总计18000条有效记录
- [ ] 网络/固定LR/6000ep/seed配置：hidden3×256；DDQN1e-3、DQN1e-3、DDPG5e-5；batch128 — None
- [x] 单变量证明：B64 vs B128行为配置差异仅batch_size 64→128；无其他超参/网络/reward/task变更
- [ ] 严格复用原1000×6任务/order文件与SHA；episode→task_id映射与三组B64历史全6000条完全一致 — None
- [x] 实际运行Batch=128校验：首更新及后续更新采样张量首维/network/actor-critic/optimizer LR全部通过
- [x] Batch128不执行Dev-300/C1/Val-Seen/Val-Unseen/Test/固定策略闭环
- [x] 最终训练reward严格等于Ep5501–6000原始episode_reward 500条均值（非M100/M150/M200替代）
- [x] Figures C1–C6 300dpi PNG+PDF+source CSV+reproducible script齐全
- [x] 完整per-episode原始/归一化日志、12个per-500窗口统计、DDQN/DQN/DDPG诊断字段及训练导出齐全
- [x] B64与B128历史基线数值由原始日志独立重算（非硬编码抄录）
- [x] 独立最终报告与验收清单已生成
- [ ] GitHub关键交付物推送并远端验证（Stage C0/C1/C2） — pending Stage C2 push/remote verify

Overall: INCOMPLETE
