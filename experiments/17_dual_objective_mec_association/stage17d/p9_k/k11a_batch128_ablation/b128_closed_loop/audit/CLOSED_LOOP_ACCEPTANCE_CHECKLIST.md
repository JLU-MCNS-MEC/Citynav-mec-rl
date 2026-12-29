# B128 Closed-Loop Acceptance Checklist

Generated: 2026-12-29 21:55:38

- [x] DDQN-B128实际配置核验通过（1000×6、6000 ep、batch128、fixed LR1e-3、hidden3×256、true Double DQN）
- [x] DQN-B128实际配置核验通过（1000×6、6000 ep、batch128、fixed LR1e-3、hidden3×256、Standard DQN target）
- [x] DDPG仍使用D2-B64（未替换为B128）
- [x] 未重复训练已完成的算法
- [x] 两算法共12组Dev-300完整记录且每组均为300条任务
- [x] C1候选范围严格为3500,4000,4500,5000,5500,6000六个指定点
- [x] 两算法均按Dev-300未四舍五入平均奖励选择checkpoint（SLE/SR仅用于平局规则且未用于主选择）
- [x] DDQN-B128完成2498条Val-Seen（无分片、无重复遗漏、audit_pass）
- [x] DQN-B128完成2498条Val-Seen（无分片、无重复遗漏、audit_pass）
- [x] 全部指标可从逐任务记录独立复算（B128 per-task重算与metrics一致；B64 per-task/CSV核验一致）
- [x] SLE两种计算方式一致（SR*(1-0.9*L/400) 与 per-task sum(S_i*R_i)/2498，误差≤1e-7）
- [x] 完成B64与B128闭环效果对比（ΔTrainingReward/ΔAvgReward/ΔSR/ΔL/ΔC/ΔSLE）
- [x] 完成正式六DRL+三固定策略九策略汇总（独立新汇总，未覆盖历史版本）
- [x] 所有图表（Figure1–5及Figure4左右单独高清图）及复现代码完整
- [x] 最终报告已生成
- [ ] GitHub推送及远端验证成功（Stage1/2/3） — pending Stage3 push
- [x] 未影响1500×4正常训练（未暂停/未修改配置，1500×4进程继续运行或按原计划完成）

Overall: PENDING
