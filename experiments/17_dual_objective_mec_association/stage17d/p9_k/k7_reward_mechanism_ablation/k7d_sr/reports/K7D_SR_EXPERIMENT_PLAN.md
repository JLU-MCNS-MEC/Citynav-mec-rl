# K7-D-SR 实验计划

实验：K7-D-SR（MEC Expert Closed-Loop SR Quality Prior Ablation），在K7-D全部完成后开展；不重训/不修改K7-D五DRL与任何专家权重。

## Phase 0（已完成/持续核验）
- 同步代码与K7-D状态，核验五专家checkpoint SHA与Macro-F1；审计Dev-300与DRL/专家/预测器/Val任务重叠；确认无历史符合要求的专家Dev闭环结果；冻结Dev-300校准决策与配置。
## Phase 1 五专家独立闭环导航评测
- 固定Dev-300 300条，expert-only（每任务全程固定专家，移除MEC通信/部署可行性影响，保留相同感知/历史/视觉/目标/动作/运动/碰撞/越界/STOP/200步）；五专家各300条，3卡并行；输出逐任务journal与统计。
- 计算 Q_SR(m)=成功数/300，生成并冻结 K7D_EXPERT_SR_PRIOR.json、K7D_EXPERT_SR_MANIFEST.json、K7D_EXPERT_QUALITY_PRIOR_COMPARISON.csv 与 K7D_EXPERT_CLOSED_LOOP_EVALUATION.md 及对比图。
## Phase 2/3 新固定策略
- Max-Quality-SR：可行集中Q_SR最高；平局在最优候选中按 sha256(seed=42|task_id|decision_step) 均匀随机，无时延次级排序；不选不可行节点。
- Weighted05-SR：可行集内Q_SR与d_coll分别Min-Max归一化（分母0置0），argmax 0.5*q_norm+0.5*(1-d_norm)，其余规则继承Weighted05-F1。

## Phase 4 代码审计与单元测试
- 五种策略相同可行集/环境/部署/时延定义/专家权重/终止条件；单元测试覆盖F1/SR最高不一致、最高SR平局、最高SR专家不可行、SR/时延归一化分母0、空可行集、单可行集、相同输入种子复现。
## Phase 5 新增正式闭环评测
- 四组完整连续任务流：Max-Quality-SR 与 Weighted05-SR 各 Val-Seen 2498 + Val-Unseen 2826（总10648条）；3卡并行调度，完整非分片，逐任务journal、K7-D奖励在线/离线一致。
## Phase 6/7 指标与十策略对比
- 统一K7-D奖励 G=0.3S+0.7(1-D/80000) 与四指标；核验线性恒等式与逐任务正确性；复用K7-D五DRL+Min-Latency+Max-Quality-F1+Weighted05-F1（Max-Quality-F1为修正纯质量版）先验证兼容性。
## Phase 8 绘图
- 专家Macro-F1 vs闭环SR柱形图（带数值与排名变化）；Val-Seen/Val-Unseen十策略四指标2×2图（统一顺序/颜色/单位，标数值）；F1 vs SR质量先验专项消融图；专家/节点选择、步数、单步时延、Regret、失败原因分析；统一颜色，PNG≥300dpi+PDF，保留K7-D八策略图不覆盖。
## Phase 9 报告与交付
- 生成 K7D_EXPERT_QUALITY_PRIOR_REPORT.md、K7D_EXPERT_SR_BASELINE_REPORT.md、K7D_SR_VAL_SEEN_RESULTS.md、K7D_SR_VAL_UNSEEN_RESULTS.md、K7D_F1_VS_SR_ABLATION_REPORT.md、K7D_TEN_METHODS_COMPARISON_REPORT.md、K7D_SR_FINAL_REPORT.md（回答17问）、K7D_SR_COMPLETION_MANIFEST.json；阶段化Git提交推送并远程验证；全部完成后停止本次专属自动化。
## 资源与监控
- 复用3×RTX 5090；不得影响其他用户进程；作业队列持久化/断点恢复；每30分钟汇报阶段、进度、ETA、GPU占用/其他用户任务、异常与GitHub状态；45分钟无汇报触发诊断/修复；专用tmux+monitor/watchdog/queue/push/cron。

