

<!-- report 2027-01-02 10:46:54 -->
【K12-Joint-DDPG-H2-Diagnostic 30分钟进展报告】

1. 当前北京时间：2027-01-02 10:46:54
2. 六项诊断完成度：
   - D0 数据/配置/环境审计=100.0%; D1 同专家最低时延选择=100.0%; D2 同专家时延遗憾=100.0%; D3 Critic Q排序=100.0%; D4 跨专家动作等价=100.0%; D5 反事实经验构造=100.0%; D6 DDPG-D坍塌=100.0%
   - 其他：Figure1-8与源数据=100.0%; 最终报告=100.0%; 最终验收=0.0%
3. 已完成checkpoint数量：36/36（H2/C/D各12个stage checkpoint在共同冻结H2状态集上的确定性Actor评估；不计读取/审计的原始checkpoint）
4. 已读取真实任务数量：6000/6000 个历史训练episodes（1000任务×6轮）；离线选中重放的历史episodes=36；H2 union 状态覆盖Ep1-6000
5. 已处理状态数/剩余状态数：verification/states processed=412435；主全量冻结H2状态 412435；剩余=0（含诊断1/2/3/5全量及诊断4/5子集）
6. 当前GPU编号及任务分配：GPU0/1/2并行诊断（D1/D2物理与统计CPU优先；D3使用GPU1；D4/D5历史重放与专家前向GPU0/1/2；D6使用空闲GPU）；当前自有进程：{"0": [], "1": [], "2": []}
7. 三张GPU利用率：GPU0=86.0%; GPU1=77.0%; GPU2=86.0%
8. 显存使用量与剩余显存：GPU0=14622.0/32607.0MiB, 剩余17490.0MiB; GPU1=8325.0/32607.0MiB, 剩余23787.0MiB; GPU2=14299.0/32607.0MiB, 剩余17813.0MiB
9. CPU及系统内存：loadavg=[35.1513671875, 36.37255859375, 34.5634765625]；内存可用=49.70 GiB / 总=94.11 GiB；CPU数=96
10. 当前处理速度 states/s：Pending（不估填）
11. H2当前同专家最低时延选择率：86.09%（last500 Ep5501-6000 n_eff>=2 口径；micro）
12. H2当前同专家平均时延遗憾：4.234 ms（同窗口 n_eff>=2 micro）
13. Critic当前Q值排序一致率：57.98%（H2 checkpoint6000 online Critic，历史候选集可比对；目标Critic见D3报告）
14. 当前Actor-Critic一致率：55.25%（checkpoint6000线上Critic，Actor自身确定性动作/资源候选集，n_eff>=2）
15. 同导航动作潜在时延优化空间：Pending ms（mean regret, diagnosis4样本；Pending若未完成）
16. 反事实转移重建成功比例：100.00%（A类子集cf_ok/feasible；全量A/B/C/D分类见D5）
17. DDPG-D早期饱和诊断进度：500（Ep500最早保存checkpoint已坍塌=[500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000]）
18. 异常/修复/缺失数据：watchdog_stuck_min=0.0 alerts=0; recovery_entries=1；缺失数据严格按DATA_AVAILABILITY标注，无伪造
19. 各项诊断独立预计完成时间：
20. 全部诊断预计完成北京时间：Pending（依据真实剩余计算与状态动态更新；无估计值替代）
21. GitHub推送及远端核验状态：{"last_stage": "Stage4", "last_commit": "1669112c24e846847c15050c3856b29c372a700f", "remote_verified": true, "time": "2027-01-02 10:45:53"}



<!-- report 2027-01-02 10:48:55 -->
【K12-Joint-DDPG-H2-Diagnostic 30分钟进展报告】

1. 当前北京时间：2027-01-02 10:48:55
2. 六项诊断完成度：
   - D0 数据/配置/环境审计=100.0%; D1 同专家最低时延选择=100.0%; D2 同专家时延遗憾=100.0%; D3 Critic Q排序=100.0%; D4 跨专家动作等价=100.0%; D5 反事实经验构造=100.0%; D6 DDPG-D坍塌=100.0%
   - 其他：Figure1-8与源数据=100.0%; 最终报告=100.0%; 最终验收=100.0%
3. 已完成checkpoint数量：36/36（H2/C/D各12个stage checkpoint在共同冻结H2状态集上的确定性Actor评估；不计读取/审计的原始checkpoint）
4. 已读取真实任务数量：6000/6000 个历史训练episodes（1000任务×6轮）；离线选中重放的历史episodes=36；H2 union 状态覆盖Ep1-6000
5. 已处理状态数/剩余状态数：verification/states processed=412435；主全量冻结H2状态 412435；剩余=0（含诊断1/2/3/5全量及诊断4/5子集）
6. 当前GPU编号及任务分配：GPU0/1/2并行诊断（D1/D2物理与统计CPU优先；D3使用GPU1；D4/D5历史重放与专家前向GPU0/1/2；D6使用空闲GPU）；当前自有进程：{"0": [], "1": [], "2": []}
7. 三张GPU利用率：GPU0=78.0%; GPU1=78.0%; GPU2=86.0%
8. 显存使用量与剩余显存：GPU0=14504.0/32607.0MiB, 剩余17608.0MiB; GPU1=13929.0/32607.0MiB, 剩余18183.0MiB; GPU2=14284.0/32607.0MiB, 剩余17828.0MiB
9. CPU及系统内存：loadavg=[30.96484375, 35.421875, 34.51611328125]；内存可用=44.94 GiB / 总=94.11 GiB；CPU数=96
10. 当前处理速度 states/s：最终阶段（无活动计算，诊断已完成）（不估填）
11. H2当前同专家最低时延选择率：86.09%（last500 Ep5501-6000 n_eff>=2 口径；micro）
12. H2当前同专家平均时延遗憾：4.234 ms（同窗口 n_eff>=2 micro）
13. Critic当前Q值排序一致率：57.98%（H2 checkpoint6000 online Critic，历史候选集可比对；目标Critic见D3报告）
14. 当前Actor-Critic一致率：55.25%（checkpoint6000线上Critic，Actor自身确定性动作/资源候选集，n_eff>=2）
15. 同导航动作潜在时延优化空间：41.385 ms（mean regret, diagnosis4样本；Pending若未完成）
16. 反事实转移重建成功比例：100.00%（A类子集cf_ok/feasible；全量A/B/C/D分类见D5）
17. DDPG-D早期饱和诊断进度：已完成（最早保存已坍塌checkpoint=500；坍塌checkpoint列表=[500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000]）
18. 异常/修复/缺失数据：watchdog_stuck_min=0.0 alerts=0; recovery_entries=2；缺失数据严格按DATA_AVAILABILITY标注，无伪造
19. 各项诊断独立预计完成时间：全部已完成
20. 全部诊断预计完成北京时间：已完成
21. GitHub推送及远端核验状态：{"last_stage": "Stage5", "last_commit": "930aa5e6ddbc9d63e229a681a0a95e865cddf12a", "remote_verified": true, "time": "2027-01-02 10:48:27"}

