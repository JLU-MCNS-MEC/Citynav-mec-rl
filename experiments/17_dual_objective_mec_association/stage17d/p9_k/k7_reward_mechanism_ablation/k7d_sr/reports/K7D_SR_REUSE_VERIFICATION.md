# K7-D-SR 历史结果复用核验

日期：2026-12-16 18:27:43。复用K7-D正式闭环结果：5 DRL + Min-Latency + Max-Quality-F1（K7-D标签Max-Quality-Pure，修正纯质量版）+ Weighted05-F1。

- 逐方法重新从原始journal读取并按K7-D公式重算，与K7-D summary逐项比较（奖励/SR/E2E/SR加权E2E/任务数/成功数）一致：**True**（明细 `K7D_SR_REUSE_VERIFICATION.csv`）。
- K7-D最终完成清单 `all_tasks_complete=True`（文件存在=True）；K7-D奖励正确性审计全部通过=True。
- 复用任务集Val-Seen 2498 / Val-Unseen 2826 与本次新增策略完全一致（同一manifest SHA与任务顺序）；同一MEC部署、同一stage14r专家权重SHA、同一环境配置（env500）、同一K7-D奖励公式；K7-D DRL checkpoint SHA未变（未重训/未修改），Min-Latency/Weighted05旧日志已由K7-D审计证明完整且等价，Max-Quality-F1使用修正后的纯质量随机平局版本而非旧字典序版。
- 历史K7-D八策略图/报告未覆盖；本次K7-D-SR所有新文件位于独立目录 `k7d_sr/`。

