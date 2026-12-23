# K11-A SWGA 固定启发式 Val-Seen 完整闭环测试自动进展报告

- 当前时间（北京时间）：2026-12-23 12:52:51（Asia/Shanghai）；触发：final_complete
- 实验阶段：结果统计/绘图/GitHub推送
- 整体进度：SWGA 2498/2498（100.00%）；运行状态=completed

## SWGA 闭环进度
- 已完成任务数：2498 / 2498
- 完成百分比：100.00%
- 当前平均每条任务耗时：2.526 s/task；实测吞吐=23.75 tasks/min
- 当前累计成功任务数：1379（失败 1119）
- 当前临时 SR：55.20% 
- 当前临时平均奖励：0.710155 
- 当前临时成功任务平均单步时延：108.235 ms 
- 当前临时成功任务平均累积时延：5384.75 ms 
- 当前临时 SLE：0.417603（SLE×100=41.7603）

## GPU 状态
- GPU0 NVIDIA GeForce RTX 5090：利用率 0%，显存 已用 28689/32607 MiB（剩余 3423 MiB）；本实验进程：无；其他用户进程：PID 2736598 VLLM::Worker_TP0 28672MiB
- GPU1 NVIDIA GeForce RTX 5090：利用率 0%，显存 已用 28688/32607 MiB（剩余 3424 MiB）；本实验进程：无；其他用户进程：PID 2736599 VLLM::Worker_TP1 28672MiB
- GPU2 NVIDIA GeForce RTX 5090：利用率 0%，显存 已用 642/32607 MiB（剩余 31470 MiB）；本实验进程：无；其他用户进程：PID 859489 /usr/libexec/gnome-remote-desktop-daemon 506MiB

## 预计完成时间（动态）
- 当前闭环测试预计完成：约 0.0 min 后（速率来源：current_measured；历史参考 K11-A RAGA-SR 30.61 tasks/min）
- 全部数据分析预计完成：约 25.0 min 后（含指标重算/Bootstrap/绘图/报告）
- 最终 GitHub 推送预计完成：约 40.0 min 后（含远端核验/验收/清理）

## 当前异常及处理情况
- [2026-12-23 11:00:20] watchdog_restart_ops: pid=3108503 log=/data/citynav_mec/logs/p9_k/k11a_swga_evaluation/ops_restart.log（原因：ops process not alive；处理：relaunch swga_ops.py (does not duplicate active worker)；恢复：True）
- [2026-12-23 12:44:50] swga_final_pipeline_error: RuntimeError: command failed rc=1: /home/zhangty/envs/citynav-mec/bin/python -I /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_swga_evaluation/scripts/swga_analysis.py
STDOUT:
STDERR:Traceback (most recent call last):
  File "/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_swga_evaluation/scripts/swga_analysis.py", line 959, in <module>
    main()
  File "/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_swga_evaluation/scripts/swga_analysis.py", line 917, in main
    behavior = behavior_analysis(ds, metrics_by)
               ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_swga_evaluation/scripts/swga_analysis.py", line 359, in behavior_analysis
    sw["candidate_feasible_count_mean"] = (sum(k * v for k, v in sw["candidate_feasible_hist"].items()) / sw["swga_decisions_total"]) if sw["swga_decisions_total"] else None
                                           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
TypeError: unsupported operand type(s) for +: 'int' and 'str'
（原因：finalize retry；处理：retry after 30s；恢复：False）
- [2026-12-23 12:45:35] swga_final_pipeline_error: RuntimeError: command failed rc=1: /home/zhangty/envs/citynav-mec/bin/python -I /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_swga_evaluation/scripts/swga_analysis.py
STDOUT:
STDERR:Traceback (most recent call last):
  File "/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_swga_evaluation/scripts/swga_analysis.py", line 959, in <module>
    main()
  File "/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_swga_evaluation/scripts/swga_analysis.py", line 917, in main
    behavior = behavior_analysis(ds, metrics_by)
               ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_swga_evaluation/scripts/swga_analysis.py", line 359, in behavior_analysis
    sw["candidate_feasible_count_mean"] = (sum(k * v for k, v in sw["candidate_feasible_hist"].items()) / sw["swga_decisions_total"]) if sw["swga_decisions_total"] else None
                                           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
TypeError: unsupported operand type(s) for +: 'int' and 'str'
（原因：finalize retry；处理：retry after 30s；恢复：False）
- [2026-12-23 12:47:44] swga_final_pipeline_error: KeyError: 'max_actual_formula_error'（原因：finalize retry；处理：retry after 30s；恢复：False）
- [2026-12-23 12:48:37] swga_final_pipeline_error: KeyError: 'max_actual_formula_error'（原因：finalize retry；处理：retry after 30s；恢复：False）

## 说明
- 临时统计直接由当前 journal.jsonl 完整任务行计算，未完成前明确标注【临时值，未完成】；完成后切换为完整审计结果。

