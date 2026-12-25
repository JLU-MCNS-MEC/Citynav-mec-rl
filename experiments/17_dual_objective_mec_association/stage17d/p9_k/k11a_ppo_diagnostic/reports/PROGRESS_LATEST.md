# K11-A-PPO-Diagnostic 自动进展报告

【当前时间】2026-12-25 11:00:00
【累计运行时间】1.09 h（65.2 min）

【总体进度】
- 已完成阶段：S1_audit, S2_trajectories, S3_branch, S5_plots
- 正在运行阶段：S4_analysis, S6_final_report_push
- 总体完成百分比：66.7%（4/6）

【Dev-300 进度】
- det_ep1000_s42: 300/300 (100.0%) done=True rate=22.556675744933173
- det_ep2000_s42: 300/300 (100.0%) done=True rate=24.414452176698195
- det_ep3000_s42: 300/300 (100.0%) done=True rate=25.85194702259298
- det_ep4000_s42: 300/300 (100.0%) done=True rate=26.132711747275334
- det_ep5000_s42: 300/300 (100.0%) done=True rate=27.603501753433143
- det_ep6000_s42: 300/300 (100.0%) done=True rate=24.35552594145341
- seml_ep6000_s42: 300/300 (100.0%) done=True rate=25.188070733773838
- stoch_ep6000_s101: 300/300 (100.0%) done=True rate=23.92726023226666
- stoch_ep6000_s102: 300/300 (100.0%) done=True rate=23.910561916709586
- stoch_ep6000_s103: 300/300 (100.0%) done=True rate=26.539977571400176

【反事实分支实验】
- {"set": "formal", "n_states_planned": 100, "n_states_done": 100, "n_branches_done": 2997, "n_branches_planned_estimate": 2997, "parts": 4, "updated_at": "2026-12-25 10:36:54", "total_branches_per_min": 205.5802775321084}

【当前阶段性发现】
- 运行时组件：{"smoke_det_ep6000": {"status": "completed", "completed": 3, "total": 3, "mode": "deterministic", "checkpoint_episode": 6000, "seed": 42, "device": "cuda:0", "pid": 3601781, "updated_at": "2026-12-25 09:57:21", "processed_this_run": 3, "elapsed_sec": 6.670791149139404, "seconds_per_task": 2.2235970497131348, "tasks_per_min": 26.983306173994325, "updated_epoch": 1798163841.0059931, "metrics": {"n": 3, "n_success": 2, "n_failure": 1, "sr": 0.6666666666666666, "sr_pct": 66.66666666666666, "avg_reward": 0.7511274419004542, "success_avg_single_step_latency_ms": 97.5134876592152, "success_avg_cumulative_latency_ms": 6423.984714376803, "sle": 0.5203964351778438, "sle_x100": 52.039643517784384, "swse": 0.5203964351778438, "swse_x100": 52.039643517784384, "sle_formula": 0.5203964351778438, "lcsr_120": 0.0, "success_mean_decision_steps": 61.5, "failure_mean_decision_steps": 66.0, "mean_decision_steps": 63.0, "mean_energy_j": 16693.760907305674, "mean_remaining_energy": 343306.23909269366, "correction_total": 0, "correction_tasks": 0, "both_success": null}, "audit_pass": true}, "det_ep6000_s42": {"status": "completed", "completed": 300, "total": 300, "mode": "deterministic", "checkpoint_episode": 6000, "seed": 42, "device": "cuda:0", "pid": 3610747, "updated_at": "2026-12-25 10:10:48", "processed_this_run": 267, "elapsed_sec": 657.7562742233276, "seconds_per_task": 2.4635066450311895, "tasks_per_min": 24.35552594145341, "updated_epoch": 1798164648.8688471, "metrics": {"n": 300, "n_success": 166, "n_failure": 134, "sr": 0.5533333333333333, "sr_pct": 55.333333333333336, "avg_reward": 0.6906692179480423, "success_avg_single_step_latency_ms": 114.5069677164069, "success_avg_cumulative_latency_ms": 5649.349404040297, "sle": 0.41077215852640675, "sle_x100": 41.07721585264068, "swse": 0.
（未完成统计结果不在此报告中冒充最终结果）

【GPU 状态】
- GPU0 NVIDIA GeForce RTX 5090：利用率 100.0%，显存 22441/32607 MiB，空闲 9671 MiB；本实验PID=[]；其他用户=[(3486793, '/usr/share/rustdesk/rustdesk', 557.0), (3731718, 'VLLM::EngineCore', 21860.0)]
- GPU1 NVIDIA GeForce RTX 5090：利用率 42.0%，显存 22064/32607 MiB，空闲 10048 MiB；本实验PID=[]；其他用户=[(2737470, '/home/qiuyh/miniconda3/envs/openflyv2-eval/bin/python3.10', 22048.0)]
- GPU2 NVIDIA GeForce RTX 5090：利用率 41.0%，显存 22732/32607 MiB，空闲 9380 MiB；本实验PID=[]；其他用户=[(859489, '/usr/libexec/gnome-remote-desktop-daemon', 506.0), (2737471, '/home/qiuyh/miniconda3/envs/openflyv2-eval/bin/python3.10', 22048.0)]

【预计完成时间】
- 当前轨迹阶段 ETA：约 0.0 min（基于当前活跃 worker 速率，动态更新）
- 全部实验 ETA（含分支/分析/图表/报告/推送粗估）：约 30.0 min
- GitHub 最终推送 ETA：约 30.0 min（粗估，完成后以实际为准）

【异常情况及修复记录】
- {"time": "2026-12-25 10:56:46", "epoch": 1798167406.4168901, "pid": 3625972, "ops_pid": 3665957, "ops_alive": true, "ops_heartbeat_age_sec": 27.141724109649658, "report_age_sec": 1632.1972923278809, "anomalies": [], "fixes": [], "own_procs": [], "gpu": {"time": "2026-12-25 10:56:46", "gpus": [{"index": 0, "name": "NVIDIA GeForce RTX 5090", "uuid": "GPU-0b98f1bf-f036-f0ae-f100-c2a7c6cdd55d", "util_pct": 0.0, "mem_used_mib": 576.0, "mem_total_mib": 32607.0, "mem_free_mib": 31536.0, "temp_c": 28.0}, {"index": 1, "name": "NVIDIA GeForce RTX 5090", "uuid": "GPU-4c6f16c8-9ac9-6f41-8b62-6a8824068cba", "util_pct": 44.0, "mem_used_mib": 22064.0, "mem_total_mib": 32607.0, "mem_free_mib": 10048.0, "temp_c": 52.0}, {"index": 2, "name": "NVIDIA GeForce RTX 5090", "uuid": "GPU-0fc51669-72c9-7486-2236-b2f5b48514cb", "util_pct": 48.0, "mem_used_mib": 22732.0, "mem_total_mib": 32607.0, "mem_free_mib": 9380.0, "temp_c": 51.0}], "compute_apps": [{"gpu_index": 0, "pid": 3486793, "process_name": "/usr/share/rustdesk/rustdesk", "used_memory_mib": 557.0}, {"gpu_index": 1, "pid": 2737470, "process_name": "/home/qiuyh/miniconda3/envs/openflyv2-eval/bin/python3.10", "used_memory_mib": 22048.0}, {"gpu_index"

说明：本报告由持久化 ops 进程写入服务器报告目录与实验目录；聊天窗口实时推送取决于会话调度；所有数值均为真实运行状态扫描。
