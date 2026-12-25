# K11-A-PPO-Diagnostic STATUS

- 生成时间：2026-12-25 11:07:08
- 累计运行：1.20 h；总体阶段进度：83.3%（5/6）
- 轨迹任务：3000/3000（100.0%）；活跃轨迹 worker：0
- 分支状态：{"set": "formal", "n_states_planned": 100, "n_states_done": 100, "n_branches_done": 2997, "n_branches_planned_estimate": 2997, "parts": 4, "updated_at": "2026-12-25 10:36:54", "total_branches_per_min": 205.5802775321084}
- 异常/修复：{"time": "2026-12-25 11:06:46", "epoch": 1798168006.7081976, "pid": 3625972, "ops_pid": 3665957, "ops_alive": true, "ops_heartbeat_age_sec": 11.611525535583496, "report_age_sec": 405.6173768043518, "anomalies": [], "fixes": [], "own_procs": [], "gpu": {"time": "2026-12-25 11:06:46", "gpus": [{"index": 0, "name": "NVIDIA GeForce RTX 5090", "uuid": "GPU-0b98f1bf-f036-f0ae-f100-c2a7c6cdd55d", "util_pct": 0.0, "mem_used_mib": 21553.0, "mem_total_mib": 32607.0, "mem_free_mib": 10559.0, "temp_c": 30.0}, {"index": 1, "name": "NVIDIA GeForce RTX 5090", "uuid": "GPU-4c6f16c8-9ac9-6f41-8b62-6a8824068cba

## Stages

- S1_audit: DONE
- S2_trajectories: DONE
- S3_branch: DONE
- S4_analysis: DONE
- S5_plots: DONE
- S6_final_report_push: PENDING/RUNNING

## Jobs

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

## GPU

- GPU0 NVIDIA GeForce RTX 5090: util=75.0%, mem=27099/32607MiB free=5013MiB temp=34.0C; ours=[]; others=[(3486793, '/usr/share/rustdesk/rustdesk', 557.0), (3731718, 'VLLM::EngineCore', 19532.0), (3754341, '/home/qiuyh/miniconda3/envs/r015-qwen35/bin/python', 1390.0), (3754700, '/data/qiuyh/Handoff-Evo-3/esar_maps/UEPackage/k2/Linux/k2/Binaries/Linux/k2-Linux-Shipping', 5513.0)]
- GPU1 NVIDIA GeForce RTX 5090: util=53.0%, mem=22064/32607MiB free=10048MiB temp=52.0C; ours=[]; others=[(2737470, '/home/qiuyh/miniconda3/envs/openflyv2-eval/bin/python3.10', 22048.0)]
- GPU2 NVIDIA GeForce RTX 5090: util=52.0%, mem=22748/32607MiB free=9364MiB temp=52.0C; ours=[]; others=[(859489, '/usr/libexec/gnome-remote-desktop-daemon', 506.0), (2737471, '/home/qiuyh/miniconda3/envs/openflyv2-eval/bin/python3.10', 22048.0)]

## Own processes

