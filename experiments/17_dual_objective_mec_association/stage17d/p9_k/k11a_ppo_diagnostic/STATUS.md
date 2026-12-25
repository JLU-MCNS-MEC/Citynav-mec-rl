# K11-A-PPO-Diagnostic STATUS

- 生成时间：2026-12-25 10:07:14
- 累计运行：0.21 h；总体阶段进度：16.7%（1/6）
- 轨迹任务：566/3000（18.9%）；活跃轨迹 worker：3
- 分支状态：{}
- 异常/修复：{"time": "2026-12-25 10:06:45", "epoch": 1798164404.974365, "pid": 3625972, "ops_pid": 3625736, "ops_alive": true, "ops_heartbeat_age_sec": 1.4402415752410889, "report_age_sec": 437.07941150665283, "anomalies": ["log pattern 'CUDA out of memory' in seml_ep6000_s42.log tail", "log pattern 'CUDA out of memory' in det_ep1000_s42.log tail", "job det_ep2000_s42 inactive with journal age 29969406.7min", "job det_ep3000_s42 inactive with journal age 29969406.7min", "job det_ep4000_s42 inactive with journal age 29969406.7min", "job det_ep5000_s42 inactive with journal age 29969406.7min", "job stoch_ep

## Stages

- S1_audit: DONE
- S2_trajectories: PENDING/RUNNING
- S3_branch: PENDING/RUNNING
- S4_analysis: PENDING/RUNNING
- S5_plots: PENDING/RUNNING
- S6_final_report_push: PENDING/RUNNING

## Jobs

- det_ep1000_s42: 168/300 (56.0%) done=False rate=23.27000047605206
- det_ep2000_s42: 0/300 (0.0%) done=False rate=None
- det_ep3000_s42: 0/300 (0.0%) done=False rate=None
- det_ep6000_s42: 217/300 (72.3%) done=False rate=24.808937252180367
- seml_ep6000_s42: 181/300 (60.3%) done=False rate=24.582710912033107
- stoch_ep6000_s101: 0/300 (0.0%) done=False rate=None
- stoch_ep6000_s102: 0/300 (0.0%) done=False rate=None

## GPU

- GPU0 NVIDIA GeForce RTX 5090: util=74.0%, mem=25132/32607MiB free=6980MiB temp=46.0C; ours=[(3610747, 'det_ep6000_s42', 8180.0), (3610877, 'det_ep1000_s42', 8180.0), (3610813, 'seml_ep6000_s42', 8180.0)]; others=[(3486793, '/usr/share/rustdesk/rustdesk', 557.0)]
- GPU1 NVIDIA GeForce RTX 5090: util=45.0%, mem=22064/32607MiB free=10048MiB temp=52.0C; ours=[]; others=[(2737470, '/home/qiuyh/miniconda3/envs/openflyv2-eval/bin/python3.10', 22048.0)]
- GPU2 NVIDIA GeForce RTX 5090: util=66.0%, mem=22732/32607MiB free=9380MiB temp=54.0C; ours=[]; others=[(859489, '/usr/libexec/gnome-remote-desktop-daemon', 506.0), (2737471, '/home/qiuyh/miniconda3/envs/openflyv2-eval/bin/python3.10', 22048.0)]

## Own processes

- pid=3610747 cmd=`/home/zhangty/envs/citynav-mec/bin/python -I /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_diagnostic/scripts/diag_tr`
- pid=3610813 cmd=`/home/zhangty/envs/citynav-mec/bin/python -I /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_diagnostic/scripts/diag_tr`
- pid=3610877 cmd=`/home/zhangty/envs/citynav-mec/bin/python -I /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_diagnostic/scripts/diag_tr`
