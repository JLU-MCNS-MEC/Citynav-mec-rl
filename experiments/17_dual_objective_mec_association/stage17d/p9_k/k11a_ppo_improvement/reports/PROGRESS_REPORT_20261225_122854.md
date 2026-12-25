# K11-A PPO 改进实验自动进展报告

【当前时间】2026-12-25 12:28:54
【累计运行时间】0.51 h（30.5 min）
【当前实验阶段】training；阶段完成计数 train 0/3, dev300 0/3, val_seen 0/3

【训练进度】
- K11-A-PPO-A: - / 6000 Episode; status=pending; Reward M100=None; SR M100=None; Successful Step Latency M100=None; Physical ranking loss=None; Same-expert regret=None; 预计训练完成 ETA=None s
- K11-A-PPO-B: 680 / 6000 Episode; status=running; Reward M100=0.6813927734969105; SR M100=0.51; Successful Step Latency M100=118.10382640503269; Prior agreement rate=0.23529411764705882; Residual norm=1.2745937266104688; 预计训练完成 ETA=14005.068808485481 s
- K11-A-PPO-C: 710 / 6000 Episode; status=running; Reward M100=0.5779252892108384; SR M100=0.55; Successful Step Latency M100=163.05321601237893; Success Critic loss=0.08383263554424047; Latency Critic loss=0.0012714967779174913; Combined EV=0.3844066058872381; 预计训练完成 ETA=13268.975072061512 s

【Dev-300 C1 筛选】
- K11-A-PPO-A: 已完成候选 0/11；最佳当前 checkpoint=None；选中=None；ETA=None s
- K11-A-PPO-B: 已完成候选 0/11；最佳当前 checkpoint=None；选中=None；ETA=None s
- K11-A-PPO-C: 已完成候选 0/11；最佳当前 checkpoint=None；选中=None；ETA=None s

【Val-Seen 测试】
- K11-A-PPO-A: 0/2498 任务；done=False；average reward=None; SR=None; successful single-step latency=None; SLE=None; ETA=None s
- K11-A-PPO-B: 0/2498 任务；done=False；average reward=None; SR=None; successful single-step latency=None; SLE=None; ETA=None s
- K11-A-PPO-C: 0/2498 任务；done=False；average reward=None; SR=None; successful single-step latency=None; SLE=None; ETA=None s

【GPU 使用情况】
- GPU0: util=83.0% mem=29995/32607MiB free=2116MiB temp=45.0C; ours=[]; others=[(3486793, '/usr/share/rustdesk/rustdesk', 557), (3731718, 'VLLM::EngineCore', 19678), (3832670, '/home/qiuyh/miniconda3/envs/r015-qwen35/bin/python', 3992), (3903378, '/data/qiuyh/Handoff-Evo-3/esar_maps/UEPackage/aotai2800/Linux/aotai2800/Binaries/Linux/aotai2800-Linux-Shipping', 5661)]
- GPU1: util=91.0% mem=30219/32607MiB free=1893MiB temp=53.0C; ours=[(3867046, 8150)]; others=[(2737470, '/home/qiuyh/miniconda3/envs/openflyv2-eval/bin/python3.10', 22048)]
- GPU2: util=89.0% mem=30901/32607MiB free=1211MiB temp=58.0C; ours=[(3867048, 8148)]; others=[(859489, '/usr/libexec/gnome-remote-desktop-daemon', 506), (2737471, '/home/qiuyh/miniconda3/envs/openflyv2-eval/bin/python3.10', 22048)]

【预计完成时间】
- K11-A-PPO-A: 训练 ETA=None s；Dev-300 ETA=None s；Val-Seen ETA=None s
- K11-A-PPO-B: 训练 ETA=14005.068808485481 s；Dev-300 ETA=None s；Val-Seen ETA=None s
- K11-A-PPO-C: 训练 ETA=13268.975072061512 s；Dev-300 ETA=None s；Val-Seen ETA=None s
- 全部实验及 GitHub 推送最终 ETA：将在三组训练/Dev-300/Val-Seen 完成后按实际吞吐动态更新（当前阶段=training）

【异常与修复记录】
- watchdog: {"time": "2026-12-25 12:28:45", "epoch": 1798172925.1320474, "pid": 3867076, "full_checks": 7, "own_processes": [{"pid": 3867046, "cmd": "/home/zhangty/envs/citynav-mec/bin/python -I /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_improvement/scripts/imp_train.py --variant B --episodes 6000 --seed 42 --device cuda:0 --out /data/citynav_mec/runs/p9_k/k11a_ppo_improvement/runs/B --save-every 100"}, {"pid": 3867048, "cmd": "/home/zhangty/envs/citynav-mec/bin/python -I /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_improvement/scripts/imp_train.py --variant C --episodes 6000 --seed 42 --device cuda:0 --out /data/citynav_mec/runs/p9_k/k11a_ppo_improvement/runs/C --save-every 100"}, {"pid": 3884435, "cmd": "/bin/bash -c source /home/zhangty/.claude/shell-snapshots/snapshot-bash-1797670219968-1u6w20.sh 2>/dev/null || true && \\builtin shopt -u extglob 2>/dev/null || true && { \\builtin unalias -- 'which'; \\builtin unset -f -- 'which'; } >/dev/null 2>&1 || true && { \\builtin unalias -- 'unsetenv'; \\builtin unset -f -- 'unsetenv'; } >/dev/null 2>&1 || true && eval '/
- ops: {"time": "2026-12-25 12:28:54", "epoch": 1798172934.2658076, "pid": 3884438, "stage_status": "alive"}

【GitHub 步态】
- {"last_stage": 1, "last_commit": "97eafe39656f01e0992ef6086f32cbc23cce0b29", "remote_verified": true, "time": "2026-12-25 12:05:51", "skipped": null, "stages": {"1": {"commit": "97eafe39656f01e0992ef6086f32cbc23cce0b29", "pushed": true, "remote_verified": true, "files_count": 0, "message": "stage1: K11-A PPO improvement A/B/C code, configs, unit/smoke tests and baseline audit", "remote_commit": "97eafe39656f01e0992ef6086f32cbc23cce0b29", "checked_files": [{"path": "experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_improvement/configs/config.json", "bytes": 6073, "local_sha256": "e010e3c6cb395415c4c2b71584f230b575fcfb3f9ad19a1ff2eb8cf81e2b9736", "remote_sha256": "e010e3c6cb395415c4c2b71584f230b575fcfb3f9ad19a1ff2eb8cf81e2b9736", "match": true, "source": "api_contents"}, {

说明：以上均为真实进程/日志/GPU 扫描值；未完成阶段不伪造结果。
