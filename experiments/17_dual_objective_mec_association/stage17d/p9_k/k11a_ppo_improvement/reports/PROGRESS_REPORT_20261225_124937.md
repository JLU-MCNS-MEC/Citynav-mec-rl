# K11-A PPO 改进实验自动进展报告

【当前时间】2026-12-25 12:49:37
【累计运行时间】0.85 h（51.2 min）
【当前实验阶段】training；阶段完成计数 train 0/3, dev300 0/3, val_seen 0/3

【训练进度】
- K11-A-PPO-A: - / 6000 Episode; status=waiting_gpu_memory; Reward M100=None; SR M100=None; Successful Step Latency M100=None; Physical ranking loss=None; Same-expert regret=None; 预计训练完成 ETA=None s
- K11-A-PPO-B: 1090 / 6000 Episode; status=running; Reward M100=0.6838519410827619; SR M100=0.53; Successful Step Latency M100=118.59912118584174; Prior agreement rate=0.5657894736842105; Residual norm=2.1567489634053696; 预计训练完成 ETA=13567.606796072163 s
- K11-A-PPO-C: 1120 / 6000 Episode; status=running; Reward M100=0.5840204285683493; SR M100=0.52; Successful Step Latency M100=154.90252931117027; Success Critic loss=0.0802338554058224; Latency Critic loss=0.0015377608779090224; Combined EV=0.44636609737006905; 预计训练完成 ETA=13163.837005189487 s

【Dev-300 C1 筛选】
- K11-A-PPO-A: 已完成候选 0/11；最佳当前 checkpoint=None；选中=None；ETA=None s
- K11-A-PPO-B: 已完成候选 0/11；最佳当前 checkpoint=None；选中=None；ETA=None s
- K11-A-PPO-C: 已完成候选 0/11；最佳当前 checkpoint=None；选中=None；ETA=None s

【Val-Seen 测试】
- K11-A-PPO-A: 0/2498 任务；done=False；average reward=None; SR=None; successful single-step latency=None; SLE=None; ETA=None s
- K11-A-PPO-B: 0/2498 任务；done=False；average reward=None; SR=None; successful single-step latency=None; SLE=None; ETA=None s
- K11-A-PPO-C: 0/2498 任务；done=False；average reward=None; SR=None; successful single-step latency=None; SLE=None; ETA=None s

【GPU 使用情况】
- GPU0: util=76.0% mem=30127/32607MiB free=1985MiB temp=47.0C; ours=[]; others=[(3486793, '/usr/share/rustdesk/rustdesk', 557), (3731718, 'VLLM::EngineCore', 19678), (3832670, '/home/qiuyh/miniconda3/envs/r015-qwen35/bin/python', 4036), (3952529, '/data/qiuyh/Handoff-Evo-3/esar_maps/UEPackage/dapeng/Linux/dapeng/Binaries/Linux/dapeng-Linux-Shipping', 5753)]
- GPU1: util=94.0% mem=18249/32607MiB free=13863MiB temp=63.0C; ours=[(3867046, 8150)]; others=[(3940841, '/home/qiuyh/miniconda3/envs/openflyv2-eval/bin/python', 10076)]
- GPU2: util=92.0% mem=18891/32607MiB free=13221MiB temp=64.0C; ours=[(3867048, 8148)]; others=[(859489, '/usr/libexec/gnome-remote-desktop-daemon', 506), (3940843, '/home/qiuyh/miniconda3/envs/openflyv2-eval/bin/python', 10036)]

【预计完成时间】
- K11-A-PPO-A: 训练 ETA=None s；Dev-300 ETA=None s；Val-Seen ETA=None s
- K11-A-PPO-B: 训练 ETA=13567.606796072163 s；Dev-300 ETA=None s；Val-Seen ETA=None s
- K11-A-PPO-C: 训练 ETA=13163.837005189487 s；Dev-300 ETA=None s；Val-Seen ETA=None s
- 全部实验及 GitHub 推送最终 ETA：将在三组训练/Dev-300/Val-Seen 完成后按实际吞吐动态更新（当前阶段=training）

【异常与修复记录】
- watchdog: {"time": "2026-12-25 12:45:49", "epoch": 1798173949.713896, "pid": 3928855, "full_checks": 11, "own_processes": [{"pid": 3867046, "cmd": "/home/zhangty/envs/citynav-mec/bin/python -I /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_improvement/scripts/imp_train.py --variant B --episodes 6000 --seed 42 --device cuda:0 --out /data/citynav_mec/runs/p9_k/k11a_ppo_improvement/runs/B --save-every 100"}, {"pid": 3867048, "cmd": "/home/zhangty/envs/citynav-mec/bin/python -I /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_improvement/scripts/imp_train.py --variant C --episodes 6000 --seed 42 --device cuda:0 --out /data/citynav_mec/runs/p9_k/k11a_ppo_improvement/runs/C --save-every 100"}, {"pid": 3928769, "cmd": "/home/zhangty/envs/citynav-mec/bin/python -I scripts/imp_ops.py"}], "gpu_free_mib": {"0": 3356.0, "1": 13865.0, "2": 13223.0}, "last_full_check_epoch": 1798173949.5970736}
- ops: {"time": "2026-12-25 12:49:26", "epoch": 1798174166.667488, "pid": 3928769, "stage_status": "alive"}

【GitHub 步态】
- {"last_stage": 1, "last_commit": "97eafe39656f01e0992ef6086f32cbc23cce0b29", "remote_verified": true, "time": "2026-12-25 12:05:51", "skipped": null, "stages": {"1": {"commit": "97eafe39656f01e0992ef6086f32cbc23cce0b29", "pushed": true, "remote_verified": true, "files_count": 0, "message": "stage1: K11-A PPO improvement A/B/C code, configs, unit/smoke tests and baseline audit", "remote_commit": "97eafe39656f01e0992ef6086f32cbc23cce0b29", "checked_files": [{"path": "experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_improvement/configs/config.json", "bytes": 6073, "local_sha256": "e010e3c6cb395415c4c2b71584f230b575fcfb3f9ad19a1ff2eb8cf81e2b9736", "remote_sha256": "e010e3c6cb395415c4c2b71584f230b575fcfb3f9ad19a1ff2eb8cf81e2b9736", "match": true, "source": "api_contents"}, {

说明：以上均为真实进程/日志/GPU 扫描值；未完成阶段不伪造结果。
