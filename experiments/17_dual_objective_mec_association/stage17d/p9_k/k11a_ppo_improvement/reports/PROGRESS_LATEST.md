# K11-A PPO 改进实验自动进展报告

【当前时间】2026-12-25 17:00:26
【累计运行时间】5.03 h（302.0 min）
【当前实验阶段】training_and_dev300_transition；阶段完成计数 train 2/3, dev300 0/3, val_seen 0/3
- 用户最新指令（2026-12-25）：仅需完成训练，不开展 Dev-300 C1 / Val-Seen 闭环验证；ops/autopilot 已按 training-only 模式跳过闭环评测。

【训练进度】
- K11-A-PPO-A: 5350 / 6000 Episode; status=running; Reward M100=0.6768882804491616; SR M100=0.43; Successful Step Latency M100=117.85260543325997; Physical ranking loss=0.0422857049270533; Same-expert regret=0.30512703967814186; 预计训练完成 ETA=1594.72219031325 s
- K11-A-PPO-B: 6000 / 6000 Episode; status=done; Reward M100=0.6886149193533639; SR M100=0.5; Successful Step Latency M100=119.72323969438631; Prior agreement rate=0.2; Residual norm=5.695371478487745; 预计训练完成 ETA=0.0 s
- K11-A-PPO-C: 6000 / 6000 Episode; status=done; Reward M100=0.6518243510467018; SR M100=0.55; Successful Step Latency M100=131.53759499561437; Success Critic loss=0.04873207147466019; Latency Critic loss=0.0009730741294333711; Combined EV=0.3007106019446403; 预计训练完成 ETA=0.0 s

【Dev-300 C1 筛选】
- K11-A-PPO-A: 已完成候选 0/11；最佳当前 checkpoint=None；选中=None；ETA=None s
- K11-A-PPO-B: 已完成候选 0/11；最佳当前 checkpoint=None；选中=None；ETA=None s
- K11-A-PPO-C: 已完成候选 0/11；最佳当前 checkpoint=None；选中=None；ETA=None s

【Val-Seen 测试】
- K11-A-PPO-A: 0/2498 任务；done=False；average reward=None; SR=None; successful single-step latency=None; SLE=None; ETA=None s
- K11-A-PPO-B: 0/2498 任务；done=False；average reward=None; SR=None; successful single-step latency=None; SLE=None; ETA=None s
- K11-A-PPO-C: 0/2498 任务；done=False；average reward=None; SR=None; successful single-step latency=None; SLE=None; ETA=None s

【GPU 使用情况】
- GPU0: util=94.0% mem=24381/32607MiB free=7731MiB temp=44.0C; ours=[]; others=[(3486793, '/usr/share/rustdesk/rustdesk', 557), (64784, '/home/zhangty/envs/citynav-mec/bin/python', 8212), (86459, '/home/zhangty/envs/citynav-mec/bin/python', 8214), (218780, '/home/qiuyh/miniconda3/envs/r015-qwen35/bin/python', 1740)]
- GPU1: util=10.0% mem=21203/32607MiB free=10909MiB temp=39.0C; ours=[(4023451, 8150)]; others=[(209245, 'VLLM::EngineCore', 13032)]
- GPU2: util=87.0% mem=16840/32607MiB free=15272MiB temp=46.0C; ours=[]; others=[(859489, '/usr/libexec/gnome-remote-desktop-daemon', 506), (93155, '/home/zhangty/envs/citynav-mec/bin/python', 8216), (216902, '/home/qiuyh/miniconda3/envs/r015-qwen35/bin/python', 2308), (249795, '/data/qiuyh/Handoff-Evo-3/esar_maps/UEPackage/k2/Linux/k2/Binaries/Linux/k2-Linux-Shipping', 5597)]

【预计完成时间】
- K11-A-PPO-A: 训练 ETA=1594.72219031325 s；Dev-300 ETA=None s；Val-Seen ETA=None s
- K11-A-PPO-B: 训练 ETA=0.0 s；Dev-300 ETA=None s；Val-Seen ETA=None s
- K11-A-PPO-C: 训练 ETA=0.0 s；Dev-300 ETA=None s；Val-Seen ETA=None s
- 全部实验及 GitHub 推送最终 ETA：将在三组训练/Dev-300/Val-Seen 完成后按实际吞吐动态更新（当前阶段=training_and_dev300_transition）

【异常与修复记录】
- watchdog: {"time": "2026-12-25 16:59:42", "epoch": 1798189182.7010956, "pid": 4030049, "full_checks": 62, "own_processes": [{"pid": 4023451, "cmd": "/home/zhangty/envs/citynav-mec/bin/python -I /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_improvement/scripts/imp_train.py --variant A --episodes 6000 --seed 42 --device cuda:0 --out /data/citynav_mec/runs/p9_k/k11a_ppo_improvement/runs/A --save-every 100"}, {"pid": 4029951, "cmd": "/home/zhangty/envs/citynav-mec/bin/python -I scripts/imp_ops.py"}], "gpu_free_mib": {"0": 5752.0, "1": 10909.0, "2": 13521.0}, "last_full_check_epoch": 1798189182.5728915}
- ops: {"time": "2026-12-25 17:00:26", "epoch": 1798189226.6878784, "pid": 4029951, "stage_status": "alive"}

【GitHub 步态】
- {"last_stage": 2, "last_commit": "5113f3dc403f70757325786ca4d8318e7ceaaba1", "remote_verified": true, "time": "2026-12-25 12:50:08", "skipped": null, "stages": {"1": {"commit": "97eafe39656f01e0992ef6086f32cbc23cce0b29", "pushed": true, "remote_verified": true, "files_count": 0, "message": "stage1: K11-A PPO improvement A/B/C code, configs, unit/smoke tests and baseline audit", "remote_commit": "97eafe39656f01e0992ef6086f32cbc23cce0b29", "checked_files": [{"path": "experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_improvement/configs/config.json", "bytes": 6073, "local_sha256": "e010e3c6cb395415c4c2b71584f230b575fcfb3f9ad19a1ff2eb8cf81e2b9736", "remote_sha256": "e010e3c6cb395415c4c2b71584f230b575fcfb3f9ad19a1ff2eb8cf81e2b9736", "match": true, "source": "api_contents"}, {

说明：以上均为真实进程/日志/GPU 扫描值；未完成阶段不伪造结果。
