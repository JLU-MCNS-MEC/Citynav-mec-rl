# K12-Joint-E 配置审计 (Config Audit)

- 生成时间: 2026-12-31 11:06:23 (BJT)
- 配置文件: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e/configs/config.json`
- SHA256: `b7e34b21dbaaf8bb5e299134db6456f7457de9a04bca1ec93cad0f240ce22716`
- 分支: `exp/citynav-mec-fixed50m-topdown`
- 范围: 仅 4 组新训练 (E1 SAC-Hybrid 4000, E2 DDQN-Branch 4000, E3 DDPG-A 6000, E4 DDPG-B 6000)，共 20000 真实 episodes；不新增 DQN；不做 Dev-300/C1/Val-Seen 闭环测试；全部 fresh Ep0 seed42 随机初始化。

## 四组配置

| 算法 | episodes | hidden | LR | batch | warmup/update | replay | gamma/tau | 其他 |
|---|---|---|---|---|---|---|---|---|
| SAC-Hybrid | 4000 | [256, 256] | 0.0003→0.0001 | 128 | 2000/4 | 50000 | 1.0/0.005 | alpha_lr=0.0003 init=0.0003 clamp[1e-05,0.001] eta=0.5 auto=True |
| DDQN-Branch | 4000 | [256, 256] | 0.0001→3e-05 | 128 | 2000/4 | 50000 | 1.0/0.005 | target_sync=200 n_step=5 eps 1.0→0.05/4000 grad_clip=1.0 |
| DDPG-A | 6000 | [256, 256] | fixed 5e-05 | 64 | 2000/4 | 50000 | 1.0/0.005 | eps 1.0→0.05/4000 grad_clip=1.0 |
| DDPG-B | 6000 | [256, 256] | fixed 5e-05 | 64 | 2000/4 | 50000 | 1.0/0.005 | eps 1.0→0.05/4000 grad_clip=1.0 |

## 数据与环境资产审计

- tasks_file: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e/configs/train1000_tasks.json`
- tasks_sha256: `651d9eabb519a306106890a605a7163457367a7d306d4fbff5a566c3f0ccd4af` (与历史 K12-B/K12-C 一致: **True**)
- mapping_file: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e/configs/episode_task_mapping_6000.csv`
- mapping_sha256: `b514e4ed7f2a091d524e1fef008b789e7c50f68aff73d81147e77f5cddabd642` (与历史 K12-B/K12-C 一致: **True**)
- pool_version: `stage14r`
- env_config: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_g_positive_linear_reward/configs/env500.json` (SHA256 `251e71b36eb063e5aecfb82addfffd106c81f569afd89f1c214dbef9616c2ac5`)
- predictor_sha: `{'J1A_M': 'a924ca3710c7f8fa8ddfd2b09e17ac73c3927ffa6f96b157b14155371dd8cffe', 'J1BC_M': '2da1286a09a91d38ff1813bcbc4dfa7f8fa9a604321575553f1aa387d8670bf6'}`
- reward family: K10-A (alpha=0.1, beta=0.9, gamma=1, d_ref=400ms, fixed resource constraints unchanged)

## 历史基线资产 (只读，不重训)

- SAC-Original: `/data/citynav_mec/runs/p9_k/k12_joint_b/runs/K12-Joint-B-SAC-Original/history.jsonl` exists=True episodes=4000
- DDQN-Original: `/data/citynav_mec/runs/p9_k/k12_joint_b/runs/K12-Joint-B-DDQN-Original/history.jsonl` exists=True episodes=4000
- DQN-Original: `/data/citynav_mec/runs/p9_k/k12_joint_b/runs/K12-Joint-B-DQN-Original/history.jsonl` exists=True episodes=4000
- PPO-2x256: `/data/citynav_mec/runs/p9_k/k12_joint_b/runs/K12-Joint-B-PPO-Continue6000/history.jsonl` exists=True episodes=6000
- DDPG-2x256: `/data/citynav_mec/runs/p9_k/k12_joint_c/runs/K12-Joint-C-DDPG-2x256/history.jsonl` exists=True episodes=6000
- TD3-2x256: `/data/citynav_mec/runs/p9_k/k12_joint_c/runs/K12-Joint-C-TD3-2x256/history.jsonl` exists=True episodes=6000

## 调度/汇报配置

- E scheduler: `{"max_own_e_workers": 4, "max_per_gpu": 2, "min_free_mib_after_launch": 5000, "worker_memory_estimate_mib": 8400, "k12_joint_d_priority": true, "priority_order": ["sac_hybrid", "ddqn_branch", "ddpg_a", "ddpg_b"], "max_workers": 4, "min_free_after_launch_mib": 5000, "startup_reserve_seconds": 90, "memory_note": "measured E worker peak ~8.1 GiB; require free>=estimate(8400MiB)+safety(5000MiB)=13400MiB before each launch (post-launch headroom >=~5.3GiB); loading reservation 8400MiB for 90s; emergency per-worker yield flag if GPU free <1800MiB to protect other users/D and avoid OOM; max2/GPU but dynamic memory headroom applies; require sustained safe free memory over 3 consecutive polls (30s); after cooperative yield wait 600s cooldown before relaunch to avoid external-memory thrash", "emergency_free_mib": 1800, "emergency_recover_free_mib": 3500, "sustained_checks": 3, "yield_cooldown_sec": 600}`
- E reporting: `{"progress_interval_minutes": 30, "watchdog_interval_seconds": 300, "stuck_minutes": 45}`
- D 优先权：调度器在 D 尚有待启动/重试任务、18 个 Dev-300 未全部完成或 3 个 Val-Seen 未全部启动时不会启动 E，并写入 `E_YIELD_FOR_D` 让 E 仅在完整 episode 边界保存 `last.pt` 后让出显存；D 进入最终 Val-Seen 阶段且无待启动任务后，E 仅在显存安全余量充足时启动。

## 结论

配置与规格一致；无历史权重/续训加载；无 reward/网络/约束的额外改动；预训练验证通过后才允许正式启动。
