# K7-D-Failure-Analysis 数据完整性与来源审计

生成时间：2026-12-17 14:33:09（北京时间 UTC+8）。

## 1. 结论

- 全部所需日志字段完整且校验通过：**True**。
- 是否需要补充闭环测评：**不需要**。现有 5 算法 × 5000 Episode 训练历史与 10 方法 × (Val-Seen 2498 + Val-Unseen 2826) 逐任务闭环日志已覆盖全部所需统计；只读复用，不重训 DRL/专家、不修改配置、不启动 GPU 评测。
- 分析模式：CPU offline analysis only; no GPU jobs launched; no retraining.
- GPU 启动时快照（只读检查，未被本实验占用）：0, 12 MiB, 32100 MiB, 0 %; 1, 8 MiB, 32103 MiB, 0 %; 2, 642 MiB, 31470 MiB, 0 %
- 补充测评理由：All required training per-episode fields (success, failure type, steps, d_sum_ms, service_count, mean_step_latency_ms, reward) exist for 5x5000 episodes; all required per-task closed-loop fields exist for all 10 methods on Val-Seen(2498) and Val-Unseen(2826); selected checkpoint manifest and SHA256 verified. No rollout needed.

## 2. 训练历史（Episode 1–5000）

| 算法 | 行数 | Episode范围 | 连续/唯一 | 成功/失败 | 失败类型 | 最大奖励公式误差 | 最大单步时延一致性误差 | 文件SHA256 |
|---|---:|---|---|---|---|---:|---:|---|
| DQN | 5000 | 1–5000 | True | 2570/2430 | out_of_bounds=1693, premature_stop=381, step_cap=356 | 4.996e-16 | 0.000e+00 | `4008187989fd0e32c08fcfc13e7a58bf725e18d0b7b6eb2edff4985596ae24f8` |
| SAC | 5000 | 1–5000 | True | 2110/2890 | collision=1, out_of_bounds=2460, premature_stop=357, step_cap=72 | 3.331e-16 | 0.000e+00 | `f7308702c6ed66eb7e587c9c73865dc5123f51c22ba913185734b555344fcf88` |
| TD3 | 5000 | 1–5000 | True | 2185/2815 | out_of_bounds=2372, premature_stop=318, step_cap=125 | 4.996e-16 | 0.000e+00 | `c7a381bd1d9d313881c11cd72bffa8fafaed38d22c3a6bff4a658e3935e0d1fb` |
| DDPG | 5000 | 1–5000 | True | 2586/2414 | out_of_bounds=1581, premature_stop=371, step_cap=462 | 3.886e-16 | 0.000e+00 | `7047a14659e377875e564a6255d5b2d9b774d64c1eef832014462c360ed10bca` |
| PPO | 5000 | 1–5000 | True | 2549/2451 | collision=1, out_of_bounds=1639, premature_stop=421, step_cap=390 | 4.441e-16 | 0.000e+00 | `abcf29a1a438c4fd5edcc96651dae3fc73b7463786b7ff328f9f22ede557385d` |

## 3. 正式闭环逐任务日志（10 方法）

| Split | 方法数 | 总行数 | 每方法任务数 | 任务ID集合跨方法一致 | order_idx连续 | 零服务次数 | 最大奖励公式误差(有存储时) | 文件SHA256 |
|---|---:|---:|---:|---|---|---:|---:|---|
| val_seen | 10 | 24980 | 2498/2498/2498/2498/2498/2498/2498/2498/2498/2498 | True | True | 0 | 5.038e-10 | `c6d9ff67efeb974c00208ebb325e0f752fa1b23bfe59eb4044d2a6ddc7061259` |
| val_unseen | 10 | 28260 | 2826/2826/2826/2826/2826/2826/2826/2826/2826/2826 | True | True | 0 | 5.038e-10 | `f68c551e0b55bd3339ce9313118181d342d7ab109b73e2810a1500f9f6dec75e` |

- 说明：`Min-Latency` 与 `Weighted05-F1` 复用 K7-D 固定策略旧日志，compact CSV 中 reward_online/offline 为空；按 K7-D 奖励定义 `G=0.3S+0.7(1-D/80000)` 用逐任务 D 与 S 精确重算。其余方法存储奖励与公式最大差均 <1e-8（compact 写盘9位小数）。
- 同一 split 下 10 个方法使用完全相同的 `task_id` 集合（各方法日志行顺序不同；`same_task_order_across_methods=False` 属历史日志顺序差异，不构成完整性问题）；所有配对分析均按真实 `task_id` 匹配，不使用日志行号。
- 单步时延一致性：val compact CSV 中 `mean_step_latency_ms` 以6位小数写盘，与 `d_sum_ms/service_count` 最大差约 5e-7 ms（写盘舍入精度）；训练历史文件中该字段最大差为 0。

## 4. 选定 checkpoint 校验

| 算法 | Episode | 路径 | 存在 | 期望SHA256与实际一致 |
|---|---:|---|---|---|
| DQN | 2000 | `/data/citynav_mec/runs/p9_k/k7d/D_dqn/stage_2000.pt` | True | True |
| SAC | 5000 | `/data/citynav_mec/runs/p9_k/k7d/D_sac/stage_5000.pt` | True | True |
| TD3 | 4500 | `/data/citynav_mec/runs/p9_k/k7d/D_td3/stage_4500.pt` | True | True |
| DDPG | 1000 | `/data/citynav_mec/runs/p9_k/k7d/D_ddpg/stage_1000.pt` | True | True |
| PPO | 3000 | `/data/citynav_mec/runs/p9_k/k7d/D_ppo/stage_3000.pt` | True | True |

## 5. 历史结果只读引用

- K7-D 最终清单：`/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k7_reward_mechanism_ablation/k7d/reports/K7D_FINAL_COMPLETION_MANIFEST.json`（all_tasks_complete=True，SHA `57c17efd7cd97e4b5c500d7bc3d976c31305e34d1bc352edd8b9b31910206ba3`）。
- K7-D-SR 最终清单：`/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k7_reward_mechanism_ablation/k7d_sr/reports/K7D_SR_COMPLETION_MANIFEST.json`（all_tasks_complete=True，SHA `5f759851d77a08b11cf29fac98567403732b3da6269e386f55b75daf17193354`）。
- K7-D-SR 冻结先验：`/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k7_reward_mechanism_ablation/k7d_sr/reports/K7D_EXPERT_SR_PRIOR.json`（frozen=True，SHA `a6e3f1ec39b6d79d6c11c410dfc07f9c1ba3b3eac8ec6a86f674cc353228f914`）。
- 所有历史目录未修改；本实验全部输出位于独立子目录 `k7d/failure_analysis/`。

