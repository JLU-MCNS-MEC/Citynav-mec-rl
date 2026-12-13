# P9-K0 实验准备与一致性验证

## 1. MEC 专家池

- 池版本：`stage14r`（与 P9-I/P9-J 相同）；`load_pool(verify_sha=True)` 在每次训练启动时校验，任何 SHA 不符会直接退出。

| 专家 | Checkpoint | SHA256（前 16 位） | Dev Macro-F1 | GFLOPs |
|---|---|---|---:|---:|
| small | `/data/citynav_mec/runs/stage14/small_r3/checkpoints/Small-R3/best.pt` | `7c683276568610e8…` | 0.6132 | 0.004 |
| medium | `/data/citynav_mec/runs/stage14/medium/checkpoints/Medium/best.pt` | `ed025abc40ebc56f…` | 0.5995 | 14.979 |
| ts | `/data/citynav_mec/runs/stage14/ts_ext/ts/seed42/checkpoints/best.pt` | `92f7e9caf135ee8c…` | 0.6459 | 39.671 |
| tm | `/data/citynav_mec/runs/stage14/tm_r3/tm/seed42/checkpoints/best.pt` | `2adda2fd88f3eb4c…` | 0.6421 | 100.025 |
| large | `/data/citynav_mec/runs/stage14/large_r4/large/seed42/checkpoints/best.pt` | `3296183d2426ba16…` | 0.6395 | 199.724 |

## 2. P9-J 预测器（冻结）

| 模型 | 路径 | 参数量 | SHA256（前 16 位） | 输入 | 输出 |
|---|---|---:|---|---|---|
| J1A_M | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_j/j1_predictors/action_prediction/J1A_M/best.pt` | 1297428 | `a924ca3710c7f8fa…` | 4786 维多模态 | 5 专家 × 4 动作 softmax |
| J1BC_M | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_j/j1_predictors/disagreement_detection/J1BC_M/best.pt` | 1293573 | `2da1286a09a91d38…` | 4786 维多模态 | 4 个 TS 一致概率 + 1 个分歧概率 |

- 两模型均 `eval()`、参数 `requires_grad=False`，训练期间不更新；检查点的 `predictor_sha` 与上表一致，恢复时会再次核对。
- 4786 维输入复用 P9-J 的特征构建与 `norm_stats.json`；不包含专家真实动作、logits、未来结果。

## 3. 状态空间

| 版本 | 维度 | 组成 |
|---|---:|---|
| K1 | 129 | 原 P9 状态（Stage-16 74 + Stage-17 53 + 累积时延/SR 2） |
| K2 | 159 | 129 + 20（五专家动作概率）+ 4（与 TS 一致概率）+ 1（分歧概率）+ 5（专家质量先验） |

- 专家质量先验取 `stage14r` 清单的 `dev_macro_f1`（训练/开发数据），非 Val-Seen 结果，所有 Episode 固定不变。
- K2 预测器与特征构建开销约 3.65 µs/步（5.4 MFLOPs / 1.5 TFLOPS），已加入每个候选 MEC 的 `d_coll_ms` 与能量，并参与 400ms/能量可行性判断；K1 不计该开销。

## 4. 奖励与 SR≥50% 约束

- 基础奖励：`G = 0.01·S + 0.99·(1 − D/80000)`；逐步 `r_t = −0.99·d_t/80000`，终止补偿 `+0.99 + 0.01·S`；单元测试在成功/失败、不同 D、U 边界下逐步求和与 G 完全一致。
- 约束：`G_opt = G + mu_sr·(S − 0.50)`，`mu_sr` 初始 0、步长 0.05、窗口 100 Episode、每 100 Episode 按 `mu=max(0, mu+0.05(0.5−SR_est))` 更新。
- DQN/SAC/TD3/DDPG：Replay 保存基础奖励、终止标志与成功标签；采样时用当前 `mu_sr` 重算 `r_opt`，避免混用历史乘子。
- PPO：同一 rollout 内 `mu_sr` 固定，仅在 PPO 更新清空缓冲区后调整。

## 5. 单元与一致性测试

- `tests/test_p9k_units.py`：基础奖励恒等式、约束项恒等式、Replay 重采样、N-step 终止成功标签、乘子方向与投影，全部通过。
- Checkpoint 恢复：K1 DQN ep12→ep20、K2 DQN ep2→ep4 均从 `last.pt` 恢复；history 无重复 episode，state_dim/预测器 SHA/mu/SR 窗口连续。
- 10 组 smoke（5 算法 × K1/K2，各 4 Episode，warmup=100、batch=32、PPO rollout=128）结果：全部 rc=0

| Smoke | rc |
|---|---:|
| ddpg_base | 0 |
| ddpg_pred | 0 |
| dqn_base | 0 |
| dqn_pred | 0 |
| ppo_base | 0 |
| ppo_pred | 0 |
| sac_base | 0 |
| sac_pred | 0 |
| td3_base | 0 |
| td3_pred | 0 |

## 6. 任务与轮次

- 任务数 1000，6 轮 × 1000 = 6000 Episode；第 5/6 轮复用第 1/2 轮顺序（与 G1-E 一致）。
- 任务文件 SHA256 `651d9eabb519a306…`，顺序文件 SHA256 `83701280e8fec0a0…`。
- 与 Val-Seen 2498 任务的 (起点,终点) 0.1m 舍入重叠：**0**；距离中位数 184.3 m。

## 7. GPU 并行计划

- 实测单个 `train_p9k.py` 进程峰值显存约 **11.94 GB**（五算法一致）；队列统一按 need=12 GB + 2 GB 安全余量放置（K2 +0.5 GB），每 GPU 最多 2 个进程，每轮每卡最多启动 1 个，避免同卡并发抢显存。
- **全局并行上限 5 个进程**（2026-12-13 用户调整，此前为 4）；在共享服务器上仍为其他用户预留可用显存；K1 优先，K2 随槽位释放逐个接续。
- 实际放置按实时空闲显存动态决定（不强制 2+1+2）；任一任务结束、槽位释放后，队列按 K1 优先、K2 随后的顺序立即接续，保持不超过 4 个并行进程。
- 队列在 tmux 中运行；每 100 Episode 保存可恢复 Checkpoint，每 500/1000 Episode 另存里程碑；OOM/崩溃从 `last.pt` 恢复。

