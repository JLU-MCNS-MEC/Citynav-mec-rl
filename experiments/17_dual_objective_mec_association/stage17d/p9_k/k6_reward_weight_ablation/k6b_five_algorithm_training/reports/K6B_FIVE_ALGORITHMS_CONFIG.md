# K6-B 五算法训练配置

日期：2026-12-14。统一配置：159 维（129+30，K2 预测器），K6 历史 SR 加权
奖励 `G=0.1S+0.9[1−D/(80000·SR_est)]`，D_ref=80000，无 SR 约束，mu=0，
1000 训练任务 ×5 轮，5000 Episode，Seed=42，随机初始化。

| 算法 | 来源 | Episode | 算法超参数 | 备注 |
|---|---|---:|---|---|
| DQN | 已有 K6-B-DQN | 5000 | warmup 2000, batch 128, replay 50000, update_every 4, n-step 5, target_sync 200, lr 1e-4→3e-5 | 不重训 |
| SAC | 已有 K6-B-SAC | 5000 | 同上 + alpha 3e-4 init, 1e-5–1e-3 自动, eta 0.5 | 不重训 |
| TD3 | 新增 | 5000 | warmup 2000, batch 128, replay 50000, update_every 4, target_sync 200, gamma 1.0, lr 3e-4→1e-4 | 继承 K5 实现 |
| DDPG | 新增 | 5000 | 同上 | 继承 K5 实现 |
| PPO | 新增 | 5000 | rollout 2048, minibatch 128, entropy 0.001, target_kl 0.02, gae_lambda 0.99, lr 3e-4→1e-4, final residual update | 继承 K5 实现 |

训练入口：`k6_reward_weight_ablation/scripts/train_p9k6.py`；输出
`/data/citynav_mec/runs/p9_k/k6_ext/{B_td3,B_ddpg,B_ppo}`；已有 DQN/SAC
位于 `/data/citynav_mec/runs/p9_k/k6/{B_dqn,B_sac}`。各 Run 独立检查点、
history 与 SHA 清单。
