# K10-C / K10-D 有效配置矩阵（Effective Config Matrix）

生成时间：2026-12-19 07:50:24。

## 1. 配置与算法

| 配置 | 机制名称 | alpha | beta | lambda_hist | D_ref | gamma | 公式 G_i (T_i>0) | 零服务(T=0) |
|---|---|---:|---:|---:|---:|---:|---|---|
| K10-C | K10-C-Fixed-Additive-Latency-020-080 | 0.2 | 0.8 | 0.0 | 400ms | 1.0 | 0.2*S_i+0.8*(1-L_i/400) | L=null, G=0 |
| K10-D | K10-D-Fixed-Additive-Latency-030-070 | 0.3 | 0.7 | 0.0 | 400ms | 1.0 | 0.3*S_i+0.7*(1-L_i/400) | L=null, G=0 |

## 2. 6 个正式 Run（从零训练，各5000 Episode，seed=42）

| Run | 配置 | 算法 | 训练入口 | 输出目录 |
|---|---|---|---|---|
| K10-C-DQN | K10-C | DQN | cd_scripts/train_p9k10_cd_base.py | /data/citynav_mec/runs/p9_k/k10_cd/K10-C/D_dqn |
| K10-C-PPO | K10-C | PPO | cd_scripts/train_p9k10_cd_ppo.py | /data/citynav_mec/runs/p9_k/k10_cd/K10-C/D_ppo |
| K10-C-DDPG | K10-C | DDPG | cd_scripts/train_p9k10_cd_base.py | /data/citynav_mec/runs/p9_k/k10_cd/K10-C/D_ddpg |
| K10-D-DQN | K10-D | DQN | cd_scripts/train_p9k10_cd_base.py | /data/citynav_mec/runs/p9_k/k10_cd/K10-D/D_dqn |
| K10-D-PPO | K10-D | PPO | cd_scripts/train_p9k10_cd_ppo.py | /data/citynav_mec/runs/p9_k/k10_cd/K10-D/D_ppo |
| K10-D-DDPG | K10-D | DDPG | cd_scripts/train_p9k10_cd_base.py | /data/citynav_mec/runs/p9_k/k10_cd/K10-D/D_ddpg |

## 3. 与 K10-A 严格一致的共享设置
- 159 维状态（含 reward.sr_base=H_raw）；10 MEC候选节点；500m覆盖；env500.json d_max_ms=400ms、max_steps=200、UAV能量360000J；冻结预测器/五专家；train1000_tasks.json（SHA256 651d9eabb519a306106890a605a7163457367a7d306d4fbff5a566c3f0ccd4af）；round_orders.json（SHA256 83701280e8fec0a0a27a331a8e2790b000f49ddfb5119e8f372ed899fca1a41d）；seed=42；schedule=4000；state_mode=pred；extra_uav_ms=0.00365；extra_energy_j=5.475e-05。
- 历史SR：初始0.5，window=100，prior_mean=0.5，prior_weight=20；每任务结束更新，episode中固定，各Run独立；仅状态特征，不参与奖励分母（lambda_hist=0）。
- DQN：网络/优化器/学习率1e-4→3e-5/schedule4000/epsilon线性探索0.05/Replay/BN?/batch/warmup/target_sync_steps/update_every 均与 K10-A 完全一致（直接复用 run_episode/updates_p9）。
- DDPG：Actor/Critic结构、lr 3e-4→1e-4、探索噪声epsilon schedule、Replay、tau、batch/warmup/update_every 与 K10-A 一致。
- PPO：Actor/Critic结构、lr 3e-4→1e-4、rollout=2048、minibatch=128、epochs=4、clip=0.2、entropy=0.001、target_kl=0.02、gae_lambda=0.99、GAE/advantage 与 K10-A PPO 完全一致。
- 通过 smoke effective_config.json 与 K10-A 对应算法逐 key 对比：除 episodes=1（smoke override）和奖励权重/机制字段外无任何差异。
- 不加载 K10-A/B/K9/K8/K7 权重/优化器/Replay/探索/学习率状态/历史SR窗口；训练checkpoint带 k10_cd=True、k10=False，恢复时强制拒绝非 K10-CD checkpoint。

## 4. 统一离线参考奖励
R_ref_10A=0.1S+0.9(1-L/400); R_ref_10C=0.2S+0.8(1-L/400); R_ref_10D=0.3S+0.7(1-L/400); R_ref_9A=S*(1-0.7L/400); R_ref_9C=S*(1-L/400); T=0→0。仅离线分析，不进入训练/Replay。
