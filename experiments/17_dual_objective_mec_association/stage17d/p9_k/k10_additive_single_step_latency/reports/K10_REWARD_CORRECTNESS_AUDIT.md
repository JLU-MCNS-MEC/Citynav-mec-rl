# K10 奖励正确性审计（最终）

生成时间：2026-12-19 07:37:26。

总体：50000/50000 Episode（10 Runs × 5000；基础 6 Run 30,000 + 扩展 TD3/PPO 4 Run 20,000）；all_tasks_complete=True；audit_pass=True。

## 1. 逐局审计

| 配置 | 算法 | 局数 | 连续 | 字段完整 | 最大奖励恒等误差 | 最大步和误差 | R_ref_A误差 | R_ref_9A误差 | R_ref_9C误差 | 历史SR无泄漏/窗口 | bad terminal/alpha/den/H/zero | 失败奖励最大绝对值 | Buffer不一致 | 审计 |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---|
| K10-A | DQN | 5000 | True | True | 1.221e-15 | 2.220e-16 | 0.00e+00 | 0.00e+00 | 0.00e+00 | True (bad=0) | 0/0/0/0/0 | 7.484e-01 | 0 | PASS |
| K10-A | DDPG | 5000 | True | True | 9.437e-16 | 2.220e-16 | 0.00e+00 | 0.00e+00 | 0.00e+00 | True (bad=0) | 0/0/0/0/0 | 7.477e-01 | 0 | PASS |
| K10-A | SAC | 5000 | True | True | 6.661e-16 | 2.220e-16 | 0.00e+00 | 0.00e+00 | 0.00e+00 | True (bad=0) | 0/0/0/0/0 | 7.572e-01 | 0 | PASS |
| K10-A | TD3 | 5000 | True | True | 6.106e-16 | 2.220e-16 | 0.00e+00 | 0.00e+00 | 0.00e+00 | True (bad=0) | 0/0/0/0/0 | 7.506e-01 | 0 | PASS |
| K10-A | PPO | 5000 | True | True | 1.166e-15 | 2.220e-16 | 0.00e+00 | 0.00e+00 | 0.00e+00 | True (bad=0) | 0/0/0/0/0 | 7.305e-01 | 0 | PASS |
| K10-B | DQN | 5000 | True | True | 1.388e-15 | 2.220e-16 | 0.00e+00 | 0.00e+00 | 0.00e+00 | True (bad=0) | 0/0/0/0/0 | 7.127e-01 | 0 | PASS |
| K10-B | DDPG | 5000 | True | True | 1.388e-15 | 2.220e-16 | 0.00e+00 | 0.00e+00 | 0.00e+00 | True (bad=0) | 0/0/0/0/0 | 7.103e-01 | 0 | PASS |
| K10-B | SAC | 5000 | True | True | 1.221e-15 | 2.220e-16 | 0.00e+00 | 0.00e+00 | 0.00e+00 | True (bad=0) | 0/0/0/0/0 | 7.010e-01 | 0 | PASS |
| K10-B | TD3 | 5000 | True | True | 1.277e-15 | 2.220e-16 | 0.00e+00 | 0.00e+00 | 0.00e+00 | True (bad=0) | 0/0/0/0/0 | 6.903e-01 | 0 | PASS |
| K10-B | PPO | 5000 | True | True | 1.110e-15 | 2.220e-16 | 0.00e+00 | 0.00e+00 | 0.00e+00 | True (bad=0) | 0/0/0/0/0 | 7.022e-01 | 0 | PASS |

## 2. Checkpoint / Replay 审计

| 配置 | 算法 | last.pt字节 | episode | k10/config/algo/weights | hist_sr窗口一致 | Buffer行数 | Replay审计 | 通过 |
|---|---|---:|---:|---|---|---:|---|---|
| K10-A | DQN | 96109373 | 5000 | True/True/True/True | True | 50000 | True | PASS |
| K10-A | DDPG | 98392407 | 5000 | True/True/True/True | True | 50000 | True | PASS |
| K10-A | SAC | 99726729 | 5000 | True/True/True/True | True | 50000 | True | PASS |
| K10-A | TD3 | 100142717 | 5000 | True/True/True/True | True | 50000 | True | PASS |
| K10-A | PPO | 1346039 | 5000 | True/True/True/True | True | 0 | True | PASS |
| K10-B | DQN | 96090301 | 5000 | True/True/True/True | True | 50000 | True | PASS |
| K10-B | DDPG | 98562135 | 5000 | True/True/True/True | True | 50000 | True | PASS |
| K10-B | SAC | 99798473 | 5000 | True/True/True/True | True | 50000 | True | PASS |
| K10-B | TD3 | 100244797 | 5000 | True/True/True/True | True | 50000 | True | PASS |
| K10-B | PPO | 1346295 | 5000 | True/True/True/True | True | 0 | True | PASS |

## 3. 口径检查
- 环境 `env500.json d_max_ms=400.0 ms`；D_ref=400ms；D_i=env.cumulative_coll_latency_ms（有效服务 d_coll_ms 之和）；T_i=env.completed_inference_count=valid_service_count；L_i=D_i/T_i；c_i=D_i/(T_i*B_i)；未裁剪奖励/时延。
- 历史 SR 窗口：每 run 独立，最多最近100个已完成任务；H_raw=(sum(prev)+10)/(n+20)；H_i=clip(H_raw,0.2,1.0)；K10-A lambda=0 B=400；K10-B lambda=0.5 B=200*(1+H_i)；每 Episode 开始确定并固定，终止结算后才更新；状态特征 reward.sr_base=H_raw 未截断。
- 逐步奖励恒等式：T>0 `Σr=-0.9*c_T + (0.9+0.1*S)`，失败无退款/无抵消；T=0 失败 `Σr=0` 不发放0.9；终止补偿仅一次；Replay/PPO rollout 存实际训练奖励；DQN n-step 含真实终态；DDPG/SAC/TD3 使用实际奖励；PPO 通过 GAE 使用实际逐步奖励；TD3/PPO 扩展 run 与基础 3 算法同奖励、同状态、同环境、同超参。
- 统一参考 R_ref_A/9A/9C 仅离线计算并记录日志，不参与训练/不进 Replay；K9-A/K9-C 历史逐任务日志已离线重算统一口径。

- 结论：奖励/步和/零服务/历史SR无泄漏/Replay/checkpoint 审计 PASS。
