# K9 预训练单元测试与 Smoke 报告

生成时间：2026-12-18 11:19:34。

## 1. 单元测试（`tests/test_k9_reward_replay.py`）
执行结果：`ALL_K9_REWARD_REPLAY_TESTS_PASSED`。

覆盖项：
1. K9-A/K9-B 任务级公式：K9-A R=S(1−0.7c)（失败0）；K9-B stripped=R+S(ρ+λ−c)、full=S(ρ−c)+λ(S−0.5)、失败 stripped=0/full=−0.5λ；D_ref=400ms；T=0 时 c=0 无除零；统一参考 R_ref=S(1−0.7c)；K9-B 成功训练奖励可为负的公式正确性。
2. 步级望远镜恒等：K9-A r_latency=-0.7Δc_t，成功 +1 一次，失败 +0.7c_T 一次；K9-B r_latency=-Δc_t，成功 +(ρ+λ) 一次，失败 +c_T 一次；单步和与任务级奖励误差 <1e-13；失败训练总奖励严格 0；每局 terminal_events=1、终止补偿恰好一次。
3. K9-B 参数更新器：每100局更新；ρ=0.9ρ+0.1·mean(c_i|成功)，无成功保持ρ不变；λ=max(0,λ+0.1(0.5-SR_M100))，无成功按SR缺口更新，λ非负裁剪；窗口统计、事件记录、state_dict/load_state_dict 一致性。
4. 8 类场景 × 3 算法（DQN/DDPG/SAC）× 2 配置 = 48 组合全部通过：正常成功、提前终止、OOB、step_cap、碰撞、能量耗尽、动作后无可行MEC（合并且不虚构）、初始无可行MEC（T=0、无除零、无转移、奖励0）；有效服务次数 T=env.completed_inference_count 与单步奖励次数一致。
5. Replay Buffer：K9-A 固定原始分量与失败/成功终止补偿校验审计；K9-B 原始分量存储、采集时 ρ/λ 奖励恒等、采样时按当前 ρ/λ 一致重算（成功终端奖励随参数变，失败 c_T 不变）、参数切换后审计通过、无历史参数混用；DQN n-step 原始后缀 return 正确合并并在参数更新后重算。

## 2. 真实环境 Smoke 测试（`tests/run_k9_smoke.py`）
- 范围：K9-A/K9-B × DQN/DDPG/SAC 共 6 组真实环境短训练；两种权重配置加载/更新/checkpoint/恢复/审计均实测。
- 结果：6/6 全部通过（root `/data/citynav_mec/runs/p9_k/k9_smoke_k9_smoke105`，episodes=105）。

| 配置 | 算法 | rc | Episodes | Updates | 最大奖励恒等误差 | Buffer一致 | 失败奖励0 | 最终Buffer审计 | 最终ρ/λ | 参数更新次数 | 通过 |
|---|---|---:|---:|---:|---:|---|---|---|---:|---:|---|
| K9-A | DQN | 0 | 105 | 1848 | 3.886e-16 | True | True | True | None / None | 0 | True |
| K9-A | DDPG | 0 | 105 | 1861 | 4.441e-16 | True | True | True | None / None | 0 | True |
| K9-A | SAC | 0 | 105 | 1602 | 6.661e-16 | True | True | True | None / None | 0 | True |
| K9-B | DQN | 0 | 105 | 1848 | 2.220e-16 | True | True | True | 0.49578475718636206 / 1.0 | 1 | True |
| K9-B | DDPG | 0 | 105 | 1861 | 2.220e-16 | True | True | True | 0.49644737816821244 / 1.004 | 1 | True |
| K9-B | SAC | 0 | 105 | 1527 | 2.220e-16 | True | True | True | 0.4950483281216905 / 1.015 | 1 | True |

## 3. 持续一致性（训练脚本内建）
- 每局校验 training reward 恒等、step-sum 恒等、terminal_events=1、成功/失败终止补偿精确、失败训练奖励=0、T_i 与有效服务次数一致、Buffer 奖励一致、K9-B ρ/λ 有限且 λ≥0；异常立即退出保存诊断，队列仅从同配置/算法自身 last.pt 恢复。
- 每100局保存 last.pt 与 K9-B 参数更新事件；每500局 stage 检查点；每1000/2000/3000/4000/5000 保存阶段统计；训练结束执行完整 Replay 审计写入 final_buffer_audit.json。
