# K8-C 预训练单元测试与 Smoke 报告

生成时间：2026-12-17 22:31:11。

## 1. 单元测试（`tests/test_k8c_reward_replay.py`）
执行结果：`ALL_K8C_REWARD_REPLAY_TESTS_PASSED`。

覆盖项：
1. 两种权重配置任务级公式精确性：成功奖励 `α+β exp(−D/10000)`、D=0 为 1、D 增大严格单调递减；失败总奖励严格 0（任意 D 列表 0..120000ms）。
2. 步级累加恒等：r_latency,t≤0；成功 Σr_latency + 1 = 任务奖励；失败 Σr_latency + β(1−exp(−D/10000)) = 0；步和恒等误差 <1e-13。
3. 终止补偿恰好一次：每局 terminal_events=1；成功终止奖励 +1 一次；失败终止补偿 β(1−exp(−D/10000)) 一次；非零补偿事件计数与预期一致。
4. 8 类场景 × 5 算法（DQN/SAC/TD3/DDPG/PPO）× 2 配置 = 80 组合全部通过：
   - 正常成功 success；
   - 提前终止 premature_stop；
   - OOB 边界失败 oob_boundary；
   - 达到步数上限 step_cap；
   - 碰撞 collision；
   - 能量耗尽 energy_exhausted；
   - 动作后无可行 MEC（合入最后真实转移，不虚构动作）；
   - 初始无可行 MEC（无转移构造，奖励仍为 0）。
5. Replay Buffer 一致性：每次写入校验 reward=r_latency+terminal_comp、非终止 comp=0、成功 comp=1、失败 comp 精确匹配指数补偿；SAC/TD3/DDPG 每转移写入一次，轨迹奖励总和等于每局奖励；DQN n-step 合并在终止时正确弹出、n-step buffer 清空、审计通过。
6. PPO Rollout 一致性：每行奖励恒等校验；无可行场景不虚构行；非终止行 comp=0；终止行 comp 恰好一次；按终止分块 GAE 可用。
7. PPO 跨 episode/跨 rollout 终止场景：使用真实 `ppo_update_p9` 在 rollout 阈值截断（跨 episode 的终止行 + 新 episode 部分片段）更新成功，随后继续至终止；两个 episode 共 4 行中终止行恰 2 行（1 成功 + 1 失败），行奖励总和等于两局奖励之和，无重复终止补偿；末尾残余 buffer 再更新成功且清空。
8. 离线参考 Reference-C1/C2/K8B 与历史参考一致性。

## 2. 真实环境 Smoke 测试（`tests/run_k8c_smoke.py`）
- 共 10 组：K8-C1/K8-C2 × DQN/SAC/TD3/DDPG/PPO；每组 3 Episodes、save-every=1、warmup=1、batch=8、PPO rollout=32，真实 159 维状态/预测器/五专家/部署环境，分两波并发（每波 ≤6 进程、每卡 ≤2 进程）。
- 结果：10/10 全部通过（root `/data/citynav_mec/runs/p9_k/k8c/smoke_20261217_222717`）。
- 注：首次 smoke 启动时日志写入运行目录导致 fresh-run 空目录检查拒绝（均为启动即止，无训练数据）；将日志移至独立目录后重跑，10/10 通过并以此为准。

| 配置 | 算法 | rc | Episodes | Updates | 末局 S/failure | 最大恒等误差 | Buffer一致 | terminal_events=1 | 失败奖励0 | 最终Buffer审计 | 耗时s | 通过 |
|---|---|---:|---:|---:|---|---:|---|---|---|---|---:|---|
| K8-C1 | DQN | 0 | 3 | 76 | False / premature_stop | 4.441e-16 | True | True | True | True | 38.21 | True |
| K8-C1 | SAC | 0 | 3 | 112 | False / step_cap | 6.661e-16 | True | True | True | True | 41.09 | True |
| K8-C1 | TD3 | 0 | 3 | 77 | False / premature_stop | 4.441e-16 | True | True | True | True | 34.9 | True |
| K8-C1 | DDPG | 0 | 3 | 77 | False / premature_stop | 4.441e-16 | True | True | True | True | 35.24 | True |
| K8-C1 | PPO | 0 | 3 | 13 | False / step_cap | 1.110e-16 | True | True | True | True | 36.64 | True |
| K8-C2 | DQN | 0 | 3 | 76 | False / premature_stop | 6.661e-16 | True | True | True | True | 36.5 | True |
| K8-C2 | SAC | 0 | 3 | 112 | False / step_cap | 4.441e-16 | True | True | True | True | 44.12 | True |
| K8-C2 | TD3 | 0 | 3 | 77 | False / premature_stop | 6.661e-16 | True | True | True | True | 38.09 | True |
| K8-C2 | DDPG | 0 | 3 | 77 | False / premature_stop | 6.661e-16 | True | True | True | True | 35.14 | True |
| K8-C2 | PPO | 0 | 3 | 13 | False / step_cap | 5.551e-16 | True | True | True | True | 35.04 | True |

## 3. Checkpoint 隔离与恢复测试
- `tests/test_k8c_checkpoint_isolation.py`：对 10 个 smoke last.pt 全部通过：
  k8c=True、config_name/alpha/beta/d_ref 正确、episode 与 global_step/updates 完整、RNG/hist_sr/history 状态存在、policy/optimizer 可加载、Replay/PPO Buffer 权重匹配与审计通过；跨 K8-C1/K8-C2、错误权重、错误 D_ref、错误算法 resume 全部被拒绝。
- `tests/run_k8c_resume_e2e.py`：K8-C1 SAC 与 K8-C2 PPO 先训练 2 Episode 再恢复至 4 Episode：

| 配置 | 算法 | train rc | resume rc | 跨配置拒绝 rc | 行数 | Episodes 1..4 连续 | 最大恒等误差 | Buffer一致 | DONE |
|---|---|---:|---:|---:|---:|---|---:|---|---|
| K8-C1 | SAC | 0 | 0 | 1 | 4 | True | 6.661e-16 | True | True |
| K8-C2 | PPO | 0 | 0 | 1 | 4 | True | 5.551e-16 | True | True |
- 结论：`True`；恢复仅允许同配置/同算法自身 last.pt，跨配置恢复被拒绝。

## 4. 持续一致性保障（训练脚本内建）
- 每局强制校验：任务奖励恒等、步和恒等、terminal_events=1、成功/失败终止奖励及补偿精确公式、失败总奖励=0、终止补偿非零事件计数、Buffer 每步行级恒等、每局 buffered_reward_sum 与日志奖励一致；任一失败立即退出并保存诊断，队列/看门狗从自身 last.pt 恢复。
- 训练结束对完整 Replay（DQN/SAC/TD3/DDPG）或 PPO Buffer 执行 audit 并写入 `final_buffer_audit.json`。
