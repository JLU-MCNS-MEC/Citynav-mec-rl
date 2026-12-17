# K8-A Replay Buffer 与动态奖励一致性审计

生成时间：2026-12-17 14:52:33（北京时间 UTC+8）。

## 1. 问题与设计

- η 每 500 Episode 变化会改变成功终止经验的目标值；若直接复用旧 η 下计算的 reward，会造成同类 state-action 目标不一致。
- K8-A Replay（`K8AReplay`）保存：s, m, a, s2, m2, done、原始 `delay_ms`、`terminal_success` 标志、`eta_collected`、采集时实际 `r_collected`（另保存 s/s2/m/m2 供网络更新）。普通非终止 transition 的 `terminal_success` 强制为 0；成功终端奖励只出现在实际终止且成功的 transition；无可行 MEC 初始状态不伪造动作/不写 transition；最后有效动作后无可行 MEC 的终止奖励合并进该真实有效 transition，且 done=True 只写一次。
- 采样训练时由 `K8AReplay.sample` 使用当前 `eta_current` 重算：`r_train = -delay_ms/80000 + eta_current * terminal_success / 80000`；不修改历史日志中的实际 reward 或 `r_collected`。

## 2. 三种算法实现

- DQN：使用 `K8ANStep` 5-step n-step 前端，将 n-step 窗口内的 delay 求和并只在包含成功终点的 tail transition 上设置 `terminal_success=1`；采样时同样按当前 η 重算。
- SAC / TD3：直接使用 `K8AReplay.add_transition`；每步有效服务延迟惩罚 `-d_t/80000` 累积进 delay_ms，终止成功 bonus 只进入正确终止 transition 的 `r_collected` 与 `terminal_success`。
- 训练更新函数（`dqn_update_p9`/`sac_update_p9`/`update_offpolicy`）未修改；只替换 replay 的 reward 采样接口。

## 3. 自动验证

- 单元测试通过：**True**（`/home/zhangty/envs/citynav-mec/bin/python -I tests/test_k8a_reward_replay_eta.py`）。
- 覆盖：η 更新前后同一经验重算；非终止 transition 无成功终端奖励；失败任务无成功终端奖励；单步时延惩罚与有效服务时延一致；完整 Episode 恒等式；η 更新无 NaN/Inf/单位错误；三种算法真实环境 smoke test。

## 4. 真实环境 smoke 结果（正式训练前）

| 算法 | 完成Episode | 最大恒等式误差 | Buffer奖励匹配 | 有效更新数 | η(使用) | η异常 |
|---|---:|---:|---|---:|---|---:|
| DQN | 3 | 1.110e-16 | True | 72 | [25000.0] | 1 |
| SAC | 2 | 1.665e-16 | True | 58 | [25000.0] | 1 |
| TD3 | 2 | 1.110e-16 | True | 48 | [25000.0] | 1 |

- smoke 使用独立目录 `/data/citynav_mec/runs/p9_k/k8a/smoke` 与 `eta_update_every=2, warmup=20, batch=16` 作为测试钩子，仅用于真实环境验证奖励/Buffer/η 更新路径；**正式训练严格使用 eta_update_every=500、warmup=2000、batch=128 及 K7-D 其余原始配置**。
- DQN smoke 另验证从本次 K8-A 自身 `last.pt` 断点恢复到 Episode 3：恢复后 episode 序列 1,2,3 连续、identity error 5.55e-17、updates 24→47→72 连续。

## 5. 非平稳性说明

- η 每 500 Episode 变化会导致成功终端目标值发生阶跃变化，虽然 Replay 重算保证同一时刻所有经验使用同一当前 η（而非新旧 η 混用），但学习目标仍随时间分段非平稳；这不能描述为完全平稳奖励机制，需在训练分析中检查 η 变化与奖励/策略波动。

