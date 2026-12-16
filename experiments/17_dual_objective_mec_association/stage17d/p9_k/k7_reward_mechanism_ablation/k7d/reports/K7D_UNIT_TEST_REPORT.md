# K7-D 单元测试与训练器集成 Smoke 报告

日期：2026-12-16。测试脚本：`k7d/tests/test_k7d_buffer_fix.py`、五算法集成smoke（`/tmp/k7d_smoke`）。

## 1. 单元测试结果

命令：`python -I k7d/tests/test_k7d_buffer_fix.py` → `ALL_K7D_BUFFER_FIX_TESTS_PASSED`。

覆盖用例（每项对 DQN/SAC/PPO 的缓冲区实现分别验证，必要时含n-step/GAE边界）：
1. 正常成功终止：3步有效动作（含累积时延）后success终止；逐步奖励和=理论G；SAC/PPO缓冲奖励和=G、最后行done=True/success=1；DQN n-step终端flush首行=G、done=1、success=1。
2. 正常失败终止（premature_stop）：done=True、success=0，终止奖励0.7正确，缓冲done/terminal正确。
3. 越界失败（out_of_bounds）：同失败终止验证。
4. 达到最大决策步数（step_cap）：同终止验证。
5. 有效动作后下一状态无可行MEC：仅1条真实有效动作transition，合并本步时延与终止奖励0.7，`done=True`、`s2=0,m2=0,success=0`；Episode奖励和=G；无编造None动作transition；DQN/SAC/PPO均正确；PPO最后一行terminal=True。
6. 初始状态无可行MEC：记录`no_feasible_mec`终止与完整奖励0.7（D=0）；`n_learning_transitions=0`；DQN/SAC/PPO缓冲区均为空，不编造学习动作。
7. K7-D奖励历史SR分离：空窗口`sr_base=0.5`；任务结束后加入窗口，下任务开始`sr_base=(1+10)/(1+20)`；奖励恒等式成立且不含SR分母；逐步奖励和等于`0.3S+0.7(1-D/80000)`。
8. PPO Episode边界：先执行一个“有效动作后下一状态无可行MEC”Episode，再执行正常成功Episode；PPO buffer两行均terminal=True，chunk切分为[(0,1),(1,2)]，不跨Episode。

## 2. 五算法真实环境集成Smoke（1 Episode，无更新）

配置：`--state-mode pred --episodes 1 --schedule 4000 --mu-eta 0 --reward-a 0.3 --reward-b 0.7 --warmup 100000 --batch 32 --ppo-rollout 100000 --no-final-residual`，输出 `/tmp/k7d_smoke/{algo}`（独立临时目录，不进入正式训练）。

| 算法 | state_dim | 机制 | failure | D ms | actual_reward | delay_sub_reward | terminal_reward | buffered_reward_sum | buffer_matches_log | reward_identity_diff | n_transitions / terminal |
|---|---:|---|---|---:|---:|---:|---:|---:|---|---:|---|
| DQN | 159 | D 0.3/0.7 | out_of_bounds | 22264.27 | 0.505188 | 0.505188 | 0.7 | 0.505188 | True | -1.1e-16 | 119/1 |
| SAC | 159 | D 0.3/0.7 | out_of_bounds | 26918.53 | 0.464463 | 0.464463 | 0.7 | 0.464463 | True | +5.6e-17 | 160/1 |
| TD3 | 159 | D 0.3/0.7 | out_of_bounds | 22264.27 | 0.505188 | 0.505188 | 0.7 | 0.505188 | True | -1.1e-16 | 119/1 |
| DDPG | 159 | D 0.3/0.7 | out_of_bounds | 22264.27 | 0.505188 | 0.505188 | 0.7 | 0.505188 | True | -1.1e-16 | 119/1 |
| PPO | 159 | D 0.3/0.7 | out_of_bounds | 26976.47 | 0.463956 | 0.463956 | 0.7 | 0.463956 | True | 0.0 | 160/1 |

结论：五算法均从空目录初始化，159维状态，`mechanism=D`、reward_a=0.3、reward_b=0.7写入effective_config；实际学习缓冲区奖励与Episode日志奖励一致、终止标志1、奖励恒等式误差<1e-15；真实环境路径无异常，可启动K7-D正式训练。
