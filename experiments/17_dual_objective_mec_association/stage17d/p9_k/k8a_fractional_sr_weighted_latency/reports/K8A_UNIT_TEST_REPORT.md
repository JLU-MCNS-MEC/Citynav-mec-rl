# K8-A 单元测试报告（奖励 / eta / Replay Buffer 重算 / 终止与缓冲）

生成时间：2026-12-17 14:52:33（北京时间 UTC+8）。测试命令：`/home/zhangty/envs/citynav-mec/bin/python -I tests/test_k8a_reward_replay_eta.py`。
返回码：0；输出判决：`PASS test_reward_step_identities
PASS test_reward_components_and_references
PASS test_eta_update_schedule_and_zero_sr
PASS test_replay_recompute_and_audit
PASS test_nstep_replay_raw_delay
PASS test_episode_buffer_termination_cases
ALL_K8A_REWARD_REPLAY_ETA_TESTS_PASSED`；全部通过：**True**。

## 覆盖用例
1. Reward step identity across termination paths：成功、Premature Stop、Out of Bounds、Step Cap、Collision、Energy Exhausted、No Feasible MEC 初始/动作后、最后有效决策触发终止；均验证 `sum r_t == (eta*S - D)/80000`，成功终端奖励只出现一次，失败终端成功奖励为 0。
2. Reward components and references：`G=(eta*S-D)/80000`、单步时延惩罚 `-d_t/80000`、固定参考 K7-D `0.3S+0.7(1-D/80000)` 与 K8-A 固定 η=25000 `(25000S-D)/80000`；拒绝 NaN/Inf η。
3. eta updater：每 500 episodes 更新 `eta_next=D_avg/SR`（用 500 个完整已结束 Episode，无未来数据）；SR=0 保留上阶段有限 eta 并记录 warning/anomaly；exact schedule；episode 5000 记录最终估计 η；状态字典/恢复一致性。
4. Replay Buffer：保存原始 delay_ms、terminal-success 标志、eta_collected 与 r_collected；η 改变后旧经验按当前 η 重算（非终止 transition 不含成功奖励项不受影响；成功终止 transition 按 `-(η_new-η_old)/80000` 变化）；历史 r_collected 不被改写；非终止 transition 不允许 succ_term=1；拒绝非有限/负时延。
5. N-step replay（DQN）：终端成功产生终止 transition 的 raw delay_sum/succ_term 与 recomputed reward 一致；非终止 transition succ_term=0。
6. Episode buffer/termination：真实样例模拟成功终止、失败终止、无可行 MEC 初始状态（不伪造动作/不写 transition）、最后有效动作后无可行 MEC（合并终止奖励到该真实 transition，done=True、只写一次）；buffer reward sum = episode reward。

## 单元测试输出
```
PASS test_reward_step_identities
PASS test_reward_components_and_references
PASS test_eta_update_schedule_and_zero_sr
PASS test_replay_recompute_and_audit
PASS test_nstep_replay_raw_delay
PASS test_episode_buffer_termination_cases
ALL_K8A_REWARD_REPLAY_ETA_TESTS_PASSED
```

