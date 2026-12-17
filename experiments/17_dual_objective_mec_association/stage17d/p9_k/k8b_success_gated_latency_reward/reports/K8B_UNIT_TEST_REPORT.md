# K8-B 单元测试与真实环境 Smoke 报告

生成时间：2026-12-17 18:55:32（北京时间 UTC+8）。

## 1. 单元测试（`tests/test_k8b_reward_replay.py`）
- 运行结果：**ALL_K8B_REWARD_REPLAY_TESTS_PASSED**（returncode=0）。
- 覆盖：相同成功任务条件下时延越低奖励越高；不同时延/不同失败类型（premature_stop、out_of_bounds、step_cap、collision、no_feasible_mec、energy_budget_exhausted、invalid_mec_action）完整任务奖励均为 0；成功/失败逐步奖励求和与任务级公式一致；成功终端奖励 +1 与失败终端补偿 +D_i/80000 各仅写入终止 transition 一次；Replay Buffer 存储 delay_ms/r_latency/terminal_comp/success/done/reward 与审计；DQN n-step 原始逐时延与终端补偿；正常成功/失败、初始无可行 MEC（不伪造动作）、最后有效动作后无可行 MEC（合并到最后一个真实 transition，done=True）场景。
- 测试源码：`tests/test_k8b_reward_replay.py`；执行输出：```ALL_K8B_REWARD_REPLAY_TESTS_PASSED```

## 2. 真实环境 Smoke（非正式结果；参数 `--episodes 2 --warmup 20 --batch 16 --save-every 1`）
| 算法 | 行数 | 最大|奖励恒等式误差| | Buffer全一致 | terminal_events全为1 | 失败奖励值 | 成功奖励值 | effective_updates |
|---|---:|---:|---|---|---|---|---|---|
| DQN | 3 | 1.110e-16 | True | True | [1.1102230246251565e-16, 8.326672684688674e-17, -5.551115123125783e-17] | [] | [24, 47, 72] |
| SAC | 2 | 1.665e-16 | True | True | [1.6653345369377348e-16, -1.1102230246251565e-16] | [] | [36, 58] |
| TD3 | 2 | 1.110e-16 | True | True | [1.1102230246251565e-16, 8.326672684688674e-17] | [] | [25, 48] |

- DQN 另做了从自身 `last.pt` 的断点恢复 smoke（ep2→ep3，history 连续，replay size/step 恢复一致）；未从 K6/K7/K8-A checkpoint 加载。
- Smoke 两局均为失败 OOB，失败完整奖励精确为 0（浮点误差 ~1e-16），证明失败终端补偿正确抵消时延惩罚且 Buffer 一致。

