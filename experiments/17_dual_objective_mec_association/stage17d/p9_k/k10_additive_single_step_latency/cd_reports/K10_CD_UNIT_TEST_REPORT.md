# K10-C / K10-D 奖励单元测试报告

生成时间：2026-12-19 07:50:24。

执行命令：`PYTHONDONTWRITEBYTECODE=1 /home/zhangty/envs/citynav-mec/bin/python -I cd_tests/test_k10_cd_reward.py`
测试文件：`cd_tests/test_k10_cd_reward.py`；日志：`/data/citynav_mec/logs/p9_k10_cd/unit_test.log`
结果：**ALL_K10_CD_UNIT_TESTS_PASSED**（80 PASS，rc=0）。

## 覆盖的 16 类测试
1. K10-C 奖励正确性：L=150ms 成功 `0.2+0.8*(1-150/400)=0.7000`，失败 `0.8*0.625=0.5000`。
2. K10-D 奖励正确性：L=150ms 成功 `0.3+0.7*0.625=0.7375`，失败 `0.7*0.625=0.4375`。
3. 成功-失败奖励差：K10-C=0.2000；K10-D=0.3000。
4. 时延敏感性：L下降10ms时成功奖励增加 K10-C=0.0200、K10-D=0.0175（精确）。
5. 时延尺度边界：L=50/100/150/200/300/400ms，成功/失败逐步求和与公式一致（<1e-8）。
6. 相同单步时延不同服务步数：10×150ms、50×150ms、100×150ms 完整奖励完全相同（差<1e-9）。
7. 随机轨迹：每配置 1000 条成功 + 1000 条失败（T∈1..100，d∈20..300ms），逐步奖励求和与公式最大误差 ≤5.56e-16 <1e-6。
8. 历史 SR 独立性：H_raw=0.2/0.4/0.5/0.6/0.8/0.917，固定 S,L 时 K10-C/D 奖励严格一致（差<1e-12）。
9. 零服务失败：T=0 -> step 奖励/分量/公式奖励全 0，L=null，无除零。
10. 有有效服务后无可用 MEC 终止：T>0 失败终止仅一次补偿且等于公式。
11. 终止原因 collision/out_of_bounds/energy_budget_exhausted/step_cap/premature_stop：均按同一失败公式，无额外退款。
12. DQN/DDPG Replay Buffer：真实 K10CDReplay/K10CDNStep 存储时延反馈+终端补偿原值；audit pass；零服务行 reward=0；错误终端补偿被拒绝。
13. PPO Rollout Buffer：真实 K10CDPpoBuffer 保存实际奖励、rows 与 audit 一致；零服务行合法；正的 r_latency（运行平均 c_t 下降）合法且可精确 telescoping。
14. 环境/逐步/任务/日志一致性：components 分项之和、step_latency_feedback_sum+terminal、与 episode reward 恒等。
15. 断点恢复状态一致性：Replay/PPO buffer state_dict 往返一致；另见 smoke 测试中 DQN/PPO 真实训练 2-episode 与 1+resume 的 episode2 逐字段完全一致（max_abs_diff=0.0）。
16. K10-A 回归测试：将新实现 alpha=0.1,beta=0.9 与原 `scripts/k10_common.py` K10Reward 在随机轨迹上逐步奖励/分量逐项比较，max diff=0.0；并验证 K10-D 与 K9-A 成功奖励相同而失败奖励不同（K10-D 失败=0.7*(1-L/400)>0；K9-A 失败=0）。

## 关键测试输出摘录
```
[PASS] T13_K10-D_positive_rlat rl=0.262500
[PASS] T14_K10-C_components 
[PASS] T14_K10-D_components 
[PASS] T15_K10-C_replay_roundtrip 
[PASS] T15_K10-C_ppo_roundtrip 
[PASS] T15_K10-D_replay_roundtrip 
[PASS] T15_K10-D_ppo_roundtrip 
[PASS] T16_K10A_regression maxd=0.000e+00 maxc=0.000e+00
[PASS] T16b_K10D_vs_K9A_L50 
[PASS] T16b_K10D_vs_K9A_L150 
[PASS] T16b_K10D_vs_K9A_L300 
ALL_K10_CD_UNIT_TESTS_PASSED n=80
```
