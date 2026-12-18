# K9-C 奖励正确性审计（训练前初版）

生成时间：2026-12-18 15:54:29。

- 环境/单位检查：`env500.json` 中 `d_max_ms=400.0`（ms，单步端边服务时延约束）；K9-C `D_ref=400.0 ms`；`D_i_ms` 为有效 MEC 服务时延累积（ms）；`T_i=env.completed_inference_count` 与 `service_count/effective_mec_service_count` 一致；`c_i=D_i/(T_i*400)`；未对时延/奖励做任意裁剪。
- 单元测试：`ALL_K9C_REWARD_REPLAY_TESTS_PASSED`（公式、步和、失败0、终止一次、T=0、无可用MEC无虚假动作、全部终止场景×三算法、DQN n-step 终态转移、DDPG/SAC Replay 实际奖励）。
- 真实环境 smoke：{('通过 ' + str(smoke.get('n_pass')) + '/' + str(smoke.get('n_runs'))) if rows else '待运行'}（见 `K9C_UNIT_TEST_REPORT.md`）。
- 训练前状态：奖励函数已实现，正式训练尚未启动；最终逐局审计（15000 局）将在训练完成后写入本文档（由 `k9c_analysis.py` 覆盖为最终版）。
