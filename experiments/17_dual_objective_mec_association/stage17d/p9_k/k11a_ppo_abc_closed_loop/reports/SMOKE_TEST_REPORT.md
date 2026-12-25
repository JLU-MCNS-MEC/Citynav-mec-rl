# K11-A-PPO-ABC-ClosedLoop Smoke Test 报告

- 时间：2026-12-25 19:52:21
- 三种改进 PPO 在独立临时 smoke 目录各运行完整 Dev-300 前 2 条任务（不完全/不污染正式 300 与 2498 历史状态），用于验证闭环 worker、PPO-B 融合先验、PPO-C 双值头 strict 加载、奖励/历史 SR 更新与审计逻辑。
- 另在复制 smoke 目录上删除第2行与 DONE 后重新启动 worker，验证从 per-task journal 断点恢复（历史 SR 连续性/确定性结果一致）。

| 算法 | n | audit_pass | avg_reward | SR | L_succ(ms) | C_succ(ms) | SLE | checkpoint |
|---|---|---|---|---|---|---|---|---|
| PPO-A | 2 | True | 0.777604 | 100.00% | 98.8425287823566 | 6411.031784446224 | 0.777604 | ep6000 sha=c4f655c155e6... |
| PPO-B | 2 | True | 0.768951 | 100.00% | 102.68858084799837 | 6543.725850550627 | 0.768951 | ep6000 sha=cbd5f49ed60a... |
| PPO-C | 2 | True | 0.575215 | 0.00% | None | None | 0.000000 | ep6000 sha=b287861e60d8... |
- PPO-A smoke diag: same_expert_hit=1.0 regret=0.0 dominance_viol=0.0 prior_agree=None correction=None correction_lower_lat=None correction_higher_quality=None policy_entropy=0.42651287925621595
- PPO-B smoke diag: same_expert_hit=1.0 regret=0.0 dominance_viol=0.0 prior_agree=0.5691056910569106 correction=0.43089430894308944 correction_lower_lat=0.0 correction_higher_quality=0.7169811320754716 policy_entropy=0.8268411887991518
- PPO-C smoke diag: same_expert_hit=0.7388888888888889 regret=25.965515061074818 dominance_viol=0.2611111111111111 prior_agree=None correction=None correction_lower_lat=None correction_higher_quality=None policy_entropy=1.000021616698388

断点恢复测试：{'orig_n': 2, 'resumed_n': 2, 'row2_reward_equal': True, 'task_ids_equal': True, 'history_continuity': True}

- 结论：smoke 三算法全部 audit_pass，PPO-B prior/logit/correction 统计字段完整，PPO-C 双值头 strict 加载成功；可进入正式 Dev-300 C1 三卡并行评测。
