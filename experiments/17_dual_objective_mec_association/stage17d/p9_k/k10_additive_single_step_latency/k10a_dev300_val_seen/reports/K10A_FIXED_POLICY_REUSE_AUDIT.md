# K10-A 三种固定策略历史 Val-Seen 结果复用审计

生成时间：2026-12-19 16:31:57。Val-Seen 任务集：`/home/zhangty/workspaces/Citynav-mec-rl/experiments/06_closed_loop_success_rate/results/seed42/manifest.json`，manifest SHA256 `2da3781677e1376c7ff37ee029956c3a8d54aa0a85f81feca5858fe611123446`，split=val_seen 共 2498 条唯一任务，任务 ID 顺序 SHA256 `6dad0740bad5f6b796d91d894bd6e7cc70e468b5f7d389df323389410967acfa`。专家闭环 SR 先验文件：`/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k7_reward_mechanism_ablation/k7d_sr/reports/K7D_EXPERT_SR_PRIOR.json`，SHA256 `a6e3f1ec39b6d79d6c11c410dfc07f9c1ba3b3eac8ec6a86f674cc353228f914`。

Min-Latency：可复用，结论=复用历史有效逐任务结果并按 K10-A 原始奖励离线重算。历史阶段：K6-B fixed-policy sharded eval -> K7-D formal reuse audit -> K7-D-SR Val-Seen reuse verification。原始文件：
`/data/citynav_mec/runs/p9_k/k6b_eval/val_seen/fixed_min_latency/shard0/journal.jsonl`（SHA256 `abd43a4d30ecfefdf146b8cc581a3c6bc574954dfc6ec0cc1d5a6c6f2026e982`）
`/data/citynav_mec/runs/p9_k/k6b_eval/val_seen/fixed_min_latency/shard1/journal.jsonl`（SHA256 `45f505ec3ab4b16c62dd383879c2248944e600783cd6e8444de3918cfa42f1e6`）

复用核验：任务数 2498、唯一 ID 2498、任务集合与 Val-Seen manifest 完全一致、缺失 0、重复 0、额外 0；每条任务均含 success、d_sum_ms、service_count，且 service_count 与 steps 完全一致（等价于有效 MEC 服务次数），sum(model_selection)=steps 证明每一步均重新选择 MEC；无 no_feasible_mec/invalid_mec_action/energy_budget_exhausted 终止；历史 MEC 专家池、部署文件 mec_positions_k10.json、环境 env500、成功与终止条件均与 K10-A 训练/评估环境一致。非分片等价性：Min-Latency is a deterministic per-step argmin d_coll_ms rule with no dependence on state/history SR/task order; K7-D_FIXED_REUSE_AUDIT documented K6 cross-shard rerun exact per-task match and K7-D_FIXED_EQUIVALENCE_SMOKE.json all_exact_match=true; this audit verifies full 2498 unique task set, shard pattern tasks[shard::2], steps==service_count==model_selection sum, and no no-feasible/invalid terminations. 逐任务使用 `k10_common.K10Reward('K10-A')` 重新计算奖励，与 `ref_k10a` 公式恒等误差 0；历史 SR 序列按 Val-Seen manifest 顺序逐条核验，history_sr_before/after 与原始 K7-D-SR 记录一致（Min-Latency 历史分片日志的 sr_base_state 不作为状态输入，当前标准化历史 SR 序列按 manifest 顺序重建且该策略与 K10-A 奖励均不读取历史 SR 作为分母）。

K10-A 口径重算四项指标：N=2498，成功 1205 条，失败 1293 条，平均奖励 0.745031（按 sum(G_i)/2498，成功与失败任务均参与），SR 48.24%，成功任务平均单步服务时延 91.03 ms（先逐任务 D_i/T_i 再对成功任务等权平均），成功任务平均累积服务时延 4265.802 ms = 4.266 s。

标准化逐任务数据写入 `val_seen/min_latency/journal.jsonl`，SHA256 `859ed5f2a8bbe1eab9f9ceb0ab092a8f1513d51e3d8d6075c8b8a6834ba48fe9`；逐任务审计 PASS（奖励恒等误差 1.110e-16，历史 SR 误差 0.000e+00）。

Max-Quality-SR：可复用，结论=复用历史有效逐任务结果并按 K10-A 原始奖励离线重算。历史阶段：K7-D-SR new continuous non-sharded Val-Seen eval (2026-12-16)。原始文件：
`/data/citynav_mec/runs/p9_k/k7d_sr/eval/val_seen/fixed_max_quality_sr/journal.jsonl`（SHA256 `b72be92825e12d9f5facd3a1e119a3355ec4de90cb003674d2d11676ac471bc4`）

复用核验：任务数 2498、唯一 ID 2498、任务集合与 Val-Seen manifest 完全一致、缺失 0、重复 0、额外 0；每条任务均含 success、d_sum_ms、service_count，且 service_count 与 steps 完全一致（等价于有效 MEC 服务次数），sum(model_selection)=steps 证明每一步均重新选择 MEC；无 no_feasible_mec/invalid_mec_action/energy_budget_exhausted 终止；历史 MEC 专家池、部署文件 mec_positions_k10.json、环境 env500、成功与终止条件均与 K10-A 训练/评估环境一致。非分片等价性：single continuous process in original Val-Seen manifest order, no sharding, 2498 unique tasks, history-SR sequence verified 逐任务使用 `k10_common.K10Reward('K10-A')` 重新计算奖励，与 `ref_k10a` 公式恒等误差 0；历史 SR 序列按 Val-Seen manifest 顺序逐条核验，history_sr_before/after 与原始 K7-D-SR 记录一致（Min-Latency 历史分片日志的 sr_base_state 不作为状态输入，当前标准化历史 SR 序列按 manifest 顺序重建且该策略与 K10-A 奖励均不读取历史 SR 作为分母）。

K10-A 口径重算四项指标：N=2498，成功 1457 条，失败 1041 条，平均奖励 0.567215（按 sum(G_i)/2498，成功与失败任务均参与），SR 58.33%，成功任务平均单步服务时延 171.99 ms（先逐任务 D_i/T_i 再对成功任务等权平均），成功任务平均累积服务时延 8887.207 ms = 8.887 s。

标准化逐任务数据写入 `val_seen/max_quality_sr/journal.jsonl`，SHA256 `352ce520c24b7ecc21da0ea74c7ba43b4ab9d980677b5589201698eafc63e18d`；逐任务审计 PASS（奖励恒等误差 1.110e-16，历史 SR 误差 0.000e+00）。

Weighted05-SR：可复用，结论=复用历史有效逐任务结果并按 K10-A 原始奖励离线重算。历史阶段：K7-D-SR new continuous non-sharded Val-Seen eval (2026-12-16)。原始文件：
`/data/citynav_mec/runs/p9_k/k7d_sr/eval/val_seen/fixed_weighted05_sr/journal.jsonl`（SHA256 `b70912e752ff579d2817ef8111b8340d0b263136309d87f8ebceed31a9bd1e39`）

复用核验：任务数 2498、唯一 ID 2498、任务集合与 Val-Seen manifest 完全一致、缺失 0、重复 0、额外 0；每条任务均含 success、d_sum_ms、service_count，且 service_count 与 steps 完全一致（等价于有效 MEC 服务次数），sum(model_selection)=steps 证明每一步均重新选择 MEC；无 no_feasible_mec/invalid_mec_action/energy_budget_exhausted 终止；历史 MEC 专家池、部署文件 mec_positions_k10.json、环境 env500、成功与终止条件均与 K10-A 训练/评估环境一致。非分片等价性：single continuous process in original Val-Seen manifest order, no sharding, 2498 unique tasks, history-SR sequence verified 逐任务使用 `k10_common.K10Reward('K10-A')` 重新计算奖励，与 `ref_k10a` 公式恒等误差 0；历史 SR 序列按 Val-Seen manifest 顺序逐条核验，history_sr_before/after 与原始 K7-D-SR 记录一致（Min-Latency 历史分片日志的 sr_base_state 不作为状态输入，当前标准化历史 SR 序列按 manifest 顺序重建且该策略与 K10-A 奖励均不读取历史 SR 作为分母）。

K10-A 口径重算四项指标：N=2498，成功 1393 条，失败 1105 条，平均奖励 0.711138（按 sum(G_i)/2498，成功与失败任务均参与），SR 55.76%，成功任务平均单步服务时延 107.90 ms（先逐任务 D_i/T_i 再对成功任务等权平均），成功任务平均累积服务时延 5454.859 ms = 5.455 s。

标准化逐任务数据写入 `val_seen/weighted05_sr/journal.jsonl`，SHA256 `d3844800074b94b65e6c64b5bf84d9da2de2bec29cfee42c8f22f6c85a346764`；逐任务审计 PASS（奖励恒等误差 1.110e-16，历史 SR 误差 0.000e+00）。
