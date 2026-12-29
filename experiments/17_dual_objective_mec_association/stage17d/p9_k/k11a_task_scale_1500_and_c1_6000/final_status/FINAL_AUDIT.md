# Final Audit — K11-A Task-Scale 1500x4 + C1 6000

Generated: 2026-12-29 19:42:28 | status: **final_passed_remote_verified**

- Route A: six DRL × six candidates [3500..6000] Dev-300 C1 complete; nine-strategy Val-Seen 2498 (six DRL selected checkpoints + three reused audited fixed policies).
- Route B: Train1500 (Train1000 ∪ Extra500) × 4 independent rounds; six algorithms fresh 0→6000 = 36000 episodes; all key checkpoints saved; no route-B closed-loop.
- Acceptance pre-push all pass: **True**; GitHub remote verified: **True**; final all pass: **True**.
- Figures1–10 manifest entries: 10; checkpoint manifest: {'n_new_training_files': 120, 'n_route_a_candidates': 36, 'n_selected_copies': 6, 'n_unique_paths': 162, 'all_route_b_exist': True, 'all_route_a_exist': True, 'all_recorded_candidate_sha_match': True, 'total_route_b_checkpoint_bytes': 9933260552}.

## Mandatory checks

| Check | Result |
|---|---|
| 路线A：六种正式DRL配置与指定历史配置一致（含环境/奖励/复用/新训练配置审计） | **PASS** |
| 路线A：六种算法均有Episode 1–6000完整训练记录 | **PASS** |
| 路线A：每种算法均有六个合法C1候选点[3500,4000,4500,5000,5500,6000] | **PASS** |
| 路线A：合计36组Dev-300测评记录完整且每组300条任务、独立审计通过 | **PASS** |
| 路线A：无3000及以前/6000之后checkpoint参与正式筛选；所有候选符合统一规则 | **PASS** |
| 路线A：所有正式C1选中checkpoint符合统一C1规则（最高Dev-300未舍入AvgReward，平局规则） | **PASS** |
| 路线A：六种DRL均完成或复用合法2498条Val-Seen完整闭环（无分片、确定性、原始journal可审计） | **PASS** |
| 路线A：三种固定策略Min-Latency/Max-Quality-SR/RAGA-SR历史journal已复核 | **PASS** |
| 路线A：九种策略（6 DRL + 3固定）五项闭环指标齐全可复算且无独立分片 | **PASS** |
| 路线A：没有使用Val-Seen反选checkpoint（SLE/SR-only/训练奖励均未用于选择） | **PASS** |
| 路线B：Train1500包含1500条唯一任务且Train1500=Train1000∪Extra500（两集合空交） | **PASS** |
| 路线B：原始1000与新增500任务关系已核实；与Dev-300/Val-Seen/Val-Unseen/Test数据隔离检查通过 | **PASS** |
| 路线B：四轮任务排列均完整、独立且每个独立任务在6000episode中恰好出现4次 | **PASS** |
| 路线B：六种算法使用完全相同的1500任务文件、四轮排列与6000 episode任务映射 | **PASS** |
| 路线B：六种算法均从Episode 0独立初始化（未加载历史权重/优化器/回放/计数器） | **PASS** |
| 路线B：六种算法均完成6000 episode，共36000条完整训练episode记录且无重复遗漏 | **PASS** |
| 路线B：六种算法所有关键checkpoint（Ep500–6000及last.pt）完整保存 | **PASS** |
| 路线B：未执行1500x4组的Dev-300/C1/Val-Seen/Val-Unseen/Test闭环测试 | **PASS** |
| 路线B：无未经授权的算法/超参数修改（与历史正式配置逐项核对一致） | **PASS** |
| 交付物：Figure1–Figure10全部生成（300dpi PNG+矢量PDF+源CSV+可复现脚本） | **PASS** |
| 交付物：所有训练奖励曲线横坐标0–6000、纵坐标0.5–0.8且无二次平滑 | **PASS** |
| 交付物：训练最终奖励均采用Ep5501–6000原始episode_reward均值（恰500条，非M100/M150/M200） | **PASS** |
| 交付物：完整最终报告生成（结论先行+7部分） | **PASS** |
| 交付物：checkpoint_manifest / completion_manifest / REPRODUCE.md 生成 | **PASS** |
| GitHub提交并推送成功且远端关键文件/commit核验成功 | **PASS** |

## Anomalies / limits / notes

- TD3-T0集中/坍塌诊断以训练动作分布/熵与固定离线probe记录；离线probe只做前向argmax，不执行导航闭环、不用于筛选checkpoint。
- 1500×4未做任何闭环测试，不宣称Val-Seen泛化提升；单随机种子不做统计显著性结论。
- 一些原始history字段命名不同（selected_mec_counts/selected_node_counts、action_entropy/action_distribution_entropy、TD3无现成maxshare字段等），导出时从原始selected counts/action_distribution/recorded fields规范化为统一列，未修改原始history与算法。

