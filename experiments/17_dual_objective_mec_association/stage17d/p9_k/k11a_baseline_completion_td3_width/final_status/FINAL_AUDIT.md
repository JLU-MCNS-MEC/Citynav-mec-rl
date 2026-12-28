# Final Audit — K11-A-Baseline-Completion-TD3-Width

Generated: 2026-12-29 03:05:09 | status: **final_passed_remote_verified**

- Training completed: SAC-S3 resume 4000→6000; Standard DQN 0→6000; TD3-T3 0→5000; TD3-T4 0→5000.
- Acceptance pre-push all pass: **True**; GitHub remote verified: **True**; final all pass: **True**.
- Figures: 13 manifest entries (Figures 1–11 + supplement variants).
- TD3 offline probe: 25/25 available; all T0–T4 deterministic single-node maxshare=1.0 entropy=0.0.
- C1 candidates: [3500, 4000, 4500, 5000]; selected: PPO=Ep4000, DDQN=Ep4500, DDPG=Ep4500, DQN=Ep4000, SAC=Ep4000
- Val-Seen DRL tasks each: 2498 unique; fixed strategies: 2498 unique; all 8 strategies audited.

## Mandatory checks

| Check | Result |
|---|---|
| C1候选严格仅[3500,4000,4500,5000]且每算法4个 | **PASS** |
| 每算法C1按Dev-300奖励及tie规则选中最佳候选 | **PASS** |
| 五算法四个候选checkpoint均存在且SHA-256一致 | **PASS** |
| 五DRL Val-Seen各2498任务且task_id唯一、独立审计通过 | **PASS** |
| 固定策略Min-Latency/Max-Quality-SR/RAGA-SR历史journal复用均审计通过 | **PASS** |
| Val-Seen 8策略（5 DRL+3固定策略）完整指标/审计齐全 | **PASS** |
| 训练Reward曲线x0–5000、y0.5–0.8、1×3 M100/M150/M200、300dpi PNG+PDF+源CSV+脚本 | **PASS** |
| 训练Reward最终统计为原始raw episode_reward[4501..5000]均值（恰500条，非M100/M200） | **PASS** |
| Figures 1–11全部生成（300dpi PNG+PDF+源CSV+脚本） | **PASS** |
| Standard DQN vs DDQN目标单元测试9/9通过 | **PASS** |
| SAC-S3严格续训4000→6000状态连续、无alpha/优化器/回放/探索/奖励重置、原S3未改动 | **PASS** |
| TD3-T3/T4实际Linear层结构审计与Ep3000–5000固定离线probe（25个checkpoint）完成 | **PASS** |
| 历史复用与新运行来源、checkpoint路径/SHA、指标重算审计可追溯 | **PASS** |
| checkpoint SHA清单登记全部新训练与历史对照checkpoint | **PASS** |
| GitHub最终交付推送并远端验证 | **PASS** |
| 最终报告包含完整10部分 | **PASS** |

## Anomalies / limitations

- 无训练崩溃/OOM/NaN；TD3 T3/T4 及 T0–T2 存在确定性单节点集中（max_node_share=1.0, entropy=0.0, top1=node5），作为研究结果保留，未自动调参/重启。
- DQN history 未记录 q_value_max，因此 Figure 4 Qmax 面板仅显示有该字段的 DDQN，DQN 留空并在源 CSV 标注。
- 固定策略为历史闭环策略 journal 独立审计复用；TD3 新增配置按指令不做闭环测试；未执行 Val-Unseen/Test。
