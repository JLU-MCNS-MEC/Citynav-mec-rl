# K11-C：K10-A 历史 Checkpoint 重新筛选报告（最终版）

**实验**：Stage17D-P9-K11-C — Checkpoint Selection Criterion Analysis  
**数据来源**：只读复用 K10-A Dev-300 45 组历史逐任务结果（5 算法 × 9 episodes × 300 = 13,500 条）；未重训、未修改 K10-A 历史结果。  
**审计**：45/45 Dev-300 journal 全部通过任务顺序、指标、K10-A 奖励恒等式、历史 SR 与 checkpoint SHA 独立审计；所有指标以完整 300 任务重算。

## 1. 四类预先固定筛选标准与 Dev-300 结果

| 标准 | 定义 | 选中 checkpoint | Dev Reward | Dev SR | 成功单步 L(ms) | Dev LCSR@120 | 成功/失败 |
|---|---|---|---|---|---|---|---|
| C1 | max_k10a_dev300_reward | sac ep5000 | 0.711986 | 43.33% | 99.06 | 37.00% | 130/170 |
| C2 | max_dev300_sr | ddpg ep3500 | 0.699785 | 58.33% | 113.64 | 37.67% | 175/125 |
| C3 | max_dev300_lcsr_120 | dqn ep4000 | 0.700595 | 56.67% | 109.77 | 40.67% | 170/130 |
| C4 | min_success_latency_sr_ge_0.50 | dqn ep4000 | 0.700595 | 56.67% | 109.77 | 40.67% | 170/130 |

Tie-breaking（固定于 `configs/k11_config.json`）：主指标全精度比较；完全相等时依次比较 SR 高、成功单步时延低、Avg Reward 高、LCSR@120 高、episode 低、算法顺序 dqn<ddpg<td3<sac<ppo。本次四标准未触发完全平局。C4 可行（45 个候选中有 16 个 Dev-300 SR≥0.50，满足约束中最低单步时延为 DQN ep4000 109.77ms）。

C3 预算敏感性：tau=100ms 选 SAC ep5000（LCSR@100=0.263333）；tau=120ms 主预算选 DQN ep4000（LCSR@120=0.406667）；tau=150ms 选 DQN ep4000（LCSR@150=0.533333）；tau=200ms 选 DDPG ep3500（LCSR@200=0.580000）。预算变化导致最优 checkpoint 变化，说明 LCSR 对预算定义敏感，主预算 tau=120ms 已预先固定。

## 2. 唯一选中 checkpoint 的 Val-Seen 2498 条闭环结果（历史复用/本次新增/重复选择）

| Checkpoint | 选中标准 | Val-Seen 来源 | Avg Reward | SR | 成功单步 L(ms) | 成功累积 L(ms) | LCSR@120 | 备注 |
|---|---|---|---|---|---|---|---|---|
| SAC ep5000 | C1 | 历史复用 | 0.702471 | 42.07% | 104.44 | 4304.9 | 32.79% | K10-A historical formal Val-Seen (C1 per algorithm) |
| DDPG ep3500 | C2 | 本次新增 | 0.691772 | 55.28% | 117.99 | 6116.0 | 35.55% | K11-C new continuous Val-Seen DDPG ep3500 |
| DQN ep4000 | C3,C4 | 历史复用 | 0.681759 | 50.96% | 118.23 | 5531.3 | 30.50% | K10-A historical formal Val-Seen (C1 per algorithm) |

Weighted05-SR 参考（历史复用 Val-Seen）：Avg Reward 0.711138，SR 55.76%，成功单步时延 107.90ms，累积 5454.9ms，LCSR@120 41.55%。

分类说明：C1/C3/C4 的 SAC ep5000、DQN ep4000 与 K10-A formal Val-Seen 精确匹配（同 checkpoint SHA、同任务顺序、独立历史 SR 协议、K10-A reward）故历史复用；C3 与 C4 重复选中 DQN ep4000 只保留一个唯一评估；C2 的 DDPG ep3500 无历史相同 checkpoint 结果，本次新增连续非分片 2498 任务，输出 `k11c_checkpoint_reselection/val_seen_runs/ddpg_ep3500/`。

## 3. 五个指定问题的回答

1. **原始奖励筛选是否系统性选择较低时延、较低 SR 的模型？** 是。45 个候选中 Dev-300 Avg Reward 与成功单步时延强负相关（Pearson≈-0.972，Spearman≈-0.916），与 SR 无正相关（Pearson≈-0.111，Spearman≈-0.065）。C1 全候选最优为 SAC ep5000（reward 0.711986，SR 仅 43.33%，成功单步时延 99.06ms 为最低时延组）；每算法 C1 在 DDPG（ep1500 vs maxSR ep3500）、TD3（ep3000 vs 2000）、SAC（ep5000 vs 2000）、PPO（ep5000 vs 3500）均选择了相对低 SR/低时延 checkpoint，仅 DQN ep4000 同为最高奖励与最高 SR。

2. **SR 最大化筛选是否改善 Val-Seen SR？** Dev-300 上 C2 选中 DDPG ep3500，Dev-300 SR 较 K10-A 历史 DDPG ep1500（46.67%）提高 11.67pp 至 58.33%（单步时延 106.79→113.64ms）。 在 Val-Seen 上 DDPG ep3500 实测 SR=55.28%，成功单步时延=117.99ms，相比 K10-A formal DDPG ep1500（SR=48.04%）变化 +7.25pp；相比 Weighted05-SR（SR=55.76%，时延=107.90ms）未在 SR 上超过 Weighted05-SR。

3. **LCSR 筛选能否取得更好的双目标折中？** C3（tau=120ms）选中 DQN ep4000（Dev LCSR@120=0.406667，SR 56.67%，单步 109.77ms），相比 C1 SAC ep5000（Dev LCSR@120=0.370000，SR 43.33%，单步 99.06ms）牺牲约 10.7ms 单步时延换取 +13.33pp SR 与 +3.67pp LCSR@120，是更偏成功率-时延折中的选择。Val-Seen 上 DQN ep4000 实测 SR=50.96%、单步=118.23ms、LCSR@120=30.50%；SAC ep5000 为 SR=42.07%、单步=104.44ms、LCSR@120=32.79%。C3 相对 C1 在 SR 与 LCSR 上更优但时延更高，二者均未同时超过 Weighted05-SR 的双指标（以表格/后续 LCSR 报告为准）。

4. **SR≥50% 的开发集选择标准能否泛化到 Val-Seen？** C4 选中 DQN ep4000，Dev-300 SR 56.67%（≥50%），Val-Seen SR=50.96%，仍满足 50% 门槛，相对 Dev 变化 -5.71pp，时延由 109.77ms 变为 118.23ms。 DDPG ep3500（Dev SR 58.33%）Val-Seen SR=55.28%，相对 Dev 变化 -3.05pp，仍≥50%。该约束在已有结果上表现为部分可迁移但绝对性能回落，不能将 Dev-300 门槛视作 Val-Seen 保证。

5. **是否存在优于当前 Weighted05-SR 的历史 checkpoint？** 截至本报告，K11-C 唯一选中 checkpoint 的 Val-Seen 结果中没有任何一个同时在 SR 与成功任务平均单步时延上超过 Weighted05-SR（SR=55.76%，时延=107.90ms）；SAC ep5000（SR=42.07%，104.44ms）、DQN ep4000（SR=50.96%，118.23ms）、DDPG ep3500（SR=55.28%，117.99ms）均未双指标同时超过 Weighted05-SR。

## 4. 数据与文件

- `K11_CHECKPOINT_SELECTION.csv`（45 行全部指标与选中标记）、`k11c_checkpoint_reselection/data/k11c_k10a_dev300_all45_metrics.csv`、`k11c_lcsr_curves_dev300_k10a45.csv`。
- 新 Val-Seen 结果：`k11c_checkpoint_reselection/val_seen_runs/ddpg_ep3500/`（journal/complete/DONE）；复用结果来源见 `k11c_dev300_reselection.json` 与 `k11d_boundary_equivalence_audit.json`。
- 无 Val-Seen 反选；所有标准与 tie rule 在运行前固定于 `configs/k11_config.json`。
