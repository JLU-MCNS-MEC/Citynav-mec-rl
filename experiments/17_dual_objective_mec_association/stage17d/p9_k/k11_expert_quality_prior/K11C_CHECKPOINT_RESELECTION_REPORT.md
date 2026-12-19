# K11-C：K10-A 历史 Checkpoint 重新筛选报告

**阶段**：Stage17D-P9-K11-C（Checkpoint Selection Criterion Analysis）  
**生成时间**：2026-12-19（CST）  
**数据来源**：只读复用 `k10_additive_single_step_latency/k10a_dev300_val_seen/dev300/` 已有 45 组 Dev-300 逐任务结果（5 算法 × 9 episodes × 300 任务 = 13,500 条），未重新训练、未修改任何 K10-A 历史文件。  
**主要数据文件**：
- `K11_CHECKPOINT_SELECTION.csv`（45 行全部指标 + 各标准选中标记）
- `k11c_checkpoint_reselection/data/k11c_k10a_dev300_all45_metrics.csv`
- `k11c_checkpoint_reselection/data/k11c_dev300_reselection.json`
- `k11c_checkpoint_reselection/data/k11c_lcsr_curves_dev300_k10a45.csv`
- `data/k11c_dev300_reselection.json`（同一结果副本）

## 1. 独立复核与指标重算

- 45 个 checkpoint journal 全部通过独立审计：任务数 300、任务 ID 与顺序严格匹配 Dev-300 manifest（SHA256 `a1477d25...`）、D/T/L 定义正确、`actual_episode_reward == ref_k10a(S,D,T)`（最大误差见 CSV）、历史 SR 字段 before/after 最大误差 0.0、checkpoint SHA256 与 K10-A 文件一致、无零服务非法记录。
- 对每个 checkpoint 重新计算 7 类指标：
  1. K10-A 原始平均奖励（全部 300 任务，含失败与零服务）；
  2. SR（成功/300）；
  3. 成功任务平均单步时延 `mean_i(D_i/T_i | S_i=1)`（逐任务等权，非 sum D/sum T）；
  4. 成功任务平均累积时延（ms 与 s 分别保存）；
  5. LCSR@100/120/150/200 ms（`sum_i[S_i*I(L_i<=tau)]/N`，分母 N=300）及完整曲线 tau=0..400ms 步长 1ms；
  6. 成功任务数；
  7. 失败任务数（并记录零服务数）。

## 2. 四类筛选标准（预先固定于 `configs/k11_config.json`）

| 标准 | 定义 | 全 45 候选中选中 | Dev-300 Avg Reward | Dev-300 SR | 成功任务平均单步时延 (ms) | Dev-300 LCSR@120 | 成功/失败 |
|---|---|---|---:|---:|---:|---:|---:|
| **C1** | 最大化 K10-A 原始平均奖励 | **SAC ep5000** | 0.711986 | 43.33% | 99.06 | 0.370000 | 130/170 |
| **C2** | 最大化 SR（并列优先低单步时延） | **DDPG ep3500** | 0.699785 | 58.33% | 113.64 | 0.376667 | 175/125 |
| **C3** | 最大化 LCSR@120ms（主预算 tau=120） | **DQN ep4000** | 0.700595 | 56.67% | 109.77 | 0.406667 | 170/130 |
| **C4** | 最小化成功任务平均单步时延 s.t. SR≥0.50 | **DQN ep4000**（可行） | 0.700595 | 56.67% | 109.77 | 0.406667 | 170/130 |

- C4 可行性：45 个候选中有 16 个满足 SR≥0.50（SR 最高 DDPG3500=58.33%，DQN4000=56.67%，DDPG3000=55.00%，PPO3500=55.33%，DQN3500=55.00% 等），因此可行；满足约束中成功单步时延最低为 DQN ep4000 的 109.77 ms（SAC 虽时延 99.06ms 但 SR 43.33% 不满足；DDPG 低时延候选 SR 不足）。
- Tie-breaking 规则（配置固定）：主指标全精度比较；若完全相等，依次：SR 高者 → 成功单步时延低者 → Avg Reward 高者 → LCSR@120 高者 → episode 低者 → 算法顺序 `dqn<ddpg<td3<sac<ppo`。本次四个标准均未触发完全平局。
- C3 预算敏感性（主预算 120ms 之外）：
  - tau=100ms：**SAC ep5000**（LCSR@100=0.263333=79/300；SR 43.33%，单步 99.06ms）
  - tau=150ms：**DQN ep4000**（LCSR@150=0.533333=160/300；SR 56.67%，单步 109.77ms）
  - tau=200ms：**DDPG ep3500**（LCSR@200=0.580000=174/300；SR 58.33%，单步 113.64ms）
  - 说明 LCSR 预算从 100→120→150→200ms 时，最优 checkpoint 由 SAC5000 → SAC5000（120）→ DQN4000 → DDPG3500 迁移，反映不同模型成功任务时延分布不同（详细数值见 JSON/CSV）。

### 2.1 各算法 C1 与最高 SR checkpoint 对照

| 算法 | C1（最高 Dev-300 奖励）ep / reward / SR / L | 该算法最高 SR ep / SR / L |
|---|---|---|
| DQN | ep4000 / 0.7006 / 56.67% / 109.77ms | ep4000 / 56.67% / 109.77ms |
| DDPG | ep1500 / 0.7039 / 46.67% / 106.79ms | ep3500 / 58.33% / 113.64ms |
| TD3 | ep3000 / 0.6858 / 37.33% / 107.79ms | ep2000 / 41.00% / 111.24ms |
| SAC | ep5000 / 0.7120 / 43.33% / 99.06ms | ep2000 / 44.33% / 108.51ms |
| PPO | ep5000 / 0.6620 / 53.33% / 125.91ms | ep3500 / 55.33% / 129.37ms |

## 3. Val-Seen 2498 闭环验证分类（历史复用 / 本次新增 / 重复选择）

C1、C2、C3、C4 去重后唯一选中 checkpoint 为 3 个：

| 唯一 checkpoint | 被哪些标准选中 | Val-Seen 处理 | 来源/进度 |
|---|---|---|---|
| **SAC ep5000** | C1（主预算 C3 敏感性 tau100 未改变选择） | **历史复用** | K10-A formal Val-Seen 已有完整 2498 条（`k10a_dev300_val_seen/val_seen/sac/`，checkpoint SHA 匹配，Task 顺序/历史 SR/K10-A reward 审计通过）；Val-Seen: Avg Reward 0.702471，SR 42.07%，成功单步时延 104.44ms，累积 4.305s（1051/1447） |
| **DQN ep4000** | C3（tau=120）、C4 | **历史复用** | K10-A formal Val-Seen 已有完整 2498 条（`val_seen/dqn/`，checkpoint SHA 匹配，审计通过）；Val-Seen: Avg Reward 0.681759，SR 50.96%，成功单步时延 118.23ms，累积 5.531s（1273/1225） |
| **DDPG ep3500** | C2 | **本次新增闭环测试** | 无历史完全相同 checkpoint 的 Val-Seen 完整结果（历史仅有 DDPG ep1500 formal 与 ep5000 supplement，均不是 ep3500）；本次按统一规范连续非分片运行 2498 条，输出目录 `k11c_checkpoint_reselection/val_seen_runs/ddpg_ep3500/` |

- 重复选择复用：C3 与 C4 同时选中 DQN ep4000，只保留一个唯一评估记录；C1 与 C3 敏感性不改变主预算选择时 SAC ep5000 共享同一结果。
- 所有结果严格区分 `historical_reused` / `new_continuous_2498`；不复用任何不等价或 checkpoint/episode 不一致数据；不使用 Val-Seen 反选 checkpoint。
- **DDPG ep3500 新 Val-Seen 进度**：截至本报告生成时已入队/运行，完整结果待阶段 6 报告补齐；其 Dev-300 指标（C2 选中）见上表。

## 4. 对指令要求的 5 个问题的回答（基于 Dev-300 重筛与已有/新增 Val-Seen 证据）

1. **原始奖励筛选是否系统性选择较低时延、较低 SR 的模型？**  
   是。45 个候选中 Dev-300 Avg Reward 与成功单步时延呈强负相关（Pearson r≈-0.972，Spearman≈-0.916），与 SR 几乎无关/略负（Pearson≈-0.111，Spearman≈-0.065）。C1 全候选最优为 SAC ep5000（reward 0.711986，但 SR 仅 43.33%，单步时延 99.06ms，为最低时延组）；5 算法中 C1 在 DDPG（ep1500 vs maxSR ep3500）、TD3（ep3000 vs 2000）、SAC（ep5000 vs 2000）、PPO（ep5000 vs 3500）均选了相对低 SR/低时延的 checkpoint，只有 DQN ep4000 同时是最高奖励和最高 SR。K10-A 历史正式选择（每算法 C1）确实偏向低时延，存在高 SR checkpoint 未被选中的系统现象。

2. **SR 最大化筛选是否改善 Val-Seen SR？**  
   Dev-300 上 C2 选中 DDPG ep3500，SR 从 K10-A 当时选择的 DDPG ep1500 的 46.67% 提升到 58.33%（+11.67pp），单步时延 106.79→113.64ms（+6.85ms）；但与 Val-Seen 上 Weighted05-SR 的 55.76% 仍需以 DDPG3500 新 Val-Seen 结果核对（报告将在完成后更新）。K10-A 历史 checkpoint 中，未按 C2 选择的 SAC5000/DQN4000 的 Val-Seen SR 分别为 42.07%/50.96%，均低于其 Dev-300 SR（43.33%/56.67%），说明 Dev-300→Val-Seen 存在分布差距；C2 是否能带来 Val-Seen SR 改善需等待 DDPG3500 新闭环结果，不能仅由 Dev-300 推断。

3. **LCSR 筛选能否取得更好的双目标折中？**  
   Dev-300 上 C3（tau=120ms）选中 DQN ep4000（LCSR@120=0.4067，SR 56.67%，单步 109.77ms），兼顾较高成功率与较低时延，相对 C1 SAC5000（LCSR@120=0.3700，SR 43.33%）更偏 SR 折中；Val-Seen 复用结果 DQN4000 为 SR 50.96% / 118.23ms，Avg Reward 0.6818，LCSR 需结合完整曲线评估（见后续 LCSR 分析）。预算改变会改变最优 checkpoint（100/120→SAC5000，150→DQN4000，200→DDPG3500），说明没有单一 LCSR 预算普适最优；应在 Dev-300 上预先固定 tau=120 并只用于因果选择，不能事后按 Val-Seen 调 tau。

4. **SR≥50% 的开发集选择标准能否泛化到 Val-Seen？**  
   C4 要求 Dev-300 SR≥50% 且成功单步时延最低，选中 DQN ep4000（Dev-300 SR 56.67%，单步 109.77ms）；其 Val-Seen SR 50.96%，仍约束满足 50% 门槛（下降 5.70pp），单步时延 118.23ms（上升 8.46ms）。DDPG ep3500 Dev-300 SR 58.33% 新 Val-Seen 结果待补齐；已有 K10-A DDPG ep1500（Dev-300 SR 46.67%）Val-Seen SR 48.04%，说明 Dev-300 门槛策略在部分算法上可大致保持但绝对性能会回落，需结合新结果最终判定。

5. **是否存在优于当前 Weighted05-SR 的历史 checkpoint？**  
   在已完成的 Val-Seen 结果中，K11-C 当前选中的历史复用 SAC5000（SR 42.07%，单步 104.44ms，reward 0.7025）与 DQN4000（SR 50.96%，118.23ms，reward 0.6818）均未在 SR 与单步时延上同时超过 Weighted05-SR（SR 55.76%，107.90ms，reward 0.7111）；DDPG3500 新结果完成后将补全最终比较；就目前证据，尚无历史 K10-A checkpoint 同时超过 Weighted05-SR 的双目标表现（后续将结合 DDPG3500 与 Pareto/LCSR 结果最终确认）。

## 5. 与 K10-A 历史选择的一致性说明

- K10-A 历史选择是在每个算法内用 Dev-300 Avg Reward 选择（每算法 1 个，共 5 个）；K11-C 的 C1 按本次指令在**全部 45 个候选**中最大化同一指标，故全候选 C1=SAC ep5000（K10-A 各算法选择结果中 SAC 本身也是 ep5000）；C1 在各算法内结果与 K10-A 历史选择一致（DQN ep4000、DDPG ep1500、TD3 ep3000、SAC ep5000、PPO ep5000）。本报告同时保留“全候选全局 C1”与“每算法 C1”口径，明确区分。
