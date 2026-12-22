# DATA_DICTIONARY — K10-A/K11-A 6000-Episode 统一闭环评估数据说明

本目录只包含本次新建实验结果，历史实验目录保持只读、未被覆盖或删除。

## 1. 核心数据文件

| 文件 | 说明 |
|---|---|
| `checkpoint_inventory.csv/json` | 154 个候选检查点（2组×7 DRL×11候选 Ep1000–6000）的路径、SHA256、字节数、Ep≤6000、网络/目标值元数据审计 |
| `historical_dev300_metrics.csv` | 旧5算法×2组×9 Ep=90 个历史 Dev-300 结果的只读重算与复用审计（checkpoint/任务/seed/奖励/历史SR/300行完整） |
| `historical_valseen_audit.csv` | 历史 10 个旧 C1 DRL Val-Seen + 3 个固定策略的完整 2498 行复用审计（仅同检查点 SHA 才可复用） |
| `historical_c1_rule_check.csv` | 统一 C1 tie rule 对历史同 9 候选复核结果 |
| `quality_provenance.json` | Q_SR / Q_F1 五专家名称、检查点、SHA、数值、来源与泄露风险记录 |
| `dev300_all_candidates.csv` | 154 个候选的 Dev-300 重算指标、来源（历史复用/新评估）、来源 journal SHA、C1 选中标记 |
| `c1_selected_checkpoints.csv/json` | 两组×7算法最终 C1 选中检查点、新旧对比、changed flag、Val-Seen 复用/新跑模式 |
| `all_strategy_val_seen_metrics.csv/json` | 两组×11策略（7 DRL+4固定）全量指标（N=2498，逐任务原始行重算） |
| `reward_contribution_decomposition.csv` | 成功/失败奖励贡献分解、条件奖励、失败时延/步数、失败奖励占比 |
| `task_alignment_audit.csv` | 18 个数据集（14 DRL + 4 固定）2498 行、唯一 task_id、任务集合与 manifest 顺序对齐审计 |
| `pareto_analysis.csv` | 每组 11 策略 SR–L_succ Pareto 非支配/支配关系 |
| `fixed_mixture_boundary.csv` / `fixed_mixture_boundary_meta.json` | 4 固定策略按任务随机混合参考边界（仅补充对照，不参与 C1） |
| `pareto_vs_fixed_mixture.csv` | 每个 DRL 的等 SR 时延节省 / 等时延 SR 增益及可行域/不可行说明 |
| `bootstrap_summary.csv` | 各数据集点估计、地图簇配对 Bootstrap 95% CI（10000 次，seed=20261222） |
| `bootstrap_pairwise_all.csv` | 全部组内/跨组/固定比较差值、CI、p_boot、Holm/BH 校正 |
| `bootstrap_focus.csv` | 聚焦比较（best-SWSE DRL vs 固定、K10 vs K11、RAGA-F1 vs RAGA-SR、top3 DRL 两两） |
| `bootstrap_metadata.json` | Bootstrap 方法、地图簇、seed、校正与单训练种子限制说明 |

## 2. 每策略逐任务数据

- DRL 完整结果：`val_seen/{K10-A,K11-A}/{strategy}/journal.jsonl` + `tasks.csv`（strategy ∈ dqn, ddqn, dueling_dqn, ppo, sac, td3, ddpg）。
- 固定策略完整结果（两实验组共享同一环境/任务）：`fixed_policies/{strategy}/journal.jsonl` + `tasks.csv`（min_latency, max_quality_sr, raga_sr, raga_f1）。
- 每个 `journal.jsonl` 含全部 2498 个任务（严格 Val-Seen manifest 顺序，禁止分片）；`tasks.csv` 至少包含：`experiment, algorithm, checkpoint_episode, checkpoint_path, task_id, map_id, success, terminal_reason, decision_steps, valid_service_steps, cumulative_e2e_latency_ms, avg_single_step_latency_ms, original_reward, swse_contribution, lcsr_120_contribution, selected_mec_counts, selected_expert_counts, no_feasible_mec_count`。
- 额外保留字段：`checkpoint_sha256`, `task_index`, `order_idx`, `formula_episode_reward`, `reward_identity_error`, `history_sr_before`, `history_sr_after`, `zero_service_task`, `selected_mec_counts_available`, `result_source`, `reused_from`, `source_journal_path`, `source_journal_sha256`。

## 3. 关键定义

- `S_i∈{0,1}` 任务成功；`T_i` 有效 MEC 服务次数；`D_i` 累计端到端服务时延；`L_i = D_i/T_i`（`T_i>0`，否则 null）。
- 原始训练/测试奖励（未改）：`R_i = 0.1*S_i + 0.9*(1 − L_i/400)`；`T_i=0` 失败 `R_i=0`。`R_avg = (1/N)Σ R_i`，N=2498，包含成功与失败。
- `SR = Σ S_i / N`；`L_succ = mean_{S_i=1}(L_i)`（成功任务等权，非服务步池化）；`C_succ = mean_{S_i=1}(D_i)`。
- `SWSE = (1/N)Σ S_i*(1 − 0.9*L_i/400) = SR*(1 − 0.9*L_succ/400) = (1/N)Σ S_i R_i`；失败项 SWSE 贡献为 0；恒等式逐成功任务与整体校验。
- `LCSR(τ) = (1/N)Σ S_i*I(L_i≤τ)`，分母始终 2498；主报告 τ=120ms；完整阈值与 0–400ms 步长1ms 曲线见图3源 CSV。
- `R_success_contrib = (1/N)Σ S_i R_i (=SWSE)`；`R_failure_contrib = (1/N)Σ(1−S_i)R_i`；`R_avg = R_success_contrib + R_failure_contrib`。
- `swse_contribution` 列 = `S_i * R_i`（成功任务即 `R_i`，失败任务 0）；`lcsr_120_contribution` = `S_i * I(L_i≤120)`；二者按 N 平均即为对应总体指标。
- `avg_single_step_latency_ms` 对零服务失败任务为 null（CSV 中空白），不得伪造。

## 4. 不可恢复字段的诚实标记

- 历史日志（K10/K11 旧 C1、历史固定策略、历史 Dev-300）原始文件未记录逐任务 10 个 MEC 节点选择计数（`selected_mec_counts`），因此统一 CSV/JSONL 中该字段显式标记 `UNAVAILABLE`，`selected_mec_counts_available=false`；绝不伪造或编造。
- `selected_expert_counts` 可由历史 `expert_selection_counts` 映射获得并保留；新运行（Standard/Dueling DQN、RAGA-F1、5500/6000 候选）记录真实 `selected_mec_counts`（10节点计数）。
- `terminal_reason` 从历史 `termination_reason` 映射；`map_id` 从历史 `map` 映射；`decision_steps` 从 `navigation_steps`；`valid_service_steps` 从 `valid_mec_service_count`；`original_reward` 从 `actual_episode_reward`；`cumulative_e2e_latency_ms` 从 `cumulative_e2e_ms`。
