# HISTORICAL_REUSE_AUDIT — 历史结果可复用性审计

生成时间：2026-12-22 19:12:28

只读审计历史数据，未修改、覆盖或删除任何历史文件。

## 检查点清单

- 候选检查点总数：154（14 DRL策略×11候选 Ep1000–6000，全部 Ep≤6000）。
- 元数据/结构审计通过：154，失败：0。
- 不同检查点路径数：154；不同 SHA256 数：154；重复 SHA 组：0。
- 清单：`data/checkpoint_inventory.csv`（含 SHA、字节数、元数据、网络结构、目标值标志、来源）。

## 历史 Dev-300（旧5算法×2组×9 Episode = 90 任务）

- 审计通过且可复用：90/90；不可复用：0。
- 复用条件：完整300行、任务顺序/task_id/task_index/map 完全一致、checkpoint SHA/路径匹配、run_meta manifest_sha/task_ids_sha/seed42/reward常量(0.1/0.9/400/0=λhist,γ=1)/n_tasks=300/max_tasks_smoke=None 全部通过、逐任务公式/时延/历史SR/终态字段校验通过。
- 详细逐候选记录：`data/historical_dev300_metrics.csv`（重算指标来自原始 journal，不采用历史取整均值）。

## 历史 Val-Seen（旧5算法×2组 + 3个固定策略）

- 历史 DRL Val-Seen 任务审计：10/10 行级审计通过；其中可作“新C1选中同一检查点则复用”的资格：10。
- 复用规则：仅当本次重新筛选后的 C1 选中 Ep 与历史选中 Ep 完全相同且 checkpoint 路径/SHA 相同、历史全量审计通过，才复用；否则对新选中 checkpoint 完整重跑 2498 连续任务。
- 历史选中检查点（旧 C1）：K10-A DDQN ep4000，DDPG ep1500，PPO ep5000，SAC ep5000，TD3 ep3000；K11-A DDQN ep5000，DDPG ep5000，PPO ep5000，TD3 ep4000，SAC ep5000。新 C1 结果见 `data/c1_selected_checkpoints.csv`。
- 详细：`data/historical_valseen_audit.csv`。

  - K10-A/DDQN (historical ep4000): row_audit=True, run_meta=True, eligible=True
  - K10-A/DDPG (historical ep1500): row_audit=True, run_meta=True, eligible=True
  - K10-A/PPO (historical ep5000): row_audit=True, run_meta=True, eligible=True
  - K10-A/SAC (historical ep5000): row_audit=True, run_meta=True, eligible=True
  - K10-A/TD3 (historical ep3000): row_audit=True, run_meta=True, eligible=True
  - K11-A/DDQN (historical ep5000): row_audit=True, run_meta=True, eligible=True
  - K11-A/DDPG (historical ep5000): row_audit=True, run_meta=True, eligible=True
  - K11-A/PPO (historical ep5000): row_audit=True, run_meta=True, eligible=True
  - K11-A/SAC (historical ep5000): row_audit=True, run_meta=True, eligible=True
  - K11-A/TD3 (historical ep4000): row_audit=True, run_meta=True, eligible=True

## 历史固定策略（Val-Seen 2498，K10/K11 共享环境）

- Min-Latency (min_latency): n=2498, row_audit=True, reuse=True, avg_reward=0.7450308631622701, SR=0.48238590872698156, L_succ=91.03144414844016
- Max-Quality-SR (max_quality_sr): n=2498, row_audit=True, reuse=True, avg_reward=0.5672150726216132, SR=0.5832666132906325, L_succ=171.98983701423293
- RAGA-SR (raga_sr): n=2498, row_audit=True, reuse=True, avg_reward=0.744879345922876, SR=0.49039231385108084, L_succ=91.06767850684157

## 历史固定策略实现说明

- Min-Latency：历史 K6-B 分片评估 → K7-D 正式非分片等价复评（确定性 argmin，无状态依赖）；K10-A/K7-D-SR 目录 journal 已逐任务校验2498顺序/公式/历史SR/唯一任务集，K7-D 等价性审计记录见 source_metadata.json。本次审计通过后复用。
- Max-Quality-SR：K7-D-SR 新连续非分片 Val-Seen 评估；修正后的并列规则为纯 sha256(seed|task_id|decision_step) 等概率随机选 expert，无额外时延 tie-break；本次按原始 journal 复用，不改写历史。
- RAGA-SR：原始 K11-A-EXT 连续非分片 Val-Seen 评估，`U=0.1*Q_SR+0.9*(1-d_coll_ms/400)`，raw d_coll_ms、固定400分母、无 min-max、argmax 首个可行并列；本次仅重算指标，不改写历史。
- 新 RAGA-F1：除 Q 使用原始 `Q_F1=dev_macro_f1` 外公式与 RAGA-SR 完全一致；新跑完整2498任务。
- Weighted05 不进入主图/主表，不新增测试、不删除历史。

