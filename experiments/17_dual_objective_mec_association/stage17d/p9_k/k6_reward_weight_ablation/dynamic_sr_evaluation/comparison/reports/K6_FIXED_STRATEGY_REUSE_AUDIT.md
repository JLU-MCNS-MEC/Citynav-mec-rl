# 固定策略历史逐任务结果复用审计与双奖励重算

日期：2026-12-15。

## 1. 审计结论

三种固定策略（min_latency、max_quality、weighted05）不读取DRL的159维状态和历史SR上下文；动作只由当前候选表的可行集、候选服务时延和专家质量先验决定。`K2Env.start(task)` 每任务重置episode缓存与全部导航状态，`K2Env.start` 显式清空 `_percept_cache`；奖励权重仅用于奖励记账，不进入环境动力学、可行性、终止条件或专家前向。因此逐任务结果与任务分片/顺序无关。
等价性证据：
1. 源码审计：固定策略 `choose_fixed` 与旧 `k6b_eval.py` 实现逐行一致（argmin d_coll_ms；max quality 平局 min latency；weighted05 min-max 归一化最大化 0.5*q+0.5*(1-d)），无随机数调用。
2. 旧 journal 完整性：Val-Seen 2498 条、Val-Unseen 2826 条，shard0+shard1 按原manifest顺序合并后唯一任务数等于总数、重复0、缺失0、额外0（见下表）。
3. 新动态SR评测器固定策略分支在独立样本上复跑并与旧逐任务 journal 逐项比对（success/failure/steps/d_sum_ms/service_count/expert_selection/model_selection）。

## 2. 等价性 smoke 结果

| 任务集:策略 | 复跑任务数 | 不一致项 | 完全一致 |
|---|---:|---:|---|
| val_seen:min_latency | 12 | 0 | 是 |
| val_seen:max_quality | 12 | 0 | 是 |
| val_seen:weighted05 | 12 | 0 | 是 |
| val_unseen:min_latency | 12 | 0 | 是 |
| val_unseen:max_quality | 12 | 0 | 是 |
| val_unseen:weighted05 | 12 | 0 | 是 |

## 3. 复用方式与重算

复用旧固定策略逐任务结果（success、d_sum_ms、steps、专家/节点选择等），按原始manifest顺序重新计算历史SR窗口（空窗口初始0.5，逐任务更新，窗口100），分别按：
- K6-B：G_B = 0.1S + 0.9[1 − D/(80000×SR_est)]
- K6-D：G_D = 0.3S + 0.7[1 − D/(80000×SR_est)]
重算四指标。两种奖励下 SR、平均累积E2E、SR加权平均累积E2E 完全一致（已验证误差 <1e-9），仅平均奖励随权重变化。无需重新运行固定策略GPU闭环。

## 4. 重算结果（Val-Seen 2498 / Val-Unseen 2826）

| 任务集 | 策略 | 任务数 | 成功数 | SR | 平均累积E2E ms | SR加权E2E ms | K6-B奖励 | K6-D奖励 | Fixed Ref |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| val_seen | min_latency | 2498 | 1205 | 48.24% | 6429 | 13327 | 0.7902 | 0.7218 | 0.8759 |
| val_seen | max_quality | 2498 | 1457 | 58.33% | 11115 | 19056 | 0.7303 | 0.6976 | 0.8333 |
| val_seen | weighted05 | 2498 | 1430 | 57.25% | 8441 | 14746 | 0.7811 | 0.7347 | 0.8623 |
| val_unseen | min_latency | 2826 | 1169 | 41.37% | 6076 | 14689 | 0.7718 | 0.6922 | 0.8730 |
| val_unseen | max_quality | 2826 | 1458 | 51.59% | 11798 | 22867 | 0.6876 | 0.6495 | 0.8189 |
| val_unseen | weighted05 | 2826 | 1421 | 50.28% | 9685 | 19261 | 0.7290 | 0.6788 | 0.8413 |

注：旧固定0.5评测的原始报告/图片/数据全部保留；此处为按新协议顺序动态历史SR重算的固定策略结果，用于与DRL动态SR结果公平对比。逐任务来源与SHA见 `history_sr_diagnostics/data/fixed_strategy_reuse_metrics.json` 及本目录 `k6_fixed_strategies_dynamic_rewards.csv`。

