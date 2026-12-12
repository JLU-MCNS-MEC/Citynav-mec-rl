# P9-I0 Oracle 实现与一致性验证

## 1. 环境一致性

- 专家池 `stage14r`，SHA256 与 P9-G 2498 评估一致（5/5）：

  - small: `7c683276568610e8…`
  - medium: `ed025abc40ebc56f…`
  - ts: `92f7e9caf135ee8c…`
  - tm: `2adda2fd88f3eb4c…`
  - large: `3296183d2426ba16…`
- MEC 部署：`/home/zhangty/workspaces/Citynav-mec-rl/experiments/mec_deployment_feasibility/results/mec_positions_k10.json`（SHA `19441011d609b4f2…`），10 节点、500m、400ms、200 步、129 维状态。
- 归一化文件 SHA `e69d30a88319a4b1…`。

## 2. 固定策略代码核对

- Min-Latency：可行集中 `argmin d_coll_ms`。
- Max-Quality：可行集中 `max pool.quality[type]`，平局取更小时延。
- Weighted05：可行集内质量/时延各自 min-max 归一化，`0.5*q_n + 0.5*(1-d_n)` 取最大；与 P9-G 评估代码完全一致（直接 import `eval_p9g_revised.choose_fixed`）。
- 同类型专家（节点 0–4 / 5–9）在同一感知输入下动作完全一致：{"small": {"nodes": [0, 5], "actions": [2]}, "medium": {"nodes": [1, 6], "actions": [2]}, "ts": {"nodes": [2, 7], "actions": [2]}, "tm": {"nodes": [3, 8], "actions": [2]}, "large": {"nodes": [4, 9], "actions": [2]}}。

## 3. Oracle 实现

- `OracleEnv17`：每步一次 `perceive()`，对每个可行专家类型查询一次动作（≤5 次前向），随后 `step()` 复用同一 percept 与缓存决策；避免重复感知导致 belief 双更新。
- 动作一致集合 = 可行且专家动作等于参考专家动作的节点；取 `argmin d_coll_ms`。参考节点必在集合内，逐步断言 `d_oracle ≤ d_ref`，全程无违反。
- 两种模式：replay（执行参考轨迹，Oracle 为反事实）与 closed（真实执行 Oracle 关联）。

## 4. 轻量一致性测试（40 条训练任务）

| 运行 | 任务数 | SR | 平均E2E | ΔD | 节约比例 | 节点替换率 | 一致候选数 | 秒/任务 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| weighted05_replay | 40 | 50.0% | 6341ms | 996ms | 15.0% | 44.0% | 9.76 | 5.02 |
| weighted05_closed | 40 | 50.0% | 5345ms | 996ms | 15.0% | 44.0% | 9.76 | 4.80 |
| max_quality_replay | 40 | 62.5% | 8003ms | 2978ms | 33.6% | 81.2% | 9.75 | 4.37 |
| max_quality_closed | 40 | 62.5% | 5024ms | 2978ms | 33.6% | 81.2% | 9.75 | 4.38 |

参考策略单专家基线：2.03 秒/任务；Oracle 五专家扫描 5.02 秒/任务（weighted05 replay）。

## 5. 回放 vs 真实闭环

| 参考 | 任务 | 成功一致 | 步数一致 | 轨迹哈希一致 | d_ref 一致 | d_or 一致 |
|---|---:|---:|---:|---:|---:|---:|
| weighted05 | 40 | 40 | 40 | 40 | 40 | 40 |
| max_quality | 40 | 40 | 40 | 40 | 40 | 40 |

## 6. 结论

- 动作一致约束、可行性、时延非倒挂均在每一步成立；真实闭环执行动作与参考动作一致。
- replay 与 closed 的轨迹、成功状态与配对时延完全一致；Oracle 只改变服务时延，不改变导航行为（在本测试样本上）。
- 无阻塞性问题，可进入 2498 条 Val-Seen 正式实验。

