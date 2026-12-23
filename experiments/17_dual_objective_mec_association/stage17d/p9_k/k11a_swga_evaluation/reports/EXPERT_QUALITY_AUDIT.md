# EXPERT_QUALITY_AUDIT — SWGA 专家质量来源与部署映射核查

生成时间：2026-12-23 10:59:10

- 质量来源：`K11-A` 状态空间与 `RAGA-SR` 使用的同一冻结专家闭环导航成功率先验 `Q_SR`。
- 原始配置文件：`/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k7_reward_mechanism_ablation/k7d_sr/reports/K7D_EXPERT_SR_PRIOR.json`
- SHA256：`a6e3f1ec39b6d79d6c11c410dfc07f9c1ba3b3eac8ec6a86f674cc353228f914`（冻结=true，no_val_seen_or_val_unseen_used=True）
- 专家池配置：`/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/configs/expert_pool_stage14r.json`，SHA256 `13b7055dd03142ae872f9f2e7eba1d2d2287d652023d7039cdcd1a4faac417f7`
- 读取方式：调用原有 `k11_common.load_expert_quality_tables()`（与 K11-A/RAGA-SR 评估器完全相同的加载接口），未手填/未重算/未重新训练。
- 注意：历史 K11-A/RAGA-SR 使用该接口的 float32 质量表；SWGA 严格复用同一 `q_sr` 表；同时记录原 JSON double 值，最大绝对差 `2.066e-08`，均在原始给定参考值 1e-12 内。

| 专家类型 | 检查点 SHA(前12) | 原JSON double Q_SR | 实际float32表 Q_SR | 偏差 | checkpoint SHA一致 |
|---|---|---:|---:|---:|---|
| small | 7c6832765686 | 0.463333333333333 | 0.463333338499069 | 5.166e-09 | True |
| medium | ed025abc40eb | 0.316666666666667 | 0.316666662693024 | 3.974e-09 | True |
| ts | 92f7e9caf135 | 0.603333333333333 | 0.603333353996277 | 2.066e-08 | True |
| tm | 2adda2fd88f3 | 0.500000000000000 | 0.500000000000000 | 0.000e+00 | True |
| large | 3296183d2426 | 0.553333333333333 | 0.553333342075348 | 8.742e-09 | True |

## 10 MEC 节点与五专家映射（全部 Val-Seen 地图）

- 核查地图数：24（Val-Seen 任务数 2498）；每个专家部署 2 个 MEC 节点，共 10 节点；不同地图节点类型模式数：1。
- 节点类型模式（按节点索引 0..9）：`['small', 'medium', 'ts', 'tm', 'large', 'small', 'medium', 'ts', 'tm', 'large']`
- 对应专家部署节点：`{'small': [0, 5], 'medium': [1, 6], 'ts': [2, 7], 'tm': [3, 8], 'large': [4, 9]}`

## 核查结论

- 专家名称/检查点/SHA 与冻结 prior、pool config 完全一致；Q_SR 数值在 [0,1]；每候选 MEC 的 `Q_m` 由 `rows[i]["model_type"]` 查询该表，与 `env.nodes[i]["model_type"]` 一致；服务时延使用与 RAGA-SR 完全相同的 `env.candidate_table()[i]["latency"]["d_coll_ms"]` 接口（ms）；动作索引即环境 `step(node)` 的节点索引，smoke trace 中 selected_mec_id 与 executed_mec_id 全部一致。
- 未使用 Val-Seen 重新估计专家质量；存在原校准 Dev-300 与 Stage14 训练池重叠的训练侧校准限制（沿用历史披露）。

