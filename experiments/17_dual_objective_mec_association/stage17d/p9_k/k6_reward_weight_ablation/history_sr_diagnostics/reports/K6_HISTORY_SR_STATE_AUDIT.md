# 历史SR状态通道审计（K6 159维状态）

日期：2026-12-15。协议：k6_dynamic_sr_v1。

## 1. 159维状态及历史SR精确索引

- `kc.build_state` 先调用 `state17.build_state17`（127维），再拼接 `cumulative_coll_latency_ms/10000` 与 `reward.sr_base` 得到129维基础状态，最后追加30维预测器特征（动作概率20 + 一致性4 + 分歧1 + 质量先验5）。
- 因此索引 0–126 = state17；索引 127 = 累积时延/10000；**索引 128 = reward.sr_base（未截断）**；索引 129–158 = 预测器30维。
- 奖励分母使用 `SR_est = clip(sr_base, 0.2, 1.0)`，状态使用未截断 `sr_base`；二者共享最近100任务历史窗口与任务结束后更新时机。
- 实际回放校验：收集的每个状态均满足 `s[128] == reward.sr_base`（误差 < 1e-6），与 `sr_base_start` 写入 journal 一致。

## 2. 使用的K6-B原始选中checkpoint（核验）

| 算法 | Episode | 路径 | SHA256 |
|---|---:|---|---|
| DQN | 4500 | `/data/citynav_mec/runs/p9_k/k6/B_dqn/stage_4500.pt` | `8f424a4bca2a7e4b64e2744f9a613f7e996b784ce55a8cbbcb2884b3e1e4f14a` |
| SAC | 4500 | `/data/citynav_mec/runs/p9_k/k6/B_sac/stage_4500.pt` | `3afbbf5474665b9a0b36d29f5dca049128a65bd815039dc8650f5d5c3b4a2db5` |
| TD3 | 1000 | `/data/citynav_mec/runs/p9_k/k6_ext/B_td3/stage_1000.pt` | `237bfbce24845fef5eb1d3ec88fd0648da321d31996dee96820e54c3f088af8c` |
| DDPG | 4500 | `/data/citynav_mec/runs/p9_k/k6_ext/B_ddpg/stage_4500.pt` | `cff2b241fc9c927ec1bf05135af7e499292b4247b692a9079481a9d981a86684` |
| PPO | 4500 | `/data/citynav_mec/runs/p9_k/k6_ext/B_ppo/stage_4500.pt` | `9a8847a1a3ae4c82cdc73d951467174929d8652e8d03dd203074fcc3da9c97c8` |

与 `/data/citynav_mec/logs/p9_k6ext/selected_checkpoints.json` 中旧选中 checkpoint、Episode 与 SHA256 全部一致。

## 3. 代表性 Dev-300 状态采样

- 任务选择：Dev-300 300 条中先按地图各取1条（22张地图），再按特征空间最远点采样补充到 30 条；任务清单见 `data/representative_tasks.json`。
- 每个checkpoint在相同任务上按动态历史SR上下文回放确定性轨迹，并校验最终 success、steps、d_sum_ms 与对应动态Dev-300 journal一致。
- 共保存 **8446** 个真实159维状态（各checkpoint: dqn=1706, sac=1686, td3=1789, ddpg=1626, ppo=1639）。
- 覆盖地图数：22/22；覆盖任务数：30；步骤阶段分位数(0/25/50/75/100%%)：[0.0, 14.0, 29.0, 47.0, 168.0]；可行MEC数量分布：{'10': 8193, '9': 253}；单步时延分位数(ms)：[63.166259765625, 92.61016845703125, 131.61041259765625, 170.28095626831055, 361.46844482421875]；覆盖有效数分布：{'10': 8193, '9': 253}；预测器一致性均值分位：[0.015108855441212654, 0.9850221127271652, 0.9958644211292267, 0.9987063705921173, 0.9999865293502808]；分歧分位：[4.018422483653694e-09, 4.124286647311237e-06, 2.5068318791454658e-05, 0.0002746100799413398, 0.9999780654907227]；专家选择计数：{'small': 2003, 'ts': 1352, 'large': 738, 'tm': 1049, 'medium': 3304}。
- 原始动态 `sr_base` 分位(0/25/50/75/100%)：[0.27102803738317754, 0.39344262295081966, 0.43333333333333335, 0.4583333333333333, 0.5714285714285714]。
- 保存字段：159维状态、动作掩码、10节点候选服务时延、10节点专家类型、步号/总步数、原始动态sr_base/SR_est、原始动作/专家/时延/regret/质量、可行MEC数、覆盖数、预测器一致性/分歧、任务来源与结果。文件：`data/states.npz`、`data/states_meta.jsonl`、`data/state_collection_meta.json`。

