# K11 预训练状态与奖励审计报告

**阶段**：Stage17D-P9-K11 — Expert Quality Prior Enhancement and Multi-Objective Decision Analysis  
**审计时间**：2026-12-19（CST，由 `scripts/audit_pretrain.py` 生成原始数据）  
**审计结论**：`audit_pass = true`；所有状态切片、维度、奖励恒等性、零服务边界、冻结预测器/专家 SHA、历史先验来源与防泄漏检查通过。  
**原始证据**：
- `data/k11_pretrain_audit.json`
- `data/k11_state_dimension_table.csv`（全部 164 维逐维审计表）
- `data/k11_state_groups.csv`（分组表）
- `data/k11_reward_trajectory_consistency.csv`
- `data/k11_expert_overlap_audit.json`
- `tests/test_k11_units.py`（7 项单元测试全部通过）

---

## 1. 审计范围与冻结来源

1. 奖励实现：`k10_additive_single_step_latency/scripts/k10_common.py` 中 `K10Reward` / `ref_k10a`，训练器 `train_p9k10.py`、`train_p9k10_ext.py`、`k10_ext_common.py`。K11 直接导入并调用同一 `K10Reward("K10-A", alpha=0.1, beta=0.9, lambda_hist=0.0, d_ref=400.0, window=100, prior=20.0)`，不复制、不修改公式。
2. K10-A 状态布局：K10-A 159 维 = Stage-17 127 维 + 历史累计时延/10000 + 历史任务 SR + 25 维冻结预测器特征 + 5 维专家质量。
3. 冻结预测器：
   - `J1A_M`：`.../p9_j/j1_predictors/action_prediction/J1A_M/best.pt`，实际 SHA256 `a924ca3710c7f8fa8ddfd2b09e17ac73c3927ffa6f96b157b14155371dd8cffe`，与预期一致；
   - `J1BC_M`：`.../p9_j/j1_predictors/disagreement_detection/J1BC_M/best.pt`，实际 SHA256 `2da1286a09a91d38ff1813bcbc4dfa7f8fa9a604321575553f1aa387d8670bf6`，与预期一致；
   - 两者均 `eval()`，全部参数 `requires_grad=False`，不重训、不改结构、不改权重。
4. 冻结专家池 `stage14r`（5 专家）：`small, medium, ts, tm, large`，顺序固定。各专家 checkpoint 路径与 SHA256 在 `K7D_EXPERT_SR_PRIOR.json` 与 `expert_pool_stage14r.json` 中一一匹配（`, true`），加载后 `pool.sha256` 与二者一致。
5. 专家闭环 SR 先验：`k7d_sr/reports/K7D_EXPERT_SR_PRIOR.json`，SHA256 `a6e3f1ec39b6d79d6c11c410dfc07f9c1ba3b3eac8ec6a86f674cc353228f914`，`frozen=true`，`no_val_seen_or_val_unseen_used=true`；Dev-300 校准清单 SHA256 `a1477d253c240bdcc283331ba735cc93f4b701e5c07f38afb23c71d428c1e239` 与配置预期一致。
6. K11 不加载任何 K10-A 或历史阶段 DRL 网络权重；训练从 Episode 0 随机初始化开始，resume 仅接受同 K11 变体 checkpoint。

---

## 2. 完整状态布局（含 64+ 特征分组表）

### 2.1 分组总表（K10-A / K11-A / K11-B）

| 变体 | 分组 | 索引范围 | 维度 | 来源/说明 | 是否变化 | 归一化/范围 |
|---|---|---:|---:|---|---|---|
| K10-A/K11-A/K11-B | stage16_uav_global | [0:4] | 4 | UAV 位置 x/1500、y/1500、step_idx/MAX_STEPS、episode 平均 e2e/NORM_MS | 是 | 固定缩放 |
| K10-A/K11-A/K11-B | stage16_mec_candidates_10x7 | [4:74] | 70 | 10 个 MEC 节点 × 7 特征：dx/500、dy/500、distance/500、comm/100、inf/25、e2e/100、available | 是 | 固定缩放/二值 |
| K10-A/K11-A/K11-B | energy3 | [74:77] | 3 | remaining_energy/initial、cumulative_energy/budget、remaining_energy/1e5 | 是 | 比例与 /1e5 |
| K10-A/K11-A/K11-B | candidate_service_latency | [77:87] | 10 | 决策前 10 个 MEC 服务时延 / d_max_ms(400) | 是 | /400 |
| K10-A/K11-A/K11-B | candidate_energy_cost | [87:97] | 10 | 决策前 10 个 MEC 服务能耗 / task_energy_budget | 是 | /budget |
| K10-A/K11-A/K11-B | deadline_valid_mask | [97:107] | 10 | 候选 deadline_valid（d_coll≤400ms） | 是 | 二值 |
| K10-A/K11-A/K11-B | coverage_valid_mask | [107:117] | 10 | 候选 coverage_valid（distance≤500m） | 是 | 二值 |
| K10-A/K11-A/K11-B | feasible_mec_mask | [117:127] | 10 | coverage & deadline & energy 可行掩码 | 是 | 二值 |
| K10-A/K11-A/K11-B | history_latency | [127:128] | 1 | 累计协作端边时延 cumulative_coll_latency_ms/10000 | 是 | /10000 |
| K10-A/K11-A/K11-B | history_sr | [128:129] | 1 | `reward.sr_base = H_raw`（此前任务历史 SR，Beta 平滑 (sum+10)/(n+20)，未裁剪；**不是专家 SR**） | 是 | [0,1] 原始概率 |
| K10-A/K11-A/K11-B | predictor_probs_5x4 | [129:149] | 20 | 冻结 J1A_M 对 5 专家 × 4 导航动作的 softmax 概率 | 是 | softmax |
| K10-A/K11-A/K11-B | predictor_agree_4 | [149:153] | 4 | 冻结 J1BC_M 对 small/medium/tm/large 相对 TS 的 sigmoid 一致度 | 是 | sigmoid [0,1] |
| K10-A/K11-A/K11-B | predictor_disagree_1 | [153:154] | 1 | 冻结 J1BC_M sigmoid 分歧度 | 是 | sigmoid [0,1] |
| **K10-A** | expert_macro_f1_5 | [154:159] | 5 | pool stage14r dev_macro_f1（Small, Medium, TS, TM, Large） | 否（常数） | 原始 F1 |
| **K11-A** | expert_closed_loop_sr_5 | [154:159] | 5 | 冻结 K7-D-SR 专家闭环导航 SR Q_SR，**替换**原 Macro-F1 位置，保持 159 维 | 否（常数） | 原始 [0,1] 概率 |
| **K11-B** | expert_macro_f1_5 | [154:159] | 5 | 保留 K10-A 原 159 维（含 Macro-F1） | 否（常数） | 原始 F1 |
| **K11-B** | expert_closed_loop_sr_5_appended | [159:164] | 5 | 追加冻结 Q_SR，形成 164 维；并非历史 K5 164 维 suitability 状态 | 否（常数） | 原始 [0,1] 概率 |

- 逐维完整审计表（全部 164 维，含每个维度的索引、名称、来源、是否变化、归一化、质量常数值）：`data/k11_state_dimension_table.csv`（164 行，无缺漏、无重叠）。
- 分组表：`data/k11_state_groups.csv`（K10-A 15 组 / K11-A 15 组 / K11-B 16 组，覆盖 0..159 或 0..164 连续无空洞）。

### 2.2 专家质量向量（顺序固定 small, medium, ts, tm, large）

| 专家 | Macro-F1（K10-A/K11-B 154:159） | Q_SR 闭环 SR（K11-A 154:159 / K11-B 159:164） | 闭环成功数/300 |
|---|---:|---:|---:|
| Small | 0.613245 | 0.463333 | 139/300 |
| Medium | 0.599474 | 0.316667 | 95/300 |
| Transformer-S | 0.645911 | 0.603333 | 181/300 |
| Transformer-M | 0.642129 | 0.500000 | 150/300 |
| Large | 0.639459 | 0.553333 | 166/300 |

- Q_SR 与 Macro-F1 不相等（`q_f1_equals_q_sr=false`，无重复），5 个专家取值均互异。
- Q_SR 向量精确等于 `success_count/300`（float32 误差 <1e-6）。
- 两向量 Pearson 相关系数 r ≈ 0.9193；排序不同：Q_SR 排名 TS > Large > TM > Small > Medium；Macro-F1 排名 TS > TM > Large > Small > Medium。K11-A 替换会改变专家间相对偏好（尤其 Large 相对 TM 上升、Medium 显著下降），这是本实验要检验的机制差异。

---

## 3. 状态切片与维度正确性验证（真实环境 + 单元测试）

1. **纯拼接单元测试**：`assemble_state_k11` 对 base154（129 维环境/历史 + 25 维预测器）分别拼接：
   - K10-A = base154 + Macro-F1（159）；
   - K11-A = base154 + Q_SR（159）；
   - K11-B = base154 + Macro-F1 + Q_SR（164）；
   - 断言 `K11-B[:159] == K10-A`（逐元素完全相等）、`K11-B[159:164] == Q_SR`、`K11-B[154:159] == Macro-F1`、`K11-A[:154] == K10-A[:154]`、`K11-B[:154] == K11-A[:154]`、Macro-F1 在 K11-B 中存在、在 K11-A 中被替换且无重复/错位。
2. **真实环境确定性轨迹验证**：在固定 Dev-300 前 3 条任务上，用不依赖变体状态的确定性固定策略（可行 MEC 中最小 `d_coll_ms`）运行真实 `K2Env` + 冻结专家池 + 冻结预测器；每一步同时构建三变体状态并核对切片：
   - `max_slice_invariant_diff = 0.0`（K11-B 前 159 维与 K10-A 完全一致；K11-B 追加 5 维与 Q_SR 完全一致；K11-A 159 维与预期切片完全一致）；
   - K10-A 的 K11 构建器输出与原始 `k_common.build_state(... mode="pred")` 最大差异 `0.0`（逐位一致，兼容 K10-A 状态定义）；
   - 3 条任务均验证通过（200/104/62 步）。
3. **网络/Replay/PPO Buffer 维度**（K11-B 164 维）：
   - DQN QNet 首层权重 `[256, 164]`，前向输出 `[2, 10]`；
   - DDPG QNet 与 ActorCritic 首层均 `[256, 164]`，输出 `[2,10]`/`[2,10]`；
   - PPO ActorCritic 首层 `[256, 164]`，logits `[2,10]`、value `[2]`；
   - `K10Replay` 164 维：`s`/`s2` 形状 `[cap,164]`，采样 `[4,164]`，`audit().pass=true`；
   - `K10PpoBuffer`：保存行状态维度 164，`audit().pass=true`。
   - 冒烟训练（6 个组合 K11-A/K11-B × DQN/DDPG/PPO，独立目录，不计入正式结果）全部完成，且 K11-A DQN 断点续训（ep2→ep3，history 连续 1..3）验证成功；smoke checkpoint 标志 `k11=true, k11_variant=K11-A/K11-B, k10=false, k10_ext=false, state_dim=159/164`。
4. **输入归一化不破坏追加质量信息**：
   - DRL 智能体网络直接接收原始状态，首层为 `Linear(dim, 256)`，无额外输入标准化；
   - 预测器内部的 NORM 仅用于其自身特征化（state129 + 视觉/位姿等特征），专家质量维 154:164 是在预测器特征之后直接拼接，保持原始 Q_SR/Macro-F1 值；
   - 真实状态检查 `max_slice_invariant_diff=0.0`；Q_SR 与 Macro-F1 值域 [0,1] 有限，无 NaN/Inf。
5. **常数 5 维特征与 bias 吸收分析**：
   - 每变体中 5 个专家质量维对所有任务/步均严格为常数（跨状态 std=0.0，浮点误差范围内）；网络第一层对常数维的贡献为 `W_const @ q`，是每个隐藏单元的固定偏置项，数学上可被第一层 bias 吸收；这些维度的梯度与常数向量成比例，等价于额外固定偏置信号，不能携带任务特定信息；
   - 但固定的专家质量先验仍可通过下游权重编码“按 MEC 节点专家类型偏好选择”的全局策略（例如更偏向 TS/Large 的 MEC），且 K11-B 同时提供 Macro-F1 与闭环 SR 两种不同但相关（r≈0.919）的固定信号，网络可学习两者的相对权重；
   - 因此 K11-A/K11-B 的核心作用是提供冻结专家质量先验（常数条件输入），而不是动态任务级专家质量预测；该性质将在最终报告中结合训练/闭环结果进一步分析。

---

## 4. K10-A 奖励实现与恒等性审计

### 4.1 奖励定义（K11-A/K11-B 完全复用，未改公式、未改超参数）

- 对任务 i：
  - `T_i = env.completed_inference_count`（有效完成 MEC 服务次数，每次有效动作 +1）；
  - `D_i = env.cumulative_coll_latency_ms`（累计协作端边服务时延，ms）；
  - `L_i = D_i / T_i`（仅在 `T_i>0` 时定义，ms）；
  - `S_i ∈ {0,1}` 任务成功标志；
  - `C_t` 为第 t 步后的累计时延，`N_t` 为累计服务次数；
  - `c_t = C_t / (N_t * 400)`（`T=0` 时 `c_t=0`）。
- 奖励：
  - 每步 `r_latency,t = -0.9 * (c_t - c_{t-1})`；
  - 非终止 `r_t = r_latency,t`；
  - 终止且 `T_i>0`：`r_t = r_latency,t + 0.9 + 0.1*S_i`；
  - 终止且 `T_i=0`（零服务失败）：整回合奖励严格为 0，无 0.9 终端项、无除法、无伪造服务；
  - `gamma=1.0`，`alpha=0.1`，`beta=0.9`，`lambda_hist=0.0`，`D_ref=400ms`，无成功门控、无失败退款、无裁剪、无历史 SR 分母、无额外历史 SR 奖励项；
  - 回合恒等式：`G_i = 0.1*S_i + 0.9*(1 - L_i/400)`（`T_i>0`），`G_i=0`（`T_i=0` 失败）。
- 历史 SR 状态特征（index 128）：`reward.sr_base = H_raw = (sum(last≤100 任务成功标志) + 0.5*20) / (n+20)`，每个 checkpoint/策略独立维护，空启动、逐任务更新；它与专家闭环 SR Q_SR 完全无关。

### 4.2 奖励恒等性与边界验证

1. **同一真实轨迹不同变体对比**：对 3 条 Dev-300 任务，K10-A/K11-A/K11-B 使用相同确定性固定策略和各自状态构建器重新运行，动作序列、D/T/S 结果完全一致：
   - 三个变体回合奖励最大差 `0.0`；与 `ref_k10a(S,D,T)` 误差 <1e-9；
   - 例：task 2503（T=200, D=18260.545ms, success=false）三变体奖励均 0.6945688693；task 2538（T=104, D=9658.016ms, success=true）均 0.7910525459；task 2545（T=62, D=4860.287ms, success=false）均 0.7236186001。
2. **奖励边界场景**：`(S,D,T)` = `(False,0,0)` → 0；`(False,500,4)` → `0.9*(1-125/400)=0.61875`（失败但 T>0 仍有终端 0.9 与负时延项）；`(True,120,2)` → `0.1+0.9*(1-60/400)=0.865`；`(True,800,1)` → `0.1+0.9*(1-800/400)=-0.8`；`(False,0,1)` → 0.9；所有场景 step 累加与 `ref_k10a` 误差 <1e-12。
3. **训练器内运行期断言**（`train_p9k11.py` 每回合执行）：奖励恒等性 `|ep_r - formula| < 1e-6`、步和恒等性 `<1e-8`、零服务奖励严格 0、服务次数与 transition 数一致、buffer 奖励和与日志奖励一致、终止事件唯一、参考公式一致性 <1e-12；任何失败立即终止并保留诊断。
4. 代码 SHA256 记录于 `data/k11_pretrain_audit.json["reward_audit"]`（`k10_common.py`、`train_p9k10.py`、`train_p9k11.py`、`k11_common.py`），确保审计后代码可追溯。

---

## 5. 专家闭环 SR 先验来源、任务重叠与泄漏分析

1. **先验数值来源**：严格读取冻结 JSON，而非手写；`Q_SR(m)=success_count/300`，5 专家共享同一 Dev-300 300 条任务。
2. **任务重叠核验**（K11 独立重算 + 引用冻结 K7D 审计）：
   - Dev-300：300 条，episode_id 与 (map,index) 均唯一 300；
   - 与 DRL train1000：episode_id 重叠 0，`(map,index)` 重叠 0；
   - 与 Val-Seen 2498：episode_id 重叠 0，坐标身份 `(map,start,target)` 重叠 0，`(map,index)` 重叠 0；
   - 与 Val-Unseen 2826：episode_id 重叠 0，坐标重叠 0；
   - 与专家 Stage14 监督池（冻结 K7D 审计）重叠：294/300 属专家梯度训练子集、6/300 属专家内部 Dev holdout。即 Dev-300 全部位于 Stage14 专家监督数据池，是**训练侧质量校准先验**，不是独立专家泛化测试；后续报告必须保留这一局限声明。
   - 先验 `no_val_seen_or_val_unseen_used=true`，未使用 Val-Seen/Val-Unseen 校准。
3. **排序与质量含义**：TS 最高（0.6033）、Medium 最低（0.3167）；先验只用于状态特征（K11-A 替换 / K11-B 追加），不进入 K11-D 之外的奖励，也不改变 K10-A 奖励值。
4. **与 K11-D 固定策略的关系**：K11-D 将严格复用 K7-D-SR 的 `Q_SR` 固定质量先验及按步重新选择逻辑；K11-A/B 训练状态中的 Q_SR 与 K11-D 使用同一冻结值向量，但 K11-D 是手工固定策略（非 DRL），两者分别报告。

---

## 6. Checkpoint 加载与初始化安全审计

- K11 checkpoint 保存标志：`k11=True`、`k11_variant=K11-A/K11-B`、`k10=False`、`k10_ext=False`、`state_dim=159/164`、不再设置 K10 标志；
- `load_ckpt` 拒绝任何非 K11 或不同变体/算法/维度/状态的 checkpoint：
  - 实测加载 K10-A checkpoint（`/data/citynav_mec/runs/p9_k/k10/K10-A/D_dqn/stage_1000.pt`）被拒绝，报错 `K11 resume requires same K11 variant checkpoint (K11-A); historical/K10 weights forbidden`；
  - 实测把 K11-B checkpoint 恢复到 K11-A 被拒绝；
- 训练入口新运行要求输出目录为空（防止覆盖/混入历史日志），resume 要求 `history.jsonl` episodes 连续 `1..start_ep`，超前行先备份再截断；
- 本阶段不修改、不覆盖 K10-A 与 K7-D-SR 历史目录（只读引用）。

---

## 7. 正式训练前配置与启动计划

- 6 个正式训练进程（均为 Episode 0 起随机初始化、5000 episodes、seed=42、K10-A 任务/顺序/环境/奖励/网络结构与超参数）：
  - GPU0：K11-A DQN + K11-B DQN；
  - GPU1：K11-A DDPG + K11-B DDPG；
  - GPU2：K11-A PPO + K11-B PPO。
- 每进程独立输出目录（`/data/citynav_mec/runs/p9_k/k11/{K11-A,K11-B}/D_<algo>`）、独立日志/checkpoint/lock/RNG，`S17C_THREADS=4`；单进程稳态约 8.1GB 显存（加载专家池后调用 `empty_cache`），每 GPU 两进程在可用显存内（GPU1 需与现有其他用户约 11GB 共用，剩余约 20.3GB，两进程约 16.2GB，留有约 4GB 余量）。
- 每个 100 episodes 保存 `last.pt`，每 500 保存 `stage_500/1000/.../5000.pt` 与 `prev.pt`，每 1000 输出 `checkpoints/milestone_*.pt` 与 `stage_stats_ep*.json`；所有日志记录奖励恒等性、历史 SR、步数、T_i、D_i、成功/失败、选专家比例、探索参数、更新统计等。
- K11-C/K11-D 与评估任务将在训练并行期间于 CPU/空闲显存完成；正式 K11-A/B 结果以独立输出目录与 VCS 提交为准，冒烟目录仅用于自检、不纳入正式统计。

**审计签署**：`audit_pass=true`；`tests/test_k11_units.py` 7/7 通过；允许进入正式 K11-A/B 训练与并行 K11-C/D 流程。
