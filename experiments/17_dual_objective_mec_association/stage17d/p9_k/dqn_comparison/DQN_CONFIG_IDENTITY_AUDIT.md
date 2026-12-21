# DQN_CONFIG_IDENTITY_AUDIT — K10-A-DQN / K11-A-DQN 配置一致性审计

生成时间：2026-12-21 15:09:00（Asia/Shanghai）；仓库 HEAD `80bb40e1a7f70d53c2098565360b496a6b1a6570`

## 一、结论

- 四个新增任务（K10-A standard / dueling、K11-A standard / dueling）均严格继承对应 K10-A / K11-A 的历史设置：159维状态、10个MEC动作、冻结预测器/专家池、任务文件与顺序、seed=42、schedule=4000、奖励公式与权重、batch/warmup/replay_cap/hidden/lr_dqn/lr_actor/target_sync_steps/update_every/gamma/optimizer 等完全一致。
- 允许且唯一的训练相关配置差异：终止目标 Episode 从5000扩展到6000（`/episodes` 与 `/config/episodes`）；新增 DQN 实现字段（dqn_variant/network/target_mode/dueling_double）用于标识 Standard / Dueling 与 Standard 目标更新；这些是本次实验唯一自变量（目标值更新方式、是否 Dueling 结构）的声明，不修改其它训练设置。
- 配置结构新增若干说明性元数据字段（mechanism/denominator_rule/zero_service_rule/train_tasks/rounds/round_size）与省略/改写部分历史元数据块（K10 cfg.p9k、K11 cfg.p11/q_meta 顶层组织）；所有实际训练超参数与数据/状态/奖励字段逐项相等，见下表。
- 历史 DDQN 复用数据为 K10-A/K11-A 历史 DQN Episode 1–6000 真实训练记录；原始 0→5000 与 EXT7000 5000→7000 续训采用真实全状态恢复且 schedule=4000 未重置，Ep5000/5001 的 lr/epsilon 已处于下限（DQN lr=3e-5、epsilon=0.05），因此 Episode 1–6000 与从0训练6000的同调度轨迹等价；无重复/缺失，reward identity 误差 <1.3e-15。
- 学习率/epsilon 轨迹：`frac=min((ep-1)/(4000-1),1.0)`；reward 权重 α=0.1 β=0.9 λ_hist=0，D_ref=400ms，γ=1；零服务/无可行/提前终止处理沿用历史实现（`K10Reward` + `run_episode_k10` 未修改）。
- 参数量：Standard `QNet17` 109,322；Dueling `DuelingQNet17` 109,579（共享主体106,752 + Value head 257 + Advantage head 2,570；差 +257，唯一结构差异为独立 value head，advantage head 等价原输出层）。共享主体初始化对齐原 QNet17 前三线性层；无 Dueling DDQN（Dueling 使用 Standard 目标更新）。

## 二、逐任务配置身份核对

| 任务 | effective_config SHA256 | state_dim | 目标 Episodes | schedule/seed | Reward α/β/λ/d_ref/γ | tasks_sha256/orders_sha256/predictor_sha 一致 | core config 差异（忽略标识/episodes） | 仅允许目标episodes差异? | lr Ep1/4000/6000 | epsilon Ep1/4000/6000 | target模式/网络 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| K10-A-DQN_standard | 9ab9ea353876fea6… | 159 | 6000 | 4000/42 | 0.1/0.9/0.0/400.0/1.0 | True | {} | True | 1e-4/3e-5/3e-5 | 1.0/0.05/0.05 | standard/QNet17 |
| K10-A-DQN_dueling | ed7cc30017d58f00… | 159 | 6000 | 4000/42 | 0.1/0.9/0.0/400.0/1.0 | True | {} | True | 1e-4/3e-5/3e-5 | 1.0/0.05/0.05 | standard/DuelingQNet17 |
| K11-A-DQN_standard | 6257e50e14ac71ac… | 159 | 6000 | 4000/42 | 0.1/0.9/0.0/400.0/1.0 | True | {} | True | 1e-4/3e-5/3e-5 | 1.0/0.05/0.05 | standard/QNet17 |
| K11-A-DQN_dueling | 291125064da67bf2… | 159 | 6000 | 4000/42 | 0.1/0.9/0.0/400.0/1.0 | True | {} | True | 1e-4/3e-5/3e-5 | 1.0/0.05/0.05 | standard/DuelingQNet17 |

## 三、历史 DDQN 复用配置与原始资产保护

| 复用任务 | 原始 5000 effective_config SHA256 | original checkpoint SHA256 | 前6000 SHA256 | 原始/扩展日志路径 |
|---|---|---|---|---|
| K10-A-DQN_ddqn | ae95acb5cb682b79… | 30bf8ca3a5e8cb67… | cdc65eecc7e4cc9d… | /data/citynav_mec/runs/p9_k/k10/K10-A/D_dqn/history.jsonl -> /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K10-A-7000/dqn/history_1_7000.jsonl |
| K11-A-DQN_ddqn | db8b81dee9dc4c98… | 420a8e5df0360bb2… | 51626d1f84ce7444… | /data/citynav_mec/runs/p9_k/k11/K11-A/D_dqn/history.jsonl -> /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/dqn/history_1_7000.jsonl |

## 四、参数量与结构差异

- Standard QNet17：109,322 参数；DuelingQNet17：109,579 参数；差值 +257（Value head 257）；共享主体 106,752；Advantage head 2,570。
- Dueling 聚合：Q(s,a)=V(s)+A(s,a)-mean_a A(s,a)；Value 输出1维、Advantage 输出10维；动作掩码在 Q 聚合后按原规则施加；Dueling 使用 Standard 目标更新（非 Double）。
- 随机初始化：Standard/Dueling 共享主体与 advantage head 的初始化顺序对齐原 QNet17 前三线性层，同 seed 下初始共享权重相同；value head 初始化消耗额外 RNG。

## 五、结论

- 全部任务配置身份核验：**PASS**；详细差异见 `diagnostics/dqn_config_identity.json`。
- 所有为达成实验唯一自变量所需的差异仅限：目标 Episode 5000→6000、Standard/Dueling 网络结构标识、Standard 目标更新声明；未引入任何 K11-B/K12-A/K12-B/SEML/新奖励/新特征/新动作映射/优先经验回放。
