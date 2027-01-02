# DATA_AVAILABILITY — K12-Joint-DDPG-H2-Diagnostic

- 生成时间：2027-01-02 10:02:57
- 严格只读复用历史产物；未修改任何历史文件；未训练/未闭环。

## 数据源优先级与覆盖

### Priority 1: H2 逐步训练日志 `steps.jsonl.gz`
- 路径：`/data/citynav_mec/runs/p9_k/k12_joint_ddpg_hyperparam/runs/K12-Joint-DDPG-H2-LR1e4/steps.jsonl.gz`；总行数 412435；覆盖 Ep1–6000（6000 episodes，唯一 episode 数 6000）；最后500轮 Ep5501–6000 行数 33762。
- 字段：47列，包含 episode/task_id/step/selected_mec/selected_expert/selected_power_w/selected_bandwidth_hz/navigation_action/exploration_flag/remaining_energy_before/after/service_latency_ms/uplink/MEC inference/energy/reward/terminal/success/raw_policy_output 等；**不含 159 维状态向量、各候选节点距离/时延**。
- 探索标志：exploration_flag=True 共 149937 步（36.3541%），训练探索真实存在，分析时必须区分 A 历史实际动作与 B 确定性 Actor。

### Priority 2: H2 checkpoint Replay Buffer
- 路径：`/data/citynav_mec/runs/p9_k/k12_joint_ddpg_hyperparam/runs/K12-Joint-DDPG-H2-LR1e4/stage_{500..6000}.pt` 与 `last.pt`；每个 checkpoint replay 保存 s(159)/mask/p_lo/b_lo/mec/pn/bn/up/ub/s2/mask2/p_lo2/b_lo2/r/d。
- 时间连续分段映射：将环形 replay 按 ptr/size 还原为时间顺序并按 done 分 episode，再按 (selected_mec, remaining_energy_before, P, B, episode step count) 与 steps 日志逐 episode 100% 签名匹配：所有 checkpoint 覆盖 episode 连续且无缺步。
- 全量去重 union：412435 条唯一 (episode,step) 转移，覆盖 Ep1–6000 全部 6000 episodes；跨 checkpoint 重复 170676 条，重复一致性 s/action/r 最大绝对差 = {'s_max_abs_diff': 0.0, 'a_max_abs_diff': 0.0, 'r_max_abs_diff': 0.0, 'n_checked': 170676}。
- Replay 容量 50000 条，单个 checkpoint 仅覆盖最近约 700–760 episodes，**不能视作完整 6000 轮**；本诊断以全部 12 个 checkpoint union 去重恢复完整轨迹状态。
- 状态重建物理核验：由 state[0:74] 恢复全部10节点距离，结合状态[76]剩余能量/存储 p_lo/b_lo/mask 调用原 JointPhysics；对历史 replay 存储 p_lo/b_lo/mask 核验覆盖率 100%，p_lo 最大误差约 5e-9 W，b_lo 约 0.02 Hz，selected latency 与 steps 日志最大误差约 1.5e-5 ms（float32 state 量化容差 1e-4 ms）。

### Priority 3/4: 现有状态缓存
- H2/C/D 各自 `offline_states.jsonl` 仅含每个 checkpoint 对应 episode 的前 20 个状态（H2 214 行；C 214 行；D 216 行），用于跨 checkpoint 复算交叉核验与轨迹重建一致性验证，不作主要大规模分布。
- 历史 k4d/selected_states 缓存属于旧诊断分布/旧专家池，未用于 H2 主统计；本实验不使用虚构或补齐状态。
- 五种专家真实动作：历史 H2/C/D 日志未保存五专家逐步动作；诊断四使用历史已记录动作序列在原环境中确定性重放得到多模态 percept，再调用冻结 stage14r 专家推理（只读前向）。优先使用已有 offline_states 对应历史状态并验证 159 维重建一致，另按分层抽样扩展（详见诊断四报告）。

## 各诊断可用数据与缺口

| 诊断 | 数据来源 | checkpoint | 任务/状态覆盖 | 是否含探索 | 缺失/限制 |
|---|---|---|---|---|---|
| D1 H2 同专家最低时延选择率 | H2 union replay states + steps 日志 | Ep1–6000 历史实际；12 ckpt 确定性 Actor 冻结集 | 全量 412435 状态（6000任务/episode episodes按1000任务映射×6）；last500 33762 | A含探索；B关闭探索 | 无主要缺口；时延浮点容差1e-4ms |
| D2 同专家时延遗憾 | 同D1 + K10-A reward 原始实现 | 同上 | 同上 | A/B分开 | 为固定历史轨迹离线反事实参考，非闭环增益 |
| D3 Critic Q 排序 | H2 checkpoint q/qt + 冻结状态集 | 12 ckpt | 全量 H2 状态 | Actor A/B分开，Critic无探索 | 同专家每类仅2节点，pairwise一致性为主；长期价值≠即时低时延 |
| D4 跨专家动作等价 | 历史任务/动作回放 + 冻结五专家真实前向 | 历史Ep对应阶段；专家冻结 | 分层抽样+offline_states（见报告样本量） | 历史动作保留记录 | 真实专家动作需前向推理，无法事后当作在线输入；样本为冻结历史分布子集 |
| D5 反事实转移构造 | H2 union replay (s,a,r,s2,d) + 原环境物理/奖励重算 | 全量H2状态+抽样环境深拷贝验证 | 全量可判定；A类子样本实际构造 | 历史记录 | 完整下一状态含predictor/history/视觉隐藏变量，159状态不足；按A/B/C/D分类 |
| D6 DDPG-D 坍塌 | D checkpoint pi/pi_t/q/qt + H2 冻结状态集 | D Ep500–6000 | 冻结H2状态集+抽样资源扫描 | B关闭探索 | 无双Critic无投影同超参对照；仅离线诊断推断，不宣称唯一原因 |

## 去重与跨checkpoint说明

- Replay buffer 每 checkpoint 仅 50k 容量且滑动覆盖最近若干 episodes，不同 checkpoint replay 存在大量重叠；已用 (episode,step) 唯一标识去重并验证重叠样本逐位一致（s_max_abs_diff=0，action/r=0）。
- 同一 task_id 在 1000×6 轮中重复6次；bootstrap 以 task_id 聚类；所有统计同时报告微平均与任务宏平均。
