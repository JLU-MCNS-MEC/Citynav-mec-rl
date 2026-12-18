# Stage 17D-P9-K9 最终报告：成功任务平均单步服务时延优化（K9-A vs K9-B）

生成时间：2026-12-18 14:40:26。仓库：JLU-MCNS-MEC/Citynav-mec-rl；分支：`exp/citynav-mec-fixed50m-topdown`。

## 1. 实验范围与奖励机制

- 独立目录 `experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/`（K9-A/、K9-B/、configs/、scripts/、reports/、plots/、data/）；未修改/覆盖 K6/K7/K8 历史结果。
- 核心改变：第二目标从累积服务时延改为**成功任务平均单步端边协同服务时延** L_i=D_i/T_i（T_i=实际有效 MEC 服务次数，非网络计算耗时），D_ref=400ms，c_i=L_i/400；不引入任务难度分类/独立难度约束/教师轨迹分母。
- K9-A：无 SR 约束；R_i=S_i[0.3+0.7(1−c_i)]=S_i(1−0.7c_i)，失败0；步级 r_latency,t=−0.7(c_t−c_{t−1})，成功终止+1一次，失败终止+0.7c_T一次（失败总0）。
- K9-B：整体 SR≥0.5 约束；完整拉格朗日 S_i(ρ−c_i)+λ(S_i−0.5)，去除常数训练奖励 R_i=S_i(ρ+λ−c_i)，失败0；步级 r_latency,t=−(c_t−c_{t−1})，成功终止+(ρ+λ)一次，失败终止+c_T一次；ρ₀=0.5，λ₀=1.0，每100局更新 ρ_new=0.9ρ+0.1ρ̂，λ_new=max(0,λ+0.1(0.5−SR_M100))。
- 统一评价参考 R_ref=S_i(1−0.7c_i) 仅用于评价；不用于 K9-B 训练；K9-A 实际奖励=R_ref。
- 6 组（K9-A/K9-B × DQN/DDPG/SAC）各 5000 Episodes 从 Episode 0 随机初始化，seed=42；30000 局总计；未加载历史 DRL 权重/Replay/优化器；仅加载冻结预测器与专家。
- 预训练验证：单元测试（48 终止场景组合+公式/参数更新/动态replay/n-step）全部通过；真实环境 smoke 测试结果见 `K9_UNIT_TEST_REPORT.md`。

## 2. 实际耗时与 GPU

| Run ID | 算法 | GPU | Episodes | 开始 | 完成 | 耗时h | 单局均值s | 审计 |
|---|---|---:|---:|---|---|---:|---:|---|
| K9-A-DQN | DQN | GPU0 | 5000/5000 | 2026-12-18 11:19:34 | 2026-12-18 14:27:45 | 3.14 | 2.207 | PASS |
| K9-A-DDPG | DDPG | GPU1 | 5000/5000 | 2026-12-18 11:19:34 | 2026-12-18 14:29:18 | 3.16 | 2.226 | PASS |
| K9-A-SAC | SAC | GPU2 | 5000/5000 | 2026-12-18 14:29:18 | 2026-12-18 14:29:50 | 0.01 | 2.194 | PASS |
| K9-B-DQN | DQN | GPU0 | 5000/5000 | 2026-12-18 11:19:34 | 2026-12-18 14:29:34 | 3.17 | 2.230 | PASS |
| K9-B-DDPG | DDPG | GPU1 | 5000/5000 | 2026-12-18 13:51:08 | 2026-12-18 13:52:08 | 0.02 | 1.755 | PASS |
| K9-B-SAC | SAC | GPU2 | 5000/5000 | 2026-12-18 11:19:34 | 2026-12-18 14:32:08 | 3.21 | 2.259 | PASS |

- 总训练 wall-clock：3.21 小时；30000 局；全部 6 组奖励/步和/失败零/终止一次/K9-B参数/Replay审计：PASS（详见 `K9_REWARD_CORRECTNESS_AUDIT.md`）。

## 3. 六组核心结果（all5000 与 last500）

| 配置 | 算法 | All SR | All R_ref | All 成功单步ms(任务等权) | All 成功累积D ms | All 成功均步数 | All 失败均步数 | Last500 SR | Last500 R_ref | Last500 成功单步ms | Last500 成功累积D ms | Last500 成功均步数 | Last500 失败均步数 | Last500 负成功奖励数 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| K9-A | DQN | 52.9% | 0.3690 | 173.1 | 7921.3 | 45.00 | 99.74 | 56.0% | 0.3980 | 165.3 | 7693.6 | 45.18 | 106.42 | 0 |
| K9-A | DDPG | 52.7% | 0.3722 | 167.6 | 7637.8 | 45.04 | 99.33 | 53.2% | 0.3735 | 170.3 | 8027.6 | 46.49 | 100.79 | 0 |
| K9-A | SAC | 49.1% | 0.3728 | 138.0 | 5998.0 | 42.85 | 87.26 | 52.6% | 0.4061 | 130.2 | 5853.6 | 43.23 | 82.91 | 0 |
| K9-B | DQN | 52.2% | 0.3656 | 171.0 | 7812.5 | 44.81 | 100.56 | 53.2% | 0.3862 | 156.6 | 7179.5 | 44.61 | 108.38 | 0 |
| K9-B | DDPG | 41.2% | 0.2912 | 167.7 | 6228.8 | 36.28 | 70.93 | 34.8% | 0.2533 | 155.6 | 4940.1 | 30.66 | 59.21 | 0 |
| K9-B | SAC | 49.8% | 0.3697 | 146.8 | 6518.8 | 43.89 | 88.08 | 52.4% | 0.4026 | 132.4 | 5671.1 | 42.70 | 88.62 | 0 |

- **数据选优（last500）**：SR最高 `K9-A-DQN`（56.0%）；成功平均单步时延最低 `K9-A-SAC`（130.2 ms）；成功平均累积D最低 `K9-B-DDPG`（4940.1 ms）；统一R_ref最高 `K9-A-SAC`（0.4061）。

## 4. 最终 8 问数据化回答

### Q1. 将累积时延优化目标调整为成功任务平均单步时延之后，DRL训练效果是否改善？

- K9-A-DQN: 首500→末500 R_ref 0.3202→0.3980，SR 46.4%→56.0%，成功单步 177.1→165.3ms，成功累积D 7857.3→7693.6ms，成功均步数 44.00→45.18。
- K9-A-DDPG: 首500→末500 R_ref 0.3539→0.3735，SR 51.0%→53.2%，成功单步 174.9→170.3ms，成功累积D 8042.1→8027.6ms，成功均步数 45.46→46.49。
- K9-A-SAC: 首500→末500 R_ref 0.2881→0.4061，SR 39.2%→52.6%，成功单步 151.5→130.2ms，成功累积D 6295.1→5853.6ms，成功均步数 41.28→43.23。
- K9-B-DQN: 首500→末500 R_ref 0.3237→0.3862，SR 47.0%→53.2%，成功单步 177.9→156.6ms，成功累积D 7550.1→7179.5ms，成功均步数 41.78→44.61。
- K9-B-DDPG: 首500→末500 R_ref 0.3277→0.2533，SR 47.6%→34.8%，成功单步 178.0→155.6ms，成功累积D 7492.0→4940.1ms，成功均步数 41.83→30.66。
- K9-B-SAC: 首500→末500 R_ref 0.2776→0.4026，SR 40.2%→52.4%，成功单步 176.8→132.4ms，成功累积D 7618.6→5671.1ms，成功均步数 43.07→42.70。

- 相对 K8-C 历史（last500，统一 K9 R_ref/SR/单步/累积D，共同 DQN/DDPG/SAC）：K9-A vs K8-C1：R_ref更高 2/3，SR更高 3/3，成功单步更低 1/3，成功累积D更低 0/3；K9-B vs K8-C1：R_ref 2/3、SR 2/3、单步 1/3、累积D 3/3。
- 相对 K8-C2：K9-A R_ref 1/3、SR 1/3、单步 0/3、累积D 0/3；K9-B R_ref 1/3、SR 1/3、单步 2/3、累积D 2/3。
- 结论：以首→末改善与相对 K8-C 的统一指标胜负综合判断；若单步时延改善但累积D未同步改善，需结合导航步数抵消与选择性放弃分析（见 Q3/Q5 与快速失败报告），不能仅凭单步指标改善宣称双目标全面改善。

### Q2. 奖励收敛是否更加稳定，算法区分度是否更加明显？

- 收敛稳定性（跨三算法平均 last1000 M100）：K9-A R_ref std=0.03528、CV=0.0936、SR std=0.0462、成功单步std=5.02、单步CV=0.0320；K9-B R_ref std=0.03950、CV=0.1267、SR std=0.0545、成功单步std=6.34、单步CV=0.0414。
- 算法区分度（last1000 M100；范围/类内std及成对标准化分离）：K9-A R_ref separation=0.8627、pairwise mean=0.5663；SR separation=0.8858；成功单步 separation=7.3606。K9-B R_ref separation=3.8084、pairwise mean=2.4891；SR separation=3.3258；成功单步 separation=4.1821。
- 历史同口径（共同 DQN/DDPG/SAC，从原始日志重算 last1000 M100）：K7-D: R_ref std=0.04482、CV=0.1249、SR std=0.0599、单步std=5.09；R_ref separation=1.4732、SR separation=1.9605、单步 separation=6.8142；K8-A: R_ref std=0.04290、CV=0.1213、SR std=0.0565、单步std=5.35；R_ref separation=1.4659、SR separation=1.6980、单步 separation=6.4957；K8-C1: R_ref std=0.04610、CV=0.1244、SR std=0.0623、单步std=6.23；R_ref separation=0.6653、SR separation=1.0393、单步 separation=5.6888；K8-C2: R_ref std=0.03909、CV=0.1057、SR std=0.0531、单步std=6.46；R_ref separation=1.1635、SR separation=1.8457、单步 separation=6.6431。
- 结论：需同时看类内波动与跨算法差异，并与 K8-C 等历史同口径比较；仅当类内波动更低且标准化区分度更高时支持“更稳定/更明显”，否则按数据如实报告权衡；单 seed 不做统计显著性断言。

### Q3. 三种算法是否真正同时学习到 SR 提升与单步时延降低的两个子目标？

- K9-A：SR与成功单步时延同时改善 ['DQN', 'DDPG', 'SAC']；仅SR改善 无；仅单步时延改善 无；均未改善 无。
  - DQN: SR 46.4%→56.0%，成功单步 177.1→165.3ms，成功累积D 7857.3→7693.6ms；累积D是否下降=是；成功均步数 44.00→45.18。
  - DDPG: SR 51.0%→53.2%，成功单步 174.9→170.3ms，成功累积D 8042.1→8027.6ms；累积D是否下降=是；成功均步数 45.46→46.49。
  - SAC: SR 39.2%→52.6%，成功单步 151.5→130.2ms，成功累积D 6295.1→5853.6ms；累积D是否下降=是；成功均步数 41.28→43.23。
- K9-B：SR与成功单步时延同时改善 ['DQN', 'SAC']；仅SR改善 无；仅单步时延改善 ['DDPG']；均未改善 无。
  - DQN: SR 47.0%→53.2%，成功单步 177.9→156.6ms，成功累积D 7550.1→7179.5ms；累积D是否下降=是；成功均步数 41.78→44.61。
  - DDPG: SR 47.6%→34.8%，成功单步 178.0→155.6ms，成功累积D 7492.0→4940.1ms；累积D是否下降=是；成功均步数 41.83→30.66。
  - SAC: SR 40.2%→52.4%，成功单步 176.8→132.4ms，成功累积D 7618.6→5671.1ms；累积D是否下降=是；成功均步数 43.07→42.70。

- 补充：成功累积D=成功均有效服务次数 T × 单步时延 L（逐任务乘积）；若单步下降但导航步数/成功均步数增加，可能抵消累积D收益；精确 Shapley 分解见 `K9_LATENCY_DECOMPOSITION.csv` 与快速失败报告。

### Q4. K9-B 整体 50% SR 约束是否有效？

- DQN：A/B末500 SR 56.0%/53.2%，末1000 M100 SR≥50%窗口比例 90.7%/57.7%，B末1000约束违反均值/最大 0.0176/0.1100；λ 首→末 1.0000→0.8910（范围 0.8840–1.0150，上升/下降事件 19/30），ρ 首→末 0.5000→0.4099，事件SR<50%数 19，负成功训练奖励局数 0；成功单步 A/B末500 165.3/156.6ms。
- DDPG：A/B末500 SR 53.2%/34.8%，末1000 M100 SR≥50%窗口比例 63.1%/0.1%，B末1000约束违反均值/最大 0.1679/0.2700；λ 首→末 1.0000→1.4390（范围 1.0000–1.4390，上升/下降事件 44/5），ρ 首→末 0.5000→0.4017，事件SR<50%数 44，负成功训练奖励局数 0；成功单步 A/B末500 170.3/155.6ms。
- SAC：A/B末500 SR 52.6%/52.4%，末1000 M100 SR≥50%窗口比例 57.0%/62.3%，B末1000约束违反均值/最大 0.0131/0.0900；λ 首→末 1.0000→1.0120（范围 1.0060–1.0770，上升/下降事件 24/25），ρ 首→末 0.5000→0.3432，事件SR<50%数 24，负成功训练奖励局数 0；成功单步 A/B末500 130.2/132.4ms。

- 汇总：K9-B 末500 SR 高于 K9-A 的算法数 0/3；K9-B 末1000 M100 SR≥50%窗口比例与约束违反、λ轨迹见上；结论需综合 SR 是否改善、约束违反是否持续、λ是否持续增长/触0及单步/累积时延是否受限；细节见 `K9_SR_CONSTRAINT_ANALYSIS_REPORT.md`。

### Q5. 是否仍然存在通过降低 SR 或快速失败获取虚假时延收益的问题？

- K9-A-DQN：SR Δ+9.60pp；成功单步 Δ-11.7ms；成功累积D Δ-163.7ms；成功均步数 Δ+1.18；失败均步数 Δ+14.61；失败OOB占比 末500 54.5%，step_cap 25.0%。
- K9-A-DDPG：SR Δ+2.20pp；成功单步 Δ-4.7ms；成功累积D Δ-14.5ms；成功均步数 Δ+1.03；失败均步数 Δ+11.77；失败OOB占比 末500 59.8%，step_cap 21.4%。
- K9-A-SAC：SR Δ+13.40pp；成功单步 Δ-21.2ms；成功累积D Δ-441.5ms；成功均步数 Δ+1.96；失败均步数 Δ+5.13；失败OOB占比 末500 83.1%，step_cap 0.8%。
- K9-B-DQN：SR Δ+6.20pp；成功单步 Δ-21.3ms；成功累积D Δ-370.6ms；成功均步数 Δ+2.83；失败均步数 Δ+14.43；失败OOB占比 末500 65.8%，step_cap 20.1%。
- K9-B-DDPG：SR Δ-12.80pp；成功单步 Δ-22.4ms；成功累积D Δ-2552.0ms；成功均步数 Δ-11.17；失败均步数 Δ-31.07；失败OOB占比 末500 96.3%，step_cap 0.0%。
- K9-B-SAC：SR Δ+12.20pp；成功单步 Δ-44.4ms；成功累积D Δ-1947.5ms；成功均步数 Δ-0.37；失败均步数 Δ+6.57；失败OOB占比 末500 72.3%，step_cap 9.2%。

- 所有失败任务训练奖励严格为 0（最大|r|=7.772e-16，非零数 0）；K9-B 负成功训练奖励局数：DQN/SAC/DDPG 见结果报告；若出现 SR 下降同时单步/累积D下降、失败步数下降或成功均步数减少，则提示选择性地放弃/快速失败，需如实认定未完全解决；失败奖励0本身仅消除直接奖励收益，不能自动消除选择性优化，需结合SR/失败步数/成功均步数数据判断。

### Q6. K9-A 与 K9-B 哪种优化问题设计更值得继续研究？

- 数据依据：K9-A/K9-B 稳定性（R_ref CV 0.0936 vs 0.1267；SR std 0.0462 vs 0.0545；成功单步std 5.02 vs 6.34）；区分度（R_ref separation 0.8627 vs 3.8084）；SR约束（K9-B末500 SR高于K9-A的算法数 0/3；K9-B约束违反与λ变化见Q4）；时延（成功单步更低算法数 B vs A: 2/3）。
- 建议：若 K9-B 在 SR/稳定性/区分度上多数占优且 λ 未持续发散/约束成本可控，则 K9-B 更值得继续（但需保留 SR 约束监控）；若 K9-A 在时延/稳定性/简单性上表现相当且 K9-B 约束违反频繁或 λ 失控/负成功奖励严重，则 K9-A 更稳健、K9-B 需改进约束机制后再研究。具体推荐以本轮数据事实为准。

### Q7. 与 K7-D、K8-B 和 K8-C2 相比，K9 阶段取得了哪些实质性改善？

- 与 K7-D（共同 DQN/DDPG/SAC，last500）：K9-A SR更高 2/3、成功单步更低 0/3、成功累积D更低 0/3、统一R_ref更高 1/3；K9-B SR更高 1/3、单步 1/3、累积D 1/3、R_ref 1/3。
- 与 K8-B（共同 DQN/SAC；DDPG历史缺失N/A）：K9-A SR更高 1/2、成功单步更低 2/2、累积D更低 2/2、R_ref更高 1/2；K9-B SR 0/2、单步 2/2、累积D 2/2、R_ref 1/2。
- 与 K8-C2（共同 DQN/DDPG/SAC）：K9-A/or K9-B 相对 K8-C2 上列 Q1 已给出 R_ref/SR/单步/累积D胜负；实质性改善应引用 K9-A/K9-B 在单步时延（任务等权）和成功率/统一R_ref上的具体增益，并同时报告累积D是否被导航步数抵消；完整表见 `K9_HISTORICAL_COMPARISON_REPORT.md`。
- 历史比较统一从原始日志重算任务等权单步口径（历史报告旧口径可能为 pooled ΣD/ΣT；已在历史报告第1节说明，不混用；N/A不虚构）。

### Q8. 目前最值得保留的算法和配置是什么？

- 按 last500 统一双目标指标：SR最高 `K9-A-DQN`（56.0%、成功单步 165.3ms、累积D 7693.6ms、R_ref 0.3980）；成功单步最低 `K9-A-SAC`（130.2ms、SR 52.6%、累积D 5853.6ms）；成功累积D最低 `K9-B-DDPG`（4940.1ms、SR 34.8%、成功单步 155.6ms）；统一R_ref最高 `K9-A-SAC`（0.4061、SR 52.6%、成功单步 130.2ms、累积D 5853.6ms）。
- 推荐保留应同时满足：较高 SR、较低成功单步时延、累积D未被导航步数抵消、后段稳定且无持续快速失败/选择性放弃；结合 Q2/Q4/Q5 数据选择；单 seed 结果，建议未来复验后再定最终默认配置。

## 5. 快速失败与约束关键发现摘要

- 失败训练奖励严格0（max|r|=7.772e-16，非零计 0）；完整拉格朗日失败值 -0.5λ 单独记录；K9-B 负成功训练奖励与 λ/ρ 事件轨迹见报告。
- 成功单步时延为任务等权平均（每条成功任务 L_i=D_i/T_i 先计算再平均），pooled ΣD/ΣT 仅补充；累积D分解与导航步数抵消见 `K9_FAST_FAILURE_ANALYSIS_REPORT.md`、`K9_LATENCY_DECOMPOSITION.csv`。

## 6. 剩余问题与限制

- 按指令不执行 Dev-300、Val-Seen、Val-Unseen、固定策略重评、TD3/PPO、其他权重/难度约束/预测器训练/状态消融；结论来自训练日志后验统计与单 seed 轨迹，非冻结策略闭环或统计显著性检验。
- 159维状态未扩充；包含进度/运行平均时延/累计时延/历史SR等，但无显式 T_i 或精确 c_i 特征，可能影响策略估计 c_t（已在 K9_REWARD_SPEC 记录）；未扩状态空间。
- K9-B 动态约束非硬投影，部分窗口可能未达50%；成功训练奖励可为负；K9-B原始训练奖励受动态ρ/λ影响，不可与K9-A原始奖励直接比较。
- 大型checkpoint保留服务器 `/data/citynav_mec/runs/p9_k/k9/`，manifest记录SHA256；未提交大文件。

## 7. GitHub 提交与固定链接

- 内容提交 SHA（pinned 链接基底）：`4d79a5ee687bb94340fb375b06113429702ed11c`；远端验证：已验证通过（remote_verified=true）；远端验证提交：`4d79a5ee687bb94340fb375b06113429702ed11c`。
- 目录树：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/4d79a5ee687bb94340fb375b06113429702ed11c/experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/
- 最终报告：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/4d79a5ee687bb94340fb375b06113429702ed11c/experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/reports/K9_FINAL_REPORT.md
- 完成清单：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/4d79a5ee687bb94340fb375b06113429702ed11c/experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/reports/K9_COMPLETION_MANIFEST.json
- 核心 2×4 训练曲线图 PNG：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/4d79a5ee687bb94340fb375b06113429702ed11c/experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/plots/K9_CORE_2X4_M100_TRAINING_CURVES.png；PDF：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/4d79a5ee687bb94340fb375b06113429702ed11c/experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/plots/K9_CORE_2X4_M100_TRAINING_CURVES.pdf
- 实际训练奖励 1×2 图 PNG：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/4d79a5ee687bb94340fb375b06113429702ed11c/experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/plots/K9_ACTUAL_TRAINING_REWARD_1X2.png；PDF：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/4d79a5ee687bb94340fb375b06113429702ed11c/experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/plots/K9_ACTUAL_TRAINING_REWARD_1X2.pdf
- 快速失败 2×3 图 PNG：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/4d79a5ee687bb94340fb375b06113429702ed11c/experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/plots/K9_FAST_FAILURE_2X3.png；PDF：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/4d79a5ee687bb94340fb375b06113429702ed11c/experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/plots/K9_FAST_FAILURE_2X3.pdf
- SR约束专项图 PNG：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/4d79a5ee687bb94340fb375b06113429702ed11c/experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/plots/K9_SR_CONSTRAINT_3X3.png；PDF：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/4d79a5ee687bb94340fb375b06113429702ed11c/experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/plots/K9_SR_CONSTRAINT_3X3.pdf
- 源数据目录：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/4d79a5ee687bb94340fb375b06113429702ed11c/experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/data；图形目录：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/4d79a5ee687bb94340fb375b06113429702ed11c/experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/plots；报告目录：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/4d79a5ee687bb94340fb375b06113429702ed11c/experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/reports
- 历史对比报告：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/4d79a5ee687bb94340fb375b06113429702ed11c/experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/reports/K9_HISTORICAL_COMPARISON_REPORT.md；收敛：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/4d79a5ee687bb94340fb375b06113429702ed11c/experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/reports/K9_CONVERGENCE_ANALYSIS_REPORT.md；SR约束：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/4d79a5ee687bb94340fb375b06113429702ed11c/experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/reports/K9_SR_CONSTRAINT_ANALYSIS_REPORT.md；快速失败：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/4d79a5ee687bb94340fb375b06113429702ed11c/experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/reports/K9_FAST_FAILURE_ANALYSIS_REPORT.md
- K9A结果：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/4d79a5ee687bb94340fb375b06113429702ed11c/experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/reports/K9A_RESULTS_REPORT.md；K9B结果：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/4d79a5ee687bb94340fb375b06113429702ed11c/experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/reports/K9B_RESULTS_REPORT.md；审计：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/4d79a5ee687bb94340fb375b06113429702ed11c/experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/reports/K9_REWARD_CORRECTNESS_AUDIT.md；GPU：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/4d79a5ee687bb94340fb375b06113429702ed11c/experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/reports/K9_GPU_RESOURCE_REPORT.md

## 8. 最终完成条件核对

- 6组×5000=30000 Episode 完整记录：PASS；奖励/步和/失败零/终止一次/K9-B参数/Replay审计：PASS。
- 图形、历史对比、SR约束与快速失败分析、最终报告与清单生成并推送，远端验证由最终化流程确认。
