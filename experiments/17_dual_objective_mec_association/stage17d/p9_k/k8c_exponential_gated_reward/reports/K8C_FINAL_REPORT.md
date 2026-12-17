# Stage 17D-P9-K8-C 最终报告：指数型成功门控奖励双目标联合优化（0.3/0.7 vs 0.2/0.8）

生成时间：2026-12-18 04:47:10。仓库：JLU-MCNS-MEC/Citynav-mec-rl；分支：`exp/citynav-mec-fixed50m-topdown`。

## 1. 实验范围与奖励机制

- 独立目录：`experiments/17_dual_objective_mec_association/stage17d/p9_k/k8c_exponential_gated_reward/`，内部独立配置目录 `K8-C1/`（α=0.3, β=0.7）与 `K8-C2/`（α=0.2, β=0.8）；未修改 K6/K7/K8-A/K8-B 历史结果/配置/代码。
- 任务级奖励：`G_i = S_i × [α + β × exp(−D_i / D_ref)]`，D_ref=10000 ms，α+β=1，γ=1；成功 `α+β exp(−D_i/10000)`，失败严格 0。
- 步级等价：`r_latency,t = β[exp(−C_t/10000) − exp(−C_{t−1}/10000)] ≤ 0`；成功终止 +1 一次；失败终止 `β[1−exp(−D_i/10000)]` 一次（仅抵消累计时延惩罚）。
- 平均奖励正确恒等：`G_avg = SR × [α + β × E(exp(−D_i/10000)|S_i=1)]`；禁止 `exp(−D_success_avg/10000)` 近似；失败总奖励严格 0。
- 训练：10 组（2 配置 × DQN/SAC/TD3/DDPG/PPO），各 5000 Episodes，全部从 Episode 0 随机初始化，seed=42；未加载任何 K6/K7/K8-A/K8-B 权重/Replay/优化器；仅奖励实现改变。
- 预训练验证：单元测试 80 组合通过；真实环境 smoke 10/10 通过；checkpoint 隔离 10/10 通过；端到端 resume（K8-C1 SAC、K8-C2 PPO）通过；详见 `reports/K8C_UNIT_TEST_REPORT.md`。

## 2. 训练完成情况与 10 组实际耗时

| Run ID | 配置 | 算法 | GPU | Episodes | 开始 | 完成检测 | 实际耗时 h | 单局均值 s | 审计 |
|---|---|---|---:|---:|---|---|---:|---:|---|
| K8-C1-DQN | K8-C1 | DQN | GPU0 | 5000/5000 | 2026-12-17 22:31:29 | 2026-12-18 01:35:52 | 3.07 | 2.161 | PASS |
| K8-C1-SAC | K8-C1 | SAC | GPU1 | 5000/5000 | 2026-12-17 22:31:29 | 2026-12-18 01:28:33 | 2.95 | 2.073 | PASS |
| K8-C1-TD3 | K8-C1 | TD3 | GPU2 | 5000/5000 | 2026-12-17 22:31:29 | 2026-12-18 01:12:38 | 2.69 | 1.881 | PASS |
| K8-C1-DDPG | K8-C1 | DDPG | GPU2 | 5000/5000 | 2026-12-18 01:07:50 | 2026-12-18 04:22:19 | 3.24 | 2.284 | PASS |
| K8-C1-PPO | K8-C1 | PPO | GPU1 | 5000/5000 | 2026-12-18 01:20:12 | 2026-12-18 04:28:55 | 3.15 | 2.228 | PASS |
| K8-C2-DQN | K8-C2 | DQN | GPU0 | 5000/5000 | 2026-12-17 22:31:29 | 2026-12-18 01:39:25 | 3.13 | 2.203 | PASS |
| K8-C2-SAC | K8-C2 | SAC | GPU1 | 5000/5000 | 2026-12-17 22:31:29 | 2026-12-18 01:20:12 | 2.81 | 1.972 | PASS |
| K8-C2-TD3 | K8-C2 | TD3 | GPU2 | 5000/5000 | 2026-12-17 22:31:29 | 2026-12-18 01:07:50 | 2.61 | 1.824 | PASS |
| K8-C2-DDPG | K8-C2 | DDPG | GPU2 | 5000/5000 | 2026-12-18 01:12:38 | 2026-12-18 04:24:36 | 3.20 | 2.255 | PASS |
| K8-C2-PPO | K8-C2 | PPO | GPU1 | 5000/5000 | 2026-12-18 01:28:33 | 2026-12-18 04:30:56 | 3.04 | 2.152 | PASS |

- 总训练 Episode：50000/50000；总 wall-clock：5.99 小时；全部 10 组奖励/步和/终止补偿/失败0/Buffer/Replay-PPO 审计：PASS。

## 3. 两配置 × 五算法核心结果（all5000 与 last500）

| 配置 | 算法 | All奖励 | All Ref-C1 | All Ref-C2 | All Ref-K8B | All SR | All 成功D ms | All 成功单步ms | Last500奖励 | Last500 Ref-K8B | Last500 SR | Last500 成功D ms | Last500 成功单步ms | Last500 失败步数 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| K8-C1 | DQN | 0.3511 | 0.3511 | 0.3259 | 0.4753 | 52.8% | 7929.6 | 174.3 | 0.3586 | 0.4804 | 53.0% | 7487.2 | 170.4 | 96.49 |
| K8-C1 | SAC | 0.3411 | 0.3411 | 0.3227 | 0.4360 | 47.0% | 5762.9 | 140.3 | 0.3590 | 0.4570 | 49.2% | 5689.9 | 134.3 | 72.10 |
| K8-C1 | TD3 | 0.3349 | 0.3349 | 0.3160 | 0.4316 | 46.7% | 6087.5 | 150.2 | 0.3425 | 0.4213 | 44.6% | 4435.1 | 122.6 | 66.95 |
| K8-C1 | DDPG | 0.3519 | 0.3519 | 0.3292 | 0.4662 | 51.1% | 7009.6 | 158.1 | 0.3657 | 0.4823 | 52.6% | 6652.0 | 153.6 | 105.95 |
| K8-C1 | PPO | 0.3570 | 0.3570 | 0.3306 | 0.4867 | 54.2% | 8186.4 | 179.1 | 0.3790 | 0.5200 | 58.2% | 8516.3 | 180.9 | 106.88 |
| K8-C2 | DQN | 0.3226 | 0.3468 | 0.3226 | 0.4664 | 51.6% | 7713.4 | 172.7 | 0.3506 | 0.5071 | 56.0% | 7558.6 | 166.0 | 99.24 |
| K8-C2 | SAC | 0.3146 | 0.3316 | 0.3146 | 0.4194 | 45.1% | 5534.1 | 135.9 | 0.3239 | 0.4157 | 44.0% | 4414.3 | 119.4 | 65.54 |
| K8-C2 | TD3 | 0.2936 | 0.3105 | 0.2936 | 0.3975 | 42.9% | 5880.5 | 150.7 | 0.3065 | 0.3917 | 41.4% | 4313.0 | 122.7 | 62.05 |
| K8-C2 | DDPG | 0.3337 | 0.3570 | 0.3337 | 0.4739 | 52.0% | 7088.3 | 161.0 | 0.3624 | 0.5143 | 56.4% | 7053.6 | 158.7 | 110.00 |
| K8-C2 | PPO | 0.3325 | 0.3569 | 0.3325 | 0.4782 | 52.7% | 7463.9 | 166.1 | 0.3650 | 0.5273 | 58.2% | 7523.4 | 163.3 | 104.25 |

- **数据选优（last500）**：SR 最高：`K8-C1-PPO`（58.2%）；成功平均累积D 最低：`K8-C2-TD3`（4313.0 ms）；统一 Ref-K8B 最高：`K8-C2-PPO`（0.5273）。若需同时满足高 SR 与低成功D，应按双目标/统一参考综合判断，避免仅凭不同权重下的实际奖励尺度选优。

## 4. 13 个核心问题的数据化回答

### Q1. 两种权重下五种 DRL 的奖励收敛情况如何？

数据（首500→末500 奖励变化、last1000 M100 均值/标准差与趋势）：

- K8-C1-DQN: Δ奖励=+0.0374, last1000 M100=0.3501±0.0423, 趋势=-0.0000255/Ep
- K8-C1-SAC: Δ奖励=+0.0818, last1000 M100=0.3428±0.0415, 趋势=+0.0000235/Ep
- K8-C1-TD3: Δ奖励=+0.0191, last1000 M100=0.3287±0.0435, 趋势=+0.0000241/Ep
- K8-C1-DDPG: Δ奖励=+0.0449, last1000 M100=0.3638±0.0459, 趋势=-0.0000145/Ep
- K8-C1-PPO: Δ奖励=+0.0794, last1000 M100=0.3602±0.0361, 趋势=+0.0000318/Ep
- K8-C2-DQN: Δ奖励=+0.0545, last1000 M100=0.3319±0.0426, 趋势=+0.0000360/Ep
- K8-C2-SAC: Δ奖励=+0.0379, last1000 M100=0.3179±0.0325, 趋势=-0.0000044/Ep
- K8-C2-TD3: Δ奖励=+0.0137, last1000 M100=0.2936±0.0423, 趋势=+0.0000316/Ep
- K8-C2-DDPG: Δ奖励=+0.0660, last1000 M100=0.3471±0.0345, 趋势=+0.0000144/Ep
- K8-C2-PPO: Δ奖励=+0.0660, last1000 M100=0.3536±0.0333, 趋势=+0.0000223/Ep

判断：逐算法奖励是否提升看 Δ奖励符号；后段是否稳定看 last1000 M100 标准差与趋势相对奖励尺度；同时须结合 SR/成功D（见 Q4/Q5）而非仅看奖励。

### Q2. 哪种权重配置的收敛稳定性更好？

- 跨五算法平均 last1000 M100 奖励标准差：C1=0.04185，C2=0.03704；平均 CV：C1=0.1201，C2=0.1136；平均 M100 SR 标准差：C1=0.0602，C2=0.0549。
- 结论：按 last1000 M100 奖励平均 CV：K8-C2 更小（更稳定）；按 last1000 M100 SR 平均标准差：K8-C2 更小（更稳定）。逐算法数值见 `K8C_WEIGHT_ABLATION_REPORT.md` 第3节；若不同指标方向不一致则说明稳定性优势依赖指标，不能笼统断言。

### Q3. 哪种权重配置对算法性能的区分度更好？

- 以跨五算法的范围（max−min）衡量区分度；统一参考与物理指标结果：
  - All Ref-C1: C1范围 0.0221 vs C2范围 0.0465 → C2
  - All Ref-C2: C1范围 0.0146 vs C2范围 0.0401 → C2
  - All Ref-K8B: C1范围 0.0551 vs C2范围 0.0807 → C2
  - Last500 Ref-C1: C1范围 0.0364 vs C2范围 0.0722 → C2
  - Last500 Ref-C2: C1范围 0.0222 vs C2范围 0.0585 → C2
  - Last500 Ref-K8B: C1范围 0.0988 vs C2范围 0.1356 → C2
  - All SR: C1范围 0.0750 vs C2范围 0.0984 → C2
  - Last500 SR: C1范围 0.1360 vs C2范围 0.1680 → C2
  - All 成功D ms: C1范围 2423.5119 vs C2范围 2179.2911 → C1
  - Last500 成功D ms: C1范围 4081.2206 vs C2范围 3245.5858 → C1
- 结论：在 10 个可比指标中，C1 范围更大 2 项、C2 范围更大 8 项；按多数/一致性判断：K8-C2 区分度更强。

### Q4. 五种 DRL 是否真正学习到 SR 与成功累积时延降低的双目标？

- K8-C1：同时改善（SR升、成功D降）算法 = ['DQN', 'SAC', 'DDPG']；仅 SR 改善 = ['PPO']；仅成功D下降 = ['TD3']；均未改善 = 无。
- K8-C2：同时改善（SR升、成功D降）算法 = ['DDPG', 'PPO']；仅 SR 改善 = ['DQN']；仅成功D下降 = ['SAC', 'TD3']；均未改善 = 无。

- 补充：成功单步时延变化与成功平均累积D、以及奖励分解（SR 贡献 vs 指数时延效用贡献）见 `K8C_CONVERGENCE_ANALYSIS_REPORT.md` 第2/3节；综合判断须基于这些物理指标与分解数据。

### Q5. 0.2/0.8 是否比 0.3/0.7 进一步降低成功累积时延？

- last500：C2 相对 C1 成功平均累积D 在 3/5 个算法上更低，平均变化 -383.5 ms；all5000：C2 更低 4/5 个算法。逐算法数值：
  - DQN: C1=7487.2 ms, C2=7558.6 ms, Δ=+71.3 ms
  - SAC: C1=5689.9 ms, C2=4414.3 ms, Δ=-1275.6 ms
  - TD3: C1=4435.1 ms, C2=4313.0 ms, Δ=-122.1 ms
  - DDPG: C1=6652.0 ms, C2=7053.6 ms, Δ=+401.7 ms
  - PPO: C1=8516.3 ms, C2=7523.4 ms, Δ=-992.9 ms

- 结论：在多数算法上进一步降低（以数据方向为准，单 seed 训练，不夸大）。

### Q6. 提高时延权重（β=0.8）是否导致 SR 下降？

- last500：C2−C1 SR 平均变化 -0.32pp，C2 在 2/5 个算法上更低；all5000：C2 更低 4/5 个算法。逐算法：
  - DQN: C1=53.0%, C2=56.0%, Δ=+3.00 pp
  - SAC: C1=49.2%, C2=44.0%, Δ=-5.20 pp
  - TD3: C1=44.6%, C2=41.4%, Δ=-3.20 pp
  - DDPG: C1=52.6%, C2=56.4%, Δ=+3.80 pp
  - PPO: C1=58.2%, C2=58.2%, Δ=+0.00 pp

- 结论：观察到 SR 下降（需关注 SR 权衡）；幅度与算法相关，见右侧数值；不将单 seed 相关误读为普遍因果。

### Q7. SAC 是否在保持 K8-B 高 SR 的同时进一步优化成功时延？

- K8-B SAC 历史：all SR=52.5%, 成功D=6908.1ms；last500 SR=57.8%, 成功D=6718.4ms, 成功单步=145.1ms。
- K8-C1 SAC：last500 SR=49.2%（< K8-B），成功D=5689.9ms（< K8-B 6718.4ms），成功单步=134.3ms；all5000 SR=47.0%, 成功D=5762.9ms。
- K8-C2 SAC：last500 SR=44.0%（< K8-B），成功D=4414.3ms（< K8-B 6718.4ms），成功单步=119.4ms；all5000 SR=45.1%, 成功D=5534.1ms。

- 结论：逐配置按上述 SR 与成功D实际对比判断；若仅 one config 同时满足 SR≥K8-B 且成功D<K8-B，则仅该配置支持该结论。

### Q8. DQN 是否重新学习时延子目标？

- K8-C1 DQN：成功D 首500 7948.3 → 末500 7487.2 ms（Δ-461.1）；成功单步 178.7 → 170.4 ms（Δ-8.3）；SR 48.2%→53.0%；all SR=52.8%，成功D=7929.6ms。
- K8-C2 DQN：成功D 首500 7444.0 → 末500 7558.6 ms（Δ+114.6）；成功单步 178.4 → 166.0 ms（Δ-12.3）；SR 46.8%→56.0%；all SR=51.6%，成功D=7713.4ms。
- K8-B DQN last500 参照：SR=55.2%, 成功D=8489.1ms。结论以首500→末500 成功D/单步是否下降及是否达到/超过 K8-B 水平为准；若仅有下降但 SR 明显降低则属于权衡而非完整双目标。

### Q9. TD3 的快速失败是否改善？

- K8-B TD3 last500 参照：SR=42.2%, 失败步数=63.53, 失败D=8332.9ms。
- K8-C1 TD3：SR 47.8%→44.6%（Δ-3.20pp）；失败步数 89.29→66.95；失败D 16288.6→8711.1ms；OOB占比 73.6%→90.3%；提前终止占比 13.8%→9.7%；all5000 SR=46.7%。
- K8-C2 TD3：SR 46.0%→41.4%（Δ-4.60pp）；失败步数 94.14→62.05；失败D 17390.9→7952.1ms；OOB占比 67.4%→90.8%；提前终止占比 15.9%→9.2%；all5000 SR=42.9%。

- 结论：快速失败改善应按失败平均步数/失败D下降且 SR 未恶化综合判断；若失败步数下降同时 SR 下降，则可能只是更早失败而非能力提升（失败总奖励恒0，不能以失败时延下降当优化收益）。

### Q10. DDPG/PPO 是否出现此前未见的双目标优化？

- K8-C1 DDPG：首500→末500 SR 47.4%→52.6%（+5.20pp），成功D 7421.5→6652.0ms（-769.6ms），成功单步 Δ-24.3ms；all5000 SR=51.1%, 成功D=7009.6ms；SR与成功D同时改善：是。
- K8-C1 PPO：首500→末500 SR 45.0%→58.2%（+13.20pp），成功D 8092.0→8516.3ms（+424.3ms），成功单步 Δ-0.5ms；all5000 SR=54.2%, 成功D=8186.4ms；SR与成功D同时改善：否。
- K8-C2 DDPG：首500→末500 SR 46.6%→56.4%（+9.80pp），成功D 7262.1→7053.6ms（-208.5ms），成功单步 Δ-18.3ms；all5000 SR=52.0%, 成功D=7088.3ms；SR与成功D同时改善：是。
- K8-C2 PPO：首500→末500 SR 48.0%→58.2%（+10.20pp），成功D 7725.1→7523.4ms（-201.7ms），成功单步 Δ-16.4ms；all5000 SR=52.7%, 成功D=7463.9ms；SR与成功D同时改善：是。

- 结论：按上述逐配置逐算法结果判断是否存在新双目标优化；若某一配置/算法同时 SR 升且成功D降即可视为观察到，否则应如实报告未观察到或仅单目标改善。

### Q11. 指数门控奖励是否优于 K7-D、K8-A、K8-B？

统一比较口径：不同实验原始奖励尺度不同，不应直接比较原始奖励；使用统一离线参考（Reference-C1/C2/K8B，按同一 S_i,D_i 公式重算）与物理指标（SR、成功累积D、成功单步D、失败步数），对比各历史任务 last500（历史日志只读）。

| 实验 | 配置/算法 | SR | 成功D ms | 成功单步ms | 失败步数 | Ref-C1 | Ref-C2 | Ref-K8B |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| K8-C | K8-C1-DQN | 53.0% | 7487.2 | 170.4 | 96.49 | 0.3586 | 0.3342 | 0.4804 |
| K8-C | K8-C1-SAC | 49.2% | 5689.9 | 134.3 | 72.10 | 0.3590 | 0.3400 | 0.4570 |
| K8-C | K8-C1-TD3 | 44.6% | 4435.1 | 122.6 | 66.95 | 0.3425 | 0.3278 | 0.4213 |
| K8-C | K8-C1-DDPG | 52.6% | 6652.0 | 153.6 | 105.95 | 0.3657 | 0.3429 | 0.4823 |
| K8-C | K8-C1-PPO | 58.2% | 8516.3 | 180.9 | 106.88 | 0.3790 | 0.3499 | 0.5200 |
| K8-C | K8-C2-DQN | 56.0% | 7558.6 | 166.0 | 99.24 | 0.3768 | 0.3506 | 0.5071 |
| K8-C | K8-C2-SAC | 44.0% | 4414.3 | 119.4 | 65.54 | 0.3384 | 0.3239 | 0.4157 |
| K8-C | K8-C2-TD3 | 41.4% | 4313.0 | 122.7 | 62.05 | 0.3199 | 0.3065 | 0.3917 |
| K8-C | K8-C2-DDPG | 56.4% | 7053.6 | 158.7 | 110.00 | 0.3876 | 0.3624 | 0.5143 |
| K8-C | K8-C2-PPO | 58.2% | 7523.4 | 163.3 | 104.25 | 0.3921 | 0.3650 | 0.5273 |
| K7-D | DQN | 55.2% | 7133.9 | 157.6 | 89.10 | 0.3762 | 0.3510 | 0.5028 |
| K7-D | SAC | 41.2% | 4158.2 | 123.0 | 62.95 | 0.3209 | 0.3079 | 0.3906 |
| K7-D | TD3 | 39.0% | 3951.1 | 121.9 | 61.62 | 0.3069 | 0.2950 | 0.3707 |
| K7-D | DDPG | 55.6% | 6916.0 | 152.2 | 105.47 | 0.3854 | 0.3610 | 0.5079 |
| K7-D | PPO | 50.4% | 7512.3 | 164.7 | 92.90 | 0.3396 | 0.3161 | 0.4567 |
| K8-A | DQN | 54.6% | 7368.3 | 167.7 | 90.41 | 0.3671 | 0.3416 | 0.4957 |
| K8-A | SAC | 43.0% | 4558.8 | 127.6 | 64.16 | 0.3275 | 0.3129 | 0.4055 |
| K8-A | TD3 | 37.6% | 4048.1 | 121.7 | 60.54 | 0.2936 | 0.2818 | 0.3570 |
| K8-A | DDPG | 53.2% | 6328.4 | 140.3 | 86.64 | 0.3798 | 0.3581 | 0.4899 |
| K8-A | PPO | 49.0% | 6989.6 | 161.6 | 81.50 | 0.3369 | 0.3150 | 0.4472 |
| K8-B | DQN | 55.2% | 8489.1 | 183.9 | 103.14 | 0.3582 | 0.3305 | 0.4934 |
| K8-B | SAC | 57.8% | 6718.4 | 145.1 | 101.95 | 0.4032 | 0.3782 | 0.5295 |
| K8-B | TD3 | 42.2% | 4770.5 | 122.0 | 63.53 | 0.3192 | 0.3045 | 0.3968 |

定量胜负（last500，按共同算法对比；Ref-K8B 越高越好、成功D 越低越好、SR 越高越好）：
- K8-C1 vs K7-D (last500, n=5 共同算法)：Ref-K8B 更高 3/5；成功D 更低 1/5；SR 更高 3/5。明细：Ref-K8B [DQN 0.4804(0.5028); SAC 0.4570(0.3906); TD3 0.4213(0.3707); DDPG 0.4823(0.5079); PPO 0.5200(0.4567)]；成功D [DQN 7487.2383(7133.8603); SAC 5689.9105(4158.2165); TD3 4435.0803(3951.0929); DDPG 6651.9632(6915.9800); PPO 8516.3009(7512.2961)]；SR [DQN 0.5300(0.5520); SAC 0.4920(0.4120); TD3 0.4460(0.3900); DDPG 0.5260(0.5560); PPO 0.5820(0.5040)]。
- K8-C1 vs K8-A (last500, n=5 共同算法)：Ref-K8B 更高 3/5；成功D 更低 0/5；SR 更高 3/5。明细：Ref-K8B [DQN 0.4804(0.4957); SAC 0.4570(0.4055); TD3 0.4213(0.3570); DDPG 0.4823(0.4899); PPO 0.5200(0.4472)]；成功D [DQN 7487.2383(7368.2679); SAC 5689.9105(4558.7563); TD3 4435.0803(4048.0775); DDPG 6651.9632(6328.4129); PPO 8516.3009(6989.5809)]；SR [DQN 0.5300(0.5460); SAC 0.4920(0.4300); TD3 0.4460(0.3760); DDPG 0.5260(0.5320); PPO 0.5820(0.4900)]。
- K8-C1 vs K8-B (last500, n=3 共同算法)：Ref-K8B 更高 1/3；成功D 更低 3/3；SR 更高 1/3。明细：Ref-K8B [DQN 0.4804(0.4934); SAC 0.4570(0.5295); TD3 0.4213(0.3968)]；成功D [DQN 7487.2383(8489.0952); SAC 5689.9105(6718.4248); TD3 4435.0803(4770.5108)]；SR [DQN 0.5300(0.5520); SAC 0.4920(0.5780); TD3 0.4460(0.4220)]。
- K8-C2 vs K7-D (last500, n=5 共同算法)：Ref-K8B 更高 5/5；成功D 更低 0/5；SR 更高 5/5。明细：Ref-K8B [DQN 0.5071(0.5028); SAC 0.4157(0.3906); TD3 0.3917(0.3707); DDPG 0.5143(0.5079); PPO 0.5273(0.4567)]；成功D [DQN 7558.5542(7133.8603); SAC 4414.3472(4158.2165); TD3 4312.9684(3951.0929); DDPG 7053.6356(6915.9800); PPO 7523.4488(7512.2961)]；SR [DQN 0.5600(0.5520); SAC 0.4400(0.4120); TD3 0.4140(0.3900); DDPG 0.5640(0.5560); PPO 0.5820(0.5040)]。
- K8-C2 vs K8-A (last500, n=5 共同算法)：Ref-K8B 更高 5/5；成功D 更低 1/5；SR 更高 5/5。明细：Ref-K8B [DQN 0.5071(0.4957); SAC 0.4157(0.4055); TD3 0.3917(0.3570); DDPG 0.5143(0.4899); PPO 0.5273(0.4472)]；成功D [DQN 7558.5542(7368.2679); SAC 4414.3472(4558.7563); TD3 4312.9684(4048.0775); DDPG 7053.6356(6328.4129); PPO 7523.4488(6989.5809)]；SR [DQN 0.5600(0.5460); SAC 0.4400(0.4300); TD3 0.4140(0.3760); DDPG 0.5640(0.5320); PPO 0.5820(0.4900)]。
- K8-C2 vs K8-B (last500, n=3 共同算法)：Ref-K8B 更高 1/3；成功D 更低 3/3；SR 更高 1/3。明细：Ref-K8B [DQN 0.5071(0.4934); SAC 0.4157(0.5295); TD3 0.3917(0.3968)]；成功D [DQN 7558.5542(8489.0952); SAC 4414.3472(6718.4248); TD3 4312.9684(4770.5108)]；SR [DQN 0.5600(0.5520); SAC 0.4400(0.5780); TD3 0.4140(0.4220)]。

结论：应综合上述统一参考与物理指标判断“是否优于”，不同历史实验可用算法数量不同（K8-B 仅 DQN/SAC/TD3；K7-D/K8-A 五算法）；若存在指标间互有胜负，则结论为部分指标优于/存在权衡，而非全面优于。该比较为训练日志后验统计（单 seed），非冻结策略闭环复评。

### Q12. 哪种权重配置更适合未来实验？

- 综合证据：收敛稳定性 CV：C1=0.1201 vs C2=0.1136；SR 稳定性：C1=0.0602 vs C2=0.0549；区分度比较（统一参考/物理指标跨算法范围）：C1占优 1 项、C2占优 7 项、持平 0 项；成功D降低方面 C2 在 3/5 个算法更低；SR 方面 C2 在 2/5 个算法更低。
- 数据建议：若更重视后段稳定性与区分度，选相应数值更优的配置；若更重视成功时延进一步降低且可接受 SR 变化，可考虑 C2；若希望保持 SR 优先，参考 C1。综合推荐应结合 Q2/Q3/Q5/Q6 的实际占优项；本轮为单 seed，建议未来复验后再定最终默认权重。

### Q13. 是否仍需要显式 SR 约束？

- 数据：末500 中 SR 最低算法为 41.4%；末500 SR<50% 的配置-算法组合有 4/10 个；C2 相对 C1 末500 SR 在 2/5 个算法下降；不同算法/权重间 SR 仍存在明显差异。
- 结论：从本轮数据看，即使指数门控奖励内嵌成功项，部分配置/算法 SR 仍偏低或随权重变化而下降，且双目标存在权衡，因此显式 SR 约束/保护仍可能有必要（数据支持）。

## 5. 快速失败与双目标关键发现摘要

- 所有失败局总奖励严格 0（最大 |r|=1.443e-15，非零计数 0）；失败步骤提前不代表 MEC 最优，成功时延分解见 `K8C_FAST_FAILURE_ANALYSIS_REPORT.md` 与 `K8C_LATENCY_DECOMPOSITION.csv`。
- 成功时延分解（精确 Shapley）与失败类型/OOB/提前终止/step_cap 份额、终止步数分布见快速失败报告；SAC/DQN/TD3 与 K8-B 历史对照及 DDPG/PPO 双目标表现已在上文 Q7–Q10 与快速失败报告逐项列出。

## 6. 剩余问题与限制

- 按指令不开展 Dev-300、Val-Seen、Val-Unseen、固定策略复评、其他权重/其他 D_ref/其他奖励/状态或预测器消融；结论来自训练日志后验统计与单 seed 训练轨迹，非冻结策略闭环或统计显著性检验。
- 两权重实际奖励尺度不同，跨权重比较使用统一离线参考与物理指标；M100 成功时延仅在窗口内成功任务上计算，窗口成功数少时波动大（已在 CSV 给出 n_success，未补零/未平滑）。
- 长训练/并发 GPU 的 wall-clock 受同卡双进程与系统环境影响；表内实际耗时已记录。
- 大型 checkpoint 留在服务器 `/data/citynav_mec/runs/p9_k/k8c/`（清单给出路径/配置/SHA256）；未提交大型 checkpoint 到 Git。

## 7. GitHub 提交与固定链接

- 内容提交 SHA（pinned 链接使用）：`3b00faeea4726d649cc7597eec0ae09fd97a4a9e`；远端验证状态：已验证通过（remote_verified=true）；远端验证提交：`3b00faeea4726d649cc7597eec0ae09fd97a4a9e`。
- 仓库目录树：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/3b00faeea4726d649cc7597eec0ae09fd97a4a9e/experiments/17_dual_objective_mec_association/stage17d/p9_k/k8c_exponential_gated_reward/
- 最终报告：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/3b00faeea4726d649cc7597eec0ae09fd97a4a9e/experiments/17_dual_objective_mec_association/stage17d/p9_k/k8c_exponential_gated_reward/reports/K8C_FINAL_REPORT.md
- 完成清单：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/3b00faeea4726d649cc7597eec0ae09fd97a4a9e/experiments/17_dual_objective_mec_association/stage17d/p9_k/k8c_exponential_gated_reward/reports/K8C_COMPLETION_MANIFEST.json
- 核心六面板图 PNG：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/3b00faeea4726d649cc7597eec0ae09fd97a4a9e/experiments/17_dual_objective_mec_association/stage17d/p9_k/k8c_exponential_gated_reward/figures/K8C_TWO_CONFIGS_FIVE_ALGORITHMS_M100_6PANELS.png
- 核心六面板图 PDF：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/3b00faeea4726d649cc7597eec0ae09fd97a4a9e/experiments/17_dual_objective_mec_association/stage17d/p9_k/k8c_exponential_gated_reward/figures/K8C_TWO_CONFIGS_FIVE_ALGORITHMS_M100_6PANELS.pdf
- 六张独立图目录：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/3b00faeea4726d649cc7597eec0ae09fd97a4a9e/experiments/17_dual_objective_mec_association/stage17d/p9_k/k8c_exponential_gated_reward/figures
- 统计表：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/3b00faeea4726d649cc7597eec0ae09fd97a4a9e/experiments/17_dual_objective_mec_association/stage17d/p9_k/k8c_exponential_gated_reward/reports/K8C_TRAINING_STATISTICS.csv；M100源数据：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/3b00faeea4726d649cc7597eec0ae09fd97a4a9e/experiments/17_dual_objective_mec_association/stage17d/p9_k/k8c_exponential_gated_reward/data/K8C_M100_SOURCE_DATA.csv
- 奖励审计：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/3b00faeea4726d649cc7597eec0ae09fd97a4a9e/experiments/17_dual_objective_mec_association/stage17d/p9_k/k8c_exponential_gated_reward/reports/K8C_REWARD_CORRECTNESS_AUDIT.md；快速失败：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/3b00faeea4726d649cc7597eec0ae09fd97a4a9e/experiments/17_dual_objective_mec_association/stage17d/p9_k/k8c_exponential_gated_reward/reports/K8C_FAST_FAILURE_ANALYSIS_REPORT.md；收敛：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/3b00faeea4726d649cc7597eec0ae09fd97a4a9e/experiments/17_dual_objective_mec_association/stage17d/p9_k/k8c_exponential_gated_reward/reports/K8C_CONVERGENCE_ANALYSIS_REPORT.md；权重消融：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/3b00faeea4726d649cc7597eec0ae09fd97a4a9e/experiments/17_dual_objective_mec_association/stage17d/p9_k/k8c_exponential_gated_reward/reports/K8C_WEIGHT_ABLATION_REPORT.md
- C1 结果：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/3b00faeea4726d649cc7597eec0ae09fd97a4a9e/experiments/17_dual_objective_mec_association/stage17d/p9_k/k8c_exponential_gated_reward/reports/K8C1_FIVE_ALGORITHMS_RESULTS.md；C2 结果：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/3b00faeea4726d649cc7597eec0ae09fd97a4a9e/experiments/17_dual_objective_mec_association/stage17d/p9_k/k8c_exponential_gated_reward/reports/K8C2_FIVE_ALGORITHMS_RESULTS.md；GPU：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/3b00faeea4726d649cc7597eec0ae09fd97a4a9e/experiments/17_dual_objective_mec_association/stage17d/p9_k/k8c_exponential_gated_reward/reports/K8C_GPU_RESOURCE_REPORT.md

## 8. 最终停止条件核对

- 10 组 × 5000 = 50,000 条可核验 Episode 记录：PASS；奖励/步和/终止补偿/Replay+PPO审计：PASS。
- 两配置五算法对比、收敛/区分度/权重消融/快速失败分析、六面板+六单图（PNG≥300dpi+PDF）、训练统计、最终报告与本清单均已生成并推送；远端文件与最终提交由完成流程验证。
