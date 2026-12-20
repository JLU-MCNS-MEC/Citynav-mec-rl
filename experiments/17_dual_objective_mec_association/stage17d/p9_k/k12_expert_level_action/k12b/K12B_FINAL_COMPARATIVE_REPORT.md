# K12-B 最终比较报告（专家级DRL动作空间 + 专家内确定性最低时延MEC选择）

- 生成时间：2026-12-21 03:51:49；实验：Stage17D-P9-K12-B；状态：完成 5×5000 训练、45 Dev-300 候选 C1、5×2498 Val-Seen、诊断与6图；实验范围仅 K12-B，无额外奖励/权重消融或其他实验。
- 核心结论（先读）：K12-B 的 5 维专家动作空间、动态专家掩码、专家内 min-latency 确定性执行实现与审计均正确；但学习性能并非全面提升，SAC 出现明显 collapse/退化，部分算法出现 Reward-SR 权衡，且未必超过 K11-A/K12-A 或强启发式，应以本报告数据与配对 CI 为准。

## 数据总览

### 1) 训练（5000 Episode，修正窗口）

| 算法 | first500 Reward/SR | last500 Reward/SR | last1000 Reward/SR | last500 单步/累计时延(ms) | last100 Top1 expert / N_eff |
|---|---|---|---|---|---|
| DQN | 0.6307/47.4% | 0.7037/54.2% | 0.6952/51.2% | 107.5/5088 | 25.9%/4.93 |
| DDPG | 0.6346/48.0% | 0.7029/53.8% | 0.6976/51.4% | 108.6/5245 | 32.7%/3.92 |
| TD3 | 0.6307/44.6% | 0.7111/38.6% | 0.7058/37.3% | 97.7/3471 | 24.4%/4.93 |
| SAC | 0.6250/37.2% | 0.6332/41.4% | 0.6287/38.8% | 133.7/5511 | 100.0%/1.00 |
| PPO | 0.6343/49.6% | 0.6980/50.0% | 0.6892/46.0% | 110.3/5127 | 35.1%/4.05 |

### 2) Dev-300 C1 与 Val-Seen（核心指标）

| 算法 | C1 ep | Dev Reward/SR | Dev 单步时延(ms) | Val Reward | Val SR | Val 成功单步/累计时延(ms) | Val LCSR@100/120/150/200 |
|---|---|---|---|---|---|---|---|---|
| DQN | 4500 | 0.7107/54.3% | 107.3 | 0.7002 | 51.08% | 108.7/5374 | 21.1%/36.9%/47.9%/51.0% |
| DDPG | 1500 | 0.7137/53.3% | 102.9 | 0.7055 | 54.08% | 107.9/5517 | 25.2%/39.9%/50.1%/54.0% |
| TD3 | 5000 | 0.7212/38.3% | 93.2 | 0.7159 | 38.67% | 96.9/3538 | 26.3%/33.3%/37.6%/38.6% |
| SAC | 1000 | 0.6486/46.3% | 128.7 | 0.6315 | 41.79% | 135.2/5685 | 10.4%/17.5%/26.7%/38.8% |
| PPO | 5000 | 0.7046/46.3% | 105.2 | 0.7006 | 47.44% | 109.3/5105 | 19.8%/32.8%/43.5%/47.3% |

### 3) 历史与启发式 Val-Seen 对照（只读）

| 策略 | Avg Reward | SR | 单步时延(ms) | 累计时延(ms) | LCSR@120 |
|---|---|---|---|---|---|
| K12-B DQN | 0.7002 | 51.08% | 108.7 | 5374 | 36.91% |
| K12-B DDPG | 0.7055 | 54.08% | 107.9 | 5517 | 39.87% |
| K12-B TD3 | 0.7159 | 38.67% | 96.9 | 3538 | 33.31% |
| K12-B SAC | 0.6315 | 41.79% | 135.2 | 5685 | 17.49% |
| K12-B PPO | 0.7006 | 47.44% | 109.3 | 5105 | 32.79% |
| K12-A DQN | 0.6821 | 52.80% | 117.7 | 5680 | 32.07% |
| K12-A DDPG | 0.6582 | 41.11% | 127.6 | 4959 | 20.90% |
| K12-A TD3 | 0.6964 | 38.63% | 107.3 | 3889 | 28.70% |
| K12-A SAC | 0.6082 | 41.79% | 144.9 | 6103 | 13.89% |
| K12-A PPO | 0.6949 | 47.40% | 112.5 | 5183 | 30.58% |
| K11-A DQN | 0.6902 | 51.64% | 113.9 | 5506 | 35.71% |
| K11-A DDPG | 0.7004 | 51.40% | 111.2 | 5339 | 36.91% |
| K11-A TD3 | 0.6749 | 37.95% | 116.7 | 4064 | 22.22% |
| K11-A SAC | 0.7133 | 42.83% | 102.1 | 4161 | 34.95% |
| K11-A PPO | 0.6827 | 54.00% | 119.4 | 6054 | 31.31% |
| Heuristic min_latency | 0.7450 | 48.24% | 91.0 | 4266 | 43.71% |
| Heuristic max_quality_sr | 0.5672 | 58.33% | 172.0 | 8887 | 7.21% |
| Heuristic weighted05_sr | 0.7111 | 55.76% | 107.9 | 5455 | 41.55% |
| Heuristic raga | 0.7449 | 49.04% | 91.1 | 4257 | 44.44% |

### 4) 机制正确性与诊断摘要
- Dev-300 C1 与 Val-Seen 全部算法：同专家最低时延选择率 100%，regret mean=P95=max=0 ms，mapping mismatch=0，infeasible=0；状态时延恒等误差 ≤1e-3ms（详见 `K12B_MEC_SELECTION_DIAGNOSTICS.md`）。
- 专家动作集中度/迁移与 SAC collapse：详见 `K12B_EXPERT_ACTION_DIAGNOSTICS.md` 与图3/图5。
- 全部 Dev-300 仅用于 C1，未与 Val-Seen 跨集合比较；K11-E SEML 仅在 Dev-300 同集合比较（`K12B_DEV300_C1_SELECTION.md` / 数据 JSON paired_dev300）；不使用 Val-Unseen/Test-Unseen/额外 ep5000 测试。

## 12 个明确问题的回答

1. **奖励是否稳定？** 训练最后1000 Episode内 M100 Reward 标准差：DQN=0.01095；DDPG=0.00870；TD3=0.00841；SAC=0.00929；PPO=0.00981。 五算法 last1000 平均 Reward 均值范围 0.7058（最高）至 0.6287（最低）；SAC 显著低于其余四算法，DQN/DDPG/TD3/PPO 在最后区间 Reward 约 0.69–0.71 且波动约 0.008–0.011。奖励在收敛后总体稳定（无发散/NaN），SAC 的稳定性需结合 collapse 解释。

2. **奖励是否能区分算法？** 跨算法 last1000 平均 Reward 极差 = 0.0771，平均两两绝对差 = 0.0325，算法内平均 M100 波动 = 0.0094。 奖励可以区分算法：TD3(0.7058)/DDPG(0.6976)/DQN(0.6952)/PPO(0.6892) 高于 SAC(0.6287)；但 DQN/DDPG/TD3/PPO 之间部分区间可能重叠，需结合 Dev/Val 结果。

3. **SR 与时延是否与奖励一起看到了？** Reward 不能替代 SR 与时延，Val-Seen 四项指标同时为： - DQN：Reward=0.7002，SR=51.08%，成功单步时延=108.72 ms，成功累计时延=5374.3 ms，LCSR@120=36.91%。 - DDPG：Reward=0.7055，SR=54.08%，成功单步时延=107.94 ms，成功累计时延=5516.6 ms，LCSR@120=39.87%。 - TD3：Reward=0.7159，SR=38.67%，成功单步时延=96.87 ms，成功累计时延=3537.9 ms，LCSR@120=33.31%。 - SAC：Reward=0.6315，SR=41.79%，成功单步时延=135.16 ms，成功累计时延=5685.4 ms，LCSR@120=17.49%。 - PPO：Reward=0.7006，SR=47.44%，成功单步时延=109.32 ms，成功累计时延=5105.0 ms，LCSR@120=32.79%。 例如 Val 上 TD3 的 Reward 与单步时延表现突出但 SR=38.67% 偏低，DQN SR=51.08% 更高而 Reward 低于最优；说明必须并列报告 Reward/SR/时延，单一 Reward 排名会掩盖成功率-时延权衡。

4. **同专家最低时延选择是否正确？** 全部 Dev-300/Val-Seen 算法：mapping mismatch=0、infeasible=0、同专家双可行步数的最低时延选择率=100%（容差 1e-9）、regret mean=P95=max=0 ms、state latency 恒等最大误差≤0.00004768 ms（<=1e-3ms 门槛），整体断言通过=True。 明细： - Dev-300 C1 DQN: comparable=19186, min_rate=100.0000%, regret_mean/P95/max=0.0000/0.0000/0.0000, mismatch=0, infeasible=0 - Dev-300 C1 DDPG: comparable=19757, min_rate=100.0000%, regret_mean/P95/max=0.0000/0.0000/0.0000, mismatch=0, infeasible=0 - Dev-300 C1 TD3: comparable=13801, min_rate=100.0000%, regret_mean/P95/max=0.0000/0.0000/0.0000, mismatch=0, infeasible=0 - Dev-300 C1 SAC: comparable=15712, min_rate=100.0000%, regret_mean/P95/max=0.0000/0.0000/0.0000, mismatch=0, infeasible=0 - Dev-300 C1 PPO: comparable=17374, min_rate=100.0000%, regret_mean/P95/max=0.0000/0.0000/0.0000, mismatch=0, infeasible=0 - Val-Seen DQN: comparable=187281, min_rate=100.0000%, regret_mean/P95/max=0.0000/0.0000/0.0000, mismatch=0, infeasible=0 - Val-Seen DDPG: comparable=195744, min_rate=100.0000%, regret_mean/P95/max=0.0000/0.0000/0.0000, mismatch=0, infeasible=0 - Val-Seen TD3: comparable=136657, min_rate=100.0000%, regret_mean/P95/max=0.0000/0.0000/0.0000, mismatch=0, infeasible=0 - Val-Seen SAC: comparable=156729, min_rate=100.0000%, regret_mean/P95/max=0.0000/0.0000/0.0000, mismatch=0, infeasible=0 - Val-Seen PPO: comparable=170572, min_rate=100.0000%, regret_mean/P95/max=0.0000/0.0000/0.0000, mismatch=0, infeasible=0 这是确定性 argmin 执行机制的机制正确性，不是 DRL 学习增益。

5. **专家动作集中度是否从训练迁移到闭环？** 训练 last100 与闭环诊断对照（集中度是否迁移）： - DQN：训练 last100 Top1=25.87%, N_eff=4.93, used=5/5 → Dev C1 Top1=36.13%, N_eff=4.55, used=5/5 → Val Top1=44.88%, N_eff=4.18, used=5/5。 - DDPG：训练 last100 Top1=32.66%, N_eff=3.92, used=5/5 → Dev C1 Top1=54.60%, N_eff=3.18, used=4/5 → Val Top1=59.32%, N_eff=3.03, used=4/5。 - TD3：训练 last100 Top1=24.42%, N_eff=4.93, used=5/5 → Dev C1 Top1=25.31%, N_eff=4.94, used=5/5 → Val Top1=23.15%, N_eff=4.96, used=5/5。 - SAC：训练 last100 Top1=100.00%, N_eff=1.00, used=1/5 → Dev C1 Top1=100.00%, N_eff=1.00, used=1/5 → Val Top1=100.00%, N_eff=1.00, used=1/5。 - PPO：训练 last100 Top1=35.09%, N_eff=4.05, used=5/5 → Dev C1 Top1=45.87%, N_eff=2.98, used=5/5 → Val Top1=40.10%, N_eff=2.96, used=5/5。 总体：各算法训练末期的集中/分散程度在 Dev/Val 中并非完全等同；SAC 的单一专家 collapse 若在 Val 仍呈现高 Top1/低 N_eff 则明确迁移，其余算法需按上表对照（不同任务分布/确定性决策会改变分布）。不将“更均匀”直接判为更好。

6. **SAC 是否 collapse？** 训练最后100 Episode：SAC Top1 expert share=100.00%, H=-0.0000, H_norm=-0.0000, N_eff=1.000, used=1/5；Dev C1 Top1=100.00%, N_eff=1.00；Val Top1=100.00%, N_eff=1.00, used=1/5。 SAC Val Reward=0.6315、SR=41.79%、成功单步时延=135.16 ms，对比其余算法；若 Top1=100% 持续到 Val 且性能落后，说明 SAC 在专家级离散动作空间中发生明显 collapse；若中间有变化，以数据为准。专家集中度是否 collapse 与性能退化应如实视为本实验负结果之一。

7. **DQN 的 SR/时延如何？** DQN Val：Reward=0.7002，SR=51.08%，成功单步时延=108.72 ms，成功累计时延=5374.3 ms，LCSR@120=36.91%；训练 last500 SR=54.20%、Reward=0.7037。 对比 K11-A Val DQN：Reward=0.6902、SR=51.64%、单步时延=113.92 ms；对比 K12-A Val DQN：Reward=0.6821、SR=52.80%、单步时延=117.71 ms。 结论：需同时看 SR 与单步/累计时延，不能只看 Reward 上升或下降；若 DQN 的 SR 下降而时延/Reward 改善，应作为成功率-时延权衡如实呈现。

8. **最佳算法是哪个？** 按 Val-Seen 平均 K10-A Reward 最高：**TD3**（0.7159）；按 SR 最高：**DDPG**（54.08%）；按成功单步时延最低：**TD3**（96.87 ms）。 若三者不一致，则不存在单一全面最优算法；综合推荐需按目标（Reward/SR/时延/LCSR）说明，而非只选一个数字。

9. **相对 K11-A/K12-A 的 Val 表现如何？** Val-Seen 同任务配对 Bootstrap（K12-B - 基线，2000 次；同一 2498 任务）： - DQN vs K11-A：ΔReward=0.01002 (95%CI [0.007190985753107023, 0.012809521324233172])，ΔSR=-0.56% (CI [-0.02321857485988793, 0.011609287429943884])，Δ共同成功单步时延=-4.44 ms (CI [-5.800787537367659, -2.938019187211682])。 - DQN vs K12-A：ΔReward=0.01806 (95%CI [0.015249828355537117, 0.02092207489833449])，ΔSR=-1.72% (CI [-0.03602882305844668, 0.0])，Δ共同成功单步时延=-9.07 ms (CI [-10.562894269203246, -7.470954905210637])。 - DDPG vs K11-A：ΔReward=0.00513 (95%CI [0.0025020858518465887, 0.007814042506057106])，ΔSR=2.68% (CI [0.011208967173738982, 0.04244395516413126])，Δ共同成功单步时延=-3.62 ms (CI [-4.996756062389241, -2.3200004942262304])。 - DDPG vs K12-A：ΔReward=0.04736 (95%CI [0.04389991203065095, 0.05068735894838311])，ΔSR=12.97% (CI [0.11247998398718971, 0.14692754203362687])，Δ共同成功单步时延=-20.89 ms (CI [-23.3617481251653, -18.339943580280814])。 - TD3 vs K11-A：ΔReward=0.04105 (95%CI [0.038601133201320664, 0.043537110719993076])，ΔSR=0.72% (CI [-0.00881705364291437, 0.023218574859887875])，Δ共同成功单步时延=-18.45 ms (CI [-20.14533191675915, -16.767089915557147])。 - TD3 vs K12-A：ΔReward=0.01950 (95%CI [0.017393059446161967, 0.021675731036033794])，ΔSR=0.04% (CI [-0.013620896717373895, 0.014011208967173727])，Δ共同成功单步时延=-9.84 ms (CI [-11.12988565445255, -8.562113357578216])。 - SAC vs K11-A：ΔReward=-0.08181 (95%CI [-0.08562835362065707, -0.07811331047019217])，ΔSR=-1.04% (CI [-0.028032425940752632, 0.00801641313050435])，Δ共同成功单步时延=34.11 ms (CI [31.658336619099032, 36.75721225364319])。 - SAC vs K12-A：ΔReward=0.02329 (95%CI [0.021545838592474387, 0.025058854909395852])，ΔSR=0.00% (CI [0.0, 0.0])，Δ共同成功单步时延=-9.78 ms (CI [-11.09407577757411, -8.56669984850562])。 - PPO vs K11-A：ΔReward=0.01791 (95%CI [0.015240280368027201, 0.0205950188922894])，ΔSR=-6.57% (CI [-0.08086469175340277, -0.05123098478783026])，Δ共同成功单步时延=-8.41 ms (CI [-9.879259825498155, -6.934065419348321])。 - PPO vs K12-A：ΔReward=0.00568 (95%CI [0.0029854985844720654, 0.008610995079219792])，ΔSR=0.04% (CI [-0.01841473178542835, 0.018815052041633307])，Δ共同成功单步时延=-0.63 ms (CI [-2.387021606810492, 1.0580852762781103])。 组均值（等权五算法）：k12b_dev300_c1: Reward=0.6998, SR=47.73%；k12b_val_seen: Reward=0.6907, SR=46.61%；k11a_val_seen: Reward=0.6923, SR=47.57%；k12a_val_seen: Reward=0.6680, SR=44.35%；k10a_val_seen: Reward=0.6841, SR=46.26% 诚实结论：K12-B 相对 K11-A/K12-A 并非全面提升；以配对差与 CI 为准，存在退化/持平/局部提升均如实列出（特别是 SAC collapse 与某些算法 SR 下降）。

10. **相对 Min-Latency / Max-Quality-SR / Weighted05 / RAGA 如何？** Val-Seen 固定启发式/权重（历史只读）指标对照：Min-Latency、Max-Quality-SR、Weighted05、RAGA（以及 K11-D 权重参考）：  | 策略 | Avg Reward | SR | 成功单步时延(ms) | 成功累计时延(ms) | LCSR@120 | |---|---|---|---|---|---| | min_latency | 0.7450 | 48.24% | 91.0 | 4266 | 43.71% | | max_quality_sr | 0.5672 | 58.33% | 172.0 | 8887 | 7.21% | | weighted05_sr | 0.7111 | 55.76% | 107.9 | 5455 | 41.55% | | raga | 0.7449 | 49.04% | 91.1 | 4257 | 44.44% | | K12-B 最优 Reward (TD3) | 0.7159 | 38.67% | 96.9 | 3538 | 33.31% | | K12-B DQN | 0.7002 | 51.08% | 108.7 | 5374 | 36.91% | | K12-B DDPG | 0.7055 | 54.08% | 107.9 | 5517 | 39.87% | | K12-B SAC | 0.6315 | 41.79% | 135.2 | 5685 | 17.49% | | K12-B PPO | 0.7006 | 47.44% | 109.3 | 5105 | 32.79% |  数据事实：历史启发式中 Val Reward 最高者为 min_latency（0.7450）；K12-B 最优算法为 TD3（0.7159）。若 K12-B 未超过 Weighted05/RAGA/Min-Latency/Max-Quality-SR，应明确说明 DRL 专家级动作空间在当前设置下未击败强启发式；Pareto 前沿（K11-D alpha=0.0, Heuristic min_latency, Heuristic raga, K11-D alpha=0.1, Heuristic weighted01_sr, K11-D alpha=0.2, K11-D alpha=0.3, Heuristic weighted03_sr, K11-D alpha=0.4, K11-D alpha=0.5, Heuristic weighted05_sr, K11-D alpha=0.6）显示各策略在 SR-时延权衡中的位置，不把非前沿策略称为最优。

11. **是否出现 Reward 上升但 SR 下降？** 存在“Reward 上升但 SR 下降”的算法-基线组合：DQN vs K11-A: ΔReward=+0.0100, ΔSR=-0.56%；DQN vs K12-A: ΔReward=+0.0181, ΔSR=-1.72%；SAC vs K12-A: ΔReward=+0.0233, ΔSR=-0.00%；PPO vs K11-A: ΔReward=+0.0179, ΔSR=-6.57%。 K12-B 内部也存在权衡：TD3 Val Reward=0.7159 但 SR=38.67%、单步时延=96.87 ms；DQN SR=51.08%、单步时延=108.72 ms、Reward=0.7002。 结论：本实验 Reward 与 SR 并不总是同向；必须把 SR/时延/LCSR 与 Reward 并列解读，不能以 Reward 单项掩盖 SR 退化。

12. **专家级动作空间是否值得下一阶段继续研究？** K12-B 五算法 Val 平均 Reward 等权均值=0.6907（K11-A=0.6923，K12-A=0.6680）；机制正确性（同专家最低选择率100%、mismatch/infeasible=0、regret=0）完全达成。 是否值得下一阶段继续研究：应基于以下三点综合判断——(1) 若 K12-B 在 Reward/SR/时延上没有稳定优于 K12-A/K11-A 或强启发式，则当前“专家级动作 + 专家内固定 min-latency”并未带来一致增益，不能仅凭动作空间更小或机制正确就宣称有效；(2) SAC collapse、SR-时延权衡与部分算法退化是明确风险；(3) 若未来继续，应先在新的明确授权阶段验证‘专家内选择是否应仅取 min-latency 还是需要质量-时延权衡’以及‘专家空间是否抑制 collapse’，本次 K12-B 不追加任何未授权实验。 诚实结论：K12-B 完成了机制验证与完整对比；是否值得继续取决于后续是否明确要求研究专家内执行/质量权衡，而非把本次结果包装为无条件成功。

## 诚实性与限制
- 本实验仅 K12-B；未重训专家/预测器，未修改奖励，未做 Val-Unseen/Test-Unseen 或额外 ep5000 独立测试，未新增固定策略或权重消融。
- 100% min-latency 选择率是确定性执行机制的机制正确性，不是 DRL 学习增益；动作空间更小不自动等于更好策略。
- 所有历史数据只读复用；若历史 CSV/日志不可用则对应项标 N/A，未虚构。
- 大文件（checkpoint、history.jsonl、训练日志、Val/Dev journal）保留服务器，路径/SHA 见 `manifests/K12B_CHECKPOINT_MANIFEST.json` 与 `K12B_COMPLETION_MANIFEST.json`。

## 报告与数据索引
- 预训练/动作映射/奖励审计：`K12B_PRETRAIN_CODE_AUDIT.md`、`K12B_ACTION_MAPPING_AUDIT.md`、`K12B_REWARD_IDENTITY_AUDIT.md`
- 训练：`K12B_FIVE_DRL_TRAINING_REPORT.md` 及五份分算法报告；C1：`K12B_DEV300_C1_SELECTION.md`；Val：`K12B_VAL_SEEN_CLOSED_LOOP_REPORT.md`
- 诊断：`K12B_EXPERT_ACTION_DIAGNOSTICS.md`、`K12B_MEC_SELECTION_DIAGNOSTICS.md`；数据：`K12B_ALL_METRICS.csv/.json`、`K12B_C1_CHECKPOINT_SELECTION.csv`、`K12B_LCSR_CURVES.csv`、`K12B_EXPERT_ACTION_DIAGNOSTICS.csv`、`K12B_MEC_SELECTION_DIAGNOSTICS.csv`、`K12B_SAME_EXPERT_REGRET.csv`
- 图（PNG 300dpi + PDF + source CSV）：`plots/fig1_k12b_training_m100_curves.*`、`plots/fig1b_k12b_training_reward_zoom.*`、`plots/fig2_k12b_val_seen_four_metrics.*`、`plots/fig3_k12b_expert_action_heatmap.*`、`plots/fig4_k12b_mec_node_selection_heatmap.*`、`plots/fig5_k12b_action_concentration_and_selection_diagnostics.*`、`plots/fig6_k12b_historical_k11a_k12a_val_seen_comparison.*`

## GitHub 发布与最终核验
- 结果提交：`227e269eb492bf694e2e97e13d37e301971ee67c`；分支 `exp/citynav-mec-fixed50m-topdown`；远端树/文件 SHA 核验通过（verified_files=281，missing=0，mismatch=0，manifest_api_hash_match=True）。
- 链接：repo: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl; branch: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/exp/citynav-mec-fixed50m-topdown; final_report: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/227e269eb492bf694e2e97e13d37e301971ee67c/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_expert_level_action/k12b/K12B_FINAL_COMPARATIVE_REPORT.md; manifest: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/227e269eb492bf694e2e97e13d37e301971ee67c/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_expert_level_action/k12b/K12B_COMPLETION_MANIFEST.json; all_metrics_csv: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/227e269eb492bf694e2e97e13d37e301971ee67c/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_expert_level_action/k12b/K12B_ALL_METRICS.csv; all_metrics_json: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/227e269eb492bf694e2e97e13d37e301971ee67c/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_expert_level_action/k12b/K12B_ALL_METRICS.json; training_stats_csv: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/227e269eb492bf694e2e97e13d37e301971ee67c/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_expert_level_action/k12b/K12B_TRAINING_STATS.csv; c1_csv: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/227e269eb492bf694e2e97e13d37e301971ee67c/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_expert_level_action/k12b/K12B_C1_CHECKPOINT_SELECTION.csv; lcsr_csv: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/227e269eb492bf694e2e97e13d37e301971ee67c/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_expert_level_action/k12b/K12B_LCSR_CURVES.csv; expert_diag_csv: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/227e269eb492bf694e2e97e13d37e301971ee67c/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_expert_level_action/k12b/K12B_EXPERT_ACTION_DIAGNOSTICS.csv; mec_diag_csv: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/227e269eb492bf694e2e97e13d37e301971ee67c/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_expert_level_action/k12b/K12B_MEC_SELECTION_DIAGNOSTICS.csv; plots_dir: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/227e269eb492bf694e2e97e13d37e301971ee67c/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_expert_level_action/k12b/plots; dev300_c1_report: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/227e269eb492bf694e2e97e13d37e301971ee67c/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_expert_level_action/k12b/K12B_DEV300_C1_SELECTION.md; val_seen_report: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/227e269eb492bf694e2e97e13d37e301971ee67c/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_expert_level_action/k12b/K12B_VAL_SEEN_CLOSED_LOOP_REPORT.md
