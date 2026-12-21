# EXT7000 最终报告：K10-A / K11-A 5000→7000 Episode 延长训练

生成时间：2026-12-21 13:40:11（Asia/Shanghai）

## 一、结论摘要（先结论）

- **任务完成**：10/10 个续训任务全部从原始真实 Episode 5000 断点续训至 Episode 7000，共新增 20,000 Episode；总墙钟时间（服务器持久化调度启动至最后一任务完成）约 **03:00:13**（记录完成时间 2026-12-21 13:33:59）。原 Episode 5000 checkpoint/history 保持未改写。
- **严格范围**：仅做训练续训与训练期统计分析；未执行 Dev-300、C1、Val-Seen/Unseen、Test-Unseen、固定策略、SEML，也未新增奖励/状态/动作/网络修改或其它实验组。奖励沿用 K10-A 原始公式，配置审计只允许目标 episodes 5000→7000 差异。
- **5000 vs 7000（等窗 4001–5000 vs 6001–7000）**：改善任务：K11-A-7000_ddpg、K11-A-7000_ppo；混合权衡：K10-A-7000_ppo；退化：无；平台：K10-A-7000_dqn、K11-A-7000_dqn、K10-A-7000_ddpg、K10-A-7000_sac、K11-A-7000_sac、K10-A-7000_td3、K11-A-7000_td3。（阈值与逐项数值见 `EXT7000_CONVERGENCE_ANALYSIS.md`；单 seed，属于训练期描述性分类。）
- **动作集中度**：全部任务 6001–7000 均未触发严重塌缩阈值；过度集中标记任务：K10-A-7000_ppo、K11-A-7000_ppo、K10-A-7000_td3、K11-A-7000_td3。需要区分“局部集中/高Top4占比”与“完全塌缩”，详情见第七节动作诊断。
- **K10-A vs K11-A**：6001–7000 组内五算法均值 Reward K11-A−K10-A=+0.0020，SR差=+0.60pp，成功单步时延差=-0.10ms；逐算法配对见 `EXT7000_K10A_VS_K11A_REPORT.md`。
- **DQN/DDPG/PPO 中作为下一阶段单一改进基础的建议**：按预定义的 multi-metric 排名（reward/SR/时延及其续训变化、两组联合比较，详见第六节第11问）**首选 DDPG**；仍需结合逐实验组数值和单 seed 不确定性理解。
- **是否需要 8000/10000 Episode**：本实验仅做分析未启动；基于 6001–7000 斜率、晚期窗口变化及 7000 时是否仍有趋势，结论见第六节第12问（按任务给出继续/谨慎/不建议的判断，并强调仅训练期证据）。

## 二、实验执行、合规与资产保护

- 断点恢复审计：10/10 原始 Episode 5000 断点为完整可恢复状态（内部 episode=5000，policy/optimizer/replay/PPO buffer/RNG/state/hist_sr 等完整；见 `EXT7000_RESUME_AUDIT.md`、`diagnostics/ext7000_resume_verify.json`）；独立 1-episode smoke 10/10 PASS（`diagnostics/ext7000_smoke_test.json`）。
- 配置身份审计：实际续训 effective_config 与原始配置仅目标 episodes 5000→7000 差异（见 `EXT7000_CONFIG_IDENTITY_AUDIT.md` 与 `diagnostics/ext7000_config_identity.json`）；奖励公式、权重、零服务处理、状态维度159、动作空间10、任务序列/顺序/seed、网络/优化器/探索计划沿用原配置。
- GPU 资源与用户要求：按用户指示保留 GPU0 空闲以便保存断点、续训；本实验只使用 GPU1/GPU2，每卡最多2个本实验进程（最大4并行）；其他用户进程未被终止或占用；PPO 在 Episode 5600 完整断点因用户要求留卡而暂停并随后从自身 `last.pt` 恢复，恢复次数记录为 1（非崩溃/非状态丢失）。
- 训练断点：每个任务保存至少 Episode 5500/6000/6500/7000 里程碑及最后/上一完整恢复点（`last.pt`/`prev.pt`，原子写入）；所有 checkpoint 路径/SHA256 见 `manifests/EXT7000_*_ARTIFACT_MANIFEST.json` 及 `EXT7000_COMPLETION_MANIFEST.json`。
- 日志完整性：每个任务合并记录 `history_1_7000.jsonl` 恰好 7000 行（Episode 1..7000 连续），前 5000 行与原始 Episode 5000 history 逐字节一致；`history_5001_7000.jsonl` 恰为新增 2000 行；未混入 smoke/恢复记录。

## 三、10个任务完成情况与时间

| 任务 | total rows | first ep | last ep | complete 1..7000 | launched | completed_at | recovered_count |
|---|---|---|---|---|---|---|---|
| K10-A-7000_dqn | 7000 | 1 | 7000 | True | True | 2026-12-21 11:50:02 | 0 |
| K11-A-7000_dqn | 7000 | 1 | 7000 | True | True | 2026-12-21 11:49:43 | 0 |
| K10-A-7000_ddpg | 7000 | 1 | 7000 | True | True | 2026-12-21 11:53:31 | 0 |
| K11-A-7000_ddpg | 7000 | 1 | 7000 | True | True | 2026-12-21 11:50:55 | 0 |
| K10-A-7000_ppo | 7000 | 1 | 7000 | True | True | 2026-12-21 12:44:01 | 1 |
| K11-A-7000_ppo | 7000 | 1 | 7000 | True | True | 2026-12-21 12:45:12 | 1 |
| K10-A-7000_sac | 7000 | 1 | 7000 | True | True | 2026-12-21 12:51:44 | 0 |
| K11-A-7000_sac | 7000 | 1 | 7000 | True | True | 2026-12-21 12:53:30 | 0 |
| K10-A-7000_td3 | 7000 | 1 | 7000 | True | True | 2026-12-21 13:32:30 | 0 |
| K11-A-7000_td3 | 7000 | 1 | 7000 | True | True | 2026-12-21 13:33:59 | 0 |

- 调度启动时间：2026-12-21 10:33:46；最后完成时间：2026-12-21 13:33:59；总墙钟时长：**03:00:13**；新增总 Episode：20,000。

## 四、5000 vs 7000 训练效果对比（关键指标）

| 任务 | Reward pre | Reward post | ΔReward | SR pre | SR post | ΔSR | 单步时延 pre | 单步时延 post | Δ时延(ms) | 累计时延 pre | 累计时延 post | M100RewardStd pre | M100RewardStd post | 分类 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K10-A-7000_dqn | 0.6796 | 0.6805 | +0.0010 | 53.70% | 55.20% | +1.50pp | 119.83 | 120.36 | +0.53 | 5427.33 | 5750.34 | 0.0094 | 0.0078 | plateau |
| K11-A-7000_dqn | 0.6732 | 0.6729 | -0.0003 | 50.90% | 51.10% | +0.20pp | 120.64 | 120.06 | -0.58 | 5705.18 | 5617.84 | 0.0121 | 0.0097 | plateau |
| K10-A-7000_ddpg | 0.6831 | 0.6909 | +0.0079 | 50.40% | 52.30% | +1.90pp | 117.22 | 115.44 | -1.78 | 5483.38 | 5486.85 | 0.0110 | 0.0087 | plateau |
| K11-A-7000_ddpg | 0.6820 | 0.6824 | +0.0004 | 48.20% | 50.80% | +2.60pp | 117.70 | 118.93 | +1.23 | 5230.21 | 5165.34 | 0.0137 | 0.0099 | improved |
| K10-A-7000_ppo | 0.6367 | 0.6505 | +0.0138 | 52.30% | 49.40% | -2.90pp | 135.77 | 129.52 | -6.25 | 6261.41 | 5908.76 | 0.0118 | 0.0104 | tradeoff_mixed |
| K11-A-7000_ppo | 0.6631 | 0.6759 | +0.0128 | 52.70% | 55.20% | +2.50pp | 127.23 | 122.89 | -4.34 | 5860.34 | 5731.21 | 0.0113 | 0.0062 | improved |
| K10-A-7000_sac | 0.6940 | 0.6950 | +0.0010 | 39.00% | 39.80% | +0.80pp | 105.74 | 104.77 | -0.97 | 3951.85 | 3906.18 | 0.0071 | 0.0075 | plateau |
| K11-A-7000_sac | 0.6995 | 0.6973 | -0.0023 | 41.60% | 41.30% | -0.30pp | 106.58 | 107.37 | +0.80 | 4008.57 | 3999.44 | 0.0059 | 0.0060 | plateau |
| K10-A-7000_td3 | 0.6699 | 0.6694 | -0.0005 | 37.70% | 35.80% | -1.90pp | 118.83 | 117.68 | -1.15 | 3771.10 | 3621.84 | 0.0089 | 0.0076 | plateau |
| K11-A-7000_td3 | 0.6693 | 0.6679 | -0.0014 | 37.90% | 37.10% | -0.80pp | 117.91 | 118.01 | +0.10 | 3761.47 | 3765.86 | 0.0078 | 0.0090 | plateau |

注：pre=4001–5000，post=6001–7000；累计时延为成功任务 `cumulative_e2e_ms` 均值（ms）；单步时延为成功任务 `L_i_ms` 均值（ms）；M100 标准差为重叠滑窗描述性离散度。完整8个固定窗口与所有指标见 `EXT7000_TRAINING_STATS.csv` / `EXT7000_WINDOW_COMPARISON.csv`。

## 五、动作分布与集中度（训练行为策略）

完整逐窗口 10 MEC 节点/5 专家计数与占比、Top1/Top4、使用节点/专家数、归一化熵、N_eff、HHI、缺失标注与可行条件率不可用说明见 `EXT7000_ACTION_CONCENTRATION.csv`；图6/7及源CSV见 `plots/`。

- 重要声明：动作分布来自训练行为策略（含探索），**不等同于确定性闭环策略**；可行条件下的条件选择率因历史未记录每步可行掩码而不可用，未补造。

## 六、十三个问题逐项回答

1. **哪些算法在 5000 Episode 时尚未完全收敛？**
   按 4001–5000 窗口内斜率阈值（|reward斜率|≥0.015/1000ep 或 |SR斜率|≥2pp/1000ep 或 |成功时延斜率|≥3ms/1000ep）判断：K10-A-7000_dqn、K11-A-7000_dqn、K10-A-7000_ddpg、K11-A-7000_ddpg、K10-A-7000_ppo、K11-A-7000_ppo、K10-A-7000_sac、K11-A-7000_sac、K10-A-7000_td3、K11-A-7000_td3。各任务具体斜率与依据见 `EXT7000_CONVERGENCE_ANALYSIS.md` 第四节；未触发阈值者在观测精度下可视为基本平台，但单 seed 下不代表严格数学收敛。

2. **续训到 7000 后哪些算法有改善？**
   按 4001–5000 与 6001–7000 等窗比较（改善判据：ΔReward≥+0.010 或 ΔSR≥+2.0pp 或 Δ时延≤−3.0ms；同时出现退化指标记为混合权衡）：明显改善：K11-A-7000_ddpg（ΔReward +0.0004, ΔSR +2.60pp, Δ时延 +1.23ms）；K11-A-7000_ppo（ΔReward +0.0128, ΔSR +2.50pp, Δ时延 -4.34ms）；混合权衡：K10-A-7000_ppo（ΔReward +0.0138, ΔSR -2.90pp, Δ时延 -6.25ms）。原始数值见第四节及 `EXT7000_CONVERGENCE_ANALYSIS.md` 第二、五节；不要只看单一指标下结论。

3. **哪些算法在 7000 附近进入平台？**
   等窗分类为平台（reward/SR/时延均未达改善/退化阈值）：K10-A-7000_dqn、K11-A-7000_dqn、K10-A-7000_ddpg、K10-A-7000_sac、K11-A-7000_sac、K10-A-7000_td3、K11-A-7000_td3；此外若最后1000 Episode 各趋势斜率均低于阈值也支持接近平台，详见 `EXT7000_CONVERGENCE_ANALYSIS.md` 第五节。

4. **是否存在明显退化？**
   按等窗退化阈值（Reward Δ≤−0.010 或 SR Δ≤−2.0pp 或成功时延 Δ≥+5ms）：无；混合权衡：K10-A-7000_ppo（ΔReward +0.0138, ΔSR -2.90pp, Δ时延 -6.25ms）。若为混合权衡，说明某一指标变差但另一指标改善，需按任务/目标权重解读；完整数值见 `EXT7000_WINDOW_COMPARISON.csv`。

5. **哪些算法 SR 上升且成功单步时延下降？**
   K11-A-7000_dqn（ΔReward -0.0003, ΔSR +0.20pp, Δ时延 -0.58ms）；K10-A-7000_ddpg（ΔReward +0.0079, ΔSR +1.90pp, Δ时延 -1.78ms）；K11-A-7000_ppo（ΔReward +0.0128, ΔSR +2.50pp, Δ时延 -4.34ms）；K10-A-7000_sac（ΔReward +0.0010, ΔSR +0.80pp, Δ时延 -0.97ms）（判据：ΔSR>0 且 Δ成功单步时延<0，均相对 4001–5000）。逐项 Δ 见 `EXT7000_CONVERGENCE_ANALYSIS.md` 第六节。

6. **是否存在 Reward 上升但 SR 下降？**
   K10-A-7000_ppo（ΔReward +0.0138, ΔSR -2.90pp, Δ时延 -6.25ms）（相对 4001–5000；幅度见 `EXT7000_TRAINING_STATS.csv` 与 `EXT7000_WINDOW_COMPARISON.csv`）。在 K10-A 奖励中单步时延项可能使 reward 与 SR 短期背离，因此必须同时报告双目标而非只报 reward。

7. **是否存在动作塌缩或过度集中？**
   严重塌缩风险（使用节点≤2 或 Top1 MEC≥70% 或 Top4 MEC≥98% 或归一化熵<0.35）：无；过度集中标记：K10-A-7000_ppo、K11-A-7000_ppo、K10-A-7000_td3、K11-A-7000_td3。
   逐任务数值：K10-A-7000_dqn Top4=52.18%, entropy_norm=0.982, used_nodes=10/10；K11-A-7000_dqn Top4=54.43%, entropy_norm=0.974, used_nodes=10/10；K10-A-7000_ddpg Top4=60.09%, entropy_norm=0.925, used_nodes=10/10；K11-A-7000_ddpg Top4=68.12%, entropy_norm=0.883, used_nodes=10/10；K10-A-7000_ppo Top4=92.07%, entropy_norm=0.653, used_nodes=10/10；K11-A-7000_ppo Top4=92.80%, entropy_norm=0.699, used_nodes=10/10；K10-A-7000_sac Top4=67.58%, entropy_norm=0.867, used_nodes=8/10；K11-A-7000_sac Top4=65.90%, entropy_norm=0.876, used_nodes=8/10；K10-A-7000_td3 Top4=91.94%, entropy_norm=0.702, used_nodes=10/10；K11-A-7000_td3 Top4=96.88%, entropy_norm=0.650, used_nodes=10/10。全部任务仍使用多个MEC节点；若某算法进入过度集中区间，应视为风险信号并检查（如 PPO/SAC 的 Top4 占比与熵趋势），但未达到完全塌缩判据时不作“塌缩”夸述。详见 `EXT7000_ACTION_CONCENTRATION.csv` 与 `EXT7000_CONVERGENCE_ANALYSIS.md` 第七节。

8. **K10-A 与 K11-A 哪个更稳定？**
   6001–7000 的 M100 波动均值：K10-A Reward std=0.0084、SR M100 std=4.50pp、时延 M100 std=4.41ms；K11-A Reward std=0.0081、SR M100 std=4.35pp、时延 M100 std=4.61ms。两组波动并非在全部指标上一致占优，需结合逐算法表判断；详见 `EXT7000_K10A_VS_K11A_REPORT.md` 第四节（单 seed，训练期描述）。

9. **五种算法的训练期区分度是否合理？**
   6001–7000 跨五算法指标范围及较优/较弱算法见 `EXT7000_CONVERGENCE_ANALYSIS.md` 第八节与 `diagnostics/ext7000_analysis.json`。例如 6001–7000 平均实际 reward 范围：K10-A 0.6505–0.6950，K11-A 0.6679–0.6973；SR与时延及动作分布也有差异，因此训练期并非五算法不可区分；但是否“合理”只能定位为训练期可区分，闭环算法优劣未验证。

10. **K11-A 的 SR 状态特征是否带来实际收益？**
    6001–7000 配对差值（K11-A−K10-A）：Reward 较高 2/5、SR 较高 3/5、成功单步时延较低 2/5；组均值差 Reward +0.0020，SR +0.60pp，时延 -0.10ms。支持在部分算法/指标上有训练期收益，但并非所有算法和指标一致；单 seed 且无闭环验证，不能宣称闭环收益或统计显著。

11. **若下一阶段只选一个 DRL 算法作为进一步改进基础，在 DQN、DDPG、PPO 中如何选择？**
    候选算法在 K10-A/K11-A 两组及联合指标如下（单个算法不做五算法平均；这里的 mean 仅是该候选在两状态组间的比较摘要，且排序使用 reward/SR/时延/续训变化的排名和，不掩盖逐项差异）：


| 算法 | K10-A post Reward | K10-A SR | K10-A 时延ms | K11-A post Reward | K11-A SR | K11-A 时延ms | 两组均值Reward | 两组均值SR | 两组均值时延ms | 均值ΔReward | 均值ΔSR | 均值Δ时延ms | 排名和(越小越优) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DQN | 0.6805 | 55.20% | 120.36 | 0.6729 | 51.10% | 120.06 | 0.6767 | 53.15% | 120.21 | 0.0003 | +0.85pp | -0.03 | 6.0 |
| DDPG | 0.6909 | 52.30% | 115.44 | 0.6824 | 50.80% | 118.93 | 0.6867 | 51.55% | 117.18 | 0.0042 | +2.25pp | -0.28 | 4.0 |
| PPO | 0.6505 | 49.40% | 129.52 | 0.6759 | 55.20% | 122.89 | 0.6632 | 52.30% | 126.20 | 0.0133 | -0.20pp | -5.29 | 5.0 |

    **建议首选：DDPG**（排名和 4.0，排序 DDPG, PPO, DQN）。理由与数值见上表；若研究目标更强调 SR/时延或某一状态组，需按目标重新权衡，且单 seed 结果需复现验证。

12. **是否需要继续训练到 8000 或 10000 Episode？**
    本实验仅做分析，**未启动**任何 8000/10000 训练。按 6001–7000 斜率与晚期变化：

    - K10-A-7000_dqn：plateau；reward -0.0146/1000ep；latency +7.34ms/1000ep → 不建议盲目延长到8000/10000；先诊断退化/趋势方向及学习率、探索下限与震荡来源。
    - K11-A-7000_dqn：plateau；reward -0.0202/1000ep；SR -3.64pp/1000ep；latency +8.57ms/1000ep → 不建议盲目延长到8000/10000；先诊断退化/趋势方向及学习率、探索下限与震荡来源。
    - K10-A-7000_ddpg：plateau；reward -0.0214/1000ep；SR -6.55pp/1000ep；latency +11.69ms/1000ep → 不建议盲目延长到8000/10000；先诊断退化/趋势方向及学习率、探索下限与震荡来源。
    - K11-A-7000_ddpg：improved；reward -0.0147/1000ep；SR +5.15pp/1000ep；latency +11.85ms/1000ep → 优先视为平台/已接近当前设置上限，直接大幅延长训练预期收益有限。
    - K10-A-7000_ppo：tradeoff_mixed；SR -3.83pp/1000ep；latency +4.23ms/1000ep → 不建议盲目延长到8000/10000；先诊断退化/趋势方向及学习率、探索下限与震荡来源。
    - K11-A-7000_ppo：improved；reward -0.0104/1000ep；SR +2.59pp/1000ep；latency +8.69ms/1000ep → 优先视为平台/已接近当前设置上限，直接大幅延长训练预期收益有限。
    - K10-A-7000_sac：plateau；reward -0.0103/1000ep；SR -8.24pp/1000ep → 不建议盲目延长到8000/10000；先诊断退化/趋势方向及学习率、探索下限与震荡来源。
    - K11-A-7000_sac：plateau；reward -0.0114/1000ep；SR +1.74pp/1000ep；latency +11.06ms/1000ep → 优先视为平台/已接近当前设置上限，直接大幅延长训练预期收益有限。
    - K10-A-7000_td3：plateau；latency +5.47ms/1000ep → 不建议盲目延长到8000/10000；先诊断退化/趋势方向及学习率、探索下限与震荡来源。
    - K11-A-7000_td3：plateau；SR +1.08pp/1000ep；latency +2.42ms/1000ep → 优先视为平台/已接近当前设置上限，直接大幅延长训练预期收益有限。
    综合：若受限于算力且目标为验证当前 schedule=4000（学习率/探索已到下限）下的收敛性，优先对上述“仍有趋势/改善”的任务做小规模增量验证而非直接全体拉到10000；是否值得延长应结合多 seed 复核。

13. **后续如需闭环验证，应优先使用哪些新检查点？**
    以下排序仅基于训练期 M100（milestone 处 reward/SR/时延）与动作集中度，用于安排后续闭环评估优先级；**不代表已验证闭环表现**。优先候选（新检查点 5500/6000/6500/7000，按训练期 M100 Reward 降序、SR/时延排序，取前 8 条；完整候选见 `diagnostics/ext7000_findings.json` 与 `EXT7000_COMPLETION_MANIFEST.json`）：

| 任务 | 检查点Episode | M100 Reward | M100 SR | M100 成功时延ms | 动作熵(6001–7000) | 集中度 | checkpoint路径(server) |
|---|---|---|---|---|---|---|---|
| K11-A-7000_sac | 5500 | 0.7065 | 43.00% | 103.18 | 0.876 | diversified | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/sac/stage_5500.pt |
| K10-A-7000_sac | 6500 | 0.7047 | 48.00% | 105.98 | 0.867 | diversified | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K10-A-7000/sac/stage_6500.pt |
| K11-A-7000_sac | 6500 | 0.7007 | 45.00% | 109.04 | 0.876 | diversified | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/sac/stage_6500.pt |
| K10-A-7000_ddpg | 6000 | 0.6998 | 54.00% | 114.62 | 0.925 | diversified | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K10-A-7000/ddpg/stage_6000.pt |
| K11-A-7000_sac | 6000 | 0.6946 | 46.00% | 113.83 | 0.876 | diversified | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/sac/stage_6000.pt |
| K10-A-7000_sac | 5500 | 0.6945 | 41.00% | 106.53 | 0.867 | diversified | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K10-A-7000/sac/stage_5500.pt |
| K10-A-7000_sac | 6000 | 0.6943 | 44.00% | 108.93 | 0.867 | diversified | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K10-A-7000/sac/stage_6000.pt |
| K10-A-7000_dqn | 6500 | 0.6941 | 64.00% | 118.42 | 0.982 | diversified | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K10-A-7000/dqn/stage_6500.pt |

    建议：优先从表现较优且动作分布未过度集中的算法/里程碑中挑选，并保留原始 Ep5000 与各算法最终 Ep7000 作为对照；具体闭环评估需另立范围与资源计划。

## 七、交付物清单与统计口径

- 必需文件：`EXT7000_RESUME_AUDIT.md`、`EXT7000_CONFIG_IDENTITY_AUDIT.md`、`EXT7000_TRAINING_STATS.csv`、`EXT7000_WINDOW_COMPARISON.csv`、`EXT7000_ACTION_CONCENTRATION.csv`、`EXT7000_CONVERGENCE_ANALYSIS.md`、`EXT7000_K10A_VS_K11A_REPORT.md`、`EXT7000_FINAL_REPORT.md`、`EXT7000_COMPLETION_MANIFEST.json`。
- 图：`plots/fig1_ext7000_m100_grid.{png,pdf}`、`fig2_ext7000_reward_m100_k10a_vs_k11a`、`fig3_ext7000_m100_zoom_3500_7000`、`fig4_ext7000_algo_vs_group_grid`、`fig5_ext7000_window_comparison_bars`、`fig6_ext7000_expert_action_heatmaps`、`fig7_ext7000_mec_node_action_heatmaps`；每图均有 PNG 300dpi、矢量 PDF 与 `plots/data/*_source.csv`。
- 完整定义：见 `EXT7000_CONVERGENCE_ANALYSIS.md` 与 `scripts/ext7000_analysis.py` 头部；固定窗口为 1–500、3501–4000、4001–4500、4501–5000、5001–5500、5501–6000、6001–6500、6501–7000；动作窗口 4001–5000、5001–6000、6001–7000。
- 声明：本报告全部结论限于训练期统计，未作闭环验证；单 seed；不对未见过的闭环策略/测试集表现作任何宣称。

## 八、GitHub 发布信息

- 阶段1 提交：断点恢复审计、配置身份审计、恢复脚本与托管调度；阶段2：周期进度报告/GPU0保留调度补丁/PPO暂停恢复元数据；阶段3：各算法7000完成验证与压缩历史/检查点SHA清单；阶段4：完整统计/动作诊断/图表；阶段5：最终报告、完成清单与远端校验元数据。
- 最终结果/元数据 commit 与 GitHub 链接将在发布核验后写入 `EXT7000_COMPLETION_MANIFEST.json`、`EXT7000_FINAL_STATUS.json` 与本报告对应字段（见 `EXT7000_FINAL_STATUS.json`）。

## 九、GitHub 最终发布与远端核验
- 结果提交（stage5）：`b3f5da045697185db2bea3e57400e48587a944ce`；分支 `exp/citynav-mec-fixed50m-topdown`；GitHub 远端树/文件 SHA 校验通过（verified_files=131，missing=0，mismatch=0，manifest_api_hash_match=True）。
- 链接：repo: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl; branch: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/exp/citynav-mec-fixed50m-topdown; final_report: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b3f5da045697185db2bea3e57400e48587a944ce/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_extended_training_7000/EXT7000_FINAL_REPORT.md; manifest: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b3f5da045697185db2bea3e57400e48587a944ce/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_extended_training_7000/EXT7000_COMPLETION_MANIFEST.json; resume_audit: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b3f5da045697185db2bea3e57400e48587a944ce/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_extended_training_7000/EXT7000_RESUME_AUDIT.md; config_identity_audit: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b3f5da045697185db2bea3e57400e48587a944ce/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_extended_training_7000/EXT7000_CONFIG_IDENTITY_AUDIT.md; training_stats_csv: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b3f5da045697185db2bea3e57400e48587a944ce/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_extended_training_7000/EXT7000_TRAINING_STATS.csv; window_comparison_csv: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b3f5da045697185db2bea3e57400e48587a944ce/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_extended_training_7000/EXT7000_WINDOW_COMPARISON.csv; action_concentration_csv: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b3f5da045697185db2bea3e57400e48587a944ce/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_extended_training_7000/EXT7000_ACTION_CONCENTRATION.csv; convergence_report: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b3f5da045697185db2bea3e57400e48587a944ce/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_extended_training_7000/EXT7000_CONVERGENCE_ANALYSIS.md; k10a_vs_k11a_report: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b3f5da045697185db2bea3e57400e48587a944ce/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_extended_training_7000/EXT7000_K10A_VS_K11A_REPORT.md; figures_dir: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/b3f5da045697185db2bea3e57400e48587a944ce/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_extended_training_7000/plots; progress_log: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b3f5da045697185db2bea3e57400e48587a944ce/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_extended_training_7000/EXT7000_PROGRESS_LOG.md; figures={'fig1': 'https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b3f5da045697185db2bea3e57400e48587a944ce/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_extended_training_7000/plots/fig1_ext7000_m100_grid.png', 'fig2': 'https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b3f5da045697185db2bea3e57400e48587a944ce/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_extended_training_7000/plots/fig2_ext7000_reward_m100_k10a_vs_k11a.png', 'fig3': 'https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b3f5da045697185db2bea3e57400e48587a944ce/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_extended_training_7000/plots/fig3_ext7000_m100_zoom_3500_7000.png', 'fig4': 'https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b3f5da045697185db2bea3e57400e48587a944ce/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_extended_training_7000/plots/fig4_ext7000_algo_vs_group_grid.png', 'fig5': 'https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b3f5da045697185db2bea3e57400e48587a944ce/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_extended_training_7000/plots/fig5_ext7000_window_comparison_bars.png', 'fig6': 'https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b3f5da045697185db2bea3e57400e48587a944ce/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_extended_training_7000/plots/fig6_ext7000_expert_action_heatmaps.png', 'fig7': 'https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/b3f5da045697185db2bea3e57400e48587a944ce/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_extended_training_7000/plots/fig7_ext7000_mec_node_action_heatmaps.png'}
- 说明：本报告与完成清单在最终元数据提交后仍保留同一结果提交内容；最终元数据提交记录见 `EXT7000_FINAL_STATUS.json` 与服务器 `final_publish_info.json`。
