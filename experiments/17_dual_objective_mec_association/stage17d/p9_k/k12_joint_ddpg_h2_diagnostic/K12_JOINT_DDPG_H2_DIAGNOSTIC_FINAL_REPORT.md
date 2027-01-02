# K12-Joint-DDPG-H2-Diagnostic 最终报告

- 生成时间（北京时间）：2027-01-02 10:42:04
- 分支：`exp/citynav-mec-fixed50m-topdown`；实验目录：`experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_h2_diagnostic/`
- 范围声明：**本阶段严格离线诊断**。未重新训练/续训任何DRL模型；未执行任何梯度优化或参数更新；未进行Dev-300 C1筛选；未进行Val-Seen/Val-Unseen/Test闭环；未改变奖励、状态、动作空间；未修改历史实验结果；未自动开展下一阶段训练。仅使用冻结模型前向推理、原始物理模型重算、历史状态/动作/转移重放与必要的反事实单步计算。

## 0. 结论摘要（先结论）

1. **H2 已学到同专家最低时延选择能力，但未饱和且仍有明确优化空间**。全量历史实际动作（Protocol A，412435状态/6000episode）n_eff>=2 选择率 71.68%、平均遗憾 15.021 ms；最后500 episode（Ep5501-6000）提升到 micro 86.09%（95%CI [84.63%,87.55%]）、遗憾 4.234 ms（随机命中参考50.00%）。冻结确定性 Actor 在共同H2状态集上 Ep6000 达 88.48%、遗憾 2.233 ms。历史实际动作中探索标记为true的状态命中46.66%/遗憾35.96 ms，false为85.11%/3.79 ms，**早期低选择率主要由探索掩盖**。
2. **H2 与 DDPG-C 在统一口径下接近，H2 历史实际策略更强**：统一replay重算的 last500 micro n_eff>=2 命中 H2 86.09% vs C 80.68%，遗憾 4.234 vs 5.967 ms（C该值为all；ge2 micro 见D1）；macro口径 H2 86.16%/3.849 ms vs C 83.94%/4.820 ms。确定性Actor Ep6000 二者接近（H2 88.48%/2.233 ms；C 88.42%/2.146 ms），但动作分布不同（H2确定性动作不使用tm、C使用tm 16.28%）。C既有报告84.01%/83.94%、4.820/4.844ms为**episode-macro平均**；统一step-micro重算为80.84%/80.68%、5.967ms，二者一致可解释。
3. **优化空间仍在3-5ms量级而非<1ms**：last500 H2实际动作 micro遗憾 4.234 ms / macro 3.849 ms；成功任务平均单步遗憾 3.338 ms；离线同专家最低替换可降成功任务单步时延 3.338 ms（4.65%），平均奖励 +0.0087，SLE_train +0.0041；确定性Actor自身仍有 2.233 ms 残差。>5ms的遗憾状态占25.31%但贡献99.63%遗憾。
4. **主要瓶颈是 Critic 排序能力弱 + Actor-Critic 不一致，而非物理/资源映射错误**：Ep6000 Critic online pairwise一致率/P_Qmin仅 57.98%（target 62.77%），最佳Ep4000为 71.50%（target 72.03%）；Actor-Critic一致性 Ep6000 55.25%；同期Actor自身同专家最低时延选择率 88.48%，显著高于Critic命中率。Ep6000错误类型 A（Critic与Actor同选最低）50.06%、D（Critic选非最低但Actor选最低）38.39%、B 6.36%、C 5.15%。
5. **Critic 不能可靠识别 >5/10/20ms 时延差距**：Ep6000 在时延差>5/10/20ms下排序一致率仅 58.36%/58.72%/59.44%；最佳Ep4000也仅 72.43%/73.28%/75.00%。Q差均值仅0.002087，而即时奖励差均值0.1181，|Q差|与Δr相关Pearson 0.157（Ep4000）。Q是长期累计回报，不应直接当作即时低时延监督真值，但当前排序能力与信号强度明显不足。
6. **跨专家“同导航动作”候选带来显著额外离线空间，但在线使用真实专家动作有Oracle泄漏风险**：36个重构历史episode/2160状态上，五专家动作全一致比例 92.55%，至少两专家一致 100.00%；两两一致率95.19%-97.41%。同动作候选集平均时延遗憾 41.385 ms vs 同子集同专家 15.212 ms（同动作参考集为超集，额外优化空间+26.173 ms）；离线成功任务单步时延实际87.90→同专家参考76.16→同动作参考58.35 ms（-11.75/-29.56 ms），平均奖励+0.0304/+0.0781，SLE_train +0.0125/+0.0314。真实专家动作必须经完整多模态感知与对应专家前向推理获得，**不能把预测器输出当作真实专家动作，也不能在线直接使用真实专家动作**。
7. **同专家反事实：全量MDP转移不可仅从159维状态重建**。全量412435转移分类：A类280（0.068%）可经原环境克隆完整重建并验证，B类400213（97.037%）仅即时奖励/成本可精确计算但完整下一159状态不可仅由状态重建，C类0，D类11942（2.895%）替代节点在固定P/B下不可行。A子集验证：原动作自一致性状态/奖励差0、无污染、Δr公式误差9.0e-17；反事实后 episode_mean_e2e变化100%、cum_latency 100%、energy 99.64%、predictor特征60.36%状态变化，position/step/node特征/参考候选特征/quality prior 0变化。**禁止简单复制原s_{t+1}构造反事实经验**；额外replay仅A类适合；B/A可做即时奖励/成本辅助监督；候选物理时延差可作为Critic排序辅助约束（需承认Q为长期价值）。
8. **DDPG-D 坍塌最早可观察 checkpoint Ep500已完全坍塌并持续至Ep6000**。确定性Actor在共同H2状态集：Ep500 node3占比0.9956、max_node_share 0.9956、masked entropy 1.088e-04、raw tanh输出≤-0.9999999比例0.9989、P等于条件下界比例1.0000、B等于条件下界比例0.9986；Ep6000熵8.570e-10、P/B条件边界相等比例均为1.0、res_head权重自Ep1000后完全冻结。实际训练动作集中度从Ep500的0.200升至Ep6000的0.955，因为早期epsilon高（0.941→0.050）掩盖了确定性坍塌。原因：**A（优化器符号实现缺陷）+ C（Actor早期tanh输出饱和与梯度消失冻结）直接证据最强，且相互强化**；B（Critic资源价值反向）不支持（Ep6000 Q_joint与-时延状态均值相关0.904，dQ/dP均值0.509、负比例10.2%，dQ/dB正但极小~1.3e-8）；E未获支持；F无证据（映射/重放/恢复审计未发现污染或重复）；D为可能次要；G因无同超参无投影对照，不能宣称单一原因或仅投影导致。
9. **关于DDPG-D Actor更新符号与诊断日志**：`j_improve.py::actor_update_coordinated` 中 `g_final` 为最大化目标 J=0.1J_nav+0.9J_lat 的上升梯度，却直接写入 `p_.grad` 后调用标准 Adam `opt_pi.step()`（无负号），实际参数更新方向与 g_final 相反（下降J）。全训练113199次更新中，非零更新下 `dot(descent=-Δθ, g_final)>0` 比例为 shared 85.97%、mec 66.09%、power 96.62%、bandwidth 99.90%（全部更新含零值比例见D6 JSON）。另外 `_descent_flat_group.whole` 漏负号使日志 `adam_descent_dot_final_whole` 与分组和反号，属于**诊断日志bug而非优化器路径**；分组字段为权威。
10. **下一步建议（证据驱动，仅建议不在本阶段执行）**：见第12节。

## 1. 核心指标表（H2 vs DDPG-C）

| 指标 | H2 | DDPG-C | 来源/窗口 | 说明 |
|---|---|---|---|---|
| 同专家最低时延选择率（全部有效状态） | 86.21% micro / 86.22% macro | 80.84% micro / 84.01% macro | D1/D2/C_A_last500；历史实际动作 Protocol A，Ep5501-6000；H2 33762状态/500episode，C 35941状态/500episode | C既有报告84.01%为episode-macro；统一replay micro为80.84% |
| 同专家最低时延选择率（n_eff>=2主口径） | 86.09% micro / 86.16% macro；95%CI任务聚类[84.63%,87.55%] | 80.68% micro / 83.94% macro | 同上；随机命中参考 H2 micro 50.00%（有效候选数+并列精确计算）；C ge2 micro来自统一replay重算 | n_eff=1比例 H2 0.84% / C 0.82%（c_last500_task_success_regret.json）；全量H2 n_eff=1 2.90% |
| 确定性Actor同专家最低时延选择率（Ep6000，n_eff>=2） | 88.48%（遗憾2.233 ms） | 88.42%（遗憾2.146 ms） | D2 actor_eval；共同冻结H2全量412435状态，Protocol B确定性Actor无探索 | H2 Ep1000曾达87.52%，Ep1500回落69.94%后恢复；非单调 |
| Critic最低时延节点命中率（Ep6000） | online 57.98% / target 62.77%；最佳Ep4000 online 71.50% | N/A（诊断3按任务定义仅审计H2 Critic） | D3；共同冻结H2全量状态，同专家固定历史物理资源候选对 | Critic Qmin命中率低于同期Actor自选最低时延率 |
| Critic Q值-物理时延排序一致率（pairwise） | Ep6000 online 57.98% / target 62.77%；Ep4000 best 71.50% | N/A（同上） | D3；同状态同专家可比候选对，排除Q并列 | Q为长期累计回报，不等同即时低时延排序 |
| Actor-Critic一致性 P_ActorQ（n_eff>=2，Ep6000） | online 55.25% / target 62.69%；最佳Ep4000 online 74.56% | N/A（同上） | D3；冻结Actor自选专家/资源物理映射下同专家两候选 | Ep6000错误类型A50.06%/B6.36%/C5.15%/D38.39% |
| 同专家平均时延遗憾（ms；last500实际动作） | 4.199 all / 4.234 ge2 micro；3.849 macro | 5.967 all micro / 6.017 ge2 micro；4.820 macro | D1/D2/C_A_last500；Ep5501-6000；C ge2 micro来自c_last500_task_success_regret.json | C macro ge2=4.844ms；全量H2为14.586/15.021ms |
| 成功任务平均单步遗憾（task-macro，last500） | 3.338 ms（n=274） | 4.220 ms（n=234） | D2 task_macro_last500；C supplement c_last500_task_success_regret.json（统一replay重算） | 失败任务 H2 4.468ms / C 5.348ms |
| 同导航动作候选集平均时延遗憾（ms） | 41.385（median 24.187；n=2160/36episodes） | N/A（诊断4仅重构H2历史episode子集；C未跑专家真实前向重放） | D4；36个分层重构历史episode；固定历史P/B；同导航动作候选集（超集） | 同子集同专家遗憾15.212ms；同动作参考集更小最小值导致更大优化空间+26.173ms，不是策略变差 |
| 可优化任务平均单步时延（成功任务，last500离线同专家最低替换） | 实际71.73→参考68.39 ms（-3.34 ms，-4.65%） | 实际72.65→参考68.43 ms（-4.22 ms，-5.81%） | D2离线反事实；成功任务274(H2)/234(C)，保持成功/轨迹/T/固定历史P,B；非闭环增益、非MDP上界 | K10-A奖励、通信时延下降=MEC推理时延变化0；服务能耗每步H2-0.708J/C-1.007J(micro) |
| 潜在平均奖励变化（成功/全部任务，last500离线同专家最低替换） | +0.0087（0.7920→0.8007） | +0.0108（0.7803→0.7911） | D2离线反事实；K10-A reward公式r=0.1S+0.9(1-L/400)，保持S/T/轨迹不变 | 离线固定历史轨迹参考，不是真实闭环收益/Q值上界 |
| 潜在SLE变化（last500离线同专家最低替换） | +0.0041（0.4596→0.4637） | +0.0044（0.3915→0.3959） | D2离线反事实；SLE_train=SR*(1-0.9*latency/400)固定SR替代口径 | 与奖励变化同向；需注意非闭环 |

> 注：1) Protocol A=历史实际执行动作（含探索/噪声），B=冻结checkpoint确定性Actor，C=Critic候选Q排序；三者绝不混为一点。2) 所有物理比较采用同一固定 P_t,B_t 同专家候选集与原始 JointPhysics 公式；不可行候选从主口径排除；容差为时延 1e-05 ms、Q 1e-06、候选数值容差 0.0001 ms。3) 本诊断只训练seed42，无跨seed显著性；95%CI为task-clustered bootstrap（n=1000,seed42）。4) C的D3 Critic相关行为N/A原因：诊断3任务定义对H2 Critic进行，未对C Critic做同口径Q排序审计。

## 2. 数据、审计与校验

- 数据来源与可用性审计：`audit/DATA_AVAILABILITY.md`、`audit/STATE_SOURCE_MANIFEST.json`、`audit/ENV_AND_REWARD_AUDIT.md`、`audit/MATH_DEFINITIONS.md`、`audit/CHECKPOINT_MANIFEST.csv`。
- H2历史配置核验：hidden [256,256], batch64, LR1e-4, gamma1, tau0.005, seed42, 6000 episodes；Actor输出10 MEC logits + 2连续tanh资源；参考last500指标 H2 0.792012/54.80%/71.7310ms/0.459556、C 0.780301/46.80%/72.65ms/0.3915、D 0.185046/49.80%/335.86ms/0.1217 全部核对通过（差异在约定容差内）。
- 历史状态缓存：H2全量412435转移（Ep1-6000，去重后覆盖全部episodes）；C last500 35941状态（Ep5501-6000）；D last500 40079状态。全部由replay缓冲区按时间环顺序+episode-step签名与steps日志精确匹配，无伪造插补；重复转移170676条逐位一致（最大差0）。
- 物理/奖励校验（`audit/validation_physics.json`，all_passed=true）：向量化物理公式与原始标量JointPhysics差异0；H2 last500选中动作latency最大误差1.32e-5 ms；C last500重算与历史step诊断命中不一致0；原始引擎K10-A奖励分解/能耗/可行性约束由环境克隆自一致性验证。
- 环境与奖励：d_coll=7.6647425707ms+上行+推理+0.00365ms；payload 4,281,664 bits；FLOPs small0.004473344/medium14.978528/ts39.671126/tm100.025418/large199.723981 GFLOPs；mec_tflops10；coverage500m；d_max400ms；P∈[0.05,0.2]W；B∈[2e6,1e7]Hz；K10-A r=0.1S+0.9(1-L/400)（终局T>0；失败终局0），step延迟奖励对应累计服务时延归一化。
- 冻结专家：stage14r专家池SHA固定（配置记录），五专家前向推理在重构历史episode历史感知上真实执行；非用预测器输出替代。

## 3. 诊断1：H2 同专家最低时延节点选择能力

**口径**：历史实际动作 Protocol A，在状态s_t的与所选节点同专家的两候选（同专家节点对(0,5),(1,6),(2,7),(3,8),(4,9)）中，使用固定实际物理资源 P_t,B_t，用原始物理模型计算所有可行候选 L(m,p_t,b_t)，命中定义 L_selected <= min L_feasible + 1e-5ms。

- 全量（412435状态，6000 episodes）：有效412435（100%），n_eff>=2 400487（97.10%），n_eff=1比例2.90%。命中率 all 72.50%、ge2 71.68%（95%CI [71.15%,72.21%]）；平均遗憾 all 14.586 ms、ge2 15.021 ms。随机命中参考（按真实有效候选数与并列计算，非假设50%）：all均值 51.45%，ge2 50.00%。
- last500（Ep5501-6000，33762状态/500ep）：有效33762，ge2 33478；命中 all 86.21%、ge2 86.09%（95%CI [84.63%,87.55%]）；遗憾 all 4.199 ms、ge2 4.234 ms（95%CI [3.792,4.727]）；macro episode命中86.22%/86.16%，遗憾3.849/3.873ms；n_eff=1比例0.84%。last1000命中all 86.26%/ge2 86.09%、遗憾4.109/4.158ms。
- 分阶段（实际动作，逐渐上升）：
| 阶段 | 状态数 | 命中all | 命中ge2 | 遗憾all(ms) | 遗憾ge2(ms) |
|---|---|---|---|---|---|
| Stage1 | 66559 | 52.93% | 49.73% | 31.298 | 33.426 |
| Stage2 | 68488 | 59.58% | 57.69% | 24.112 | 25.238 |
| Stage3 | 69743 | 71.01% | 70.11% | 15.675 | 16.162 |
| Stage4 | 68448 | 79.24% | 78.87% | 8.554 | 8.708 |
| Stage5 | 71457 | 85.08% | 84.97% | 4.538 | 4.573 |
| Stage6 | 67740 | 86.26% | 86.09% | 4.109 | 4.158 |
- 分专家（全量聚合）：small命中ge2 72.99%/遗憾15.27；medium 71.33%/14.37；ts 77.14%/9.55；tm 46.53%/37.81；large 69.95%/17.01。tm最差。
- 分导航进度：0-25% 命中ge2 73.15%/遗憾13.97；25-50% 72.40%/14.53；50-75% 71.38%/15.37；75-100% 69.90%/16.15（越靠后略差）。
- 成功/失败：成功任务状态命中ge2 72.23%/遗憾14.41；失败任务 71.40%/15.34。
- 候选时延差距分箱（全量ge2）：
| 差距区间 | 状态数 | ge2占比 | 命中ge2 | 随机参考all | 平均遗憾(ms) |
|---|---|---|---|---|---|
| 0-1ms | 3695 | 0.92% | 50.99% | 50.00% | 0.250 |
| 1-3ms | 7607 | 1.90% | 50.90% | 50.00% | 0.981 |
| 3-5ms | 7470 | 1.87% | 53.36% | 50.00% | 1.864 |
| 5-10ms | 18872 | 4.71% | 56.57% | 50.00% | 3.218 |
| 10-20ms | 38044 | 9.50% | 61.61% | 50.00% | 5.729 |
| 20-50ms | 136832 | 34.17% | 75.73% | 50.00% | 8.292 |
| >50ms | 187967 | 46.93% | 74.26% | 50.00% | 24.368 |
- 探测掩蔽：exploration_flag=true 149937状态命中ge2 46.66%/遗憾35.96ms；false 262498状态 85.11%/3.79ms。
- 节点维度（全量）：命中最低 node0(small) 21.50%、node3(tm) 35.08%、node4(large) 47.98%；较高 node5(small) 83.31%、node7(ts) 84.82%。
- H2 vs C统一口径：C last500 uniform replay micro命中 80.84%/ge2 80.68%、遗憾5.967ms；macro命中84.01%/ge2 83.94%、遗憾4.820/4.844ms。C各阶段：
| 阶段 | 命中micro | 命中ge2 micro | 遗憾micro(ms) | 命中macro | 遗憾macro(ms) |
|---|---|---|---|---|---|
| 1 | 53.05% | 49.99% | 30.583 | 52.94% | 30.563 |
| 2 | 61.80% | 59.77% | 23.656 | 61.87% | 23.300 |
| 3 | 68.40% | 66.98% | 17.167 | 68.91% | 16.722 |
| 4 | 79.99% | 79.45% | 8.539 | 81.06% | 7.982 |
| 5 | 82.42% | 82.09% | 5.369 | 84.14% | 4.830 |
| 6 | 82.55% | 82.37% | 5.437 | 85.45% | 4.327 |
- 解释：C既有报告84.01%/83.94%、4.820/4.844ms是episode-macro平均（每episode先平均再对500episode等权平均）；统一step-micro（每步等权）为80.84%/80.68%、5.967ms。两者差异来自episode长度加权不同，不是数据矛盾；本文所有H2/C比较同时给出micro与macro并标明口径。
- 结论：H2已学到同专家选择但未饱和；探索掩盖早期表现；与C相比历史实际策略H2更好（last500 micro +5.41pp，macro +2.22pp），确定性Actor Ep6000接近（+0.06pp，遗憾略高0.087ms）；主要错误集中在tm专家、节点0/3/4、失败任务后段以及大差距候选中的约25%漏选。

## 4. 诊断2：H2 同专家时延遗憾及离线优化空间

- 遗憾分布（全量实际A）：均值/中位/P75/P90/P95/P99/max 见 `diagnostics/d2_same_expert_regret.json`；全量均值 all 14.586ms / ge2 15.021ms；last500均值 4.199/4.234ms，macro 3.849ms，任务级成功任务 3.338ms。
- 误差状态：非零遗憾状态113411（27.50%），条件平均遗憾53.045ms、中位41.595ms。
- 阈值占比与贡献（全量A valid，regret>阈值）：
| 阈值 | 状态数 | 状态占比 | 遗憾贡献占比 | 组内平均遗憾(ms) |
|---|---|---|---|---|
| >1 ms | 111600 | 27.06% | 99.98% | 53.897 |
| >3 ms | 107865 | 26.15% | 99.86% | 55.695 |
| >5 ms | 104381 | 25.31% | 99.63% | 57.420 |
| >10 ms | 96185 | 23.32% | 98.62% | 61.682 |
| >20 ms | 81579 | 19.78% | 95.00% | 70.054 |
| >50 ms | 48374 | 11.73% | 76.14% | 94.686 |
- 分专家/节点/阶段/成功失败/地图/导航进度/checkpoint完整表见 `diagnostics/d1_breakdowns_h2.csv`、`d2_overall_summary.csv`、`d2_per_episode_all_h2.csv.gz`。
- 任务级离线反事实参考（last500，Ep5501-6000，K10-A reward保持成功/轨迹/T；**固定历史轨迹离线参考，非闭环增益、非MDP上界**）：
  - H2（500任务，成功274，SR54.80%）：成功任务平均单步时延 71.7310→68.3931 ms（降低 3.3379 ms，4.65%）；平均奖励 0.792012→0.800672（Δ+0.008660）；SLE_train 0.459556→0.463671（Δ+0.004116）；微平均步遗憾4.1986ms、任务宏平均3.8488ms；通信时延下降同值、MEC推理时延变化 0.0000ms（同专家推理FLOPs相同）；服务能耗每步微平均 -0.708J、宏平均 -0.649J。
  - C（500任务，成功234，SR46.80%）：72.6502→68.4306 ms（-4.2196ms，5.81%）；奖励 0.780301→0.791146（Δ+0.010845）；SLE 0.391499→0.395943（Δ+0.004443）；服务能耗Δ micro -1.007J。
  - 剩余能量/未来可行性分析：离线替换同专家节点固定P/B，服务能耗变化有限（均~0.7-1.0J/步，相对剩余数十万J），全量同专家反事实中剩余能量最小 302145.9J，无状态低于10000J/1000J，无能量耗尽；但能量过低时未来可行性可能变化见诊断5（本数据上无限制），因此离线奖励变化未含未来可行性约束反馈。
- 结论：H2 last500仍非<1ms；实际动作还有约4.20-3.85ms级别空间，乐观离线同专家参考可释放3.34ms（上限参考，不是可达闭环增益）；确定性Actor自身仍有2.23ms（2-3ms区间）。

## 5. 诊断3：H2 Critic Q值排序与Actor-Critic一致性

**方法**：加载H2全部12个checkpoint的pi/pit/q/qt（eval，无更新）；在共同冻结H2状态集上对同专家固定物理资源可行候选构造精确Critic动作编码（10维onehot MEC + 全局归一化pn,bn，由物理P,B反算），记录Q_online/Q_target、Actor logits/prob/确定性动作；分别计算历史候选C_hist与Actor自身候选C_actor。Q为长期累计回报（gamma=1），与即时低时延目标不同。结果完整JSON见 `diagnostics/d3_critic_q_ranking.json`，last500 Ep6000候选对CSV见 `diagnostics/d3_checkpoint6000_last500_pairs.csv.gz`。

- 全checkpoint趋势（历史候选集C_hist）：
| Checkpoint | Online一致率 | Target一致率 | Critic命中ge2 | Critic遗憾ge2(ms) | P_ActorQ_ge2 online | Q_regret online ge2 |
|---|---|---|---|---|---|---|
| 500 | 45.12% | 48.78% | 45.12% | 29.113 | 46.22% | 0.004842 |
| 1000 | 58.19% | 58.10% | 58.19% | 20.498 | 71.26% | 0.001067 |
| 1500 | 60.26% | 63.07% | 60.26% | 19.489 | 66.31% | 0.000747 |
| 2000 | 62.68% | 63.42% | 62.68% | 17.918 | 64.99% | 0.000567 |
| 2500 | 61.53% | 64.94% | 61.52% | 17.980 | 79.77% | 0.000271 |
| 3000 | 66.19% | 66.74% | 66.18% | 15.201 | 71.63% | 0.000307 |
| 3500 | 64.33% | 67.65% | 64.32% | 16.557 | 68.63% | 0.000370 |
| 4000 | 71.50% | 72.03% | 71.49% | 12.415 | 74.56% | 0.000255 |
| 4500 | 68.84% | 70.37% | 68.84% | 13.883 | 78.45% | 0.000289 |
| 5000 | 68.71% | 66.10% | 68.70% | 14.231 | 75.40% | 0.000276 |
| 5500 | 68.13% | 66.40% | 68.12% | 14.339 | 74.45% | 0.000363 |
| 6000 | 57.98% | 62.77% | 57.98% | 20.405 | 55.25% | 0.000813 |
- Ep6000（最新保存）历史候选：n_ge2=400487，可比对400349（Q并列135对，latency tie 0对）；online正确232129/错误168220，一致率/P_Qmin 57.98%；target 62.77%。Qmin regret online 20.405ms、target 17.529ms；comparable正确对平均Q差0.002200 vs 错误对|Q差|0.001933；正确对时延差均值55.34ms vs 错误对48.56ms。Spearman 0.1156、Pearson 0.1068、Kendall tau-b 0.0794。
- Ep6000按时延差阈值一致率：>1ms 58.07%（n=396657）、>3ms 58.22%、>5ms 58.36%、>10ms 58.72%、>20ms 59.44%；Q并列率~0.0340%。接近相等时延对（<=1e-5ms）n=0，Q非并列正确率N/A；不把浮点差计为错误。
- 子集分析（Ep6000）：能量充足(rem>10000J)一致率57.98%；QoS双候选<=200ms 57.48%；下一状态有可行节点 57.89%；组合子集57.39%；高资源饱和sat95 57.57% vs 低饱和 58.66%。未见明显饱和退化；最佳Ep4000高饱和73.33% vs 低68.52%反而略好。
- 即时奖励差对比（Ep6000，同专家swap，K10-A Δr=0.9ΔL/400）：平均Δr 0.1181，平均|Q差| 0.002087（约小2个数量级），Pearson(|Qmargin|,Δr) 0.0626、Spearman 0.0667；最佳Ep4000 Pearson 0.1566。Q是长期累计价值，不能要求等于即时奖励差；但在同导航动作/能量充足/无未来边界等子集下Q排序与低时延排序仍显著不一致，且Q差信号弱。
- Actor-Critic一致性（Actor自身确定性动作/资源候选，n_eff>=2）：Ep6000 online P_ActorQ_all_valid 55.38%、ge2 55.25%、Q_regret均值0.000813、中位0.000；target P_ActorQ_ge2 62.69%、Q_regret 0.000566。错误类型（Ep6000 ge2=411196，clean=411044）：A 50.06%、B 6.36%、C 5.15%、D 38.39%、tie/ambiguous 0.0370%。A=Critic与Actor都选最低时延；B=Critic选最低但Actor选其他；C=Critic非最低且Actor跟随Critic；D=Critic非最低但Actor仍选最低（Actor优于Critic）。
- 最佳checkpoint Ep4000细节：online一致率71.50%、target 72.03%、Critic命中ge2 71.49%、遗憾12.415ms、P_ActorQ_ge2 74.56%；错误类型A 67.67%/D 19.90%/B 5.54%/C 6.85%；>5/10/20ms一致率72.43%/73.28%/75.00%。
- 分专家（Ep6000 Critic最高Q动作，基于历史候选同专家对）：small命中36.63%/遗憾35.06ms；medium 66.10%/13.94；ts 73.04%/9.73；tm 64.63%/18.82；large 42.21%/31.79（见 `diagnostics/d1_fig1_supplement.csv`）。Critic在small/large上尤其弱。
- 结论：Critic排序能力在Ep4000最好但仍仅~71-72%，Ep6000出现明显退化（57.98%，target62.77%）；对>5/10/20ms差距识别不可靠；Actor自身确定性选择优于Critic，Actor-Critic不一致（D类38.4%）。Q排序弱并非简单因Q是长期回报：在受限子集上仍弱，且Q对时延差的信号幅度远小于即时奖励差。

## 6. 诊断4：跨专家同导航动作等价与额外优化空间

**方法**：固定历史36个episode（6 per stage，固定种子42，覆盖18地图/多状态）按原始环境重放；在每个历史状态用冻结stage14r五专家完整多模态感知前向得到真实确定性导航动作（不使用预测器输出冒充）；定义 C_t^action={m | VLN_action(m)=VLN_action(m_t), feasible at fixed P_t,B_t}。环境克隆自一致性验证：历史实际动作重放159状态最大误差0（全部36ep），nav action/expert action/reward/latency/remaining energy误差0，无污染。结果 `diagnostics/d4_cross_expert_actions.json`、`d4_same_action_per_episode.csv`、`data/replay_states_manifest.json`。

- 样本：2160状态，36 episodes（分层6×6阶段；成功17/失败19；动作分布 STOP19(0.88%)/Forward1962(90.83%)/Turn Left80(3.70%)/Turn Right99(4.58%)）；重建vs D1全量regret最大差6.68e-6ms（一致性验证通过）。
- 动作一致性：五专家全部相同比例 92.55%；至少两专家相同 100.00%；不同动作数分布 `{'1': 0.9254629629629629, '2': 0.07407407407407407, '3': 0.000462962962962963, '4': 0.0, '5': 0.0}`；与所选专家同动作的专家数分布 `{'1': 0.005555555555555556, '2': 0.0125, '3': 0.020833333333333332, '4': 0.03564814814814815, '5': 0.9254629629629629}`（均值候选专家数含自身= 9.529；最大10）。专家两两动作一致矩阵（行/列顺序 small,medium,ts,tm,large）：`[[1.0, 0.9671296296296297, 0.9597222222222223, 0.9518518518518518, 0.9564814814814815], [0.9671296296296297, 1.0, 0.9601851851851851, 0.9537037037037037, 0.9643518518518519], [0.9597222222222223, 0.9601851851851851, 1.0, 0.9726851851851852, 0.9736111111111111], [0.9518518518518518, 0.9537037037037037, 0.9726851851851852, 1.0, 0.9740740740740741], [0.9564814814814815, 0.9643518518518519, 0.9736111111111111, 0.9740740740740741, 1.0]]`，非对角范围95.19%-97.41%。
- 同动作候选集vs同专家候选集（同一2160状态子集，固定历史P/B，可行候选）：
  - 同专家候选数均值1.978，同动作候选数均值9.529（最大10）；99.44%状态同动作集合更大；68.29%状态同动作集合最小可行时延严格低于同专家集合最小值。
  - 同专家命中率（选中所选专家候选最低）70.97%、平均遗憾15.212ms（中位0、P90 66.41、P95 93.78、max243.10）；同动作命中率（所选动作专家候选集最低）25.00%、平均遗憾41.385ms（中位24.19、P90 113.03、P95 141.76、max250.91）。**因为同动作候选集是同专家对的超集，其最小值<=同专家最小值，所以以各自集合最小值为参考的regret_action>=regret_expert恒成立；差值+26.173ms（中位+13.291ms）是额外优化空间(headroom)，不是策略更差**。
  - 分导航动作：STOP同动作遗憾44.39/同专家18.74、Forward 41.41/15.14、Turn Left 31.93/13.41、Turn Right 47.97/17.35；分进度0-25%/25-50%/50-75%/75-100%同动作约39-46ms、同专家约13.7-16.2ms；分成功/失败同动作成功30.92ms（n=509）/失败44.61ms。
- 离线任务级同动作替换（36 episode，17成功，固定历史P/B/成功/T/轨迹，K10-A；**非闭环、非全分布；真实专家动作在线不可得**）：实际成功任务单步时延 87.90ms→同专家最低参考 76.16ms（-11.75ms）→同动作最低参考 58.35ms（-29.56ms）；平均奖励 0.7218→0.7522（+0.0304）→0.7999（+0.0781）；SLE_train 0.3788→0.3913（+0.0125）→0.4102（+0.0314）。
- 在线实现警告：真实五专家动作需在历史状态对五专家分别做完整感知前向推理；在线关联决策时无法直接获得，若用真实专家动作构造候选即Oracle信息泄漏。基于现有预测器的在线方案只能使用预测器输出（本诊断未把预测器输出当作真实动作）；报告不将同动作收益当作可实现闭环收益。

## 7. 诊断5：同专家反事实经验构造可行性

- 全量412435 H2转移分类：
  - **A类（完整反事实MDP转移可构造并验证）**：280（0.068%）—来自36个重构历史episode的克隆环境完整逐状态重建（A子集280状态/317采样cf记录中316可行且cf_ok；原动作自一致状态/奖励差0；无污染；cf_done与原done一致100%；cf_nav与原nav一致100%；agent位置/step不因换节点改变）。
  - **B类（仅即时奖励/成本可精确计算，完整下一状态不可仅由状态重建）**：400213（97.037%）。
  - **C类（仅相对时延排序）**：0。
  - **D类（缺数据/约束不可行不可靠）**：11942（2.895%）—同专家另一节点在固定历史实际P_t,B_t下不可行/能量不可行。
- 全量即时反事实（A+B可行替代=400487，占0.971）：Δ时延(替代-原)均值22.45ms（中位34.75、min-316.5、max339.8）；28.32%状态替代更快、71.68%更慢；Δ服务能耗均值+3.79J（中位+5.86）；Δ单步奖励均值-0.00334（保持同专家/导航动作/T/成功，K10-A）；替代后剩余能量最小302145.9J，无<10000J/1000J，无能量耗尽。
- A子集克隆验证（`worker_clone_validation`）：原动作重放状态最大误差0.0、奖励差0.0、Latency差0.0、剩余能量差0.0、导航/专家/终局不一致0、原环境污染事件0；克隆自一致原动作next state最大差0.0、奖励差0.0；Δreward公式误差max 9.021e-17。
- 下一状态字段变化（A子集280，cf vs 原）：xy位置0%、step_index0%、episode_mean_e2e 100%、节点特征4:74 0%、energy[74:77] 99.64%、参考候选特征77:127 0%、cum_latency[127] 100.00%、sr_base0%、predictor特征129:154 60.36%（predictor max abs diff 4.6336e-02、energy max 3.9673e-04、cum_latency max 2.3526e-02、mean_e2e max 1.8909e+00）、quality prior0%；next feasible mask改变节点最大0。
- 10项条件清单：
| 条件 | 状态 | 证据 |
|---|---|---|
| 1 同专家同导航动作 | confirmed_empirically | reconstructed subset cf_nav==orig_nav fraction=1.0 |
| 2 不同节点不改变同动作下的导航/位置转移 | no_position_stepping_change_under_same_nav_action | cf_s2 pos_xy/step max diff see worker cf_s2 arrays; same expert deterministic action identical |
| 3 服务时延改变时间/累计相关状态 | yes | next state episode_mean_e2e feature3, cumulative latency feature127, predictor features129:154 change; see cf_s2 arrays |
| 4 剩余能量差影响下一步可行性 | negligible_in_full_dataset | min remaining after cf=302145.9337011425, states<10000J=0; worker next_mask_changed_nodes_max=0 |
| 5 奖励依赖累计时延历史 | yes | K10-A step reward depends cumulative latency & T; formula check error max=9.020562075079397e-17 |
| 6 隐藏/未记录状态 | yes | 159-d state lacks raw visual/history/belief inputs needed to recompute next predictor features; see DATA_AVAILABILITY/MATH |
| 7 下一状态全字段可重建性 | only_with_env_clone_subset | A-class subset n=280 reconstructed by env clone; B-class 400213 not reconstructable from stored state alone |
| 8 不同MEC影响未来可观测输入 | yes | predictor feature group changes in cf_s2 arrays; cumulative latency/energy features change |
| 9 反事实动作满足约束 | yes_for_classified_B_plus_A_subset | partner feasible count=400487; cf feasibility checked exact physics; cf_done matches orig checked in worker records |
| 10 反事实样本与原环境转移一致 | A_subset_identical_clone_validation | original-action clone next-state max abs diff={'n': 280, 'mean': 0.0, 'max': 0.0, 'min': 0.0}; pollution checks zero fraction=1.0 |
- 可用性判断：额外replay经验仅A类（可由原环境克隆完整构造）适合，且样本有限；即时辅助监督（时延/能耗/step reward/remaining）A+B可精确计算，但不得冒充完整MDP转移；Critic排序辅助损失可用同专家候选物理时延序（不依赖下一状态），但需承认Q是长期价值且有隐藏状态偏差风险；**简单复制原s_{t+1}作为反事实下一状态不可靠**（A子集已实证predictor特征60.36%状态、energy99.64%、cum_latency100%、mean_e2e100%变化），会污染训练。

## 8. 诊断6：DDPG-D 早期饱和/坍塌辅助诊断

- 坍塌判定（冻结H2共同状态集确定性Actor，无条件探索）：Ep500即满足 max_node_share>=0.95 & entropy<=0.01 & raw_u_p<=-0.99；全部12个checkpoint均坍塌；最早保存Ep500已坍塌，无更早保存checkpoint，无法从现有artifact缩小Ep0-500内的精确起点；持续至Ep6000。
- 关闭checkpoint Actor统计：Ep500 node3占比0.9956、node4占比0.0044、max_node_share 0.9956、entropy 1.088e-04、top1-top2 logit gap 15.44、raw_u_p mean -1.000000、P=条件下界比例1.0000、B=条件下界比例0.9986、P均值0.0500W、B均值2.925MHz；Ep1000起raw_u_p/raw_u_b全部精确=-1（≤-0.9999999比例1.0），P/B条件边界相等1.0，熵3.07e-7；Ep6000 entropy 8.570e-10、gap 27.16、raw均值-1.0、node3占比0.9956（其余node9 0.0044）、P/B边界相等1.0。无tm（node8）选择；expert_tm_share 99.56%（等于node3占比，因node3=tm）。
- logits/隐藏层统计（固定4096随机H2状态）：logits均值从Ep500 node3约17.34增至Ep6000约33.85，其他节点更负；hidden1 zero_frac~0.348、hidden2 zero_frac~0.698；隐藏层持续变化而res_head冻结（见输出层轨迹表 `diagnostics/d6_output_layer_trajectory.csv`：Ep500→Ep1000 res_head power row L2变化0.00576，Ep1000之后所有checkpoint变化0，权重/偏置完全相同；res_head frozen after Ep1000）。
- Critic资源敏感性（固定128状态/节点，P∈[p_lo,0.2]×B∈[b_lo,10MHz] 9×9网格，12 checkpoint）：Q_joint与-时延状态均值相关范围[0.845,0.929]，状态负相关比例范围[0.000,0.055]；Ep6000 corr 0.904、frac_neg 0.008、dQ_joint/dP均值0.5086（负比例0.102）、dQ_joint/dB均值1.322e-08（负比例0.016）。Critic方向整体正确，dB梯度极小（~1e-8/W量级以下）是弱点但不是反向偏好。
- 真实训练日志梯度审计（113199次actor更新）：分组 `dot(descent=-Δθ,g_final)>0` 全部更新比例：shared 72.47%、mec 60.23%、power 6.91%、bandwidth 5.43%、whole(日志bug反号) 35.82%；非零更新比例：shared 85.97%、mec 66.09%、power 96.62%、bandwidth 99.90%。Stage1 power/bandwidth梯度均值7.04e-5/2.39e-4，Stage2起为0（与Ep1000 res_head冻结一致）；Stage1 shared正比例97.23%，各stage均~78-95%。投影本身公式实现正确（autograd.grad、分组、scatter、clip、Adam step前梯度写入、soft_update目标、dual critic Q_nav/Q_lat与0.1/0.9组合、reward分解均已审计），**缺陷在于写入的是最大化上升梯度却未在Adam.step前取负**。
- Ep299恢复审计：恢复日志存在（数值边界不可行崩溃，从Ep200恢复，非策略/数据污染）；history 1-6000连续无重复；D replay buffers全量映射到steps日志无重复/损坏证据；但恢复发生在Ep299早于最早保存Ep500，无法直接观察恢复前确定性策略状态，不能完全排除时间巧合；无证据支持F类映射/恢复异常。
- 原因分类与证据等级（详见 `d6_ddpg_d_collapse.json::cause_assessment`）：
  - A 投影实现/优化器符号错误：**直接证据强**（代码路径无负号 + 分组训练日志非零更新绝大多数descent dot final>0）。
  - B Critic资源价值错误：**不支持作为主要原因**（方向正确，corr 0.845-0.929，dQ/dP正；dB极小）。
  - C Actor早期输出饱和：**直接证据强**（Ep500已99.89% tanh输出≤-1+1e-7，P条件边界=1.0；Ep1000起100%精确-1，res_head冻结）。
  - D 共享特征更新影响资源输出：**可能次要，无法隔离**（共享trunk仍更新，MEC logits大改而res_head冻）。
  - E 双分支Critic不稳定：**未获支持为主要原因**（方向稳定；无对照不能完全排除）。
  - F 映射/恢复异常：**无证据支持**。
  - G 归因局限：**无同超参无投影对照组，不能宣称投影是唯一单独原因；直接支持A+C相互强化**。

## 9. 回答 Q1–Q12

**Q1. H2 是否已经学习到同专家最低时延选择？** 是，但未饱和。全量实际动作命中71.68%（随机参考50%），last500 micro 86.09%、macro 86.16%；分阶段从49.73%单调升至86.09%；探索false vs true 85.21% vs 46.66%；确定性Actor Ep6000 88.48%/遗憾2.233ms。残差仍存（last500实际遗憾4.23ms micro/3.87 macro；确定性2.23ms），且checkpoint非单调（Ep1000 87.52%后Ep1500回落69.94%）。

**Q2. H2 与 DDPG-C 对比如何？** 统一replay同口径下，历史实际last500 micro H2命中86.09%/遗憾4.234ms vs C80.68%/6.017ms（macro H2 86.16%/3.873 vs C83.94%/4.844；C既有84.01%/83.94%/4.820/4.844为macro，micro为80.84%/80.68%/5.967/6.017）；确定性Actor Ep6000 H2 88.48%/2.233ms vs C88.42%/2.146ms接近；动作分布差异大（H2确定性不用tm且偏向small/ts/large等；C用tm16.28%）；H2历史实际策略更优，确定性Actor与C同档，C残差略小。C Critic Q排序未做同口径审计。

**Q3. 时延优化空间还有多大？是否已<1ms？** 否。last500实际动作仍有4.2ms（micro）/3.85ms（macro）同专家遗憾；成功任务平均单步遗憾3.338ms；确定性Actor残差2.233ms；>1/5/10/20/50ms遗憾占状态27.06/25.31/23.32/19.78/11.73%并贡献99.98/99.63/98.62/95.00/76.14%遗憾；离线同专家最低替换成功任务单步时延可降3.338ms（4.65%），奖励+0.00866，SLE+0.00412。仍在3-5ms量级空间，未达到<1ms。

**Q4. 主要原因是Critic、Actor、探索、资源映射还是其他？** 证据指向**Critic排序/价值学习弱 + Actor-Critic不一致**为主：Ep6000 Critic排序一致率57.98%、P_Qmin57.98%（target62.77%），最佳Ep4000 71.50%；Actor自选最低时延88.48%显著高于Critic命中；Actor-Critic一致率55.25%，D类错误38.39%（Critic认为非最低而Actor正确选最低）。探索主要影响早期（expl true命中46.66%，false85.11%；last500 epsilon低，det vs actual only ~2.4pp差距），不是last500主要瓶颈；物理公式/资源映射已核对0误差、动作边界正确，不是物理或映射错误；H2 Actor把P/B推向上界（raw_u≈+1）是K10-A只奖励时延的结果，未造成选择错误但与能量/资源约束优化相关，可视为次要资源策略因素。Q排序弱不能仅用“Q是长期回报”解释：在能量充足/QoS好/下一状态可行/同导航动作等子集上仍弱，且|Q差|均值0.0021远小于即时Δr0.118。

**Q5. Critic 是否能识别较大候选时延差距（>5/10/20ms）？** 不能可靠识别。Ep6000 >1/3/5/10/20ms一致率58.07/58.22/58.36/58.72/59.44%（几乎平坦）；最佳Ep4000 71.69/72.06/72.43/73.28/75.00%，虽略升但仍低；Q并列率仅0.034%，说明失败不是数值并列。正确与错误对平均Q差差异小（0.00220 vs |0.00193|，Ep6000）。Critic信号幅度远小于即时奖励差（Δr均值0.1181 vs |Q差|0.00209；Ep4000 0.00189）。

**Q6. 错误集中在哪些节点/场景？** 全量实际动作中tm专家最差（命中46.53%/遗憾37.81ms），small 72.99%/15.27，medium 71.33%/14.37，ts 77.14%/9.55，large 69.95%/17.01；节点0（small，命中21.5%/遗憾63.2ms）、节点3（tm，35.1%/51.8ms）、节点4（large，48.0%/36.9ms）低；节点5（small，83.3%/5.66）、节点7（ts，84.8%/5.40）高；失败任务略差于成功（71.40% vs72.23%，遗憾15.34 vs14.41ms）；导航后段略差（75-100% hit69.90%/16.15ms vs 0-25% 73.15%/13.97）；大差距20-50ms/>50ms命中75.73%/74.26%但>50ms遗憾24.37ms；探索状态明显差（46.66%/35.96ms）；Critic Ep6000在small/large上尤其弱（命中36.6%/42.2%，遗憾35.1/31.8ms），ts最好73.0%。高饱和sat95略降Ep6000一致率（57.57% vs58.66%），Ep4000反而高饱和更好，不存在一致的高饱和退化。近等时延对在数据中为0（n_eff>=2对都非并列；按tie容差）故不构成误差源。

**Q7. 跨专家同导航动作是否带来额外优化空间？** 是，离线潜力大但实现受限：五专家全一致92.55%，至少两一致100%；同动作候选均值9.53（最大10）vs同专家1.98；99.44%状态候选集更大，68.29%状态最小值严格更低；同动作参考下平均遗憾41.39ms vs同子集同专家15.21ms（额外空间+26.17ms）；36episode/17成功离线成功任务单步时延实际87.90→同专家76.16→同动作58.35ms（-11.75/-29.56ms），奖励0.7218→0.7522→0.7999（+0.0304/+0.0781），SLE 0.3788→0.3913→0.4102（+0.0125/+0.0314）。但这些需真实五专家动作，在线不可得（Oracle泄漏）；且子集分层非训练全分布，不能当闭环收益。在线可用预测器输出探索近似，但本诊断未证明其可靠性。

**Q8. 同专家反事实replay经验能否构造？** 仅A类（280/412435=0.068%，来自重构历史子集的克隆环境）可完整构造并验证；B类97.037%可精确计算即时latency/energy/step reward但完整下一159状态不可仅由状态/Replay重建；C0；D2.895%替代节点不可行。不能简单复制原s_{t+1}：A子集实证cf后predictor特征60.36%状态变化、energy99.64%、cum_latency100%、mean_e2e100%（隐藏状态偏差，非马尔可夫风险）；A类可做额外replay（有限样本），B/A可做即时辅助监督，候选时延序可用于Critic排序辅助损失。简单复制将污染predictor/energy/累计时延特征并引入隐藏偏差。

**Q9. Critic排序辅助损失是否有依据？** 有依据但需限定：同专家固定P/B候选的物理时延差可直接计算，不依赖下一状态，能提供低成本排序监督，针对本诊断发现的Critic弱排序（>20ms仅59-75%一致）和D类错误；可作为pairwise margin/ranking辅助损失（如对明确时延差>阈值对施加Q序约束，平滑阈值及并列处理，避免把长期Q强行等于即时奖励）。风险/注意：Q是长期累计回报，辅助损失权重需保守（辅助而非替代Bellman TD），需监控是否损害长期价值与Actor-Critic一致；只对可行候选同步长（B类可即时但无完整s2）；A类有限可做one-step Bellman校验。DDPG-D审计还提示critic资源敏感性方向可学，但连续资源dB梯度极小，辅助损失可同时加入资源单调/物理时延序正则。

**Q10. DDPG-D策略坍塌从哪个checkpoint开始？** 最早保存的Ep500确定性Actor已完全坍塌（node3占比99.556%，max_node_share0.9956，entropy1.09e-4，raw tanh≈-1，P/B几乎条件边界）；无Ep500之前checkpoint，无法更细定位Ep0-500内确切起点；此后至Ep6000持续（Ep1000起精确-1、res_head冻结，熵8.6e-10）。实际训练中epsilon从0.941降到0.05，实际动作max node share由0.200升到0.955，探索掩盖了坍塌。

**Q11. DDPG-D坍塌原因分类（投影实现/Critic资源价值/Actor饱和/共享特征/双critic不稳定/映射恢复/证据不足）？** A投影实现/优化器符号错误：直接证据强（g_final未取负即交Adam.step；非零更新descent·g_final>0比例shared85.97%/mec66.09%/power96.62%/bandwidth99.90%；whole诊断日志另漏负号）；C Actor早期tanh输出饱和：直接证据强（Ep500已99.89% tanh≤-1+1e-7，P条件边界100%，Ep1000起100%精确-1并res_head冻结）；A与C相互强化（错误方向把资源推向下界，tanh饱和后梯度消失锁死）。B Critic资源价值：不支持（Q与-时延相关0.904，dQ/dP正0.509但dB极小1.3e-8）；D共享特征：可能次要不可隔离；E双critic不稳定：未获支持为主要原因；F映射/恢复异常：无证据（Ep299数值边界恢复日志、无重复/污染）；G证据不足/归因限制：无同超参无投影对照，无法宣称单一原因，但A+C直接证据最强，不能仅归因于投影设计本身（是符号实现错误）。

**Q12. 下一步最值得做的改进（A-F，仅建议）？**
- A（最高优先，修DDPG-D实现）：在 `actor_update_coordinated` 中把最终梯度取负再写p_.grad（或改用loss.backward），确保标准Adam做上升；同步修正 `_descent_flat_group.whole` 负号与日志；加单元测试断言更新方向 dot(-Δθ,g_final)>0 对最大化目标。重训前应仅在修复后验证（本阶段不执行）。
- B（H2 Critic/稳定性）：对Critic加保守pairwise ranking辅助损失（同专家可行候选、时延差>阈值对优先，处理并列、限制权重避免破坏长期Q）；查Ep6000 Critic退化原因（target/online一致性、学习率/目标更新/过拟合），考虑使用更稳定target或早停选择策略采用Ep4000式checkpoint选择（需独立验证集，不在本阶段做闭环）。
- C（Actor-Critic一致性与训练探索）：监控P_ActorQ与Q regret，减少Critic落后；早中期探索已足够（expl true→false差距大），可考虑后期提高有效actor更新质量而非只加探索；分析tm/small/large专家选择偏差并检查mask/特征是否使Actor系统性忽略低命中节点。
- D（资源输出饱和防护）：对H2/DDPG资源头加入tanh饱和监控与参数化/损失约束（避免输出贴边后梯度消失；如用logit参数化+范围内映射、饱和惩罚或冻结检测），并检查K10-A奖励未含能量项导致Actor总选P/B上界；若后续目标含能耗，需重新审视reward设计（本阶段不得改奖励）。
- E（跨专家动作在线近似）：仅在离线先验证预测器动作概率是否足以近似真实专家动作一致集（本诊断未验证）；不得直接使用真实专家动作；可研究基于共享专家预测的可行候选扩展与保守门控。
- F（反事实数据使用）：仅A类用于额外replay（需扩大可克隆eplisode覆盖或保留环境回放管线），B类用于即时辅助监督；禁止复制s_{t+1}；Critic排序辅助损失不依赖完整s2可先落地并离线验证；同时保留DDPG-D符号修复后的对照实验证明归因。

## 10. 统计可靠性与局限

- 计数：全量H2 412435状态/6000 episodes；last500 33762状态/500 episodes（ge2 33478）；C last500 35941状态/500ep；D last500 40079状态；D4/D5重构子集36 episodes/2160状态（分层固定种子42，含17成功）；D5 A类280/316 cf records；D6固定采样4096状态（logits/hidden）与128状态9×9 P/B网格（critic sensitivity seed42）。
- 统计：均值/中位数/分位数/std/P75/P90/P95/P99/max；95% CI为task-clustered bootstrap（n=1000, seed42；micro按episode聚类，macro按episode/direct bootstrap）；H2/C/D比较使用同一冻结H2状态集配对；单seed42训练无跨seed显著性检验；D4/D5子集为分层小样本，不能直接外推全分布；所有离线反事实参考（D2/D4）非闭环、非MDP上界；物理计算容差/并列规则已写入配置与MATH_DEFINITIONS.md。
- 不可得/缺失标记：C Critic Q排序与Actor-Critic一致性N/A（D3仅H2）；C同动作重放遗憾N/A（D4仅H2子集）；H2/DDPG-D 无Ep500前checkpoint无法定位更早坍塌；DDPG-D无同超参无投影对照无法隔离单一原因；所有缺失均标N/A，不伪造。

## 11. 交付物路径

- 审计与配置：`audit/`（DATA_AVAILABILITY.md, STATE_SOURCE_MANIFEST.json, CHECKPOINT_MANIFEST.csv, ENV_AND_REWARD_AUDIT.md, MATH_DEFINITIONS.md, validation_physics.json, audit_summary.json, config_and_provenance_audit.json）；`configs/config.json`及数据副本；`data/cache_manifest_*.json`、`data/replay_states_manifest.json`、`data/selected_episodes_summary.json`。
- 诊断脚本：`scripts/d00_audit.py`, `d01_build_cache.py`, `d_validate.py`, `d02_eval_actors.py`, `d03_diag12.py`, `d03b_fig1_supplement.py`, `d04_diag3.py`, `d04_prep_episodes.py`, `d04_replay_worker.py`, `d04_analyze.py`, `d05_diag5.py`, `d06_diag6.py`, `d07_plots.py`, `d_final_report.py`（离线重放/分析代码与配置；大缓存/模型在服务器`/data/citynav_mec/runs/p9_k/k12_joint_ddpg_h2_diagnostic/`按manifest记录路径/大小/SHA）。
- 诊断结果：`diagnostics/`（d1_same_expert_selection.json, d2_same_expert_regret.json, d3_critic_q_ranking.json, d4_cross_expert_actions.json, d5_counterfactual.json, d6_ddpg_d_collapse.json；d1_fig1_supplement.csv/json；d2/d3/d4/d5/d6 CSV/GZ明细；actor_eval_summary_*.json；c_last500_task_success_regret.json）。
- 图与源数据：`plots/fig1..fig8` PNG(320dpi)+PDF+`plots/source/*_source.csv`+`*_source.py`；`plots/figures_manifest.json`。
- 阶段报告：`stages/STAGE1_REPORT.md` ~ `STAGE5_REPORT.md`；进度报告与日志：`reports/PROGRESS_LATEST.md`、`reports/PROGRESS_LOG.md`、`RECOVERY_LOG.md`。
- 验收与清理：`final_status/acceptance_checklist.json`、`completion_manifest.json`、`checkpoint_manifest.json`、`GITHUB_VERIFY.json`、`SERVICES_CLEANED.json`；`REPRODUCE.md`（本报告生成时部分final_status将在Stage5生成，以最终文件为准）。

## 12. 最终建议摘要（回答 Q12）

1. 立即可做（低风险）：H2 Critic加同专家可行候选pairwise ranking辅助损失+资源单调性正则；对Critic资源dB极小/排序弱做针对性分析；保留物理时延差辅助而非替代TD。
2. DDPG-D先修符号bug（A）与tanh饱和冻结监控（C）后再考虑任何新训练；做同超参无投影对照以分离因果贡献（后续阶段需用户批准，不在本阶段执行）。
3. 跨专家同动作潜力大但需在线可获得信号：先验证预测器动作一致集近似，禁止Oracle真实专家动作在线使用。
4. 反事实经验：仅A类克隆可做完整replay；B类只做即时辅助；严禁复制s_{t+1}。
5. H2当前last500实际同专家命中86.09%（ge2），确定性Actor88.48%，仍有约3-4ms实际/2.2ms确定性优化空间；优先修Critic排序与Actor-Critic一致性，再评估跨专家动作与反事实数据。
