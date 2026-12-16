# Stage 17D-P9-K7-D-SR 最终报告

生成时间：2026-12-16 18:34:26（北京时间 UTC+8）。实验：K7-D-SR（MEC专家闭环导航质量先验消融），在K7-D全部完成后开展；仓库 `JLU-MCNS-MEC/Citynav-mec-rl`，分支 `exp/citynav-mec-fixed50m-topdown`。

## 0. 执行概要与合规

- 未重训/未修改K7-D五DRL、专家权重、159维状态/预测器、MEC部署/通信/计算/覆盖、UAV运动/能量、导航成功判定与最大200步；未覆盖K7-D/K6/K7历史结果。
- 仅新增基于专家闭环SR质量先验的规则驱动关联策略：Max-Quality-SR 与 Weighted05-SR。质量先验来自5×300固定Dev-300独立专家闭环导航评测并冻结；绝不使用Val-Seen/Val-Unseen真实SR作为先验。
- 重要局限：Dev-300 300/300在Stage14专家memmap监督池中，其中294/300属专家梯度训练子集、6/300属专家内部Dev holdout；因此本先验为训练侧质量校准，不是完全独立专家泛化能力；与DRL训练/预测器训练/Val-Seen/Val-Unseen无重叠。详见 `K7D_SR_HISTORY_CONFIG_AUDIT.md`。

## 1. 最终17问逐项回答

### 1. 五种专家各自的独立闭环导航SR是多少？
- 固定Dev-300 N=300（训练侧校准）：Small 139/300=46.33%；Medium 95/300=31.67%；Transformer-S 181/300=60.33%；Transformer-M 150/300=50.00%；Large 166/300=55.33%。

### 2. Dev Macro-F1与闭环SR的专家排名是否一致？
- 不一致。Macro-F1排序：ts(0.6459) > tm(0.6421) > large(0.6395) > small(0.6132) > medium(0.5995)；闭环SR排序：ts(60.33%) > large(55.33%) > tm(50.00%) > small(46.33%) > medium(31.67%)。五专家Spearman秩相关（描述性，不夸大显著性）：0.9000。

### 3. 哪一种专家具有最高的实际闭环导航能力？
- 闭环SR最高：**Transformer-S**（SR 60.33%，成功 181/300，Macro-F1 0.6459）。

### 4. 单步动作预测Macro-F1是否能够准确反映长期导航能力？
- 证据：五专家完整排名并不一致，Spearman=0.9000；Macro-F1最高专家为 ts（0.6459），闭环SR最高专家为 ts（60.33%），两者最高专家相同；虽然最高专家相同，但五专家完整排序仍不一致（tm与large在F1与SR下名次互换），且Macro-F1与闭环SR数值尺度不同。- 结论：单步Macro-F1与长期闭环导航SR并非等价指标，不能简单用Macro-F1准确替代长期闭环能力判断；但本比较仅基于5个专家的描述性结果（Spearman仅作描述），不足以推断统计显著性，也不能仅据此否定二者相关性，需要更大专家集合或受控实验验证。

### 5. Max-Quality-SR是否相比Max-Quality-F1提高了SR？
- val_seen: SR 58.33% → 58.33%（Δ +0.00pp）。
- val_unseen: SR 51.59% → 51.59%（Δ +0.00pp）。

### 6. Max-Quality-SR是否导致累积时延明显改变？
- val_seen: 平均累积E2E 13814 → 13814 ms（Δ +0 ms）；单步平均服务时延 179.3 → 179.3 ms。
- val_unseen: 平均累积E2E 16606 → 16606 ms（Δ +0 ms）；单步平均服务时延 184.9 → 184.9 ms。
- 如最高质量专家在F1与SR先验下相同，Max-Quality-SR与F1在相同可行集和同一随机平局机制下轨迹应一致或近似；此处差异/一致性如实反映在数值中。

### 7. Max-Quality-SR的K7-D平均奖励是否优于Max-Quality-F1？
- val_seen: 0.7541 → 0.7541（Δ +0.0000）。
- val_unseen: 0.7095 → 0.7095（Δ +0.0000）。

### 8. Weighted05-SR是否相比Weighted05-F1获得更好的时延与SR权衡？
- val_seen: SR 57.25% → 55.76%（Δ -1.48pp）；平均累积E2E 8441 → 8587 ms（Δ +145 ms）；平均奖励 0.7979 → 0.7922（Δ -0.0057）；SR加权E2E 14746 → 15398 ms。
- val_unseen: SR 50.28% → 50.74%（Δ +0.46pp）；平均累积E2E 9685 → 10081 ms（Δ +396 ms）；平均奖励 0.7661 → 0.7640（Δ -0.0021）；SR加权E2E 19261 → 19867 ms。
- 权衡是否“更好”以统一K7-D奖励和SR/E2E联合指标判断；如果SR/E2E未同时改善，则不能称为整体更优；详见 `K7D_F1_VS_SR_ABLATION_REPORT.md`。

### 9. 基于SR的质量先验是否改善了Val-Unseen上的泛化效果？
- Val-Unseen Max-Quality-SR vs Max-Quality-F1: ΔSR +0.00pp，Δ平均奖励 +0.0000，Δ平均累积E2E +0 ms；对应Val-Seen ΔSR +0.00pp，Δ奖励 +0.0000。
- Val-Unseen Weighted05-SR vs Weighted05-F1: ΔSR +0.46pp，Δ平均奖励 -0.0021，Δ平均累积E2E +396 ms；对应Val-Seen ΔSR -1.48pp，Δ奖励 -0.0057。
- 结论：本实验中未观察到SR先验带来一致的Val-Unseen泛化改善。Max-Quality-SR相对Max-Quality-F1在两集完全一致（ΔSR +0.00pp，Δ平均奖励 +0.0000，ΔE2E +0 ms；因最高专家相同且平局随机机制一致）；Weighted05-SR相对Weighted05-F1在Val-Unseen ΔSR +0.46pp、Δ平均奖励 -0.0021、ΔE2E +396 ms，而在Val-Seen ΔSR -1.48pp、Δ平均奖励 -0.0057、ΔE2E +145 ms；两策略均未在统一K7-D奖励/E2E上取得稳定改善，且Seen/Unseen方向不一致，因此当前证据不支持SR质量先验改善了Val-Unseen泛化效果。

### 10. 五种DRL能否超过新增的两个基于SR的规则驱动策略？
- val_seen: 最优DRL DDPG 平均奖励 0.7618、SR 43.07%、E2E 7703 ms；Max-Quality-SR 0.7541/58.33%/13814 ms；Weighted05-SR 0.7922/55.76%/8587 ms。 DRL中超过Max-Quality-SR奖励的数量 3/5，超过Weighted05-SR奖励的数量 0/5。
- val_unseen: 最优DRL DDPG 平均奖励 0.7441、SR 41.30%、E2E 9122 ms；Max-Quality-SR 0.7095/51.59%/16606 ms；Weighted05-SR 0.7640/50.74%/10081 ms。 DRL中超过Max-Quality-SR奖励的数量 5/5，超过Weighted05-SR奖励的数量 0/5。

### 11. 五种DRL与五种固定策略中，哪一种获得最高奖励？
val_seen: Weighted05-F1（0.7979）；val_unseen: Min-Latency（0.7709）。

### 12. 哪一种具有最高SR？
val_seen: Max-Quality-F1、Max-Quality-SR（并列，58.33%）；val_unseen: Max-Quality-F1、Max-Quality-SR（并列，51.59%）。

### 13. 哪一种具有最低平均累积时延？
val_seen: TD3（6324 ms）；val_unseen: Min-Latency（6076 ms）。

### 14. 哪一种具有最低SR加权平均累积时延？
val_seen: Min-Latency（13327 ms）；val_unseen: Min-Latency（14689 ms）。

### 15. 五种DRL是否真正利用了预测器和状态空间提供的额外信息？
- 证据：五DRL使用包含预测器动作概率/一致性/分歧与质量先验的159维状态，而五种固定规则只使用当前候选表（专家质量先验/时延）与可行性掩码；val_seen 最优DRL奖励 0.7618 vs 最优固定策略 0.7979、最优DRL SR 52.40% vs 固定 58.33%；val_unseen 最优DRL奖励 0.7441 vs 最优固定策略 0.7709、最优DRL SR 46.74% vs 固定 51.59%。
- 判断：若DRL在闭环指标上普遍低于不读取159维状态的固定规则，则在本K7-D设置下没有证据表明DRL真正有效利用了预测器/状态额外信息（至少未能转化为更高闭环奖励/SR/更低E2E）；若要声称DRL利用了这些信息，需要状态消融或预测器消融的受控实验，本实验不能单独证明因果。

### 16. 现有DRL状态空间中的质量先验是否有必要由Macro-F1替换为闭环SR？
- 本实验仅研究固定规则的质量先验替换，未重训DRL，因此不能直接声称替换DRL状态空间质量先验会改善DRL。证据：
  - 专家排名Macro-F1 vs SR不一致；固定策略 Max-Quality-SR相对Max-Quality-F1 在两个split的Δ奖励分别为 +0.0000 / +0.0000，Weighted05-SR相对Weighted05-F1分别为 -0.0057 / -0.0021。
  - 若SR先验未在固定策略上带来一致改善且排名相近/最高专家相同，则目前必要性证据不足；若带来明显改善且排名变化，则值得进一步验证。无论固定策略结果如何，DRL状态空间替换会改变训练分布，需独立状态消融实验才能确认，不能在当前实验中直接推断。
  - 明确结论：本次固定策略结果显示 Max-Quality-SR 与 Max-Quality-F1 在两集完全一致（Δ奖励均为 +0.0000 / +0.0000），Weighted05-SR 相对 Weighted05-F1 的Δ奖励为 -0.0057 / -0.0021（均为负）且SR/E2E变化方向不一致；同时最高专家相同（ts），且先验校准集与专家训练存在重叠。因此，目前没有证据支持有必要立即将DRL状态空间质量先验由Macro-F1替换为闭环SR，必要性证据不足。

### 17. 后续是否值得增加基于SR质量先验的新状态空间消融实验？
- 明确结论：基于本次实验结果，暂不建议直接开展替换DRL状态空间质量先验的大规模重训消融，优先级较低。建议先：(1) 在真正独立、无专家训练重叠的校准集上复测五专家闭环SR；(2) 开展小规模状态/预测器消融诊断；(3) 若复测与诊断显示一致且可复现的收益，再以独立预注册实验研究将159维状态中的Macro-F1质量先验通道替换为冻结SR先验（只能新增实验并重训DRL，不得覆盖当前K7-D checkpoint）。任何后续实验均需披露先验校准集独立性局限。

## 2. 交付与验证索引

- 专家先验：`K7D_EXPERT_CLOSED_LOOP_EVALUATION.md`、`K7D_EXPERT_QUALITY_PRIOR_REPORT.md`、`K7D_EXPERT_SR_BASELINE_REPORT.md`、`K7D_EXPERT_QUALITY_PRIOR_COMPARISON.csv`、`K7D_EXPERT_SR_PRIOR.json`、`K7D_EXPERT_SR_MANIFEST.json`、`../plots/K7D_EXPERT_SR_VS_MACRO_F1.png/.pdf`。
- 新策略：`K7D_SR_BASELINE_CODE_AUDIT.md`、`K7D_SR_BASELINE_UNIT_TEST_REPORT.md`、`K7D_SR_BASELINE_EFFECTIVE_CONFIG.md`、`../scripts/k7d_sr_eval.py`、`../tests/test_new_policies.py`。
- Val结果：`K7D_SR_VAL_SEEN_RESULTS.md`、`K7D_SR_VAL_UNSEEN_RESULTS.md`、`K7D_SR_F1_VS_SR_ABLATION_REPORT.md`、`K7D_TEN_METHODS_COMPARISON_REPORT.md`、`K7D_SR_REWARD_CORRECTNESS_AUDIT.md`、`K7D_SR_REUSE_VERIFICATION.md`、`K7D_SR_SELECTION_FAILURE_ANALYSIS.csv`及各CSV/图。
- 清单：`K7D_SR_COMPLETION_MANIFEST.json`；历史K7-D结果未覆盖。

