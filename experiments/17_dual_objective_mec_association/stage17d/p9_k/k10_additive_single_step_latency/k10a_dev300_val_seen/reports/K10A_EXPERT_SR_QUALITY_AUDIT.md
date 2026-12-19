# K10-A 专家闭环导航 SR 质量先验审计

生成时间：2026-12-19 16:31:57。冻结质量表：`/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k7_reward_mechanism_ablation/k7d_sr/reports/K7D_EXPERT_SR_PRIOR.json`，SHA256 `a6e3f1ec39b6d79d6c11c410dfc07f9c1ba3b3eac8ec6a86f674cc353228f914`，frozen=True，no_val_seen_or_val_unseen_used=True，公式 `Q_SR(m)=sum_i S_{i,m}/N`，N=300（固定 Dev-300 校准任务）。校准任务 manifest SHA256 `a1477d253c240bdcc283331ba735cc93f4b701e5c07f38afb23c71d428c1e239`。

质量表不是从 Val-Seen 或 Val-Unseen 的本次结果统计得到，也未在本次实验中使用 Val-Seen/Val-Unseen 重新计算或优化质量表；它来自 K7-D-SR 阶段基于固定 Dev-300 校准集完成的各 MEC 专家单独闭环导航 SR 评测。需要明确的数据来源局限：该 Dev-300 校准集与专家 Stage14 梯度训练子集重合 294/300、与专家内部 Dev holdout 重合 6/300（与 Val-Seen/Val-Unseen 无 ID 重合），因此专家质量先验是训练侧校准能力，不是完全独立的专家泛化测试；绝对数值解读时需注意这一先验来源限制。

Small（small）：闭环导航成功 139/300，Q_SR=0.463333333333（约 46.33%），checkpoint `/data/citynav_mec/runs/stage14/small_r3/checkpoints/Small-R3/best.pt`，先验 checkpoint SHA256 `7c683276568610e8beb1119655ce368d95ba888ac4e6d6707e3df07f2a214c7b`，当前文件 SHA256 `7c683276568610e8beb1119655ce368d95ba888ac4e6d6707e3df07f2a214c7b`，SHA 一致=True。

Medium（medium）：闭环导航成功 95/300，Q_SR=0.316666666667（约 31.67%），checkpoint `/data/citynav_mec/runs/stage14/medium/checkpoints/Medium/best.pt`，先验 checkpoint SHA256 `ed025abc40ebc56f8a35fa182073373fc4feed7143c3072da680bd54a4e9c2a9`，当前文件 SHA256 `ed025abc40ebc56f8a35fa182073373fc4feed7143c3072da680bd54a4e9c2a9`，SHA 一致=True。

Transformer-S（ts）：闭环导航成功 181/300，Q_SR=0.603333333333（约 60.33%），checkpoint `/data/citynav_mec/runs/stage14/ts_ext/ts/seed42/checkpoints/best.pt`，先验 checkpoint SHA256 `92f7e9caf135ee8c2a5cc19b219b19ec3e619730abb3a764b85dde88eb37e938`，当前文件 SHA256 `92f7e9caf135ee8c2a5cc19b219b19ec3e619730abb3a764b85dde88eb37e938`，SHA 一致=True。

Transformer-M（tm）：闭环导航成功 150/300，Q_SR=0.500000000000（约 50.00%），checkpoint `/data/citynav_mec/runs/stage14/tm_r3/tm/seed42/checkpoints/best.pt`，先验 checkpoint SHA256 `2adda2fd88f3eb4c79d27acc7ae2c5410be4a6bbf2bf26d1f8c5446f3b292fe9`，当前文件 SHA256 `2adda2fd88f3eb4c79d27acc7ae2c5410be4a6bbf2bf26d1f8c5446f3b292fe9`，SHA 一致=True。

Large（large）：闭环导航成功 166/300，Q_SR=0.553333333333（约 55.33%），checkpoint `/data/citynav_mec/runs/stage14/large_r4/large/seed42/checkpoints/best.pt`，先验 checkpoint SHA256 `3296183d2426ba16a6d037fd69e17c3b06190140ceb54ebd8507d80805a38d0b`，当前文件 SHA256 `3296183d2426ba16a6d037fd69e17c3b06190140ceb54ebd8507d80805a38d0b`，SHA 一致=True。

策略公式记录（严格复用 K7-D-SR 实现，未自行发明新公式）：Min-Latency 每一步在当前可行 MEC 集合中选择 d_coll_ms 最小的 MEC（`argmin d_m,t`）；Max-Quality-SR 每一步在当前可行集合中选择 `Q_SR` 最高的 MEC，多个并列最高质量时采用纯最大质量并列机制：按 sha256(seed=42|task_id|decision_step) 生成独立随机数在并列节点中均匀选择，不引入最低时延或其它二次排序条件；Weighted05-SR 每一步在当前可行集合中计算 `q_norm=(Q_SR-min Q)/(max Q-min Q)`（分母为 0 时取 0）、`d_norm=(d-min d)/(max d-min d)`（分母为 0 时取 0），联合效用 `0.5*q_norm + 0.5*(1-d_norm)` 取最大值，完全并列时取可行列表中最先出现节点；Min-Latency 完全并列时取可行列表中首个最小节点。

结论：专家闭环 SR 质量表来源、SHA256、五类专家能力表征与 Max-Quality-SR/Weighted05-SR 公式均已核验，质量表未使用 Val-Seen/Val-Unseen 结果生成，未使用 Macro-F1、单步分类准确率、参数量、FLOPs 替代闭环 SR；本次离线复用未修改质量表。
