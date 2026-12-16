# K7-D-SR 专家闭环导航SR基线报告


## 1. 任务集独立性与重叠披露

- Dev-300 300/300位于Stage14专家memmap监督池(18,521)；其中294/300属于专家梯度训练子集(18,151)，6/300属于专家内部2% Dev holdout(370)。因此本次得到的是**训练侧质量校准**结果，不是完全独立的专家泛化能力测试；所有五种专家使用同一300条任务；Dev-300与DRL train1000、部署预测器训练任务、K4-A/K4-B、Val-Seen、Val-Unseen均0重叠。
- 未发现既有合适的独立固定300条专家验证任务集（K4-A 293/300、K4-B 491/500与专家训练重叠；Stage14内部Dev370用于checkpoint选择且与DRL训练/预测器任务有重叠）。按任务书允许的回退方案采用固定Dev-300作为质量校准集，并明确标注该局限。
- 未使用Val-Seen或Val-Unseen真实SR作为先验；历史Stage14 Val-Seen闭环结果仅存档不用于先验。

## 2. 五专家结果（N=300）

| 专家 | 成功数/300 | 闭环SR | 平均步数 | 成功平均步数 | 失败平均步数 | Premature STOP | OOB | Collision | Step-Cap | 最终导航误差均值 m | OSR | SPL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Small (small) | 139/300 | 46.33% | 53.2 | 39.7 | 65.0 | 7.00% | 44.33% | 0.00% | 2.33% | 84.5 | 47.33% | 0.4346 |
| Medium (medium) | 95/300 | 31.67% | 46.1 | 28.5 | 54.3 | 1.67% | 66.67% | 0.00% | 0.00% | 94.1 | 33.67% | 0.3162 |
| Transformer-S (ts) | 181/300 | 60.33% | 66.3 | 46.7 | 96.1 | 6.33% | 24.33% | 0.00% | 9.00% | 71.1 | 60.67% | 0.5329 |
| Transformer-M (tm) | 150/300 | 50.00% | 71.5 | 45.1 | 98.0 | 5.00% | 32.67% | 0.00% | 12.33% | 85.1 | 51.67% | 0.4415 |
| Large (large) | 166/300 | 55.33% | 65.8 | 47.9 | 87.9 | 7.00% | 29.67% | 0.00% | 8.00% | 72.0 | 57.67% | 0.4855 |

## 3. Macro-F1 与闭环SR对比及排名分析

| 专家 | Checkpoint SHA256(前16位) | Dev Macro-F1 | F1排名 | 闭环SR | SR排名 | 排名变化(F1→SR) |
|---|---|---:|---:|---:|---:|---:|
| Small | `7c683276568610e8` | 0.6132 | #4 | 0.4633 | #4 | 0 |
| Medium | `ed025abc40ebc56f` | 0.5995 | #5 | 0.3167 | #5 | 0 |
| Transformer-S | `92f7e9caf135ee8c` | 0.6459 | #1 | 0.6033 | #1 | 0 |
| Transformer-M | `2adda2fd88f3eb4c` | 0.6421 | #2 | 0.5000 | #3 | -1 |
| Large | `3296183d2426ba16` | 0.6395 | #3 | 0.5533 | #2 | +1 |

- 排名是否完全一致：**否**；五种专家Spearman秩相关（描述性，不夸大显著性）：**0.9000**。
- Macro-F1最高专家：**Transformer-S**（0.6459）；闭环SR最高专家：**Transformer-S**（60.33%）。
- Small闭环SR 46.33% 对比 TS/TM/Large 的 60.33%/50.00%/55.33%；TS/TM/Large之间SR范围 50.00%–60.33%（最大差 10.33 pp）。
- 单步Macro-F1与闭环SR排名差异及“F1较高但闭环SR较低”的具体专家见上表排名变化（如存在负排名变化即该现象）。相关性仅基于5个点，仅作描述性分析。

## 4. 冻结质量先验

- `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k7_reward_mechanism_ablation/k7d_sr/reports/K7D_EXPERT_SR_PRIOR.json`（SHA256 `a6e3f1ec39b6d79d6c11c410dfc07f9c1ba3b3eac8ec6a86f674cc353228f914`）已生成并冻结，包含每专家checkpoint/SHA256、原Macro-F1、新闭环SR/Q_SR、校准任务集、任务数、任务清单SHA256与生成时间。后续Max-Quality-SR与Weighted05-SR只读该冻结文件，不得动态修改。
- 本结果衡量的是专家自身导航能力先验，不是MEC通信/资源约束下的端边协同系统性能。


## 文件
- 逐任务journal：`/data/citynav_mec/runs/p9_k/k7d_sr/expert_eval/dev300/{expert}/journal.jsonl`（repo含精简CSV见K7D_SR_VAL基础输出）。
- 先验JSON：`K7D_EXPERT_SR_PRIOR.json`；清单：`K7D_EXPERT_SR_MANIFEST.json`；CSV：`K7D_EXPERT_QUALITY_PRIOR_COMPARISON.csv`。
- 图：`../plots/K7D_EXPERT_SR_VS_MACRO_F1.png/.pdf`。
