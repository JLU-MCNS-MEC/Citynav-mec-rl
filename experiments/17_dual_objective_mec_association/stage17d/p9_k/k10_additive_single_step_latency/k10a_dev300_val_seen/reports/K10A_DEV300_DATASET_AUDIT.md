# K10-A Dev-300 数据集与任务清单核查

生成时间：2026-12-19 16:27:08。

Dev-300 任务文件：`/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k6_reward_weight_ablation/diagnostics/configs/dev300_manifest.json`，文件 SHA256 `a1477d253c240bdcc283331ba735cc93f4b701e5c07f38afb23c71d428c1e239`，共 300 条任务，唯一 ID 300 条，任务 ID 顺序 SHA256 `177618dc50923d2fce93b6e693d8fdc6eb2addff706d22c040194d6f82b9983a`。任务来源为项目既有固定 Dev-300 清单（make_dev300.py 从 citynav_train_seen.json 中排除 DRL train1000、Val-Seen、K4-A 诊断任务及 K4-B 任务后按地图×起终点距离四分位分层抽样，seed 20261214），全部 45 个候选 checkpoint 使用完全相同的 300 条任务与相同任务顺序。

Val-Seen 任务文件：`/home/zhangty/workspaces/Citynav-mec-rl/experiments/06_closed_loop_success_rate/results/seed42/manifest.json`，文件 SHA256 `2da3781677e1376c7ff37ee029956c3a8d54aa0a85f81feca5858fe611123446`，筛选 split=val_seen 后共 2498 条任务，唯一 ID 2498 条，任务 ID 顺序 SHA256 `6dad0740bad5f6b796d91d894bd6e7cc70e468b5f7d389df323389410967acfa`，保持 manifest 原始顺序。

重叠核查：Dev-300 与 Val-Seen 任务 ID 重合 0 条；Dev-300 与 DRL 训练 train1000 重合 0 条。Dev-300 不是 Val-Seen 的子集，Dev-300 与 Val-Seen 无任务重叠，且 Dev-300 与 DRL 训练任务无重叠；未根据测试结果重新构造开发集。

历史协议既有重叠（如实记录，本次不修改历史划分）：Val-Seen 与 DRL train1000 按任务 ID 重合 113 条（与 K7D_SR_TASK_OVERLAP_AUDIT 一致）；Dev-300 与 Val-Unseen 按任务 ID 重合 14 条（与历史审计一致）；Val-Seen 与 Dev-300 为 0 重合。
Dev-300 与 K4-A 诊断任务重合 0 条；与 K4-B 训练任务重合 0 条。

说明：Dev-300 曾用于 K7-D-SR 的 MEC 专家闭环 SR 先验校准，该校准集与专家 Stage14 训练任务存在 294/300 重合、与专家内部 Dev 存在 6/300 重合（与 Val-Seen/Val-Unseen 无重合）；这是专家质量先验的数据来源局限，不在本次 DRL 模型训练中使用，也不用于 checkpoint 筛选。

结论：任务集核查 PASS；Dev-300 300 条唯一任务、Val-Seen 2498 条唯一任务，任务顺序固定并已记录 SHA256。
