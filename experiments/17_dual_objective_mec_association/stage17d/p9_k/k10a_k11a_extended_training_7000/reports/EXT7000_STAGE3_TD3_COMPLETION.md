# EXT7000 阶段3完成报告：TD3（K10-A / K11-A，Episode 5000→7000）

- 生成时间：2026-12-21 13:34:22；算法：TD3；两组任务：K10-A-7000_td3、K11-A-7000_td3
- 结论：两任务均从原始 Episode 5000 真实断点完整续训至 Episode 7000；合并历史 1..7000 连续且前 5000 行与原始历史逐字节一致；新增 5001..7000 共2000行；检查点已保存并通过 SHA256 核验。

## 任务核验

| 任务 | 合并历史行数 | 前5000行一致 | 新增行数 | 里程碑 5500/6000/6500/7000 | final last.pt Episode7000 | 最大Reward恒等误差 | 最大公式重算误差 |
|---|---|---|---|---|---|---|---|
| K10-A-7000_td3 | 7000 | True | 2000 | all present | not_loaded_stage3 / last==stage7000 True | 6.106e-16 | 7.216e-16 |
| K11-A-7000_td3 | 7000 | True | 2000 | all present | not_loaded_stage3 / last==stage7000 True | 1.166e-15 | 1.166e-15 |

## 检查点路径与 SHA256（完整列表见对应任务 manifest）

| 任务 | 里程碑 | 路径 | SHA256 |
|---|---|---|---|
| K10-A-7000_td3 | 5500 | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K10-A-7000/td3/stage_5500.pt | 41e92d35a8ba5e7ea6134790faacc3cc50c66f9993521161908efefceaf2d920 |
| K10-A-7000_td3 | 6000 | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K10-A-7000/td3/stage_6000.pt | a06b39623f860108e91fbe8289e0e279114dec5ec262f71d18eb6d4be0042260 |
| K10-A-7000_td3 | 6500 | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K10-A-7000/td3/stage_6500.pt | 7634aa98344f45f1647e7c02c58dc019ef3fcb13f4246e2121e426f4486bb215 |
| K10-A-7000_td3 | 7000 | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K10-A-7000/td3/stage_7000.pt | f0fd7145a844c72bb88c8252a6e64ab86cc6244c2bbf55dae5fa88c4f9aefd1f |
| K10-A-7000_td3 | last.pt | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K10-A-7000/td3/last.pt | f0fd7145a844c72bb88c8252a6e64ab86cc6244c2bbf55dae5fa88c4f9aefd1f |
| K11-A-7000_td3 | 5500 | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/td3/stage_5500.pt | 0b0c8fd9a983aa4965325492955c723d17c5f42ecd3e860a726aa2ae5b9ab921 |
| K11-A-7000_td3 | 6000 | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/td3/stage_6000.pt | 29c4aa38dbd6dc2fce1d83c1ffb0460629baef837818799669b9886275e18229 |
| K11-A-7000_td3 | 6500 | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/td3/stage_6500.pt | 6441cf8ca996e60f1b5bb119f4c47dd0db9f315c5afa48e87f60d9704e03b88e |
| K11-A-7000_td3 | 7000 | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/td3/stage_7000.pt | 3f0f39ce78c2a734b31f3fc483eed11b902b0adee2cd5290f82d6e808ed51637 |
| K11-A-7000_td3 | last.pt | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/td3/last.pt | 3f0f39ce78c2a734b31f3fc483eed11b902b0adee2cd5290f82d6e808ed51637 |

## 压缩保存文件（仓库）

| 任务 | 合并7000历史压缩包 | SHA256 | 训练日志压缩包 | SHA256 |
|---|---|---|---|---|
| K10-A-7000_td3 | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_extended_training_7000/data/history_gz/K10-A-7000_td3_history_1_7000.jsonl.gz | 18f6863ed30fe1bbf2565902b48a7f00ff0a71deb5f7c8465ed4f7e08322f2c7 | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_extended_training_7000/data/training_logs/K10-A-7000_td3.log.gz | 3b4ad661c1dd397e584c77ba926bd0878bc4fdc5d1ae088584f6691f9b95d848 |
| K11-A-7000_td3 | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_extended_training_7000/data/history_gz/K11-A-7000_td3_history_1_7000.jsonl.gz | 67448007d89b104c1e71c44b0fdea08b22c1b7e7f548da840ece4ac6b5a5771a | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_extended_training_7000/data/training_logs/K11-A-7000_td3.log.gz | 5c48bdf06bb3fcceab71c514940974549a00776ac0638e0a0ee333ab0b39cb7d |

- 原始 Episode 5000 checkpoint/history 及原始控制实验目录保持未修改（SHA256 与恢复审计基线一致）。
