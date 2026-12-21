# EXT7000 阶段3完成报告：DDPG（K10-A / K11-A，Episode 5000→7000）

- 生成时间：2026-12-21 12:23:09；算法：DDPG；两组任务：K10-A-7000_ddpg、K11-A-7000_ddpg
- 结论：两任务均从原始 Episode 5000 真实断点完整续训至 Episode 7000；合并历史 1..7000 连续且前 5000 行与原始历史逐字节一致；新增 5001..7000 共2000行；检查点已保存并通过 SHA256 核验。

## 任务核验

| 任务 | 合并历史行数 | 前5000行一致 | 新增行数 | 里程碑 5500/6000/6500/7000 | final last.pt Episode7000 | 最大Reward恒等误差 | 最大公式重算误差 |
|---|---|---|---|---|---|---|---|
| K10-A-7000_ddpg | 7000 | True | 2000 | all present | not_loaded_stage3 / last==stage7000 True | 9.437e-16 | 9.437e-16 |
| K11-A-7000_ddpg | 7000 | True | 2000 | all present | not_loaded_stage3 / last==stage7000 True | 8.882e-16 | 9.437e-16 |

## 检查点路径与 SHA256（完整列表见对应任务 manifest）

| 任务 | 里程碑 | 路径 | SHA256 |
|---|---|---|---|
| K10-A-7000_ddpg | 5500 | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K10-A-7000/ddpg/stage_5500.pt | d2a73e4248ce5bfddd57c17e3ce9f7c69def4b98430fa9de19bfd250472fdc4c |
| K10-A-7000_ddpg | 6000 | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K10-A-7000/ddpg/stage_6000.pt | eadc61771b8fdc117d3ece4be51fe600d01fea062e4405271844b48ea2d5cccb |
| K10-A-7000_ddpg | 6500 | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K10-A-7000/ddpg/stage_6500.pt | d68c0f4bea7d0634307201eddafd6fa73977b20c825e5e6e486642eaff7bcf3f |
| K10-A-7000_ddpg | 7000 | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K10-A-7000/ddpg/stage_7000.pt | 05c25c2c060aa3cbc0f9c69513b4c818c5d3f94e98aef57b7657a963194e5fec |
| K10-A-7000_ddpg | last.pt | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K10-A-7000/ddpg/last.pt | 05c25c2c060aa3cbc0f9c69513b4c818c5d3f94e98aef57b7657a963194e5fec |
| K11-A-7000_ddpg | 5500 | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/ddpg/stage_5500.pt | fc4a6f978b172ed4fa693649c369bd2bfdab5e99b8e87271e5a5cb66a1df4e06 |
| K11-A-7000_ddpg | 6000 | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/ddpg/stage_6000.pt | 5991cd18250e72ce0be867be7a9c766881abedb3896b28743fe4b97d8e0fe169 |
| K11-A-7000_ddpg | 6500 | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/ddpg/stage_6500.pt | 30a2e875cfdc229c4b1a4875082482fb55f5a845ad170f7c2ae7aa604b5b7166 |
| K11-A-7000_ddpg | 7000 | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/ddpg/stage_7000.pt | 0e0378f47317fb1a984dd725c919411047458342d6b6a71290aaf75b5ba9b698 |
| K11-A-7000_ddpg | last.pt | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/ddpg/last.pt | 0e0378f47317fb1a984dd725c919411047458342d6b6a71290aaf75b5ba9b698 |

## 压缩保存文件（仓库）

| 任务 | 合并7000历史压缩包 | SHA256 | 训练日志压缩包 | SHA256 |
|---|---|---|---|---|
| K10-A-7000_ddpg | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_extended_training_7000/data/history_gz/K10-A-7000_ddpg_history_1_7000.jsonl.gz | 1b887afee59230bbf08bac0d8ee8c0e53b82178bda2418d8dabcc8b370b76b66 | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_extended_training_7000/data/training_logs/K10-A-7000_ddpg.log.gz | 04698a4ae510acf03d055825cdef813047303cd3628946bb1823385b2d6cefb4 |
| K11-A-7000_ddpg | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_extended_training_7000/data/history_gz/K11-A-7000_ddpg_history_1_7000.jsonl.gz | cfcbbf1532d8416b199f8bfd90b5dc4f673950c8dedc8c7a2cfdfbe3d33c6092 | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_extended_training_7000/data/training_logs/K11-A-7000_ddpg.log.gz | 8dfad838da8c3bfaf0ab596aa659497d981b913a116409688c80120342a1a793 |

- 原始 Episode 5000 checkpoint/history 及原始控制实验目录保持未修改（SHA256 与恢复审计基线一致）。
