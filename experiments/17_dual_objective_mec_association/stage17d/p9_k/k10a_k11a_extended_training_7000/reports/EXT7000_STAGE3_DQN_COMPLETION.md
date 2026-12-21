# EXT7000 阶段3完成报告：DQN（K10-A / K11-A，Episode 5000→7000）

- 生成时间：2026-12-21 12:22:44；算法：DQN；两组任务：K10-A-7000_dqn、K11-A-7000_dqn
- 结论：两任务均从原始 Episode 5000 真实断点完整续训至 Episode 7000；合并历史 1..7000 连续且前 5000 行与原始历史逐字节一致；新增 5001..7000 共2000行；检查点已保存并通过 SHA256 核验。

## 任务核验

| 任务 | 合并历史行数 | 前5000行一致 | 新增行数 | 里程碑 5500/6000/6500/7000 | final last.pt Episode7000 | 最大Reward恒等误差 | 最大公式重算误差 |
|---|---|---|---|---|---|---|---|
| K10-A-7000_dqn | 7000 | True | 2000 | all present | not_loaded_stage3 / last==stage7000 True | 1.221e-15 | 1.221e-15 |
| K11-A-7000_dqn | 7000 | True | 2000 | all present | not_loaded_stage3 / last==stage7000 True | 1.277e-15 | 1.277e-15 |

## 检查点路径与 SHA256（完整列表见对应任务 manifest）

| 任务 | 里程碑 | 路径 | SHA256 |
|---|---|---|---|
| K10-A-7000_dqn | 5500 | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K10-A-7000/dqn/stage_5500.pt | 2b08abf523a8a7dfc524bbc9218f8d770bc43f7e1748df1d6a4d721ae1ca06ac |
| K10-A-7000_dqn | 6000 | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K10-A-7000/dqn/stage_6000.pt | f933357611de66ef90df78ae8e590812acbd59150ad00f96f1d984b897be289b |
| K10-A-7000_dqn | 6500 | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K10-A-7000/dqn/stage_6500.pt | 1a9e6563d4718803751e1d23aa73b633cb01d72aa7479c0318eb5054c9fbacba |
| K10-A-7000_dqn | 7000 | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K10-A-7000/dqn/stage_7000.pt | e2c738b309dd1371953ac3e4913b07de5136781f34cd2b9dedf05f5c7e0908bf |
| K10-A-7000_dqn | last.pt | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K10-A-7000/dqn/last.pt | e2c738b309dd1371953ac3e4913b07de5136781f34cd2b9dedf05f5c7e0908bf |
| K11-A-7000_dqn | 5500 | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/dqn/stage_5500.pt | aee91e60f5adcc9f3299871ed930a81d523f4bd38571d32a910436bd3baaa179 |
| K11-A-7000_dqn | 6000 | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/dqn/stage_6000.pt | 79c2659109fa7ba3d461c091df6d83bc4bb8608267851a81019722fd320ad852 |
| K11-A-7000_dqn | 6500 | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/dqn/stage_6500.pt | 101ea54104f9f98d5eb5d7d165b7e2dbff2559ee746e55571569cb5c1dd6de52 |
| K11-A-7000_dqn | 7000 | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/dqn/stage_7000.pt | bc105893bca9eab168992d1e4810d8fe7cacfdbb3557ea54dabd90115dc11aab |
| K11-A-7000_dqn | last.pt | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/dqn/last.pt | bc105893bca9eab168992d1e4810d8fe7cacfdbb3557ea54dabd90115dc11aab |

## 压缩保存文件（仓库）

| 任务 | 合并7000历史压缩包 | SHA256 | 训练日志压缩包 | SHA256 |
|---|---|---|---|---|
| K10-A-7000_dqn | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_extended_training_7000/data/history_gz/K10-A-7000_dqn_history_1_7000.jsonl.gz | a76155caf47ae26734071fd335b3a3813f37942149d0fdecb0baacc7c5482609 | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_extended_training_7000/data/training_logs/K10-A-7000_dqn.log.gz | 2a1ff56299667908e44001901f7c18c59f7bdd63d06b6331abf2c315ab0db466 |
| K11-A-7000_dqn | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_extended_training_7000/data/history_gz/K11-A-7000_dqn_history_1_7000.jsonl.gz | e1d17728cacc9bd27ea9d786972deed4843a01bd6394af5ded53688ad9aa8bce | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_extended_training_7000/data/training_logs/K11-A-7000_dqn.log.gz | b0c36f013cc95309140d2983aa620e2bf718da56073b53d462852b14a1bc696a |

- 原始 Episode 5000 checkpoint/history 及原始控制实验目录保持未修改（SHA256 与恢复审计基线一致）。
