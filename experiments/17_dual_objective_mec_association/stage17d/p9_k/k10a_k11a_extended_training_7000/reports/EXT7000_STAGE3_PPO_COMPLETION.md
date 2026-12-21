# EXT7000 阶段3完成报告：PPO（K10-A / K11-A，Episode 5000→7000）

- 生成时间：2026-12-21 12:45:14；算法：PPO；两组任务：K10-A-7000_ppo、K11-A-7000_ppo
- 结论：两任务均从原始 Episode 5000 真实断点完整续训至 Episode 7000；合并历史 1..7000 连续且前 5000 行与原始历史逐字节一致；新增 5001..7000 共2000行；检查点已保存并通过 SHA256 核验。

## 任务核验

| 任务 | 合并历史行数 | 前5000行一致 | 新增行数 | 里程碑 5500/6000/6500/7000 | final last.pt Episode7000 | 最大Reward恒等误差 | 最大公式重算误差 |
|---|---|---|---|---|---|---|---|
| K10-A-7000_ppo | 7000 | True | 2000 | all present | not_loaded_stage3 / last==stage7000 True | 1.166e-15 | 1.166e-15 |
| K11-A-7000_ppo | 7000 | True | 2000 | all present | not_loaded_stage3 / last==stage7000 True | 7.772e-16 | 7.772e-16 |

## 检查点路径与 SHA256（完整列表见对应任务 manifest）

| 任务 | 里程碑 | 路径 | SHA256 |
|---|---|---|---|
| K10-A-7000_ppo | 5500 | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K10-A-7000/ppo/stage_5500.pt | b19342887bf9dd7ac2f3edbf4bd153fa463c73d9550dc8edd2d000478defbd16 |
| K10-A-7000_ppo | 6000 | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K10-A-7000/ppo/stage_6000.pt | dfe3993bc8f93c6c8a27f2a840c47e3427f3727b4d4cc6e6510a0fc020198a65 |
| K10-A-7000_ppo | 6500 | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K10-A-7000/ppo/stage_6500.pt | 51d0b1c77abe863e56aebeeba4b7c6c6f988618114e21d6b130fca2b7055ce44 |
| K10-A-7000_ppo | 7000 | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K10-A-7000/ppo/stage_7000.pt | b752cd4f8fd3d6a2992f010b6bf8e62c6862b6893433d25d03f3c5011601b401 |
| K10-A-7000_ppo | last.pt | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K10-A-7000/ppo/last.pt | b752cd4f8fd3d6a2992f010b6bf8e62c6862b6893433d25d03f3c5011601b401 |
| K11-A-7000_ppo | 5500 | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/ppo/stage_5500.pt | 083e1ab592265bd014db6d3ca9e512ad77f19042e8b3786ee0014de3f1c4bcb6 |
| K11-A-7000_ppo | 6000 | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/ppo/stage_6000.pt | 2a195f1a4f3db90651be1378b08a6344f2262b48bc8bba9b25359021c719ad35 |
| K11-A-7000_ppo | 6500 | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/ppo/stage_6500.pt | ed3546749acbe4efeb36e60ab58efdc07bf35bf392ffcb30312564b01bb1bcde |
| K11-A-7000_ppo | 7000 | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/ppo/stage_7000.pt | cc171cfedcdde251d196c45197b5f7e9f6d95a8f74dc351427b75c2e30fb09a0 |
| K11-A-7000_ppo | last.pt | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/ppo/last.pt | cc171cfedcdde251d196c45197b5f7e9f6d95a8f74dc351427b75c2e30fb09a0 |

## 压缩保存文件（仓库）

| 任务 | 合并7000历史压缩包 | SHA256 | 训练日志压缩包 | SHA256 |
|---|---|---|---|---|
| K10-A-7000_ppo | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_extended_training_7000/data/history_gz/K10-A-7000_ppo_history_1_7000.jsonl.gz | e4621716149ec7bddb3d6ba846f3772cf5118044973f250e40e948eab912aeff | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_extended_training_7000/data/training_logs/K10-A-7000_ppo.log.gz | fc8b3581f4dce85fc4599100b47a40c6d63660fc259b64b8166c0771de99cfae |
| K11-A-7000_ppo | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_extended_training_7000/data/history_gz/K11-A-7000_ppo_history_1_7000.jsonl.gz | c5e6eb7afff427926407b064f8fad3265e18bc579a3313b4aa75cd14f96584d4 | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_extended_training_7000/data/training_logs/K11-A-7000_ppo.log.gz | 85976f40e6bc84d37fd174eb9140bc0726417a166634fd89078eae0b81af20b4 |

- PPO 说明：两 PPO 任务在 Episode 5600 因用户要求保留 GPU0 空闲便于断点续训而被主动暂停并保存完整断点，之后从自身完整 `last.pt` 恢复续训；恢复次数=1；最终合并历史完整性通过核验（前5000行逐字节一致、5001–7000连续）。

- 原始 Episode 5000 checkpoint/history 及原始控制实验目录保持未修改（SHA256 与恢复审计基线一致）。
