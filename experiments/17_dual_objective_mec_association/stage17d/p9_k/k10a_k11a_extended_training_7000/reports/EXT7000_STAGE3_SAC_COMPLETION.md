# EXT7000 阶段3完成报告：SAC（K10-A / K11-A，Episode 5000→7000）

- 生成时间：2026-12-21 12:53:45；算法：SAC；两组任务：K10-A-7000_sac、K11-A-7000_sac
- 结论：两任务均从原始 Episode 5000 真实断点完整续训至 Episode 7000；合并历史 1..7000 连续且前 5000 行与原始历史逐字节一致；新增 5001..7000 共2000行；检查点已保存并通过 SHA256 核验。

## 任务核验

| 任务 | 合并历史行数 | 前5000行一致 | 新增行数 | 里程碑 5500/6000/6500/7000 | final last.pt Episode7000 | 最大Reward恒等误差 | 最大公式重算误差 |
|---|---|---|---|---|---|---|---|
| K10-A-7000_sac | 7000 | True | 2000 | all present | not_loaded_stage3 / last==stage7000 True | 6.661e-16 | 7.772e-16 |
| K11-A-7000_sac | 7000 | True | 2000 | all present | not_loaded_stage3 / last==stage7000 True | 6.661e-16 | 6.661e-16 |

## 检查点路径与 SHA256（完整列表见对应任务 manifest）

| 任务 | 里程碑 | 路径 | SHA256 |
|---|---|---|---|
| K10-A-7000_sac | 5500 | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K10-A-7000/sac/stage_5500.pt | a4d408b2453975eb6dfb2853d995cea380894aaaefd4a4764ee048e9963b7373 |
| K10-A-7000_sac | 6000 | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K10-A-7000/sac/stage_6000.pt | 43e0fda12961009d707e7c7209b29dfb2aed52886fb9860d1a198d552dea9972 |
| K10-A-7000_sac | 6500 | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K10-A-7000/sac/stage_6500.pt | 75261de93aca60ea4b46e2189bfcc5a5921991be482e570341320e847f77e612 |
| K10-A-7000_sac | 7000 | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K10-A-7000/sac/stage_7000.pt | 11e21eadd20ad5407f099a4bf155353c8df9aa30efccba17c62f9a7a026232a3 |
| K10-A-7000_sac | last.pt | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K10-A-7000/sac/last.pt | 11e21eadd20ad5407f099a4bf155353c8df9aa30efccba17c62f9a7a026232a3 |
| K11-A-7000_sac | 5500 | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/sac/stage_5500.pt | bf1de44ea50244db415d0709ba2097a44e3c7be96d2e0b21810647412caa5e0d |
| K11-A-7000_sac | 6000 | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/sac/stage_6000.pt | 6cedc02cfb154216547793b8a871bebb934b4204d96b853e19d5c8cd32098716 |
| K11-A-7000_sac | 6500 | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/sac/stage_6500.pt | 98c62023d6f63b06b48ed31637c006917b7166b9501a5c1f1f1c60835c82edc1 |
| K11-A-7000_sac | 7000 | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/sac/stage_7000.pt | 9f1d45046988297bc278a24ab0d3fec6c28eb7274caacbdbcab41bb9db58d59d |
| K11-A-7000_sac | last.pt | /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/sac/last.pt | 9f1d45046988297bc278a24ab0d3fec6c28eb7274caacbdbcab41bb9db58d59d |

## 压缩保存文件（仓库）

| 任务 | 合并7000历史压缩包 | SHA256 | 训练日志压缩包 | SHA256 |
|---|---|---|---|---|
| K10-A-7000_sac | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_extended_training_7000/data/history_gz/K10-A-7000_sac_history_1_7000.jsonl.gz | 1b90de1cb8cd4fff25de962cee6322f02444840c972f41aac89f8b36b8e8726c | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_extended_training_7000/data/training_logs/K10-A-7000_sac.log.gz | 7062d73bf28cd0ce06319bcced7c825c724a7acc85f24eb6aea4b1037af887ea |
| K11-A-7000_sac | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_extended_training_7000/data/history_gz/K11-A-7000_sac_history_1_7000.jsonl.gz | f6d6b23dae29483a2b2a3d730f4cf4b3b5e34c732b1eb870ade017adfd050dd4 | /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_extended_training_7000/data/training_logs/K11-A-7000_sac.log.gz | 3c7464e3e8a940844c6b8a16e4f63066a2aaec3d588e6110c556bf180a15d88c |

- 原始 Episode 5000 checkpoint/history 及原始控制实验目录保持未修改（SHA256 与恢复审计基线一致）。
