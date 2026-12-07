# Stage 14 Checkpoint 恢复审计

日期：2026-12-07
范围：五种 MEC 专家（Small-R3、Medium、Transformer-S、TM-R3、Large-R4）的
`best.pt` / `last.pt` / 任何完整训练 checkpoint。

## 1. 搜索范围与方法

只访问 zhangty 有权访问的位置，不读取其他用户个人目录：

```
/home/zhangty
/data/zhangty
/data/citynav_mec            (本次新建)
/mnt/mcns-nas/zhangty        (本次新建)
/data/datasets               (共享只读)
Git 跟踪文件 / Git LFS / 全部 Git 历史对象
```

检查项：文件名、大小、SHA256、epoch、参数量、架构可加载性、RNG/优化器/
scheduler 是否齐全。`training_history.jsonl`、`best_epoch.json`、`config.json`、
SHA256 清单**都不是权重**，不能用于恢复参数。

## 2. 搜索结果

| 位置 | 结果 |
|---|---|
| `/home/zhangty` | 仅 Stage 16 DRL 的 `final.pt`/`checkpoint.pt`（0.35–1.06 MB，DQN/PPO/SAC/DDPG/TD3 Agent），**不是 MEC 专家** |
| `/data/zhangty` | 空 |
| `/data/citynav_mec` | 仅本次生成的测试 checkpoint（合成 Small，非训练结果） |
| `/mnt/mcns-nas/zhangty` | 空 |
| `/data/datasets` | 无模型权重 |
| Git 跟踪文件 | 11 个 Stage 16 DRL `.pt`，无 Stage 14 权重 |
| Git LFS | 0 个文件；无 `.gitattributes` |
| Git 历史 | 无 `.ply` / `.tif` / Stage 14 `.pt` 对象 |

**结论：本机没有任何可恢复的 Stage 14 专家权重。**

## 3. 历史期望权重（仅作为核对基准）

| 模型 | 历史 best.pt 路径（旧服务器） | SHA256 前缀 | params | best epoch | Dev F1 |
|---|---|---|---:|---:|---:|
| Small-R3 | `/mnt/hdd2t/workspaces/Citynav-mec-rl-fixed50m/experiments/14_mec_expert_retraining/small_r3_original_architecture/checkpoints/Small-R3/best.pt` | `b875e5a8` | 2,239,236 | 16 | 0.6107223 |
| Medium | `.../14_mec_expert_retraining/checkpoints/Medium/best.pt` | `68f9250f` | 166,011,908 | 15 | 0.6025219 |
| Transformer-S | `.../stability_revision/runs/ts/seed42/checkpoints/best.pt` | `9f959616` | 211,181,060 | 16 | 0.6499585 |
| TM-R3 | `.../tm_r3_lr_continuation/runs/tm/seed42/checkpoints/best.pt` | `abbfbfe8` | 498,567,684 | 15 | 0.6407195 |
| Large-R4 | `.../large_r4_lr_continuation/runs/large/seed42/checkpoints/best.pt` | `6dce35bc` | 1,034,877,444 | 16 | 0.6304786 |

历史记录完整保留了 config、逐 epoch history、best_epoch、Val-Seen 汇总和 SHA，
足以构建逐 epoch 对比表；但**没有权重本身**，无法做 SHA 逐字节核对。

## 4. 旧服务器可复制路径（推荐，若仍可访问）

旧迁移文档（`docs/M0_NEW_SERVER_CHECK_2026-10-31.md`）记录了原始资产：

```
tenant2@<old-host>:/mnt/hdd2t/workspaces/Citynav-mec-rl-fixed50m/experiments/14_mec_expert_retraining/...
tenant2@<old-host>:/mnt/hdd8t/Citynav-MEC/DATA/rgbd/                  # 3.4 GB, 34 maps
tenant2@<old-host>:/mnt/hdd8t/Workspace/DATA/SensatUrban_Dataset/ply/train/  # full PLY
```

若旧机器可达，复制 `best.pt` 可跳过重训；若不可达，按下述结论重新训练。

## 5. 结论与处理

1. **五种模型全部需要重新训练**：
   - Small-R3 / Medium：从头训练；
   - Transformer-S / TM-R3 / Large-R4：重新执行 2-epoch 稳定性初始化，
     再从该 checkpoint 执行正式续训（历史流程不允许跳过）。
2. 不直接恢复旧 P9-F/P9-G DRL checkpoint：新专家池权重 SHA 与旧 P4 不同，
   Agent 环境状态已变，必须重新训练（见 `STAGE17_P9_FG_RESTART_PLAN.md`）。
3. 训练脚本的断点能力已审计：
   - `train_expert.py`（Small/Medium）：保存并恢复 model/optimizer/scheduler/
     epoch/global_step/RNG；`--resume` 可用。
   - `train_stable.py`（TS/TM/Large）：保存并恢复 model/optimizer/best/
     global_step/RNG；**不恢复 scheduler**。TS 的 OneCycle 续训按剩余 epoch
     新建周期（历史即如此）；TM/Large 用 `--sched-offset-steps` 显式续接
     cosine。TS 中断后不能无损续训，需从 2-epoch checkpoint 重跑续训阶段。
4. 每个 `best.pt` 训练后必须用
   `retrain_2026_12/scripts/verify_checkpoint.py` 校验架构/参数量/SHA；
   `last.pt` 还必须包含 optimizer/scheduler/RNG。
