# Stage 14 五模型重训配置矩阵

日期：2026-12-07
代码基：`exp/citynav-mec-fixed50m-topdown` @ `35e9e540f`
新产物目录：`/data/citynav_mec/runs/stage14/<model>/`（历史 `results/`、`checkpoints/` 不写入）

## 1. 总表

| 项 | Small-R3 | Medium | Transformer-S | TM-R3 | Large-R4 |
|---|---|---|---|---|---|
| 架构 | SmallMEC4 `d=256, dropout=0.1` | MediumPreset | TransformerPreset `d=1408,L=8,H=8,ffn_gc=4224,ffn_fusion=5376` | TransformerM12Fix `d=2048,L=10,H=16,ffn=7424` | TransformerPreset `d=2560,L=12,H=16,ffn_gc=10240,ffn_fusion=10240` |
| 参数量 | **2,239,236** | **166,011,908** | **211,181,060** | **498,567,684** | **1,034,877,444** |
| FLOPs | 0.004473 G | 14.9785 G | 39.6711 G | 100.0254 G | 199.7240 G |
| 初始化 | scratch | scratch | 2-ep stability → continuation | 2-ep stability → continuation | 2-ep stability → continuation |
| Optimizer | AdamW | AdamW | AdamW | AdamW | AdamW |
| Weight decay | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 |
| LR | **3e-4** | **3e-4** | **5e-5** | stability 5e-5 → cosine **5e-6 → 5e-7** | stability 5e-5 → cosine **5e-6 → 5e-7** |
| Scheduler | OneCycleLR `pct_start=0.03` | OneCycleLR `pct_start=0.03` | OneCycleLR warmup 0.10，cosine | Cosine continuation，no warmup，T_max=176,472 | Cosine continuation，no warmup，T_max=176,472 |
| Batch | 128 × 1 | 128 × 1 | 128 × 1 | 128 × 1 | **64 × 2**（有效 128） |
| BF16 autocast | 是 | 是 | 是 | 是 | 是 |
| Grad clip | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| Gradient checkpointing | 否 | 否 | 否 | 否 | **是** |
| Epochs | 20 | 20 | 20（2 stability + 18 continuation） | 20（2 + 18） | 20（2 + 18） |
| Early stopping | patience 10 | patience 10 | patience 10 | **patience 0**（跑满） | **patience 0**（跑满） |
| Seed | 42 | 42 | 42 | 42 | 42 |
| Normalization | **无** | **无** | Train-only belief/match/history_pose（新 memmap 重算） | 同 TS | 同 TS |
| Best selection | Dev Macro-F1 | Dev Macro-F1 | Dev Macro-F1 | Dev Macro-F1 | Dev Macro-F1 |
| 训练入口 | `small_r3_original_architecture/train_small_r3.py` | `train_expert.py --model medium` | `stability_revision/train_stable.py --model ts`（2 阶段） | `train_stable.py --model tm`（2 阶段） | `train_stable.py --model large`（2 阶段） |
| Val-Seen 入口 | `eval_small_r3.py`（注入 SmallMEC4） | `eval_val_seen.py --model medium` | `eval_val_seen_norm.py --model ts --norm-file …` | `eval_val_seen_norm.py --model tm --norm-file …` | `eval_val_seen_norm.py --model large --norm-file …` |
| 历史 best Dev F1 / epoch | 0.6107223 / 16 | 0.6025219 / 15 | 0.6499585 / 16 | 0.6407195 / 15 | 0.6304786 / 16 |
| 历史 Val-Seen SR | 43.755% | 31.946% | 63.010% | 56.045% | 59.207% |

所有模型：四分类 Cross Entropy，**无类别加权、无 label smoothing**。

## 2. 两阶段流程（TS / TM-R3 / Large-R4）

历史流程：

1. **稳定性初始化**：`train_stable.py --epochs 2`，OneCycle max_lr 5e-5，
   warmup 0.10，batch 128（Large 64×2），保存 `checkpoints/last.pt`。
2. 备份为 `checkpoints_stability_2ep/{best,last}.pt`。
3. **正式续训**：
   - **TS**：`--epochs 20 --resume <2ep last.pt>`，默认 OneCycle 5e-5，
     `train_stable.py` 为剩余 18 个 epoch 新建 OneCycle 周期（**不恢复 scheduler**，
     历史 TS 就是这样跑的）；
   - **TM-R3**：`--scheduler cosine_cont --lr 5e-6 --lr-end 5e-7
     --sched-total-steps 176472 --sched-offset-steps 0 --patience 0`，
     从 2-ep checkpoint 起算；
   - **Large-R4**：同 TM-R3，另加 `--grad-checkpoint`，batch 64×2。
4. 若续训中断：
   - TM/Large：从 `last.pt` 恢复，offset = 已完成续训 `optimizer_steps` 之和，
     cosine 连续；
   - TS：`train_stable.py` 无法恢复 OneCycle scheduler，**必须从 2-ep
     checkpoint 重新开始续训阶段**（不能把部分 TS 结果当作可无损续训）。

## 3. 输入契约（训练 / 推理逐字段一致）

依据 `experiments/10_goal_query_mec_training/10C_mec_input_dataset/INPUT_CONTRACT.md`
与当前 `models.py` 实际数据流：

| 模态 | 形状/维度 | 说明 |
|---|---|---|
| Current Visual | 49 × 2048 | 俯视局部 RGB（100 m × 100 m，航向朝前，224×224），冻结 ResNet-50 layer4 7×7×2048 |
| History Visual | 16 × 2048 | 严格因果 t−16..t−1，layer4 全局池化 |
| History Pose / Action / Mask | 16×3 / 16×4 / 16 | 当前 heading 帧相对位姿、四动作 one-hot |
| Target descriptor | 512 | C1 目标中心 2×2 layer2 描述子，L2 |
| Belief（原始） | 10 | 09C 连续信念，因果更新 |
| Match（原始） | 5 | C1 匹配 dx,dy,score,margin,sharpness |
| Landmark | 8 × 3 | [mean_x, mean_y, weight] |
| Relation | 28 × 3 | V5FIX 几何层 [d/50, Δ/π, valid] |
| State token（模型内部） | 12 | `belief[BELIEF_IDX=7] + match[MATCH_IDX=5]` 去重后拼接 |
| Transformer token | **104** | 1 cls + 49 current + 1 goal + 16 history + 1 state + 8 landmark + 28 relation |
| Label | 4 类 | STOP / Forward / TurnLeft / TurnRight |

明确排除：语言、BERT、网络状态、**MEC 计算能力状态**、真实目标坐标、
目标 ID、未来动作、成功标签、评测器信息。训练与闭环评测共用同一特征/
归一化实现（`dataset_v2.FrozenEncoder`、`dataset11b`、`eval_val_seen*`）。

**论文初稿**：本次在本机未找到论文初稿文件（全盘 PDF/DOCX/“draft/paper/论文”
搜索为空）。当前契约以上述 10C 文档、SMOKE_AUDIT 和实际代码为准，
**未擅自修改任何输入维度/架构**。请提供论文初稿路径以便最终逐字段核对。

> 归一化文件：历史 `stability_revision/normalization_statistics.json` 只作对照；
> 正式训练/评测使用新 memmap 上重算的
> `/data/citynav_mec/features/normalization_statistics_stage14_retrain.json`。
> 队列在三个 Transformer 启动前检查该文件；缺失则拒绝启动。

## 4. 与历史记录的差异 / 需确认事项

1. **TS scheduler 不恢复**：见 §2，历史行为如此；已保留，不修改代码。
2. **Large gradient checkpointing**：`SMOKE_AUDIT.md` 写“Large 不启用
   gradient checkpointing”，但 `large_r4_lr_continuation/config.json` 与
   `run_large_r4.sh` 均使用 `--grad-checkpoint`，用户配置也要求保留。
   本计划按 **true** 执行；这是文档与代码的历史差异，已如实记录。
3. **SMOKE_AUDIT 的 Small 行是 SmallPreset（61,121,028 params）**，不是
   Small-R3。Small-R3 以 `ARCHITECTURE_AUDIT.md` 与本次实测
   **2,239,236 params** 为准。
4. **Large 历史停在 epoch 18（用户指令）**，R4 配置允许 20、patience 0。
   本计划默认跑满 20 个 epoch；若要求严格复刻历史，可改为 18。**待确认**。
5. **Medium 历史在 epoch 17 中断（未完成）**；本次按 20 epochs / patience 10
   重训，可能提前早停。
6. `train_expert.py` 的 `last.pt` 用直接 `torch.save`（非原子）；训练后必须
   用 `verify_checkpoint.py` 校验，损坏时回退上一阶段备份。

## 5. 已完成的代码/配置验收

| 检查 | 结果 |
|---|---|
| 五模型参数量 | 2,239,236 / 166,011,908 / 211,181,060 / 498,567,684 / 1,034,877,444，**全部 MATCH** |
| CPU 前向 shape | 五模型输入 104-token 契约，输出 `(1,4)`，全部 finite |
| 项目 pytest | `70 passed, 2 skipped`（venv Python 3.12，torch 2.11.0+cu128） |
| Small-R3 架构检查 | `train_small_r3.py` 内置 expected params 校验通过 |
| 合成 checkpoint 验证 | `verify_checkpoint.py` best/last 均通过；缺 RNG 的 last 正确拒绝 |
| 调度 dry-run | 双 GPU 队列命令、两阶段命令、eval 命令全部打印正确 |
| 逐 epoch 报告 | 历史 5 模型表格、Pending 五模型表、ETA 生成成功 |
| 30 分钟健康报告 | 生成成功（GPU/CPU/RAM/磁盘/NAS/tmux/进程/ETA） |

## 6. 正式训练命令（仅在用户明确授权后）

```bash
cd /home/zhangty/workspaces/Citynav-mec-rl/experiments/14_mec_expert_retraining/retrain_2026_12
# 先做无副作用检查
scripts/run_stage14_queues.sh --dry-run
# 正式启动（双 GPU 队列；显式人工命令，cron/开机不会触发）
scripts/run_stage14_queues.sh
```
