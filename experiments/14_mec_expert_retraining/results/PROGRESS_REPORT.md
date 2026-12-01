# Stage 14-R1：五种 MEC 导航专家训练进度

更新时间：2026-11-18 15:08:58

Dev = 训练池 2% episode 独立留出（与 Val-Seen 2498 任务无重叠）；Best 由 Dev Macro-F1 选择，不使用 Val-Seen。

| 模型 | 目标FLOPs | 参数量 | Best Epoch | Train Time | Dev Macro-F1 | Val-Seen SR | OSR | SPL | NE | nDTW |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Small | 5 G | 61.1 M | 7 | 9.52 h | 0.5771 | 0.5392 | 0.5460 | 0.4773 | 75.87 | 0.4988 |
| Medium | 15 G | 166.0 M | 16 | 8.02 h | 0.6025 | 0.3195 | 0.3259 | 0.3184 | 91.20 | 0.5468 |
| Transformer-S | 40 G | 211.2 M | 1 | 3.95 h | 0.3989 | Pending | Pending | Pending | Pending | Pending |
| Transformer-M | 100 G | 498.6 M | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending |
| Large | 200 G | 1034.9 M | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending |

## 实时状态

```text
当前模型：Transformer-S
当前Epoch / 20：4 / 20
当前optimizer step：38412（Epoch 内 9000/9804）
当前micro-step：9000
Train Loss：0.7734
Dev Macro-F1：0.2138
Learning Rate：0.0002888
Gradient Norm：9057088540.6879
GPU显存：13350 MiB (峰值 10.08 GB)
GPU利用率：0 %
当前Epoch耗时：32.5 min（进行中）
当前模型预计剩余时间：6.5 h（按 15 epochs 早停口径）
剩余模型预计训练时间：51.6 h
预计Val-Seen评测时间：0.6 h/模型
```

## 剩余时间估计（基于实测 Epoch 耗时）

剩余训练合计约 **51.6 h**；明细：Transformer-S（进行中）6.5 h; Transformer-M: R3 1.14 h/ep × 15 = 17.1 h; Large: R3 1.86 h/ep × 15 = 27.9 h。
闭环评测按 0.6 h/模型预留。

## 图

- `figures/sr_by_model.png`（已完成的 Val-Seen SR）
- `figures/loss_curves.png`（Train/Dev Loss）
- `figures/dev_macro_f1.png`（Dev Macro-F1）
- `figures/compute_vs_params.png`（计算量 vs 参数量）
- `MODEL_COMPARISON.md`（跨模型同 epoch 对比、闭环指标对比）

未完成模型保持 Pending，未填入任何估计 SR。
