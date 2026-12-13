# P9-K2 Episode 6000 Checkpoint 保护记录

日期：2026-12-13。K2 五种算法（修复 percept 缓存泄漏后的正式有效训练）的
Episode 6000 完整状态已校验并做独立 NAS 备份。

## 1. 本地持久化路径

`/data/citynav_mec/runs/p9_k/k2/<algo>/`（algo = dqn, sac, ppo, td3, ddpg）

| 文件 | 大小 | SHA256（前 16 位） |
|---|---:|---|
| dqn/last.pt | 92,675,461 | `f647c1bcca87c7da` |
| sac/last.pt | 96,551,005 | `e859ca5f23391c16` |
| ppo/last.pt | 1,348,217 | `8f2c8d34813d341a` |
| td3/last.pt | 96,976,709 | `31fb61eb9ffd0de9` |
| ddpg/last.pt | 95,285,177 | `046d3da69862e742` |

同目录另有 `prev.pt`、每 500 Episode 的 `stage_*.pt`、`history.jsonl`、
`effective_config.json`。完整 SHA 清单：
`/data/citynav_mec/runs/p9_k/k2_ep6000_protected/sha256_manifest.json`。

## 2. NAS 备份

`/mnt/mcns-nas/zhangty/p9_k/k2_ep6000_20261213/`（7.1 GB，含全部 run 目录）；
`aux/j1_predictors/` 与 `aux/reports/` 同步保存。已逐文件复核五个 `last.pt` 与
manifest 的 SHA256 一致（ALL_OK）。

## 3. Checkpoint 内容（已逐项验证）

`torch.load(..., weights_only=False)` 可读取以下字段：`policy`（含 Actor、
Critic、Target Network）、`optimizers`、`replay`（容量 50000，含 s/m/a/r/s2/
m2/d/succ、size、ptr、RNG）、`mu`（mu_sr 与窗口历史）、`state`（任务排列、
指针、RNG）、`rng`（Python/NumPy/PyTorch/CUDA）、`episode=6000`、
`global_step`、`updates`、`state_dim=159`、`state_mode=pred`、
`predictor_sha`（J1A_M/J1BC_M 与冻结权重一致）、`hist_sr`。PPO 另有
`ppo_rows`（Episode 边界为空）。SAC 温度参数与优化器包含在 `policy`/
`optimizers` 中。

## 4. 恢复方法（仅用于历史复现）

```bash
cd .../stage17d/p9_k
/home/zhangty/envs/citynav-mec/bin/python -I scripts/train_p9k.py \
  --algorithm <algo> --state-mode pred --episodes 6000 \
  --resume /data/citynav_mec/runs/p9_k/k2/<algo>/last.pt \
  --out /data/citynav_mec/runs/p9_k/k2/<algo>
```

注意：按 2026-12-13 修正指令，**K5 正式训练不得使用上述权重初始化**；
K2 权重只用于 K4 诊断、历史对比与分析。K5 必须随机初始化并从 Episode 1
重新训练 6000 Episode。
