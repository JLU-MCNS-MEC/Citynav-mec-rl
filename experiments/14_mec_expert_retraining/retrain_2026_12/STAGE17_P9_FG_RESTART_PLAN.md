# Stage 17D P9-F / P9-G 新专家池重启计划

日期：2026-12-07
前置条件：五种 MEC 完成训练 + 各自 2,498 条 Val-Seen 闭环评测 + 新专家池
manifest 冻结。**未满足前不启动 P9。**

## 1. 新专家池 manifest

路径：`/data/citynav_mec/checkpoints/stage14_experts/expert_manifest_v5.json`

每个专家记录：

```json
{
  "version": "p5_stage14_retrain_2026_12",
  "frozen": true,
  "created": "2026-MM-DD",
  "input_contract": "104-token-v5fix; state12; no MEC state",
  "normalization": {
    "file": ".../normalization_statistics_stage14_retrain.json",
    "sha256": "...",
    "fit_split": "train only"
  },
  "experts": {
    "small": {
      "version": "Small-R3",
      "loader": "stage11_small_mec4",
      "kwargs": {"d_model": 256, "dropout": 0.1},
      "checkpoint": "/data/citynav_mec/runs/stage14/small_r3/checkpoints/Small-R3/best.pt",
      "sha256": "...",
      "params": 2239236,
      "gflops": 0.004473344,
      "best_epoch": 16,
      "dev_macro_f1": 0.6107,
      "val_seen_sr": 0.4376
    }
  },
  "deployment": {"nodes": 10, "per_model": 2}
}
```

- 必须与 `configs/expert_pool_p4.json` 同 schema（`experts`、`deployment`、
  `sha256`、`gflops`、`dev_macro_f1` 等），这样 `pool17.load_pool` 无需改动
  加载逻辑。
- 五个专家：small=Small-R3、medium=Medium、ts=TS、tm=TM-R3、large=Large-R4。
- 记录 `val_seen_sr`、`best_epoch`、`ckpt_epoch`、训练/评测 SHA。

## 2. 代码接入（不修改历史实验）

旧 `train_p9f.py` / `train_p9g.py` 中调用 `base.load_pool("p4", …)` 是硬编码。
为避免修改历史脚本，新增 `retrain_2026_12/p9fg/` 包装器：

1. 包装器先 import `pool17`，把 `pool17.POOL_CONFIGS["p4"]` 指向新 manifest
   （或注入 `pool17.POOL_CONFIGS["p5_stage14_retrain_2026_12"]`，
   并把训练器的 pool 参数替换为新版本）；
2. 再调用原 trainer 的 `main()`；
3. 所有 P9-F/G 命令、输出目录、日志使用新目录
   `/data/citynav_mec/runs/stage17/<p9f|p9g>/<algo>/`；
4. 不覆盖 `experiments/17_.../stage17d/p9_f.../runs` 与 `p9_g.../runs`。

启动前必须核对：

- manifest 五个 SHA 与 checkpoint 文件一致；
- `load_pool` 加载的参数量/FLOPs/质量先验与 manifest 一致；
- `QUALITY_DEV_F1`/pool quality 使用新值；
- 旧的 P9 queue / boot recover 脚本（硬编码旧 Python/数据路径）**禁止使用**。

## 3. P9-F 协议（不变）

| 项 | 值 |
|---|---|
| 覆盖半径 | 300 m |
| 算法 | DQN、SAC |
| 任务 | 1000 Train tasks × 4 rounds |
| Episodes | 4000 |
| Seed | 42 |
| State | 129 |
| Historical SR beta | 0.5 |
| SAC alpha init / max | 0.01 / 0.02 |
| Checkpoint | 每 100 episodes |
| 阶段备份 | 每 500 episodes |

## 4. P9-G 协议（不变）

| 项 | 值 |
|---|---|
| 覆盖半径 | 500 m |
| 算法 | DQN、SAC |
| 任务 | 1000 Train tasks × 4 rounds |
| Episodes | 4000 |
| Seed | 42 |
| State | 129 |
| Dref | 35,000 ms |
| Delay weight | 2.0 |
| Success weight | 1.0 |
| SAC alpha init / max | 0.01 / 0.02 |
| Checkpoint | 每 100 episodes |
| 阶段备份 | 每 500 episodes |

奖励函数、任务顺序、seed、环境配置一律不改。不得恢复 P9-B。
DDPG/TD3 不启动。

## 5. 双 GPU 调度

```
GPU 0: P9-F DQN -> P9-G DQN
GPU 2: P9-F SAC -> P9-G SAC
```

- 一项完成（4000 episodes）后立即启动同队列下一项；
- DQN 与 SAC 必须使用完全相同的：新专家池、训练任务、四轮顺序、seed、环境配置；
- 每组训练完成后在 Val-Seen 2,498 条任务上闭环评测；
- P9-F 与 P9-G 结果分开保存，不覆盖旧结果。

## 6. 汇报

每 500 episodes：

- Reward、SR、累积 E2E 时延、单次服务时延、Latency Regret；
- 模型选择分布、可用 MEC 数量；
- GPU 利用率/显存；
- 当前 ETA。

每 30 分钟：服务器健康 + 训练 ETA（复用 Stage14 的 health/epoch 报告机制，
但使用 P9 的 history/episode 解析）。

## 7. 启动前 smoke / 审计（必须）

1. 新 pool manifest 加载，五专家 SHA 校验；
2. 40-episode DQN smoke + 40-episode SAC smoke；
3. 奖励 telescope/单位测试（P9-F/P9-G 各自）；
4. checkpoint save → load → 1 update 一致性；
5. 无 NaN/Inf/OOM；动作合法性；feasible mask 正确；
6. 若 smoke 失败：停止并报告，不进入正式 4000 episodes。

## 8. 与旧 P9 的关系

- 旧 P9-F/P9-G 历史数据、结果、报告全部保留；
- 旧 DRL checkpoint **不恢复**（专家池 SHA 不同）；
- 旧 `run_p9g_queue.sh` / `p9g_boot_recover.sh` 含旧服务器路径，禁止运行；
- 新 P9 使用新的 manifest、新的输出目录、新的调度包装器。
