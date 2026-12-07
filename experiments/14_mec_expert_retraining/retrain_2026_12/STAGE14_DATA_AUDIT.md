# Stage 14 数据审计

日期：2026-12-07
目标：确认 Stage 11B 纯四动作教师监督池（18,521 episodes / 1,279,882 states）
及其派生缓存是否完整、可复现、无泄露。

## 1. 协议要求的训练池

| 项 | 数量 | 来源 |
|---|---:|---|
| 原始 Train-Seen | 22,002 episodes | CityNav 官方 split |
| Stage 02 High | 14,237 episodes | 轨迹质量审计 |
| Stage 02 Medium | 4,284 episodes | 同上 |
| High+Medium | 18,521 episodes | 交集 |
| Stage 03 四动作教师成功 | 19,105 episodes | 四动作教师 |
| **最终池** | **18,521 episodes / 1,279,882 states** | 11A 审计 |
| 独立 Dev（Train 内部 2%） | 370 episodes / 25,089 states | `make_dev_split(seed=42)` |
| Train（扣除 Dev） | 18,151 episodes / 1,254,793 states | 同上 |
| Seed | 42 | — |

红线：训练池只含 Stage 03 四动作教师；**不得混入** Stage 03B 闭环轨迹、
Stage 10C C1 恢复轨迹、Val-Seen/Val-Unseen/Test-Unseen 教师标签。

## 2. 原始数据（可用）

| 资产 | 位置 | 状态 |
|---|---|---|
| CityNav split JSON | `/data/datasets/CityNav/data/citynav/` | 完整：train 22,002 / val_seen 2,498 / val_unseen 2,826 / test 5,311 |
| GROUND_LEVEL | 仓库 `src/data/mapdata.py` | 40 个条目，覆盖全部开发地图 |
| SensatUrban PLY | `/data/datasets/CityNav/sensaturban/ply/` | **25 个 / 22.74 GB**；缺 3 个训练地图 |
| 11A manifests | `experiments/11_teacher_geometry_ablation/11A.../results/` | `teacher_episode_manifest.csv`、`teacher_state_manifest.csv`、`teacher_pool_audit.json` |
| 06 manifest | `experiments/06_.../results/seed42/manifest.json` | SHA256 `2da3781677e1376c7ff37ee029956c3a8d54aa0a85f81feca5858fe611123446`，与历史一致 |
| Val-Seen 2498 task ids | `retrain_2026_12/data/val_seen_ids.txt` | 2,498 行，SHA `8a6161b2…a390` |
| 归一化统计量 | `stability_revision/normalization_statistics.json` | Train-only，SHA `64f55b1d…fac7` |

## 3. 派生资产状态

| 资产 | 协议要求 | 当前状态 |
|---|---|---|
| Stage 03 `four_action_labels.npz` | 20.2 MB，22,002 条 | **已重建**：22,002 / 19,105 成功 / 2,571,989 states / 1,342,094 成功 states；动作计数与历史完全一致 |
| Val-Seen teacher 参考 | nDTW 参考轨迹 | **已重建**：2,145 / 2,498 条成功转换，146,480 states；失败任务按历史回退逻辑处理 |
| 俯视 RGBD | 28 张开发地图，3.59 GB | **21 / 24 张必需地图已重建**；缺 `cambridge_block_6/7/9` 的 PLY，无法重建 |
| `cache_v2/candidates24` | 28 地图，4,190 候选 | **未构建**（需 GPU；且 3 张地图无栅格） |
| 11B 特征缓存 | ~81 GB（`hist_vis` 78.1 GiB + 其余 3.0 GiB） | **未构建**（需 GPU；缺 3 张地图） |
| `train_seen_memmap` | ~81 GB + `ep_ranges.json` | **未构建**（依赖特征缓存） |
| `val_teacher/teacher_val_seen.npz` | 评测 nDTW | **已重建**（见上） |
| 新 Train-only 归一化统计量 | TS/TM/Large 训练+评测 | **未生成**（memmap 完成后运行 `recompute_normalizer.sh`；输出 `/data/citynav_mec/features/normalization_statistics_stage14_retrain.json`） |

### 3.1 已重建的 Stage 03 标签

- 路径：`/data/citynav_mec/datasets/stage03_labels/four_action_labels.npz`
- 仓库期望路径已建软链：`experiments/03_fixed50m_four_action_teacher/results/four_action_labels.npz`
- SHA256：`dd0a1aa033ccb1af210d05cdaada7545c3e82764bc008ba5ac1a9f7dd8f3c983`
- 计数：22,002 episodes；19,105 replay success（86.83%）；2,571,989 states；
  1,342,094 success states；失败 2,331 step_limit / 565 never_entered_20m / 1 degenerate。
- 说明：历史文件 SHA 前缀为 `19ad144c…`，本次为重新压缩生成，字节 SHA 不同；
  但 **episode/state/动作计数逐项一致**，数据内容等价。

### 3.2 已重建的俯视 RGBD

- 路径：`/data/citynav_mec/datasets/rgbd/`（2.12 GB TIF + 0.44 GB PNG）
- 方法：直接从 SensatUrban binary little-endian PLY 按 0.1 m 网格重建
  max-Z TIF（float64，nodata=-9999）与 mean-RGB PNG（北向上）。
- 对照 `map_assets.csv` 的 24 张已完成地图：
  - 尺寸：24/24 一致；
  - **z_max：24/24 逐值一致**；
  - z_min：最大偏差 0.11 m（birmingham_block_1，单点边界归属）；
  - z_median：最大偏差 0.01 m（birmingham_block_13）；
  - nodata 比例：最大偏差 3.2e-4（几十个边界像素）。
- 结论：重建栅格可用于训练/评测；与历史栅格的差异仅限边界像素，不影响
  100 m/96 m 局部裁剪与 1 m 有效掩码的统计性质。

### 3.3 缺失地图（硬阻塞）

共享 PLY 镜像（`WhiteFlamesCN/sensaturban-citynav-ply`）只有 25 个文件，
缺 3 张 **train_seen 与 val_seen 都使用**的地图：

| 地图 | 最终池 episodes | 最终池 states | Val-Seen tasks |
|---|---:|---:|---:|
| cambridge_block_6 | 241 | 16,465 | 33 |
| cambridge_block_7 | 1,055 | 90,608 | 162 |
| cambridge_block_9 | 1,237 | 101,124 | 180 |
| **合计** | **2,533 (13.68%)** | **208,197 (16.27%)** | **375 (15.0%)** |

无法在缺失这 3 张地图的情况下复现 18,521/1,279,882 协议池。
公开镜像已确认没有这些文件；Git 历史、NAS、共享数据集也没有副本。

**修复路径（二选一）**：
1. 从旧服务器复制完整的 `DATA/rgbd/`（3.4 GB，34 图，含这 3 张）到
   `/data/citynav_mec/datasets/rgbd/`，或复制 3 个 PLY 后重新运行
   `build_rgbd_from_ply.py`；
2. 若旧服务器不可达，需要从 SensatUrban 官方完整数据集获取这 3 个 block。

## 4. 特征缓存规格（待构建）

`materialize_11b.py` 写入的 memmap：

| array | shape | dtype | 大小 |
|---|---|---|---:|
| `hist_vis` | (1,279,882, 16, 2048) | float16 | **78.1 GiB** |
| `hist_pose` | (N, 16, 3) | float32 | 0.23 GiB |
| `hist_act` / `hist_mask` | (N,16) | uint8/float32 | 0.02/0.08 GiB |
| `belief` / `match` | (N,10) / (N,5) | float32 | 0.05/0.02 GiB |
| `target_emb` | (N,512) | float32 | 2.44 GiB |
| `states` / `labels` / `maps` | (N,3)/(N,)/(N,) | f32/u8/u8 | 0.02 GiB |
| `landmarks` | (N,8,3) | float32 | 0.11 GiB |
| **合计（不含 `current.npy`）** | | | **≈ 81 GiB** |

`current.npy`（49×2048 f16）可选，约 244 GiB；历史 11B 训练未物化它，
训练时在 DataLoader 中实时裁剪 + 冻结 ResNet 编码。本次保持该历史行为。

## 5. 重建命令（GPU 空闲且 3 张地图补齐后）

```bash
cd /home/zhangty/workspaces/Citynav-mec-rl/experiments/14_mec_expert_retraining/retrain_2026_12
bash scripts/prepare_data_root.sh
GPU=0 bash scripts/build_candidates24.sh          # ~1 min
GPU=0 bash scripts/build_features_11b.sh          # 预计 3–6 h（需标定）
bash scripts/materialize_11b.sh                   # 预计 15–30 min
bash scripts/recompute_normalizer.sh             # 秒级；Train-only
```

状态检查：

```bash
test -f experiments/11_teacher_geometry_ablation/11B_transformer_m_v4/results/data/train_seen_memmap/ep_ranges.json
python -I -c "import json;print(json.load(open('.../meta.json'))['n_states'])"
```

## 6. 审计结论

- 原始 CityNav JSON、GROUND_LEVEL、11A 池、06 manifest、2498 task ids：
  **完整且 SHA 对齐**。
- Stage 03 标签与 Val-Seen teacher：**已重建，计数一致**。
- 俯视 RGBD：**21 / 24 必需地图可用**，重建统计与历史一致；
  **3 张地图缺失**。
- candidates24 / 11B features / memmap：**未构建**。
- 因此 **数据尚未达到正式训练就绪状态**。在补齐 3 张地图并构建缓存之前，
  队列脚本会主动拒绝启动（`build_features_11b.sh` 预检查）。
