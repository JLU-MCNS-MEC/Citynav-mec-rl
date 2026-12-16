# K7-D-SR Phase 0 历史结果与实验配置检查

生成时间：2026-12-16 14:21:00（北京时间）。仓库：`/home/zhangty/workspaces/Citynav-mec-rl`，分支 `exp/citynav-mec-fixed50m-topdown`。

## 1. K7-D 上一阶段完成状态检查

- 五算法5000 Episode训练/DONE：True；Dev-300 checkpoint选择（5/5）：True；Max-Quality-F1(pure) Val-Seen/Val-Unseen完成：True；正式Val五DRL完成：False；Min-Latency/Weighted05复用审计与等价smoke文件：True；最终报告存在：False。
- 截至本报告生成时，上一阶段K7-D若有正式Val/最终报告尚在收尾，本脚本将在K7-D全部完成后再次运行并更新状态；K7-D-SR仅在K7-D全部完成并验证后开始占用GPU。

K7-D选中checkpoint：
- DDPG: ep1000 `/data/citynav_mec/runs/p9_k/k7d/D_ddpg/stage_1000.pt` SHA256 `d957b803658e308b04548167886ad4a946e07b119ada9a27af4f5b1d0011244d`
- DQN: ep2000 `/data/citynav_mec/runs/p9_k/k7d/D_dqn/stage_2000.pt` SHA256 `f406a83581b6f2e16238784b9a4602ebb7a9433e66647ef159fa332d5530bc75`
- SAC: ep5000 `/data/citynav_mec/runs/p9_k/k7d/D_sac/stage_5000.pt` SHA256 `3a27263f29cc5b9b714668839f2fcdd42b77abf54c621f6ccfd20862d401b2f0`
- PPO: ep3000 `/data/citynav_mec/runs/p9_k/k7d/D_ppo/stage_3000.pt` SHA256 `fd89414afbcd4b75c1f8e16c9fb365d5a65f662dc66614f192cf4501485e5290`
- TD3: ep4500 `/data/citynav_mec/runs/p9_k/k7d/D_td3/stage_4500.pt` SHA256 `fcaa21e55cb756d9cc4b9f7e2418f86d9ba0e15a81d8ab5cc8e0a975dab644df`

## 2. 当前K7-D实际加载的五专家（stage14r）

| 专家 | Checkpoint | SHA256（实际=配置） | Bytes | Dev Macro-F1 | GFLOPs |
|---|---|---|---:|---:|---:|
| small | `/data/citynav_mec/runs/stage14/small_r3/checkpoints/Small-R3/best.pt` | `7c683276568610e8beb1119655ce368d95ba888ac4e6d6707e3df07f2a214c7b` (MATCH) | 8965209 | 0.613245 | 0.004 |
| medium | `/data/citynav_mec/runs/stage14/medium/checkpoints/Medium/best.pt` | `ed025abc40ebc56f8a35fa182073373fc4feed7143c3072da680bd54a4e9c2a9` (MATCH) | 664060153 | 0.599474 | 14.979 |
| ts | `/data/citynav_mec/runs/stage14/ts_ext/ts/seed42/checkpoints/best.pt` | `92f7e9caf135ee8c2a5cc19b219b19ec3e619730abb3a764b85dde88eb37e938` (MATCH) | 844774583 | 0.645911 | 39.671 |
| tm | `/data/citynav_mec/runs/stage14/tm_r3/tm/seed42/checkpoints/best.pt` | `2adda2fd88f3eb4c79d27acc7ae2c5410be4a6bbf2bf26d1f8c5446f3b292fe9` (MATCH) | 1994326545 | 0.642129 | 100.025 |
| large | `/data/citynav_mec/runs/stage14/large_r4/large/seed42/checkpoints/best.pt` | `3296183d2426ba16a6d037fd69e17c3b06190140ceb54ebd8507d80805a38d0b` (MATCH) | 4139578263 | 0.639459 | 199.724 |

- 归一化文件 SHA256：`e69d30a88319a4b138629e9af945ec21c4fca613161eaa244f4ec3ae4b919932`；专家池配置 SHA256：`13b7055dd03142ae872f9f2e7eba1d2d2287d652023d7039cdcd1a4faac417f7`。
- 五专家checkpoint实际SHA256与K7-D `stage14r`配置逐项一致（`load_pool`校验同样通过）；后续独立闭环评测必须使用这些权重，不得使用历史其他版本。

## 3. 任务集、部署与K7-D配置

- Dev-300（固定校准候选）：`/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k6_reward_weight_ablation/diagnostics/configs/dev300_manifest.json`，300条，SHA256 `a1477d253c240bdcc283331ba735cc93f4b701e5c07f38afb23c71d428c1e239`。
- Val-Seen 2498 / Val-Unseen 2826：`/home/zhangty/workspaces/Citynav-mec-rl/experiments/06_closed_loop_success_rate/results/seed42/manifest.json`，SHA256 `2da3781677e1376c7ff37ee029956c3a8d54aa0a85f81feca5858fe611123446`；Val-Unseen使用`mec_positions_k10_all_tasks.json` SHA256 `6f4593beff1c1b56c6f7480e10e6dcbe0a774c9094d588b4e4c99c2860525c42`。
- 部署官方文件 `mec_positions_k10.json` SHA256 `19441011d609b4f2f4bca3f245fbc0ed280e36c80a3b3a13fe72c5fb95008ff2`；DRL训练任务 `train1000_tasks.json` SHA256 `651d9eabb519a306106890a605a7163457367a7d306d4fbff5a566c3f0ccd4af`。
- 保留不变：K7-D奖励 `G=0.3S+0.7(1-D/80000)`，无历史SR分母；159维状态/预测器（含Macro-F1质量先验通道）；五种专家checkpoint；MEC部署/计算/通信/覆盖；UAV运动/能量；导航成功判定；最大200步；K7-D五DRL与三种固定策略闭环结果。

## 4. 任务重叠审计（关键）

| 任务集/角色 | 数量 | 与Dev-300重叠 | 与专家训练18151重叠 | 与专家内部Dev370重叠 | 与专家池18521重叠 | 与DRL train1000重叠 | 与K4-A重叠 | 与K4-B重叠 | 备注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Dev-300 (K6/K7-D fixed) | 300 | 300 | 294 | 6 | 300 | 0 | 0 | 0 | fixed quality calibration set; 294/300 expert gradient train + 6/300 expert dev; not fully independent; 0 overlap val/train1000/predictor |
| Expert Stage14 training subset | 18151 | 294 | 18151 | 0 | 18151 | 980 | 293 | 491 | 18,521 memmap pool minus seed42 2% dev holdout 370 |
| Expert Stage14 internal dev holdout | 370 | 6 | 0 | 370 | 370 | 20 | 7 | 9 | used for best.pt early stopping/Macro-F1; overlaps DRL train1000 20 and K4-A/K4-B; not a fixed 300-task independent test set |
| Expert memmap supervised pool | 18521 | 300 | 18151 | 370 | 18521 | 1000 | 300 | 500 | 18,521 teacher-pool episodes in memmap |
| DRL train1000 | 1000 | 0 | 980 | 20 | 1000 | 1000 | 0 | 0 | all 1000 inside expert memmap; 0 overlap Dev-300 |
| P9-J deployed predictor training tasks (Dataset-R source train1000) | 1000 | 0 | 980 | 20 | 1000 | 1000 | 0 | 0 | J1A_M/J1BC_M Dataset-R generated on train1000 tasks; 0 overlap Dev-300 |
| P9-J predictor train split | 800 | 0 | 783 | 17 | 800 | 800 | 0 | 0 | task-level split of train1000 |
| P9-J predictor val/test split | 200 | 0 | 197 | 3 | 200 | 200 | 0 | 0 | from train1000 |
| K4-A dev 300 | 300 | 0 | 293 | 7 | 300 | 0 | 300 | 0 | also overlap expert training heavily; 0 overlap Dev-300 |
| K4-B 500 | 500 | 0 | 491 | 9 | 500 | 0 | 0 | 500 | overlap expert training heavily; 0 overlap Dev-300 |
| Val-Seen 2498 | 2498 | 0 | 2096 | 39 | 2135 | 113 | 12 | 20 | separate official split; id overlap Dev300=0, coord overlap Dev300=0 |
| Val-Unseen 2826 | 2826 | 14 | 2367 | 49 | 2416 | 127 | 13 | 22 | separate official split; id overlap Dev300=0, coord overlap Dev300=0 |
| Train-Seen leftover not in expert memmap | 3481 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3,481 original train_seen episodes not in expert teacher pool; not an existing fixed 300 validation set; maps 24; not selected as calibration set |

- Val身份核验：{"dev300_unique_ids": 300, "dev300_vs_val_seen_id_overlap": 0, "dev300_vs_val_unseen_id_overlap": 0, "dev300_vs_val_seen_map_start_target_overlap": 0, "dev300_vs_val_unseen_map_start_target_overlap": 0, "dev300_vs_train1000_id_overlap": 0, "note": "Val-Seen/Val-Unseen indices refer to separate official split files; comparison uses episode_id and (map,start,target) identity."}。
- 详细CSV：`K7D_SR_TASK_OVERLAP_AUDIT.csv`；JSON：`K7D_SR_PHASE0_AUDIT.json`。

### 4.1 独立性结论与校准任务集决定

- Dev-300 300条全部位于Stage14专家memmap监督池(18,521)中：其中 **294/300** 属于专家梯度训练子集(18,151)，**6/300** 属于专家内部2% Dev holdout(370条，用于专家best.pt选择)。因此Dev-300并非“完全独立的专家泛化能力”测试集，所得闭环SR只能作为**训练侧质量校准先验**，报告中必须明确标注该局限。
- Dev-300与DRL训练任务(train1000)、部署预测器(J1A_M/J1BC_M)训练任务来源(train1000)、K4-A、K4-B、Val-Seen、Val-Unseen均为0重叠（按task ID与维度/坐标核验；Val-Seen/Val-Unseen为官方独立split文件，索引空间不同但任务ID/坐标均无交集）。
- 已检查是否存在更合适的既有独立验证集：K4-A 300中293/300属专家训练子集；K4-B 500中491/500属专家训练子集；Stage14内部Dev 370条与DRL train1000重叠20、与K4-A重叠7、与K4-B重叠9，且已用于专家checkpoint选择，不是真正独立固定300测试集；train_seen剩余3,481条不在专家teacher池（被Stage02 teacher质量筛选排除），不是既有固定验证集，改用会改变校准分布。
- 决定：按任务书允许的回退方案，采用**此前K6/K7-D固定Dev-300**作为五种专家共同的质量校准任务集，5×300=1500条独立专家闭环评测；明确记录其训练侧校准属性，不将其描述为独立泛化能力；绝不使用Val-Seen或Val-Unseen真实导航SR作为质量先验。

## 5. 历史专家独立闭环结果检查

- 历史Stage14 `expert_checkpoint_manifest.json` 中记录过五专家在**Val-Seen**上的闭环SR（现记录于 `K7D_SR_PHASE0_AUDIT.json` 的 `historical_expert_val_seen_closed_loop`，仅作审计留档）：Val-Seen属于正式评测且任务书禁止将其真实SR用作质量先验，因此**不复用为质量先验**；另外历史manifest部分checkpoint SHA与当前stage14r实际权重不完全一致（如TS历史记录与当前ext权重不同），进一步不能直接复用。
- 全量搜索历史运行目录未发现符合要求的“五种专家独立闭环导航**Dev-300**评测结果”（仅发现Stage14 Val-Seen相关结果与Macro-F1 Dev记录）；因此本次重新执行5×300专家独立闭环导航评测。

## 6. 阶段结论与下一步

- Phase 0历史配置与重叠审计完成；专家权重已按当前K7-D实际加载版本核验；Phase 1评测任务集确定为固定Dev-300，并冻结清单与SHA；Phase 1将使用与正式实验一致的K2Env/EpisodeEnv17感知与导航转移机制，但移除MEC通信/部署可行性影响（expert-only），每任务全程固定同一专家。
- 下一步：K7-D全部完成并释放GPU后，在3卡并行执行五专家独立闭环评测（5×300任务），生成并冻结 `K7D_EXPERT_SR_PRIOR.json`。

