# 数据与历史资料核查（INITIAL_AUDIT）

- 生成时间：2026-12-25 09:54:51

## C1 checkpoint 核查

- C1 CSV：`/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_6000_closed_loop_evaluation/data/c1_selected_checkpoints.csv`（SHA `485126607437a7367e63b5c71c444881e619c0668700c47457c394177f5d1faf`）
- K11-A PPO 选中 episode：**6000**；实际 checkpoint episode **6000**
- 路径一致=True；SHA 一致=True；预期 SHA 一致=True
- Dev-300 历史指标（C1 CSV）：avg_reward=0.690669218, SR=55.3333%, L_succ=114.5070ms

## 历史 Val-Seen 一致性核查（仅离线复用，不重跑）

- avg_reward: 原始 journal 重算=0.6890989199595631；参考=0.6890989199595631；差值=0.000e+00
- sr: 原始 journal 重算=0.5424339471577262；参考=0.5424339471577262；差值=0.000e+00
- success_avg_single_step_latency_ms: 原始 journal 重算=116.76247560186458；参考=116.76247560186458；差值=0.000e+00
- success_avg_cumulative_latency_ms: 原始 journal 重算=5883.610463123037；参考=5883.610463123037；差值=0.000e+00
- swse: 原始 journal 重算=0.39992810348631525；参考=0.39992810348631525；差值=0.000e+00

## 历史 Dev-300 ep6000 一致性核查

- n=300；avg_reward=0.690669218；SR=55.3333%；L_succ=114.5070ms；cum=5649.3494ms

## 历史 rollouts 与检查点

- Ep1000: /data/citynav_mec/runs/p9_k/k11/K11-A/D_ppo/stage_1000.pt，SHA `bc867e2a4c9cb49403bf03ace3297d358a6a2c68d6f50703dfb686a3f317338b`，buffer rows=963，terminal=17
- Ep2000: /data/citynav_mec/runs/p9_k/k11/K11-A/D_ppo/stage_2000.pt，SHA `32d5a73ee93a43f316a5f007b2987ebe888f67c5454932f910e6a1372f7d57b5`，buffer rows=1414，terminal=17
- Ep3000: /data/citynav_mec/runs/p9_k/k11/K11-A/D_ppo/stage_3000.pt，SHA `464a125e37c74a7972e2c51bca122cc1a39eeca507b7fcdf3bdcc0c0fa965548`，buffer rows=1780，terminal=15
- Ep4000: /data/citynav_mec/runs/p9_k/k11/K11-A/D_ppo/stage_4000.pt，SHA `9ea90c1afbc911f860533e75057aa2362c31ed019fcabdccd43125350ba3d741`，buffer rows=12，terminal=1
- Ep5000: /data/citynav_mec/runs/p9_k/k11/K11-A/D_ppo/stage_5000.pt，SHA `e06f4e95fcf23004623bec7f44f65052767c560d49f1b7b54cd3d970ec661ba7`，buffer rows=0，terminal=0
- Ep6000: /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/ppo/stage_6000.pt，SHA `2a195f1a4f3db90651be1378b08a6344f2262b48bc8bba9b25359021c719ad35`，buffer rows=2042，terminal=23

## 历史资料文件存在性

- K11-E / K11E_FINAL_DIAGNOSTIC_REPORT.md: exists=True, sha=8e893940bed56b3244def4c3d2ffbb5cc0ed8078fb4c45ac3615f545714c3539
- K11-E / K11E_SEML_CLOSED_LOOP_REPORT.md: exists=True, sha=6120aae2598fdfcef758fa687897b2724b170db047141fbbd7c55f2ef5290f15
- K11-E / K11E_DUAL_LATENCY_CONSISTENCY_REPORT.md: exists=True, sha=54d7164df079658379e706e159a6b71eae0c1773c5cdf855826bfc48a6df216a
- K11-E / K11E_STATE_SENSITIVITY_REPORT.md: exists=True, sha=7a3eeee806232ba9b17feabd5daec77138a9412970a7968aa8b64a330e2b0109
- K11-E / K11E_CODE_AND_MODEL_AUDIT.md: exists=True, sha=d789ab9fbdad6c3c2f1ecf0be336107894dab59a358fb8fe51171853042c8b88
- K11-E / K11E_SEML_COMPARISON.csv: exists=True, sha=d531f4db0ea4daa95cb78564dff1f39f6762a11099c12f29ff5a2e6bb83d228c
- K11-E / K11E_SAME_EXPERT_REGRET.csv: exists=True, sha=f1616c4fb8b243bec5cbd5d44a1aacf80d747fda2992b9de41d904ee75007603
- K11-E / K11E_NODE_SELECTION.csv: exists=True, sha=6860485d06bc540819a0b85900538b87c66de63ccbb1ceae042d54dcd3c31543
- K12-A / K12A_FINAL_COMPARATIVE_REPORT.md: exists=True, sha=fa3c4bf54b98ec46fece28193ed4699482cd88bf8b353046c9f7d1f44b089f34
- K12-A / K12A_STATE_CONSISTENCY_AUDIT.md: exists=True, sha=c7cb9af06461b16df9616ad49ec9bc8319f08c93374439f85f7bcdc1661c0389
- K12-A / K12A_SAME_EXPERT_DIAGNOSTICS.md: exists=True, sha=b8340426c675d596826a5f2f6045cccc15746792b0a2bc5f82e3f66a86e7830e
- K12-A / K12A_ALL_METRICS.json: exists=True, sha=35387de4308914ca67d3143de7daab95a30864e85b0818791223037d6772459b
- K12-B / K12B_FINAL_COMPARATIVE_REPORT.md: exists=True, sha=ab92b67592b91a4cfaa80b82962f31be88f8a7292274f957c6853f5d2ade8ff2
- K12-B / K12B_ACTION_MAPPING_AUDIT.md: exists=True, sha=eda1d571cf4a973bd1b97141c97d46e017d418eaf7c8c32bd4429f4c34f99f49
- K12-B / K12B_MEC_SELECTION_DIAGNOSTICS.md: exists=True, sha=4d1d5a949227f5b5bb0d4be79a4db14c50b68559ee121e76a6c96b52f3d09626
- K12-B / K12B_ALL_METRICS.json: exists=True, sha=fc84bdbc4a433f65bf408bc0fb741b5dae5e72986c20320df9e6f19374117c1e
- K10-A/K11-A 6000 报告: exists=True, sha=3632e0ef94a0a2708a7f15d0e3e4bb63c3716e4ab3346bf46213578adc212d1d
