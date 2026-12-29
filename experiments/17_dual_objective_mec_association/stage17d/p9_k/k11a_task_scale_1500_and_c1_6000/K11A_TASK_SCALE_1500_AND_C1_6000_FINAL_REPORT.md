# K11-A Task-Scale 1500x4 + C1 6000 最终报告

- 实验：`K11-A-Task-Scale-1500x4-And-C1-6000`；分支：`exp/citynav-mec-fixed50m-topdown`
- 生成时间：2026-12-29 19:42:28（post-push 远端验证更新）
- 本实验目录：`/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_task_scale_1500_and_c1_6000`；服务器 runs：`/data/citynav_mec/runs/p9_k/k11a_task_scale_1500_and_c1_6000`；日志：`/data/citynav_mec/logs/p9_k/k11a_task_scale_1500_and_c1_6000`
- 结论先行；所有指标由原始history/journal独立重算/审计，未硬编码用户参考数值作为结果；参考值仅用于历史核验交叉检查。

## 第1部分 实验结论摘要

1. **1500×4 vs 1000×6 是否改善奖励提升与收敛？** 六算法逐算法最终训练Reward(Ep5501–6000原始均值)差值 (1500×4−1000×6): 平均 0.005962，4/6 个算法提升；逐算法：PPO 0.673611→0.670544 (Δ-0.003067)；SAC 0.675537→0.687408 (Δ0.011871)；DDQN 0.623365→0.618028 (Δ-0.005337)；DDPG 0.663600→0.690336 (Δ0.026735)；DQN 0.613396→0.616100 (Δ0.002704)；TD3 0.599456→0.602322 (Δ0.002866)。收敛到最终M200−0.01的episode中位/逐算法见第5/6部分；并非所有算法均改善，详见逐算法数据。
2. **是否改善SR？** 最终500轮训练SR差值 (1500×4−1000×6): 平均 4.67 个百分点，5/6 个算法提升；逐算法：PPO Δ1.00pp；SAC Δ5.00pp；DDQN Δ10.40pp；DDPG Δ9.40pp；DQN Δ-0.40pp；TD3 Δ2.60pp。SR为训练阶段窗口内全部任务为分母，不来自Val-Seen。
3. **是否降低成功任务平均单步时延？** 成功任务平均单步时延M500（Ep5501–6000）差值: 平均 1.329 ms，2/6 个算法降低；逐算法：PPO Δ1.079ms；SAC Δ-2.872ms；DDQN Δ10.674ms；DDPG Δ-6.619ms；DQN Δ2.024ms；TD3 Δ3.686ms。
4. **是否提高不同算法的稳定区分度？** 最后500轮M100奖励标准差（后期稳定性）差值平均 -0.00263（负值表示波动更低），最后500轮RewardStd差值平均 -0.00263；最终训练Reward跨算法极差 1000×6=0.0761 vs 1500×4=0.0880。区分度与稳定性需结合逐算法差异解读，不能仅凭均值判断。
5. **DDQN后期退化是否改善？** DDQN 1000×6: 最终Reward 0.623365, M100峰值 0.6603 (Ep4586), 峰值至最终回落 -0.0301, M100最终 0.6302, Ep4501–5000 Reward vs Ep5501–6000: 0.649252 vs 0.623365。DDQN 1500×4: 最终Reward 0.618028, M100峰值 0.6439 (Ep4621), 回落 -0.0288, M100最终 0.6151, Ep4501–5000 vs 5501–6000: 0.625359 vs 0.618028；Δ最终Reward=-0.005337。
6. **TD3动作坍塌是否缓解？** 最终500轮训练：1000×6 max_node_share=0.9546, 熵=0.0899；1500×4 max_node_share=0.9565, 熵=0.0867。固定离线probe（500固定状态，seed=20261228）：1000×6 各checkpoint maxshare={'3000': 1.0, '3500': 1.0, '4000': 1.0, '4500': 1.0, '5000': 1.0, '5500': 1.0, '6000': 1.0}, top1={'3000': 'node5', '3500': 'node5', '4000': 'node5', '4500': 'node5', '5000': 'node5', '5500': 'node5', '6000': 'node5'}；1500×4 maxshare={'3000': 1.0, '3500': 1.0, '4000': 1.0, '4500': 1.0, '5000': 1.0, '5500': 1.0, '6000': 1.0}, top1={'3000': 'node5', '3500': 'node5', '4000': 'node5', '4500': 'node5', '5000': 'node5', '5500': 'node5', '6000': 'node5'}。1500×4离线probe仍呈现高度集中/坍塌（maxshare≥0.8或熵≤0.3），未缓解。
7. **PPO是否仍然是值得进一步改进的算法？** 1000×6 PPO 最终Reward(5501–6000)=0.673611，Val-Seen(闭环保留Ep5500) AvgReward=0.698502, SR=54.12%, SLE=0.403863；1500×4 PPO 最终训练Reward=0.670544, SR500=54.60%, L500=124.533 ms, SLE_train500=0.393011。PPO在六DRL中闭环AvgReward排名第1/6、SLE排名1/6；其是否值得继续改进应依据这些相对排名与训练稳定性，而非仅凭单次结果。
8. **SAC是否仍然过于偏向降低时延？** SAC(1000×6, Ep4000) Val-Seen AvgReward=0.697345, SR=43.67%, 成功单步时延=106.912 ms, SLE=0.331688；六DRL中时延排名（越低越好）=1/6，SR排名=5/6。训练阶段1500×4 SAC 最终500轮 SR=45.80%, L=112.010 ms, Reward=0.687408。SAC时延导向是否过强需结合上述SR/时延/Reward权衡判断；本报告不将Val-Seen结果用于任何checkpoint选择。
9. **后续更推荐使用1000×6还是1500×4？** 基于本轮仅训练阶段证据：值得为1500×4开展Dev-300与Val-Seen验证。理由：1500×4 六算法最终训练Reward提升4/6、平均ΔReward=0.005962，SR提升5/6、平均ΔSR=4.67pp，时延降低2/6、平均ΔL=1.329ms。但**1500×4未做任何Dev-300/C1/Val-Seen/Val-Unseen/Test闭环测试**，因此不能宣称其闭环泛化性能已提高；所有结论基于单随机种子训练实验，不构成统计显著性结论。是否将1500×4转为正式协议需后续显式授权并补充闭环验证。

## 第2部分 实验配置与数据准备

- 六种正式DRL：PPO-LR5-Decay、SAC-S3、TD3-T0、DDQN-D3、DDPG-D2、Standard DQN。历史基线实际runtime配置从checkpoint config与effective_config逐项核对；Route B仅改变训练任务集/轮数（1500独立任务×4轮=6000 episode），网络、奖励、环境、优化器、LR调度、warmup、replay、target更新、epsilon/exploration、seed=42等全部保持不变。
- 关键配置核对：PPO hidden[256,256], lr 5e-4→1e-4 linear over4000 then1e-4, rollout2048/minibatch128/epochs4; SAC hidden3×256, actor/critic/alpha lr1e-4 fixed, batch128, auto alpha eta=0.3 (target entropy coef; target entropy=eta*log(K_feasible)≈0.690), alpha_init3e-4,min1e-5,max0.003 (clamp upper bound, NOT fixed alpha=0.003); TD3-T0 hidden3×256, actor/critic lr1e-4 fixed, batch128, twin critics/delayed policy/target smoothing; DDQN-D3 hidden3×256, fixed lr1e-3, batch64, true Double DQN; DDPG-D2 hidden3×256, fixed lr5e-5, batch64; Standard DQN hidden3×256, fixed lr1e-3, batch64, standard target max feasible Q_target, double_dqn=false. 详见 `BASELINE_CONFIG_AUDIT.md`、`baseline_config_registry.json`、`baseline_config_comparison.csv`。
- 环境/奖励：K11-A 159维状态（含冻结专家闭环SR特征/预测器）、10维MEC候选动作、5类冻结stage14r专家、K10-A奖励 `R_i=0.1*S_i+0.9*(1-L_i/400)` 与零服务处理全部沿用历史实现；原/新wrapper抽样任务对比与奖励身份检查通过（`audit/CONFIG_AND_ENVIRONMENT_AUDIT.md`、`audit/env_consistency_check.json`）。
- Historical 1000×6 Ep5501–6000参考核验（原始history逐条重算）：PPO 0.673611 vs ref 0.673611 (|Δ|=1.80e-07, n=500)；SAC 0.675537 vs ref 0.675537 (|Δ|=1.86e-07, n=500)；TD3 0.599456 vs ref 0.599456 (|Δ|=4.06e-07, n=500)；DDQN 0.623365 vs ref 0.623365 (|Δ|=4.84e-07, n=500)；DDPG 0.663600 vs ref 0.663600 (|Δ|=4.24e-07, n=500)；DQN 0.613396 vs ref 0.613396 (|Δ|=1.86e-07, n=500)。全部匹配=True。
- Train1500构建：来源为历史验证的P9/P8 train4000池（SHA `91e27f80efcee7bd87190da7cdc1c416a7755023109f35098f88b2fa10f3316a`），Train1000(1000)+Extra500(500)=1500唯一任务；Extra500用与Train1000相同的 map × 起终点距离四分位分层比例抽样（固定seed 20261229），排除Train1000、Dev-300、Val-Seen、Val-Unseen、Test及已知本地dev集合；Train1000∩Extra500空集；Extra500与Dev-300/Val-Seen/Val-Unseen/Test键/坐标交集均为0。四轮独立排列（seed=20261258）每轮完整置换0..1499，6000 episode映射中每个任务恰好出现4次。详见 `reports/TRAIN1500_CONSTRUCTION_REPORT.md`、`configs/task_overlap_audit.json`、`configs/task_order_audit.json`、`reports/task_distribution_comparison.csv`。

## 第3部分 路线A完整C1结果（六算法×六候选点=36组）

C1规则：固定Dev-300 300任务，逐任务闭环、原始K10-A奖励；候选严格 `[3500,4000,4500,5000,5500,6000]`；最大化未舍入Dev-300平均奖励；平局：更高SR→更低成功单步时延→更低episode；不使用SLE/训练奖励/Val-Seen；无≤3000或>6000候选。

### PPO — 选中 Ep5500

- 来源：`/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/runs/K11-A-PPO-LR5-Decay/stage_5500.pt`；SHA256 `8a94bfd8b90deebbfe58e6c612a1f7cbcaa38abd55367bac251da74dd4bd0eb9`；选中Dev AvgReward=0.7001124425，SR=50.67%，L=110.123 ms。

| Rank | Ep | Dev AvgReward | SR% | L_success ms | C_success ms | SLE(aux) | maxshare | entropy | Selected | Result Source |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | 5500 | 0.7001124425 | 50.67 | 110.123 | 4733.259 | 0.3811 | 0.2174 | 0.8431 | YES | reused_k11a_ppo_e_lr5_verified |
| 2 | 4000 | 0.6948938816 | 48.33 | 110.713 | 4393.568 | 0.3629 | 0.2766 | 0.8861 |  | reused_k11a_ppo_e_lr5_verified |
| 3 | 3500 | 0.6901285839 | 49.33 | 113.713 | 4982.771 | 0.3671 | 0.3158 | 0.7685 |  | reused_k11a_ppo_e_lr5_verified |
| 4 | 4500 | 0.6896479609 | 48.33 | 114.463 | 4710.370 | 0.3589 | 0.2513 | 0.7699 |  | reused_k11a_ppo_e_lr5_verified |
| 5 | 5000 | 0.6860454013 | 47.00 | 115.221 | 5106.724 | 0.3482 | 0.3035 | 0.7205 |  | reused_k11a_ppo_e_lr5_verified |
| 6 | 6000 | 0.6843021054 | 48.67 | 114.789 | 4968.681 | 0.3610 | 0.3363 | 0.6947 |  | reused_k11a_ppo_e_lr5_verified |

### SAC — 选中 Ep4000

- 来源：`/data/citynav_mec/runs/p9_k/k11a_td3_sac_hyperparam/runs/K11-A-SAC-S3-Eta03-AlphaMax003/stage_4000.pt`；SHA256 `d69959e53ec0459ccc5417e828461649e2ee258d590d43179cc90be3ecff43d1`；选中Dev AvgReward=0.6982236842，SR=40.33%，L=102.212 ms。

| Rank | Ep | Dev AvgReward | SR% | L_success ms | C_success ms | SLE(aux) | maxshare | entropy | Selected | Result Source |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | 4000 | 0.6982236842 | 40.33 | 102.212 | 3705.398 | 0.3106 | 0.2192 | 0.8486 | YES | reused_k11a_baseline_completion_verified |
| 2 | 5500 | 0.6947964532 | 40.00 | 105.933 | 3490.181 | 0.3047 | 0.3065 | 0.7906 |  | new_route_a_eval_20261229 |
| 3 | 3500 | 0.6947849626 | 41.67 | 105.415 | 3905.183 | 0.3178 | 0.2461 | 0.8162 |  | reused_k11a_baseline_completion_verified |
| 4 | 6000 | 0.6934397990 | 44.00 | 113.178 | 4266.727 | 0.3280 | 0.2641 | 0.8028 |  | new_route_a_eval_20261229 |
| 5 | 5000 | 0.6933877666 | 42.00 | 107.770 | 4061.803 | 0.3182 | 0.2877 | 0.8116 |  | reused_k11a_baseline_completion_verified |
| 6 | 4500 | 0.6919292925 | 40.67 | 107.711 | 3998.047 | 0.3081 | 0.2209 | 0.8611 |  | reused_k11a_baseline_completion_verified |

### DDQN — 选中 Ep4500

- 来源：`/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDQN-B64-LR1e3-6000/stage_4500.pt`；SHA256 `e608d0e2b2cb88bb49eae723d3c74b17a81f604c83dd6ad1b3480037bb4da447`；选中Dev AvgReward=0.6699643177，SR=49.33%，L=117.216 ms。

| Rank | Ep | Dev AvgReward | SR% | L_success ms | C_success ms | SLE(aux) | maxshare | entropy | Selected | Result Source |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | 4500 | 0.6699643177 | 49.33 | 117.216 | 4929.866 | 0.3632 | 0.2444 | 0.8038 | YES | reused_k11a_baseline_completion_verified |
| 2 | 5000 | 0.6576831750 | 45.67 | 121.515 | 4913.399 | 0.3318 | 0.2587 | 0.8077 |  | reused_k11a_baseline_completion_verified |
| 3 | 5500 | 0.6542194293 | 43.00 | 127.808 | 4926.299 | 0.3063 | 0.3714 | 0.7834 |  | new_route_a_eval_20261229 |
| 4 | 3500 | 0.6525277107 | 49.33 | 130.339 | 5816.309 | 0.3487 | 0.3052 | 0.7847 |  | reused_k11a_baseline_completion_verified |
| 5 | 6000 | 0.6377176830 | 47.33 | 134.023 | 5539.473 | 0.3306 | 0.3627 | 0.8158 |  | new_route_a_eval_20261229 |
| 6 | 4000 | 0.6279863571 | 53.67 | 140.107 | 6608.885 | 0.3675 | 0.5710 | 0.5594 |  | reused_k11a_baseline_completion_verified |

### DDPG — 选中 Ep6000

- 来源：`/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDPG-B64-LR5e5-6000/stage_6000.pt`；SHA256 `8c2e54c88e552c0640da692e86d748765f9bbd8eb791b7ebfb7f2282a687fe61`；选中Dev AvgReward=0.6898962183，SR=46.67%，L=113.093 ms。

| Rank | Ep | Dev AvgReward | SR% | L_success ms | C_success ms | SLE(aux) | maxshare | entropy | Selected | Result Source |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | 6000 | 0.6898962183 | 46.67 | 113.093 | 4168.403 | 0.3479 | 0.3070 | 0.7464 | YES | new_route_a_eval_20261229 |
| 2 | 4500 | 0.6648627145 | 40.00 | 117.797 | 4020.067 | 0.2940 | 0.3647 | 0.5511 |  | reused_k11a_baseline_completion_verified |
| 3 | 5000 | 0.6641349101 | 42.33 | 123.597 | 4402.142 | 0.3056 | 0.2836 | 0.6779 |  | reused_k11a_baseline_completion_verified |
| 4 | 5500 | 0.6621283907 | 47.00 | 122.661 | 4740.205 | 0.3403 | 0.2942 | 0.7275 |  | new_route_a_eval_20261229 |
| 5 | 4000 | 0.6476881361 | 36.67 | 124.840 | 4283.011 | 0.2637 | 0.4878 | 0.5155 |  | reused_k11a_baseline_completion_verified |
| 6 | 3500 | 0.6323727970 | 40.33 | 134.618 | 4974.049 | 0.2812 | 0.3212 | 0.5947 |  | reused_k11a_baseline_completion_verified |

### DQN — 选中 Ep6000

- 来源：`/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/runs/K11-A-DQN-B64-LR1e3-6000/stage_6000.pt`；SHA256 `0cfd17f98f087ec7eec17008c73e5d2463b0d834d388dd4dc184f1d04f5cacb0`；选中Dev AvgReward=0.6418672780，SR=52.33%，L=130.167 ms。

| Rank | Ep | Dev AvgReward | SR% | L_success ms | C_success ms | SLE(aux) | maxshare | entropy | Selected | Result Source |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | 6000 | 0.6418672780 | 52.33 | 130.167 | 6060.023 | 0.3701 | 0.6577 | 0.5418 | YES | new_route_a_eval_20261229 |
| 2 | 5500 | 0.6341293535 | 47.67 | 134.628 | 6087.720 | 0.3323 | 0.5350 | 0.7111 |  | new_route_a_eval_20261229 |
| 3 | 4000 | 0.6272124264 | 50.00 | 141.170 | 6544.959 | 0.3412 | 0.5007 | 0.6986 |  | reused_k11a_baseline_completion_verified |
| 4 | 5000 | 0.6202848737 | 49.67 | 141.077 | 6245.328 | 0.3390 | 0.5088 | 0.6856 |  | reused_k11a_baseline_completion_verified |
| 5 | 3500 | 0.6152442128 | 45.67 | 141.770 | 5838.795 | 0.3110 | 0.4730 | 0.5298 |  | reused_k11a_baseline_completion_verified |
| 6 | 4500 | 0.6089199287 | 49.33 | 144.178 | 6504.401 | 0.3333 | 0.5293 | 0.6506 |  | reused_k11a_baseline_completion_verified |

### TD3 — 选中 Ep3500

- 来源：`/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-TD3/stage_3500.pt`；SHA256 `767c64db7564ecdc7a11d681482342428d863c3442ec9e698a67e4304b414433`；选中Dev AvgReward=0.6229209587，SR=46.33%，L=139.358 ms。

| Rank | Ep | Dev AvgReward | SR% | L_success ms | C_success ms | SLE(aux) | maxshare | entropy | Selected | Result Source |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | 3500 | 0.6229209587 | 46.33 | 139.358 | 5548.843 | 0.3181 | 1.0000 | -0.0000 | YES | reused_k11a_baseline_final_verified |
| 2 | 4000 | 0.6229209587 | 46.33 | 139.358 | 5548.843 | 0.3181 | 1.0000 | -0.0000 |  | reused_k11a_baseline_final_verified |
| 3 | 4500 | 0.6229209587 | 46.33 | 139.358 | 5548.843 | 0.3181 | 1.0000 | -0.0000 |  | reused_k11a_baseline_final_verified |
| 4 | 5000 | 0.6229209587 | 46.33 | 139.358 | 5548.843 | 0.3181 | 1.0000 | -0.0000 |  | reused_k11a_baseline_final_verified |
| 5 | 5500 | 0.6229209587 | 46.33 | 139.358 | 5548.843 | 0.3181 | 1.0000 | -0.0000 |  | reused_k11a_baseline_final_verified |
| 6 | 6000 | 0.6229209587 | 46.33 | 139.358 | 5548.843 | 0.3181 | 1.0000 | -0.0000 |  | reused_k11a_baseline_final_verified |

- 30个新增/复用候选结果全部独立重算审计通过；无Val-Seen反选；选中checkpoint服务器副本已校验SHA一致；完整CSV/JSON见 `dev300/`。

## 第4部分 路线A正式九策略Val-Seen结果（2498唯一任务）

| Algorithm | Checkpoint | Training Reward (5501–6000, 1000x6) | Val-Seen Average Reward | SR | Successful Single-step Latency (ms) | Successful Cumulative Latency (ms) | SLE | Result Source |
|---|---|---:|---:|---:|---:|---:|---:|---|
| PPO | Ep5500 (stage_5500.pt) | 0.673611 | 0.698502 | 54.1233% | 112.804 | 5710.219 | 0.403863 | reused_k11a_ppo_e_lr5_val_seen_verified |
| SAC | Ep4000 (stage_4000.pt) | 0.675537 | 0.697345 | 43.6749% | 106.912 | 4305.602 | 0.331688 | reused_k11a_baseline_completion_val_seen_verified |
| DDQN | Ep4500 (stage_4500.pt) | 0.623365 | 0.655475 | 50.0801% | 125.305 | 6241.617 | 0.359607 | reused_k11a_baseline_completion_val_seen_verified |
| DDPG | Ep6000 (stage_6000.pt) | 0.663600 | 0.686859 | 45.0761% | 116.096 | 4864.568 | 0.333015 | new_route_a_val_seen_20261229 |
| DQN | Ep6000 (stage_6000.pt) | 0.613396 | 0.634001 | 54.8038% | 138.041 | 7113.325 | 0.377822 | new_route_a_val_seen_20261229 |
| TD3 | Ep3500 (stage_3500.pt) | 0.599456 | 0.608187 | 41.7934% | 144.944 | 6103.170 | 0.281636 | reused_k11a_td3_c1_late_val_seen_verified |
| Min-Latency | Fixed historical policy | — | 0.745031 | 48.2386% | 91.031 | 4265.802 | 0.383583 | historical_fixed_policy_journal_audited_reused |
| Max-Quality-SR | Fixed historical policy | — | 0.567215 | 58.3267% | 171.990 | 8887.207 | 0.357556 | historical_fixed_policy_journal_audited_reused |
| RAGA-SR | Fixed historical policy | — | 0.744879 | 49.0392% | 91.068 | 4256.592 | 0.389910 | historical_fixed_policy_journal_audited_reused |

排名（基于同一2498任务闭环结果；DRL内部/九策略）：
- **AvgReward** — DRL(6): PPO 0.6985 > SAC 0.6973 > DDPG 0.6869 > DDQN 0.6555 > DQN 0.6340 > TD3 0.6082；九策略: Min-Latency 0.7450 > RAGA-SR 0.7449 > PPO 0.6985 > SAC 0.6973 > DDPG 0.6869 > DDQN 0.6555 > DQN 0.6340 > TD3 0.6082 > Max-Quality-SR 0.5672
- **SLE** — DRL(6): PPO 0.4039 > DQN 0.3778 > DDQN 0.3596 > DDPG 0.3330 > SAC 0.3317 > TD3 0.2816；九策略: PPO 0.4039 > RAGA-SR 0.3899 > Min-Latency 0.3836 > DQN 0.3778 > DDQN 0.3596 > Max-Quality-SR 0.3576 > DDPG 0.3330 > SAC 0.3317 > TD3 0.2816
- **SR%** — DRL(6): DQN 54.80 > PPO 54.12 > DDQN 50.08 > DDPG 45.08 > SAC 43.67 > TD3 41.79；九策略: Max-Quality-SR 58.33 > DQN 54.80 > PPO 54.12 > DDQN 50.08 > RAGA-SR 49.04 > Min-Latency 48.24 > DDPG 45.08 > SAC 43.67 > TD3 41.79
- **L_success(ms, lower better)** — DRL(6): TD3 144.9441 > DQN 138.0410 > DDQN 125.3051 > DDPG 116.0955 > PPO 112.8042 > SAC 106.9123；九策略: Max-Quality-SR 171.9898 > TD3 144.9441 > DQN 138.0410 > DDQN 125.3051 > DDPG 116.0955 > PPO 112.8042 > SAC 106.9123 > RAGA-SR 91.0677 > Min-Latency 91.0314
- DRL内部训练Reward(5501–6000,1000×6)排名: SAC 0.675537 > PPO 0.673611 > DDPG 0.663600 > DDQN 0.623365 > DQN 0.613396 > TD3 0.599456

双目标权衡专项：
- PPO vs SAC: PPO AvgReward=0.698502 vs SAC=0.697345；SR 54.12% vs 43.67%；L 112.804 vs 106.912 ms；SLE 0.403863 vs 0.331688。
- PPO vs RAGA-SR: PPO Reward/SR/L/SLE=0.698502/54.12%/112.804ms/0.403863; RAGA-SR=0.744879/49.04%/91.068ms/0.389910。
- PPO vs Min-Latency: PPO Reward/SR/L/SLE=0.698502/54.12%/112.804ms/0.403863; Min-Latency=0.745031/48.24%/91.031ms/0.383583。
- PPO vs Max-Quality-SR: PPO Reward/SR/L/SLE=0.698502/54.12%/112.804ms/0.403863; Max-Quality-SR=0.567215/58.33%/171.990ms/0.357556。
- 固定策略三行仅复用历史2498 journal（Min-Latency/Max-Quality-SR/RAGA-SR，独立审计通过），未加入Weighted0.5/RAGA-F1/SWGA等其他策略；所有DRL结果按C1选中checkpoint完整2498新评估或经严格SHA/配置/任务顺序/journal审计复用；未做Val-Unseen/Test。

## 第5部分 路线B训练效果（1500独立任务×4轮=6000 episode；六算法共36000 episode）

| Algorithm | Episodes | Final Reward(5501–6000 raw mean) | Final500 Reward Std | Final500 SR | Final500 L_success(ms) | Final500 Training SLE | Final500 maxshare | Final500 entropy | Final M100 | Final M200 | M100 Peak (Ep) | Peak→Final Drawdown | Convergence Ep(M200 within0.01) | Late M100 Std(last500) | Env Steps | Updates | Train Sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| PPO | 6000/6000 | 0.670544 | 0.090419 | 54.60% | 124.533 | 0.393011 | 0.6408 | 0.3898 | 0.6776 | 0.6752 | 0.6854 (Ep5533) | -0.0078 | 3434 | 0.006656 | 423809 | 206 | 13448.6 |
| SAC | 6000/6000 | 0.687408 | 0.075284 | 45.80% | 112.010 | 0.342573 | 0.5725 | 0.4579 | 0.6868 | 0.6838 | 0.7003 (Ep4913) | -0.0134 | 2848 | 0.004406 | 364478 | 90620 | 16417.7 |
| DDQN | 6000/6000 | 0.618028 | 0.104947 | 55.40% | 146.888 | 0.370904 | 0.5777 | 0.4653 | 0.6151 | 0.6167 | 0.6439 (Ep4621) | -0.0288 | 3586 | 0.008368 | 403202 | 100300 | 16153.5 |
| DDPG | 6000/6000 | 0.690336 | 0.081312 | 52.60% | 116.022 | 0.388688 | 0.6621 | 0.3595 | 0.6979 | 0.6925 | 0.7053 (Ep5730) | -0.0073 | 3508 | 0.004831 | 403176 | 100295 | 17999.2 |
| DQN | 6000/6000 | 0.616100 | 0.101403 | 51.20% | 147.231 | 0.342390 | 0.5458 | 0.4976 | 0.6303 | 0.6140 | 0.6481 (Ep4762) | -0.0178 | 3493 | 0.010514 | 416616 | 103654 | 17855.2 |
| TD3 | 6000/6000 | 0.602322 | 0.110703 | 43.00% | 151.389 | 0.283532 | 0.9565 | 0.0867 | 0.5994 | 0.6012 | 0.6262 (Ep5300) | -0.0268 | 2233 | 0.007732 | 370672 | 92169 | 12665.8 |

每1500轮阶段统计（route B；SR分母为窗口全部任务；成功时延仅成功任务；无成功为NaN）：

| Algorithm | Stage | Reward Mean | Reward Std | SR% | L_success(ms) | C_success(ms) | Training SLE | maxshare | entropy |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO | 1-1500 | 0.593275 | 0.087885 | 49.93% | 155.003 | 7008.609 | 0.325188 | 0.3661 | 0.7779 |
| PPO | 1501-3000 | 0.639385 | 0.082455 | 53.33% | 136.944 | 6296.450 | 0.369001 | 0.5031 | 0.6120 |
| PPO | 3001-4500 | 0.657520 | 0.088454 | 51.07% | 129.204 | 5820.706 | 0.362211 | 0.6015 | 0.4509 |
| PPO | 4501-6000 | 0.665877 | 0.090526 | 52.93% | 125.582 | 5973.495 | 0.379765 | 0.6297 | 0.4071 |
| SAC | 1-1500 | 0.592656 | 0.112024 | 45.00% | 151.662 | 6683.682 | 0.296442 | 0.8779 | 0.1303 |
| SAC | 1501-3000 | 0.654998 | 0.083467 | 42.20% | 124.308 | 4905.908 | 0.303969 | 0.5808 | 0.4491 |
| SAC | 3001-4500 | 0.680508 | 0.073994 | 40.87% | 112.754 | 4382.606 | 0.304989 | 0.5590 | 0.4680 |
| SAC | 4501-6000 | 0.687605 | 0.074717 | 43.07% | 111.400 | 4391.883 | 0.322720 | 0.5540 | 0.4731 |
| DDQN | 1-1500 | 0.555567 | 0.089238 | 49.60% | 171.357 | 7550.994 | 0.304765 | 0.2178 | 0.9057 |
| DDQN | 1501-3000 | 0.571193 | 0.092574 | 48.93% | 163.521 | 7359.211 | 0.309297 | 0.3322 | 0.8012 |
| DDQN | 3001-4500 | 0.601992 | 0.102365 | 48.60% | 149.442 | 6672.930 | 0.322585 | 0.4866 | 0.5842 |
| DDQN | 4501-6000 | 0.615778 | 0.102454 | 48.60% | 142.669 | 6419.898 | 0.329992 | 0.5395 | 0.4993 |
| DDPG | 1-1500 | 0.564906 | 0.087225 | 48.13% | 168.098 | 7292.341 | 0.299283 | 0.2683 | 0.8819 |
| DDPG | 1501-3000 | 0.621008 | 0.082969 | 48.87% | 143.460 | 6163.831 | 0.330932 | 0.4441 | 0.7120 |
| DDPG | 3001-4500 | 0.671246 | 0.080481 | 47.80% | 120.264 | 5326.582 | 0.348656 | 0.6406 | 0.4169 |
| DDPG | 4501-6000 | 0.687697 | 0.077146 | 49.53% | 115.626 | 5246.867 | 0.366468 | 0.6652 | 0.3511 |
| DQN | 1-1500 | 0.549868 | 0.090363 | 50.07% | 174.499 | 7862.599 | 0.304094 | 0.2194 | 0.9071 |
| DQN | 1501-3000 | 0.561124 | 0.095114 | 49.47% | 170.584 | 7673.619 | 0.304807 | 0.3301 | 0.8001 |
| DQN | 3001-4500 | 0.592162 | 0.104853 | 49.20% | 153.545 | 7147.933 | 0.322026 | 0.4793 | 0.5920 |
| DQN | 4501-6000 | 0.615929 | 0.106192 | 49.40% | 144.325 | 6597.003 | 0.333583 | 0.5324 | 0.5070 |
| TD3 | 1-1500 | 0.562161 | 0.087801 | 49.73% | 169.317 | 7492.980 | 0.307868 | 0.2835 | 0.8756 |
| TD3 | 1501-3000 | 0.582640 | 0.096673 | 46.73% | 157.288 | 6798.467 | 0.301945 | 0.5856 | 0.6195 |
| TD3 | 3001-4500 | 0.598476 | 0.110001 | 41.00% | 148.163 | 6120.183 | 0.273320 | 0.8855 | 0.2086 |
| TD3 | 4501-6000 | 0.602876 | 0.112943 | 40.47% | 145.683 | 6135.475 | 0.272022 | 0.9548 | 0.0904 |

每500轮完整统计已保存 `data/route_b_training_window_metrics_all.csv`（12区间×6算法）；关键区间摘要：

| Algorithm | Window | Reward Mean | Reward Std | SR% | L_success(ms) | Training SLE | maxshare | entropy |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| PPO | 1-500 | 0.563178 | 0.086655 | 47.60% | 166.727 | 0.297435 | 0.2447 | 0.8858 |
| PPO | 3501-4000 | 0.655918 | 0.093288 | 51.20% | 129.790 | 0.362482 | 0.6045 | 0.4474 |
| PPO | 4001-4500 | 0.656994 | 0.087277 | 49.60% | 127.696 | 0.353492 | 0.6256 | 0.4163 |
| PPO | 4501-5000 | 0.663268 | 0.088675 | 51.80% | 125.803 | 0.371376 | 0.6222 | 0.4199 |
| PPO | 5501-6000 | 0.670544 | 0.090419 | 54.60% | 124.533 | 0.393011 | 0.6408 | 0.3898 |
| SAC | 1-500 | 0.595298 | 0.112898 | 48.60% | 148.034 | 0.324125 | 0.9519 | 0.0556 |
| SAC | 3501-4000 | 0.682569 | 0.075974 | 41.80% | 111.804 | 0.312849 | 0.5622 | 0.4721 |
| SAC | 4001-4500 | 0.681616 | 0.073731 | 39.20% | 111.932 | 0.293276 | 0.5540 | 0.4677 |
| SAC | 4501-5000 | 0.690949 | 0.074165 | 42.80% | 109.776 | 0.322286 | 0.5453 | 0.4775 |
| SAC | 5501-6000 | 0.687408 | 0.075284 | 45.80% | 112.010 | 0.342573 | 0.5725 | 0.4579 |
| DDQN | 1-500 | 0.547044 | 0.088698 | 49.40% | 175.807 | 0.298591 | 0.1929 | 0.9216 |
| DDQN | 3501-4000 | 0.605135 | 0.102880 | 50.20% | 149.067 | 0.333628 | 0.4863 | 0.5814 |
| DDQN | 4001-4500 | 0.609213 | 0.106812 | 45.80% | 143.701 | 0.309916 | 0.5325 | 0.5070 |
| DDQN | 4501-5000 | 0.625359 | 0.096376 | 46.20% | 135.919 | 0.320712 | 0.5312 | 0.5073 |
| DDQN | 5501-6000 | 0.618028 | 0.104947 | 55.40% | 146.888 | 0.370904 | 0.5777 | 0.4653 |
| DDPG | 1-500 | 0.548444 | 0.089548 | 47.20% | 173.009 | 0.288265 | 0.2046 | 0.9181 |
| DDPG | 3501-4000 | 0.671555 | 0.079852 | 46.60% | 120.281 | 0.339886 | 0.6633 | 0.3909 |
| DDPG | 4001-4500 | 0.684900 | 0.077088 | 46.40% | 113.489 | 0.345518 | 0.6785 | 0.3344 |
| DDPG | 4501-5000 | 0.690171 | 0.073596 | 49.20% | 113.234 | 0.366650 | 0.6574 | 0.3525 |
| DDPG | 5501-6000 | 0.690336 | 0.081312 | 52.60% | 116.022 | 0.388688 | 0.6621 | 0.3595 |
| DQN | 1-500 | 0.547670 | 0.088561 | 50.20% | 174.407 | 0.305007 | 0.1935 | 0.9232 |
| DQN | 3501-4000 | 0.594244 | 0.101402 | 49.00% | 154.571 | 0.319585 | 0.4732 | 0.5936 |
| DQN | 4001-4500 | 0.588925 | 0.108097 | 50.20% | 156.294 | 0.325465 | 0.5176 | 0.5255 |
| DQN | 4501-5000 | 0.625757 | 0.106261 | 49.60% | 137.357 | 0.342710 | 0.5241 | 0.5110 |
| DQN | 5501-6000 | 0.616100 | 0.101403 | 51.20% | 147.231 | 0.342390 | 0.5458 | 0.4976 |
| TD3 | 1-500 | 0.552119 | 0.086775 | 48.80% | 172.811 | 0.298254 | 0.2030 | 0.9189 |
| TD3 | 3501-4000 | 0.598408 | 0.110696 | 40.60% | 145.433 | 0.273147 | 0.9063 | 0.1794 |
| TD3 | 4001-4500 | 0.597346 | 0.113386 | 39.00% | 148.461 | 0.259725 | 0.9535 | 0.0935 |
| TD3 | 4501-5000 | 0.601975 | 0.111683 | 41.00% | 144.833 | 0.276391 | 0.9546 | 0.0914 |
| TD3 | 5501-6000 | 0.602322 | 0.110703 | 43.00% | 151.389 | 0.283532 | 0.9565 | 0.0867 |

- 路线B仅训练与训练诊断；每算法原始逐episode记录（含task_id/task_index/round/round_pos/reward/success/latency/termination/selected node/expert counts/maxshare/entropy/LR/global_step/update_count/time）保存于 `training/{task}/raw_episode_records.csv.gz` 与 `history.jsonl.gz`；原始history保留全量字段。

## 第6部分 1000×6 与 1500×4 直接对比（逐算法，不使用六算法平均值替代逐算法判断）

| Algorithm | 1000×6 Reward | 1500×4 Reward | ΔReward | ΔSR(pp) | ΔL(ms) | ΔTrainingSLE | ΔRewardStd(5501–6000) | ΔMaxNodeShare | ΔActionEntropy | 1000×6 EnvSteps/Updates | 1500×4 EnvSteps/Updates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| PPO | 0.673611 | 0.670544 | -0.003067 | 1.00 | 1.079 | 0.005897 | 0.010284 | 0.1142 | -0.1297 | 414314/202 | 423809/206 |
| SAC | 0.675537 | 0.687408 | 0.011871 | 5.00 | -2.872 | 0.040036 | -0.010098 | -0.0009 | 0.0081 | 325377/80845 | 364478/90620 |
| DDQN | 0.623365 | 0.618028 | -0.005337 | 10.40 | 10.674 | 0.058821 | 0.000533 | 0.0299 | -0.0290 | 395362/98340 | 403202/100300 |
| DDPG | 0.663600 | 0.690336 | 0.026735 | 9.40 | -6.619 | 0.075895 | -0.007753 | 0.0067 | -0.0002 | 365397/90850 | 403176/100295 |
| DQN | 0.613396 | 0.616100 | 0.002704 | -0.40 | 2.024 | -0.005025 | -0.004850 | 0.0269 | -0.0278 | 411878/102469 | 416616/103654 |
| TD3 | 0.599456 | 0.602322 | 0.002866 | 2.60 | 3.686 | 0.013793 | -0.003898 | 0.0019 | -0.0032 | 374645/93162 | 370672/92169 |

- 完整逐算法差异CSV：`data/task_scale_comparison_1000x6_vs_1500x4.csv`（含Reward/训练SR/L/SLE/RewardStd/maxshare/entropy、收敛episode、后期M100标准差、实际环境步数/更新次数）。
- 解读注意：两组均为6000 episode，但1500×4使用1500独立任务×4轮 vs 1000×6使用1000独立任务×6轮；任务难度分布与每episode交互步数不同，实际总环境步数/更新次数如上表，不能将所有差异简单归因于任务数量；任务数量增加与重复次数减少同时发生。
- 单随机种子（seed=42）结果；不构成统计显著性结论。1000×6对照为正式历史基线（其中TD3-T0 Ep5501–6000来自baseline-final同任务续训history；配置审计一致）；1500×4为本次全新训练。
- **重要限制：1500×4未执行任何Dev-300/C1/Val-Seen/Val-Unseen/Test闭环测试，因此本部分不得宣称1500×4的Val-Seen泛化性能已提高。**

### TD3-T0 策略集中诊断
- 训练曲线/集中度诊断见 Figure 10（Reward M200、SR M200、maxshare rolling100、归一化动作熵rolling100、以及两配置500-ep MEC节点选择热力图）。
- 固定离线probe（500固定随机状态 seed=20261228；前向argmax；非环境rollout、非闭环、不用于筛选）：available=14/14。
  - T0_1000x6: maxshare={'3000': 1.0, '3500': 1.0, '4000': 1.0, '4500': 1.0, '5000': 1.0, '5500': 1.0, '6000': 1.0}；归一化熵={'3000': -0.0, '3500': -0.0, '4000': -0.0, '4500': -0.0, '5000': -0.0, '5500': -0.0, '6000': -0.0}；top1_node={'3000': 'node5', '3500': 'node5', '4000': 'node5', '4500': 'node5', '5000': 'node5', '5500': 'node5', '6000': 'node5'}；collapse_risk={'3000': True, '3500': True, '4000': True, '4500': True, '5000': True, '5500': True, '6000': True}。
  - TD3_1500x4: maxshare={'3000': 1.0, '3500': 1.0, '4000': 1.0, '4500': 1.0, '5000': 1.0, '5500': 1.0, '6000': 1.0}；归一化熵={'3000': -0.0, '3500': -0.0, '4000': -0.0, '4500': -0.0, '5000': -0.0, '5500': -0.0, '6000': -0.0}；top1_node={'3000': 'node5', '3500': 'node5', '4000': 'node5', '4500': 'node5', '5000': 'node5', '5500': 'node5', '6000': 'node5'}；collapse_risk={'3000': True, '3500': True, '4000': True, '4500': True, '5000': True, '5500': True, '6000': True}。
- 离线probe结果与训练阶段动作分布/熵/热力图共同用于判断策略集中；即使probe呈单节点也不等同闭环性能，且本轮不据此调参或修改TD3。

## 第7部分 后续建议

- 是否值得为1500×4开展Dev-300与Val-Seen：基于本轮训练证据，值得为1500×4开展Dev-300与Val-Seen验证；若后续授权，应使用与1000×6完全相同的Dev-300 300任务与Val-Seen 2498协议及统一C1候选规则进行闭环验证，不预先假定其更好。
- 是否保留原1000×6作为正式协议：本轮1000×6六算法完成统一C1(3500–6000)与九策略Val-Seen闭环基准，可作为当前正式协议基线；是否变更正式协议需以闭环结果与后续授权为准，不能仅凭训练Reward替换。
- 是否需要进一步诊断TD3：1500×4最终训练maxshare=0.9565、熵=0.0867；离线probe maxshare={'3000': 1.0, '3500': 1.0, '4000': 1.0, '4500': 1.0, '5000': 1.0, '5500': 1.0, '6000': 1.0}。策略集中/坍塌仍明显，建议在获得授权后进一步从动作分布、探索机制与优化目标层面诊断，而非仅调整宽度；本轮不自行开展新算法改进。
- 后续PPO改进应采用哪种训练任务规模：结合PPO在1000×6闭环中的优势与1500×4训练差异逐项决定；当前证据仅支持训练阶段结论，后续如开展PPO改进需经明确授权并固定基线协议，本轮不启动任何未经授权的新算法/超参数/网络结构实验。

## 附：交付物、可复现性与GitHub远端验证

- 主要产物：`configs/`、`BASELINE_CONFIG_AUDIT.md`、`baseline_config_registry.json`、`baseline_config_comparison.csv`、`reports/TRAIN1500_CONSTRUCTION_REPORT.md`、`audit/`、`dev300/`、`val_seen/`、`training/`、`stages/`、`plots/`、`plots/source/`、`REPRODUCE.md`、`final_status/`（acceptance_checklist、final_audit、checkpoint_manifest、completion_manifest、EXPERIMENT_STATE、GITHUB_VERIFY、FINAL_PUSHED）。
- checkpoint SHA清单：120 个新训练checkpoint文件 + 36 个route-A候选 + 6 个selected副本；全部新训练/候选存在=True，recorded SHA匹配=True；大型checkpoint保留在服务器原目录，未提交Git。
- 图表：Figures1–10（300dpi PNG+PDF+源CSV+脚本，见 `plots/plots_manifest.json`；route-A列可见 `plots/route_a_manifest.json`）；源脚本 `scripts/ts_plots.py`。

### GitHub 远端验证
- 最终交付推送：stage=`stage5_final_delivery`，commit=`fd2554e286cd123401ce621ae4fb847792389b66`，all_done=True，remote_verified=True，time=2026-12-29 19:40:27。
- 验证记录：`final_status/GITHUB_VERIFY.json` stage5 commit=`fd2554e286cd123401ce621ae4fb847792389b66` remote_verified=True；stage5b_commit=`recorded after Stage5b push`；authoritative files `final_status/GITHUB_VERIFY.json`、`final_status/FINAL_PUSHED.json`。

---

### Post-push 远端验证记录（2026-12-29 19:42:28）

<!-- GITHUB_POST_PUSH -->

- FINAL_PUSHED: `{"time": "2026-12-29 19:40:27", "stage": "stage5_final_delivery", "all_done": true, "commit": "fd2554e286cd123401ce621ae4fb847792389b66", "remote_verified": true}`
- GITHUB_VERIFY: `{"time": "2026-12-29 19:40:27", "stage": "stage5_final_delivery", "commit": "fd2554e286cd123401ce621ae4fb847792389b66", "remote_verified": true}`

- 结论：Stage5最终交付提交已由GitHub API/远端SHA与tree校验；本Stage5b更新验收清单、最终审计、checkpoint/completion清单并推送验证记录由远端复核。

