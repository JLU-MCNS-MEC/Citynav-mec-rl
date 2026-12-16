# K7-D-SR 有效配置（Phase 2/3/4）

日期：2026-12-16 15:58:57。实验：K7-D-SR；不重训K7-D五DRL；不修改专家权重/159维状态/预测器/部署/通信/UAV/成功判定。

## 1. 质量先验

- 冻结文件：`/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k7_reward_mechanism_ablation/k7d_sr/reports/K7D_EXPERT_SR_PRIOR.json` SHA256 `a6e3f1ec39b6d79d6c11c410dfc07f9c1ba3b3eac8ec6a86f674cc353228f914`；生成时间 2026-12-16 15:58:57；校准任务集 fixed Dev-300 (300 tasks; training-side calibration, overlap with expert Stage14 training 294/300 + internal dev 6/300; not independent generalization)；任务清单SHA256 `a1477d253c240bdcc283331ba735cc93f4b701e5c07f38afb23c71d428c1e239`。

| 专家 | Checkpoint | SHA256 | Dev Macro-F1 | Dev闭环SR(Q_SR) |
|---|---|---|---:|---:|
| small | `/data/citynav_mec/runs/stage14/small_r3/checkpoints/Small-R3/best.pt` | `7c683276568610e8beb1119655ce368d95ba888ac4e6d6707e3df07f2a214c7b` | 0.613245 | 0.463333 |
| medium | `/data/citynav_mec/runs/stage14/medium/checkpoints/Medium/best.pt` | `ed025abc40ebc56f8a35fa182073373fc4feed7143c3072da680bd54a4e9c2a9` | 0.599474 | 0.316667 |
| ts | `/data/citynav_mec/runs/stage14/ts_ext/ts/seed42/checkpoints/best.pt` | `92f7e9caf135ee8c2a5cc19b219b19ec3e619730abb3a764b85dde88eb37e938` | 0.645911 | 0.603333 |
| tm | `/data/citynav_mec/runs/stage14/tm_r3/tm/seed42/checkpoints/best.pt` | `2adda2fd88f3eb4c79d27acc7ae2c5410be4a6bbf2bf26d1f8c5446f3b292fe9` | 0.642129 | 0.500000 |
| large | `/data/citynav_mec/runs/stage14/large_r4/large/seed42/checkpoints/best.pt` | `3296183d2426ba16a6d037fd69e17c3b06190140ceb54ebd8507d80805a38d0b` | 0.639459 | 0.553333 |

## 2. 新增策略配置

- Max-Quality-SR：可行集内Q_SR最大；平局均匀随机，`seed=42`，键 `sha256(seed|task_id|decision_step)`；无时延次级排序；不选不可行节点。
- Weighted05-SR：可行集内Q_SR与d_coll分别Min-Max归一化（分母0置0），`argmax 0.5*q_norm+0.5*(1-d_norm)`；其余规则继承Weighted05-F1。

## 3. 不变项

- K7-D奖励：`G=0.3*S+0.7*(1-D/80000)`，reward_a=0.3，reward_b=0.7，d_upper=80000.0，gamma=1.0；无历史SR分母；无奖励裁剪/门控。
- 任务集：Val-Seen 2498 / Val-Unseen 2826（manifest SHA256 `2da3781677e1376c7ff37ee029956c3a8d54aa0a85f81feca5858fe611123446`）；单进程连续非分片全量任务；动态历史SR状态空窗口初始0.5、任务内固定、任务后更新（仅状态/日志，不进入奖励）。
- 部署：official `experiments/mec_deployment_feasibility/results/mec_positions_k10.json` SHA256 `19441011d609b4f2f4bca3f245fbc0ed280e36c80a3b3a13fe72c5fb95008ff2`；Val-Unseen `experiments/mec_deployment_feasibility/results/mec_positions_k10_all_tasks.json` SHA256 `6f4593beff1c1b56c6f7480e10e6dcbe0a774c9094d588b4e4c99c2860525c42`。
- 专家池：`stage14r`，配置SHA256 `13b7055dd03142ae872f9f2e7eba1d2d2287d652023d7039cdcd1a4faac417f7`；归一化文件SHA256 `e69d30a88319a4b138629e9af945ec21c4fca613161eaa244f4ec3ae4b919932`；五专家checkpoint实际SHA与K7-D实际加载一致。
- 环境：`env500.json`/`k_common.K2Env`、Stage17 `EpisodeEnv17`、Stage14r专家池、159维状态/预测器未变；最大步数200；覆盖500m、d_max=400ms、能量预算等未变。

## 4. 复用方法与新方法

- 复用K7-D正式Val结果（重算核验）：DQN、SAC、TD3、DDPG、PPO、Min-Latency、Max-Quality-F1（K7-D标签Max-Quality-Pure，修正纯质量版）、Weighted05-F1。
- 本次新执行（四组）：Max-Quality-SR Val-Seen/Val-Unseen；Weighted05-SR Val-Seen/Val-Unseen。

## 5. 代码与测试

- 评测器 `k7d_sr/scripts/k7d_sr_eval.py` SHA256 `611a24b488f7d864c04b4c8b04fa5760fa0668cc29fb7277f436e5099723bc96`；单元测试 `tests/test_new_policies.py` 通过（见 `K7D_SR_BASELINE_UNIT_TEST_REPORT.md`）。

