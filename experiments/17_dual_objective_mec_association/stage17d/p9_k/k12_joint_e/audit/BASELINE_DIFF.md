# K12-Joint-E 基线差异 (Baseline Diff)

所有基线均只读引用，不重新训练、不修改。本实验仅执行 4 组新训练与离线诊断/对比/绘图/报告。

| 组 | 新算法 | 对应历史基线 | 基线路径 (server) |
|---|---|---|---|
| E1 | SAC-Hybrid (4000 ep) | K12-Joint-B SAC-Original | `/data/citynav_mec/runs/p9_k/k12_joint_b/runs/K12-Joint-B-SAC-Original/history.jsonl` |
| E2 | DDQN-Branch (4000 ep) | K12-Joint-B DDQN-Original | `/data/citynav_mec/runs/p9_k/k12_joint_b/runs/K12-Joint-B-DDQN-Original/history.jsonl` |
| E3 | DDPG-A (6000 ep) | K12-Joint-C DDPG-2x256 | `/data/citynav_mec/runs/p9_k/k12_joint_c/runs/K12-Joint-C-DDPG-2x256/history.jsonl` |
| E4 | DDPG-B (6000 ep) | K12-Joint-C DDPG-2x256 | 同上 |
| 辅助 | — | K12-Joint-B PPO-2x256 (PPO-Continue6000), K12-Joint-C TD3-2x256, K12-Joint-B Standard DQN | `.../k12_joint_b/runs/K12-Joint-B-PPO-Continue6000/history.jsonl`, `.../k12_joint_c/runs/K12-Joint-C-TD3-2x256/history.jsonl`, `.../k12_joint_b/runs/K12-Joint-B-DQN-Original/history.jsonl` |

## 公共不变项（四组与各自基线一致）

- 状态：K11-A 159 维；任务序列和映射文件 SHA256 与历史一致
  (`tasks 651d9eab...`, `mapping b514e4ed...`)；seed=42；fresh Ep0 独立随机初始化。
- 联合动作空间：10 MEC，P∈[0.05,0.20]W，B∈[2,10]MHz；条件可行矩形映射与执行物理完全一致。
- K10-A 奖励：`0.1*S + 0.9*(1-L/400)`，gamma=1，逐 transition 与终局规则完全一致。
- 环境约束：battery/energy/deadline/coverage 与 K12-A/B/C 完全一致，无额外惩罚、预算或后处理。
- 网络宽度 hidden `[256,256]`；ReLU；Adam；replay 50000；warmup 2000；update_every 4；batch
  (SAC/DDQN 128, DDPG 64)；gamma=1；tau=0.005；6 个算法之外无新增算法。

## 精确差异表

### E1 SAC-Hybrid vs K12-B SAC-Original

| 项目 | SAC-Original | SAC-Hybrid (E1) |
|---|---|---|
| Actor 输出/主干 | 10 logits + 4 Gaussian params，2×256 | 相同 |
| Critic | twin JointCritic，输入 159+12 全局归一化物理动作 | 相同 |
| Actor/Critic LR | 3e-4→1e-4 (4000 ep) | 相同 |
| alpha | init3e-4，lr3e-4，min1e-5，max1e-3，eta0.5，auto True | 相同 |
| batch/replay/warmup/update/gamma/tau | 128/50000/2000/4/1.0/0.005 | 相同 |
| **连续资源 log-prob** | `logN(z)-log(1-tanh²u)-log(scale_P)-log(scale_B)`（物理仿射尺度项） | **无仿射尺度项**：`logN(z)-log(1-tanh²z)`，稳定 Jacobian `2(log2-z-softplus(-2z))` |
| **Actor/Critic target/温度坐标** | Actor 用物理 logp；温度熵代理使用 tanh(mu) 的 Jacobian proxy | **统一 normalized joint logp**；相同重参数化样本；实际样本熵 `H_mec+H_P+H_B`；target `eta(logK+2log2)`；同 pre-update 样本 detach 更新 |
| 奖励/环境/动作执行 | — | 完全不变 |

### E2 DDQN-Branch vs K12-B DDQN-Original

| 项目 | DDQN-Original | DDQN-Branch (E2) |
|---|---|---|
| Q 网络输出 | 159→256→256→240 直接 | **BranchQNet** 共享 159→256→256，21 头：V(1)+MEC adv(10)+Power adv(4)+BW adv(6)；各 adv 独立中心化，广播 [B,10,4,6] 展平 240 |
| 240 动作顺序 | `action_id=24*m+6*p+b`，mask 240 | 相同（严格保留 240 动作与 mask） |
| LR/batch/replay/warmup/update/gamma | 1e-4→3e-5 /128/50000/2000/4/1.0 | 相同 |
| target_sync / grad_clip / n_step / eps | 200 / 1.0 / 5 / 1→0.05 (4000) | 相同 |
| 目标计算 | 真 Double DQN (online argmax feasible + target eval) | **真 Double DQN**，显式同可行 mask 与 n-step/终局处理；无 Standard DQN/PER |
| 探索/贪心 | 可行 240 均匀随机 / feasible argmax | 相同；不使用各分支独立 argmax 拼接 |
| 奖励/环境 | — | 完全相同 |

### E3 DDPG-A vs K12-C DDPG-2x256

| 项目 | DDPG-2x256 | DDPG-A (E3) |
|---|---|---|
| Actor 主干/输出 | 159→256→256；10 logits + 2 全局资源 =12 | 共享主干相同；**10 logits + 10 Power raw + 10 BW raw =30**；逐节点独立 tanh 与条件边界映射 |
| 执行 | argmax MEC 取全局 P,B | argmax MEC 只取该节点自己的 `P_m,B_m`；从不执行全部10 |
| Critic | 单个 JointCritic 输入 state+onehot+2 normalized | **不变**；逐候选节点用其自身资源计算 `Q_m` |
| Actor loss | `-E[Q(s,m_Pi,P_Pi,B_Pi)]` (均用策略动作) | `-E[Σ_m pi_m Q_m(s)]`，masked softmax 概率加权 |
| Target Actor/Critic | 确定 Actor + 软更新 Critic | Target Actor 同30维结构，按确定性 MEC 选择后仅取该节点资源；Target Critic 原单个 |
| LR/batch/replay/warmup/update/gamma/tau/eps | 5e-5 /64/50000/2000/4/1.0/0.005/(1→0.05) | 相同（actor_lr=critic_lr=5e-5 固定） |
| 奖励 | — | 完全相同；无第二 Critic/值分解/额外奖励 |

### E4 DDPG-B vs K12-C DDPG-2x256

| 项目 | DDPG-2x256 | DDPG-B (E4) |
|---|---|---|
| Actor | 159→256→256；10 logits+2 resource=12 | **相同**（无 DDPG-A 条件头） |
| Critic | 单个 JointCritic 回归原始 r | **DualCritic**：同输入/共享 256→256，两个标量头 `Q_nav, Q_lat` |
| 监督奖励 | 原始总奖励 r | **精确分解** `r=0.1*r_nav+0.9*r_lat`；`r_nav` 成功终局指示，`r_lat=-(c_t-c_prev)+1[terminal & T>0]`；逐 transition/回合恒等 |
| Critic loss | SmoothL1(Q,r) | `0.5*(SmoothL1(Q_nav,y_nav)+SmoothL1(Q_lat,y_lat))` |
| Actor loss | `-E[Σ_m pi_m Q_m]` | `-E[Σ_m pi_m (0.1 Q_nav,m + 0.9 Q_lat,m)]`，同 MEC 概率加权/共享资源动作 |
| Target | Target Actor+Target Critic 软更新 | Target Actor 同原动作；Target Critic 双头软更新 tau=0.005 |
| Replay | s,a,r,s',done | 额外保存 r_nav,r_lat；原字段全保留；无额外奖励/动态权重/0.1/0.9 改动 |
| 其他超参/奖励/环境 | — | 完全相同 |

## 只读基线统计复用

最终分析与图 1–图 10 直接读取上述历史 `history.jsonl` 原始逐 episode 记录，使用统一 M100/M150/M200
滑动窗口（纯原始均值，无额外平滑）；不修改历史基线文件，不重训基线，也不把 E 的 checkpoint 用于
历史闭环评估。所有比较仅限训练曲线/训练统计/必要离线 Q 与资源诊断。
