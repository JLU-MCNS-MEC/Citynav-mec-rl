# K12-Joint-E 数学改动说明 (Math Change Design)

本文件记录 E1–E4 相对历史基线的唯一数学改动、实现坐标与验证要点。未列出的状态 (159 维 K11-A)、
联合动作执行物理、条件可行矩形、环境/约束、K10-A 奖励与训练任务序列均保持不变。

## 公共记号

- 状态 `s ∈ R^159`；MEC 节点数 `M=10`，可行节点 mask `m_feas ∈ {0,1}^10` 由能量/覆盖/时延条件决定。
- 物理资源：`P ∈ [0.05, 0.20] W`，`B ∈ [2, 10] MHz`。
- 各节点条件可行矩形 `[P_lo,m, Pmax] × [B_lo,m, Bmax]`；条件归一化变量 `u_P,m, u_B,m ∈ [-1,1]`。
- 物理资源映射（所有算法执行时不变）：
  `P_m = P_lo,m + 0.5(u_P,m + 1)(Pmax - P_lo,m)`，
  `B_m = B_lo,m + 0.5(u_B,m + 1)(Bmax - B_lo,m)`。
- Critic 输入（不变）：`[s, onehot(m) (10), p_norm, b_norm]`，其中 `p_norm=(P-Pmin)/(Pmax-Pmin)`，
  `b_norm=(B-Bmin)/(Bmax-Bmin)`（全局物理归一化，范围 `[0,1]`）。
- K10-A 原始奖励：`r_t = -0.9(c_t - c_{t-1}) + 1[t terminal]·(0.9 + 0.1 S)`，`c_t = D_t/(T_t·400)`；
  零服务终局 `r=0`；`gamma=1`。

## E1 SAC-Hybrid：统一归一化资源概率密度/熵空间

基线 K12-B `SAC-Original` 的 Actor 输出混合动作分布：MEC 离散类别 `p_m=softmax(logits masked)`，
P/B 各为高斯 `z~N(mu,sigma^2)` 经 `u=tanh(z)` 映射到条件归一化区间 `[-1,1]`。基线的 log-prob 在
Actor/温度中使用了物理仿射尺度项 `-log(scale_P)-log(scale_B)` 与 `tanh` Jacobian，而熵代理使用了
`tanh(mu)` 处的 Jacobian，导致熵/温度与 Critic 目标中的概率密度坐标不一致。

**E1 唯一改动**：统一在 `[-1,1]` 归一化资源坐标定义连续概率密度，不加物理仿射尺度项，且熵使用
实际重参数化样本；Actor、Critic target、温度更新共用同一 normalized joint log-prob。

对每个状态和 `M` 个可行节点：

1. 离散 MEC：`p_m = masked_softmax(logits, m_feas)`，非法节点概率严格为 0。
2. 连续资源：`z_P = mu_P + sigma_P * eps_P`，`z_B = mu_B + sigma_B * eps_B`，`u_P=tanh(z_P)`，
   `u_B=tanh(z_B)`；`log sigma` 由网络输出并在 `[-5, 0.5]` 裁剪（与基线一致）。
3. 归一化连续 log-prob（无仿射尺度项）：
   `log pi_P = log N(z_P; mu_P, sigma_P) - log(1 - tanh^2(z_P))`，
   `log pi_B = log N(z_B; mu_B, sigma_B) - log(1 - tanh^2(z_B))`。
   数值稳定实现：`log(1 - tanh^2 z) = 2*(log 2 - z - softplus(-2z))`。
4. 联合 log-prob（每个 MEC 候选一份连续项）：
   `log pi_joint(m, P, B | s) = log p_m + log pi_P + log pi_B`。
5. Twin Critics `Q1,Q2` 输入不变（状态 + one-hot MEC + 全局归一化物理资源），取
   `Q_min(s,m,P,B)=min(Q1,Q2)`。
6. Soft Bellman target（无 done 时 bootstrap，终局不 bootstrap）：
   `y = r + gamma * (1-done) * Σ_m p_m [ Q_min(s',m,P',B') - alpha * (log p_m + log pi_P' + log pi_B') ]`，
   目标网络为 `Q1_t,Q2_t`；`P',B'` 来自当前 Actor 在同一 `s'` 的重参数化样本（与基线一致）。
7. Actor loss：`L_pi = E_s[ Σ_m p_m ( alpha * log pi_joint(m) - Q_min(s,m,P,B) ) ]`，
   其中 `p_m` 与连续样本来自同一次前向和同一组 `eps`。
8. 温度自动调节（同一更新前分布/同一样本，detach，不改变符号）：
   - 实际熵：`H_mec = -Σ_m p_m log p_m`，`H_P = -log pi_P`，`H_B = -log pi_B`，
     `H_joint = H_mec + H_P + H_B`，`K_feas = Σ_m m_feas,m`。
   - 目标熵：`H_target = eta * (log K_feas + 2 log 2)`，`eta=0.5`。
   - 温度损失：`L_alpha = E[ log_alpha * (H_joint.detach() - H_target) ]`，
     更新后 `log_alpha` 裁剪到 `[log 1e-5, log 1e-3]`；`alpha_lr=3e-4`, `alpha_init=3e-4`。
   - 符号检查：`H_joint < H_target` 时 `dL_alpha/dlog_alpha < 0`，梯度下降使 `log_alpha`/`alpha`
     增大，反之减小；实现与原始 SAC 符号一致。
9. 物理执行映射、条件边界、Critic 输入与资源约束完全不变；熵/log-prob 中不含
   `log(scale_P)`、`log(scale_B)`，连续熵使用实际样本 `u` 而非 `tanh(mu)` 代理。

额外记录：alpha、上下限 clamp 命中、MEC/P/B/Joint 熵、目标熵、熵差、Actor/Critic loss、
Q1/Q2 均值、Bellman target、TD error、熵正则项、Gaussian mu/std、采样资源与确定性均值资源。

## E2 DDQN-Branch：Action Branching 结构化 Q 网络 + 真 Double DQN

基线 K12-B `DDQN-Original` 使用 `159→256→256→240` 直接输出 240 个联合 Q 值。动作空间严格保留：
`m∈{0..9}`，`P∈{0.05,0.10,0.15,0.20}` (4 档)，`B∈{2,4,5,6,8,10} MHz` (6 档)，
`action_id = 24*m + 6*p + b` ∈ [0,239]。

**E2 唯一改动**：Q 网络改为 Action Branching 结构，保留 Value/Advantage 分解与原始 240 掩码，
并使用真 Double DQN target；不启用 Standard DQN、PER 或额外奖励。

1. 共享主干：`159 → Linear 256 → ReLU → Linear 256 → ReLU`。
2. 输出 21 维：Value `V(s)` (1) + MEC advantage `A_m^raw` (10) + Power advantage `A_p^raw` (4)
   + Bandwidth advantage `A_b^raw` (6)。
3. 每个 advantage 分支独立中心化：`A_c = A^raw - mean(A^raw)`。
4. 组合 Q：`Q(s,m,p,b) = V(s) + A_m,c(m) + A_p,c(p) + A_b,c(b)`；
   广播为 `[B,10,4,6]` 后按 `action_id = 24*m+6*p+b` 顺序展平为 `[B,240]`。
5. 行为探索：
   - 随机探索（ε-greedy 的探索分支）：在当前可行 240 动作中均匀随机采样（不合法动作概率 0）；
   - 贪心：仅对可行 240 动作取 argmax，不使用各 head 独立 argmax 拼接。
6. 真 Double DQN target（n-step=5，`gamma=1`，目标网络每 200 次更新同步，`grad_clip=1`）：
   `a* = argmax_{a feasible at s'} Q_online(s', a)`，
   `y = R_n + gamma^n * (1 - done) * Q_target(s', a*)`。
   n-step 长度、终局 mask、可行 mask 与原 240 动作顺序完全保留；终局 `1-done=0` 不 bootstrap。
7. 优化器 Adam，LR 线性 `1e-4 → 3e-5` (4000 episodes)，batch 128，replay 50000，
   warmup 2000，update_every 4，epsilon `1→0.05`，hidden `[256,256]`。

额外诊断：每步/每检查点记录 240 Q 分布统计、Value 头、三分支 advantage 分布、各分支梯度范数、
TD error、Online/Target Q 差、Q abs max/mean/std、Power/BW 档位与 MEC 节点选择分布、epsilon 与真实
exploration_flag、联合动作覆盖数、动作熵；并在公开离线状态上对比基线计算 BW/Power Q ranking、
Spearman(Q,-latency)、最小/最大 BW 最高 Q 率、同 MEC latency regret、TD error 改善。

## E3 DDPG-A：MEC 条件化资源 Actor（30 维输出，单 Actor 单 Critic）

基线 K12-C `DDPG-2x256` 的 Actor 为 `159→256→256`，输出 10 MEC logits + 2 个全局资源 `u_P,u_B`
（共 12 维）；Critic 为单个 `159+12 → 256→256→1`，输入 one-hot MEC + 2 个归一化资源。
基线策略无法为不同 MEC 节点学习不同资源响应。

**E3 唯一改动**：Actor 连续资源参数化改为逐 MEC 条件头，其他配置/损失/目标/网络宽度不变。

1. 网络：共享主干 `159→256→256 ReLU`，输出 30 维：
   - MEC logits 10 维；
   - Power raw 10 维（每节点独立 `z_P,m`，`u_P,m = tanh(z_P,m)`）；
   - Bandwidth raw 10 维（每节点独立 `z_B,m`，`u_B,m = tanh(z_B,m)`）。
2. 每节点独立条件边界映射：
   `P_m = P_lo,m + 0.5(u_P,m+1)(Pmax - P_lo,m)`，
   `B_m = B_lo,m + 0.5(u_B,m+1)(Bmax - B_lo,m)`。
3. 执行：`pi = masked_softmax(logits)`，`m_sel = argmax_{m feasible} pi_m`；只执行选中节点自己的
   `P_{m_sel}, B_{m_sel}`，从不执行全部 10 组资源；ε 探索时在可行节点与 `[-1,1]` 均匀采样。
4. Critic 不变：单个 Critic 仍计算 `Q(s, m, P, B)`；对每个候选节点 `m`，使用该节点自己的
   one-hot + 全局归一化 `(P_m,B_m)` 计算 `Q_m = Q(s,m,P_m,B_m)`，不混用其他节点资源。
5. Actor loss：`L_pi = - E_s[ Σ_m pi_m · Q_m(s) ]`，`pi` 为 masked softmax（非法节点概率 0）。
6. 目标：Target Actor 具有相同 30 维结构；目标动作按 Target Actor 的确定性 MEC 选择 `argmax pi_t`
   并仅取该选中节点的 `P_m,B_m`；Target Critic 为原单个 Critic；Bellman target 与原 DDPG 相同。
7. 回放存储实际执行动作（执行的 MEC 与其物理资源全局归一化），Critic 监督不变；不新增第二 Critic、
   不做值分解、不改奖励、不改节点选择机制。
8. 超参：6000 episodes，hidden `[256,256]`，actor_lr=critic_lr=5e-5 固定，batch64，warmup2000，
   update_every4，replay50000，gamma1，tau0.005，epsilon `1→0.05`，Adam，ReLU，grad clip 1。

额外诊断：逐候选节点资源输出、逐节点 power/bandwidth 均值/标准差、不同 MEC 节点资源差异、
选中节点资源分布、条件资源头梯度范数、各节点 Q 值/均值、节点概率 vs Q 排序一致性(Spearman/top1)、
资源饱和、Actor/Critic loss、TD error、梯度范数；不抑制资源使用。

## E4 DDPG-B：双目标 Critic 监督分解（Q_nav/Q_lat）

基线 K12-C `DDPG-2x256` 使用单 Critic 回归总量奖励 `r`。E4 只改 Critic 监督与价值分解，
不添加 DDPG-A 的条件资源头，Actor 保持原始 12 维输出（10 MEC logits + 2 资源）。

1. 原始 K10-A 步奖励精确分解（保留 episode 总奖励不变）：
   对每个 transition（含终局前最后一步、终局与 max-step/无可行后续合并情形）：
   - `r_nav,t = S_i · 1[t terminal]`（成功终局指示；仅成功且 T>0 为 1，否则 0）；
   - `r_lat,t = -(c_t - c_{t-1}) + 1[t terminal 且 T>0]`
     （即原始单步延迟分量除以 0.9，加终局常数；零服务终局两分量均为 0）；
   - 恒等式：`r_original,t = 0.1 * r_nav,t + 0.9 * r_lat,t`（逐 transition 与整个 episode 均验证）。
   - 整个任务：`Σ_t r_nav,t = S_i`；`Σ_t r_lat,t = 1 - L_i/400`（T>0），零服务失败为 0；
     `Σ r_original = 0.1 S_i + 0.9(1 - L_i/400)`。
   - 边界情形（首步、非终局、成功/失败、max-step、无可行动作、零服务、最后动作与终局合并）
     均在验证脚本中逐项检查；不发明新的边界规则。
2. 双价值 Critic：原 Critic 输入不变（159 状态 + one-hot MEC 10 + 2 归一化资源），共享特征层
   `Linear(171,256)→ReLU→Linear(256,256)→ReLU`，两个独立标量头 `Q_nav(s,a)`、`Q_lat(s,a)`。
3. 目标（Target Actor 产生下一动作，与基线一致；Target Critic 双头软更新 tau=0.005）：
   `y_nav = r_nav + gamma(1-done) Q_nav_target(s',a')`，
   `y_lat = r_lat + gamma(1-done) Q_lat_target(s',a')`，
   `L_nav = SmoothL1(Q_nav, y_nav)`，`L_lat = SmoothL1(Q_lat, y_lat)`，
   `L_critic = 0.5 * (L_nav + L_lat)`（等权重 0.5/0.5）。
4. Actor loss：对每个候选 MEC 节点 `m` 用原始共享资源动作计算两个头，组合
   `Q_joint,m = 0.1 Q_nav(s,m,P,B) + 0.9 Q_lat(s,m,P,B)`，
   `L_actor = - E_s[ Σ_m pi_m · Q_joint,m ]`；保留原 MEC 概率加权方式与共享资源动作。
5. Replay 同时存原始 `r`、`r_nav`、`r_lat`、done 与全部原始状态/动作信息；不添加额外资源奖励、
   历史 SR 分母、动态权重、0.1/0.9 改动或启发式先验；超参同 DDPG-2x256。
6. 额外诊断：Q_nav/Q_lat/Q_joint、TD_error_nav/lat、L_nav/L_lat/L_critic、actor loss、终局成功奖励、
   延迟奖励、分解一致性误差；每 100 次 actor 更新在不修改梯度/不执行 optimizer step 的情况下，
   用 `torch.autograd.grad` 计算 nav target、lat target、weighted joint 的 actor 梯度范数、
   weighted/unweighted 梯度比、余弦相似度、元素级冲突比例、共享层梯度范数、不同导航阶段的
   target value 误差；不采用 PCGrad/投影/动态权重。

## 不变项清单

- 159 维 K11-A 状态、状态归一化、专家预测器与质量先验不变；
- 10 MEC、P/B 范围、条件可行矩形、执行物理、能耗/时延/覆盖/截止期约束不变；
- K10-A 奖励函数与 gamma=1 不变；不允许修改 reward/超参/网络（除上述指定改动）；
- 任务序列 `train1000_tasks.json` 与 6000 行 episode→task 映射完全复用（SHA 校验一致）；
- 不加载任何历史权重/优化器/replay；四组均从 Ep0 seed42 独立随机初始化；
- 不进行 Dev-300/C1/Val-Seen 新闭环测试，不自动启动 DQN 或下一阶段训练。
