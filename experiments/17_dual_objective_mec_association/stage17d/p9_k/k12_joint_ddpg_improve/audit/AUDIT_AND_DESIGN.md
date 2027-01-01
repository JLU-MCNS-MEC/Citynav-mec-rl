# K12-Joint-DDPG-Improve Stage 0 Audit & Math Design

- 生成时间：2027-01-01 18:05:40
- 结论：PASS

## 统一配置继承 H2

- 两实验均继承 H2：hidden [256,256]、state159、Actor 12维、Batch64、固定 LR1e-4、Replay50000、warmup2000、update_every4、gamma1.0、tau0.005、epsilon1.0→0.05 over4000、grad_clip1.0、seed42、6000 episodes、1000任务×6轮。
- 共享参数与H2 effective config 逐字段一致：True。任务/映射 SHA 与H2一致：651d9eabb519a306106890a605a7163457367a7d306d4fbff5a566c3f0ccd4af / b514e4ed7f2a091d524e1fef008b789e7c50f68aff73d81147e77f5cddabd642。

## 真实 MEC-专家映射

- 从 env16.build_deployment_by_map 实测 24 个地图节点：['small', 'medium', 'ts', 'tm', 'large', 'small', 'medium', 'ts', 'tm', 'large']；索引映射 [0, 1, 2, 3, 4, 0, 1, 2, 3, 4]；专家顺序 ['small', 'medium', 'ts', 'tm', 'large']。

## DDPG-C Expert-Shared Structured Critic 数学设计

- `Q_nav(s,e_m)`: 共享状态编码器 159→256 ReLU；与专家 one-hot(5) 拼接 → 256 ReLU → 1。该分支不接收 MEC id、功率或带宽。相同状态+相同专家 → Q_nav 严格相等（smoke 实测最大差 0）。
- `Q_lat(s,m,p,b)`: 同一共享状态编码器(仅状态) 输出 256，与 H2 的12维动作表示(10节点one-hot + 全局归一化 p,b) 拼接 → 256 ReLU → 1。
- `Q_joint=0.1*Q_nav(s,e_m)+0.9*Q_lat(s,m,p,b)`；Actor 保持 H2 12维输出；Actor 目标 `J_C=E_s[sum_m pi_m(s) Q_joint(s,m,p_m,b_m)]`，候选资源使用 H2 节点条件下界映射。
- Critic 更新：`y_nav=r_nav+gamma(1-done)Q_nav_target(s',e_{m'})`；`y_lat=r_lat+gamma(1-done)Q_lat_target(s',m',p',b')`；`loss=0.5*(SmoothL1(q_nav,y_nav)+SmoothL1(q_lat,y_lat))`（与 DDPG-B 一致）。
- 结构近似声明：同一专家共享长期导航价值是结构性近似；剩余能量/未来状态可能受节点与资源影响，不宣称为严格 Bellman 恒等式。

## DDPG-D Dual-Objective Gradient Coordination 数学设计

- Critic 为 K12-Joint-E DDPG-B 的 `DualCritic`（shared trunk 171→256→256，`Q_nav(s,m,p,b)`, `Q_lat(s,m,p,b)` 均含完整联合动作），源代码 AST 与 DDPG-B 严格一致；损失同为 0.5(loss_nav+loss_lat)，目标同 DDPG-C。
- Actor 候选目标 `J_nav=E_s[sum_m pi_m Q_nav]`，`J_lat=E_s[sum_m pi_m Q_lat]`；用 `torch.autograd.grad` 计算真实 actor 参数梯度 `g_nav=∇J_nav, g_lat=∇J_lat`（最大化方向），`g_base=0.1*g_nav+0.9*g_lat`；pytoch optimizer 内部按梯度下降处理负号。
- 参数分组：A shared hidden (`body`), B MEC logits output (`mec_head`), C power output (`res_head` 第0行+bias[0]), D bandwidth output (`res_head` 第1行+bias[1])。
- 对 protected groups A,B 分别独立执行：若 `dot(g_base,g_nav)>=0` 则 `g_final=g_base`；若 `dot<0` 且 `||g_nav||>eps_norm` 则 `g_final=g_base - dot(g_base,g_nav)/(||g_nav||^2+eps_proj) * g_nav`；否则保持 g_base。C,D 组始终 `g_final=0.1*g_nav+0.9*g_lat` 不投影。eps_proj=eps_norm=eps_cos=1e-12。
- 协调后继续全局 `clip_grad_norm_(actor,1.0)`、Adam 固定学习率步进、soft_update targets。局限：投影仅保证原始梯度空间局部一阶性质；Adam 预条件/共享参数/有限学习率可能改变实际参数方向，不承诺严格 SR 不下降。

## 奖励精确分解（逐字复用 DDPG-B）

- `r_t = r_lat_raw_t + term_t`；`r_nav=1[done & success & T>0]`；`r_lat = r_lat_raw/0.9 + 1[done & T>0]`；零服务终止两者0；`r_t=0.1*r_nav+0.9*r_lat`。
- 数学等价性：smoke步级最大误差=0.0；episode累计最大误差=2.7755575615628914e-17。

## 与 H2 / DDPG-A / DDPG-B 的区别

- H2：单 Critic Q(s,m,p,b)（无条件共享约束）；Actor 12维。DDPG-C 将 Critic 分解为专家共享 Q_nav + 完整动作 Q_lat；DDPG-D 使用 DDPG-B 双分支 Q 且两分支均保留完整联合动作，并对 Actor 梯度做保护导航投影。
- DDPG-A：30维 MEC-conditioned 条件资源 Actor；本实验 C/D 均严格保持 H2 12维 Actor，不采用 DDPG-A。
- DDPG-B：双目标 Critic 且使用固定 LR=5e-5（历史配置），未做梯度协调；本实验 D 在 H2 LR=1e-4 下增加梯度协调，因此 D−H2 同时包含双目标 Critic 与梯度协调，不能严格单变量归因于投影（历史 DDPG-B 报告将一并引用说明）。

## Stage 0 核验结果

- config_diff：True；frozen j_action/j_env 字节一致：True/True；decompose/DualCritic AST一致：True/True；Actor AST一致：True；专家映射：True；H2只读校验：True；smoke：18/18。
