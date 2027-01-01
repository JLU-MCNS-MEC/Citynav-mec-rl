# K12-Joint-DDPG-Hyperparam 网络与实现一致性审计

- 生成时间：2027-01-01 13:07:28（北京时间）
- 结论：H0/H1/H2/H3 均为 K12-Joint-C 原始 DDPG-2x256 实现（`JointActorCritic` deterministic 12维输出 + `JointCritic`，hidden_dims `[256,256]` ReLU），不是 DDPG-A(30输出)/DDPG-B(DualCritic)/三层256旧DDPG。

## 参数与结构

- Actor 参数量=109836；Target Actor=109836；Critic=110081；Target Critic=110081；四组配置共享同一网络构造函数，参数量一致。
- Actor 输出维度=12（10 MEC logits + raw_u_p + raw_u_b），输入 `(4,159)` → logits `[4, 10]`、raw_u_p `[4]`、raw_u_b `[4]`；Critic 输入 state159+12维动作输出 `[4]`。
- Actor 线性层：`['159->256', '256->256', '256->10', '256->2']`；Critic 线性层：`['171->256', '256->256', '256->1']`（2 个 256 隐藏层，ReLU）。
- H0 已有 stage_5000 checkpoint 严格加载进本实验网络结构：{'pi': True, 'pit': True, 'q': True, 'qt': True}（仅用于结构核验，绝不作为 H1/H2/H3 初始化或训练权重）。

## 源文件与关键函数一致性

| 文件 | K12-C SHA256 | 本实验 SHA256 | 字节一致 |
|---|---|---|---|
| j_action.py | `3c3ee18abfd0f5b1416528c104bf070d778b3a4e32092831e8728169251000c9` | `3c3ee18abfd0f5b1416528c104bf070d778b3a4e32092831e8728169251000c9` | True |
| j_env.py | `8fc980e0597a3104e2d640e257ae7ae6422c95dbc9d98628d6e205b55da336ea` | `8fc980e0597a3104e2d640e257ae7ae6422c95dbc9d98628d6e205b55da336ea` | True |
| j_nets.py | `4108a84f22abeb906afa632605937c915bc615d1fe93be7d14c43a24bc0fbd0e` | `4108a84f22abeb906afa632605937c915bc615d1fe93be7d14c43a24bc0fbd0e` | True |
| j_buffers.py | `2825db9251a2cc0f278c5be7a834c618e8720df2ad0945c7184f421b0eabe2d0` | `2825db9251a2cc0f278c5be7a834c618e8720df2ad0945c7184f421b0eabe2d0` | True |
| j_common.py | `d53d039438757a27954bb0a5e6d86dabe313ee1fa0fc42402b8dde73bd1761c2` | `d15669e781ccfaed621ec207c6f9e5376b709ab819b2a061d92f2390d7ad3100` | False |
| j_train.py | `6d5f2bd17321cde4b47f8782aa73f88055aeb16de0d1562f339546fac56dfff8` | `8fbdea3ac78c8efb47c8cf01b5f7ea3c257db3c7f43ca70df879c8a04e3b8b7f` | False |

| 关键函数 | 源码完全一致 | 说明 |
|---|---|---|
| make_agents | True | identical |
| set_lr_by_role | True | identical |
| read_opt_lrs | True | identical |
| q_all_mec | True | identical |
| execute_action_continuous | True | identical |
| update_ddpg | False | only read-only diagnostics appended to returned dict (td_error/td_error_abs_mean/td_error_signed_mean/batch_size_actual); optimizer/loss/update math unchanged |
| resource_episode_stats | True | identical |

## 与原始 trainer 的允许改动清单

- 仅在冻结副本 `scripts/j_train.py` 中加入：`--variant h1/h2/h3` 选择本实验配置；fresh 目录重复启动保护；checkpoint identity 增加 variant/task_name 校验；checkpoint/effective_config 增加 variant/batch_size/fixed_lr/参数量字段；history/checkpoint 增加只读诊断字段（td_error/td_error_abs_mean/td_error_signed_mean/actual_batch_size/GPU显存/initial_state指纹）与 route H 标签。
- `update_ddpg` 核心损失/梯度/优化器/target 更新代码在 `return {` 之前逐字节一致，仅在返回字典增加只读诊断键；不改变 RNG、网络、优化器或超参数。
- H0 初始权重未在历史中记录初始 SHA256，本项明确标记不可直接核验；不重新训练 H0。
