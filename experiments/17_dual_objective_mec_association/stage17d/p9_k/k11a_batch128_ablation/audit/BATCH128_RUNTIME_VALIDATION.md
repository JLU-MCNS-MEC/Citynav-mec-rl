# BATCH128_RUNTIME_VALIDATION — 实际 Batch Size / 优化器 / 更新频率校验

Generated: 2026-12-29 13:33:37

所有数值直接读取正式训练 `updates.jsonl` / `history.jsonl` / checkpoint config 与 trainer 运行时断言；非静态推断。

| 算法 | 状态 | 已记录更新的batch | 首更新batch | 首更新network shape | tensor首维 | actor/critic batch | optimizer lr(实际/期望) | 更新频率/无梯度累积 | 失败文件 |
|---|---|---:|---:|---|---|---|---|---|---|
| DDQN | PASS | 98592 | 128 | [128, 159] | [[128, 159], [128, 10], [128], [128], [128, 159], [128, 10], [128]] | actor=None, critic=128 | {'opt': [0.001]} / 0.001 | {'global_step': 396368, 'updates': 98592, 'warmup_assumed': 2000, 'first_update_global_step': 2004, 'first_update_step_mod_update_every_4': True, 'updates_le_global_step_over_4': True, 'update_every': 4, 'no_grad_accumulation_equivalent_batch': True} | [] |
| DQN | PASS | 101744 | 128 | [128, 159] | [[128, 159], [128, 10], [128], [128], [128, 159], [128, 10], [128]] | actor=None, critic=128 | {'opt': [0.001]} / 0.001 | {'global_step': 408977, 'updates': 101744, 'warmup_assumed': 2000, 'first_update_global_step': 2004, 'first_update_step_mod_update_every_4': True, 'updates_le_global_step_over_4': True, 'update_every': 4, 'no_grad_accumulation_equivalent_batch': True} | [] |
| DDPG | PASS | 101774 | 128 | [128, 159] | [[128, 159], [128, 10], [128], [128], [128, 159], [128, 10], [128]] | actor=128, critic=128 | {'opt_q': [5e-05], 'opt_pi': [5e-05]} / 5e-05 | {'global_step': 409092, 'updates': 101774, 'warmup_assumed': 2000, 'first_update_global_step': 2000, 'first_update_step_mod_update_every_4': True, 'updates_le_global_step_over_4': True, 'update_every': 4, 'no_grad_accumulation_equivalent_batch': True} | [] |

## 单变量证明（行为差异仅 batch_size 64→128）

- **DDQN**: single_variable_batch_only=True; behavior differences=[{'field': 'batch_size', 'b64': 64, 'b128': 128, 'classification': 'intended_single_variable_batch_change'}]; hardcoded64_bad=[]; nstep=['nstep = K10NStep(5, replay) if algo == "ddqn" else None']; provenance=DDQN-D3 B64 uses K10NStep(5); B128 keeps n-step5 unchanged, only batch64->128.
- **DQN**: single_variable_batch_only=True; behavior differences=[{'field': 'batch_size', 'b64': 64, 'b128': 128, 'classification': 'intended_single_variable_batch_change'}]; hardcoded64_bad=[]; nstep=['nstep = K10NStep(5, replay) if algo in ("ddqn", "dqn") else None']; provenance=IMPORTANT INHERITED PROVENANCE: historical Standard DQN-B64 (bc_dqn_train.py) already used K10NStep(5) aligned with DDQN-D3; historical DQN_DDQN_IMPLEMENTATION_AUDIT documents n-step5; B128 keeps the same n-step5 unchanged and does NOT switch standard target/Dueling/PER/NoisyNet; only batch64->128.
- **DDPG**: single_variable_batch_only=True; behavior differences=[{'field': 'batch_size', 'b64': 64, 'b128': 128, 'classification': 'intended_single_variable_batch_change'}]; hardcoded64_bad=[]; nstep=['nstep = K10NStep(5, replay) if algo == "ddqn" else None']; provenance=DDPG-D2 has no n-step buffer (K10NStep only for ddqn/dqn); unchanged.

## 说明与注意事项

- 三个 trainer 在每次实际梯度更新时都断言 `actual_sampled_batch == cfg.batch == BATCH_SIZE == 128`，并校验所有 optimizer param group 的 LR 等于对应固定学习率（DDQN/DQN 1e-3，DDPG 5e-5）；不匹配会写 `BATCH_FAILURE.json`/`LR_FAILURE.json` 并退出。
- `sample_tensor_shapes` 由实际回放采样张量给出（按 Replay 返回顺序：state, feasible_mask, action, reward, next_state, next_mask, done），首维均为128；network input shape=[128,159]。DDPG actor/critic 数据计数均为128；DDQN/DQN critic/Q update数据计数128。
- 更新频率 `UPDATE_EVERY=4`、warmup=2000、target_sync=200、replay_cap=50000、gamma=1.0、tau=0.005、epsilon调度4000、seed42 全部未改；无梯度累积/等效批大小调整/学习率线性缩放。
- **DQN n-step继承说明（重要）**：历史 Standard DQN-B64 (`bc_dqn_train.py`) 已沿用 `K10NStep(5)` 与 DDQN-D3 对齐（历史 `DQN_DDQN_IMPLEMENTATION_AUDIT.md` 明确记录 n-step5）；B128消融保持 n-step5 不变，仅改变 batch 64→128，不切换 Dueling/PER/NoisyNet，也不更改标准 target 规则；此历史继承来源已突出记录，不构成额外变量变更。
- 历史固定1e-4 Batch128实验仅作为补充参考，不混入本次严格单变量核心结论。
